//! The streaming engine: audio in, one analysed frame per speaker step out.
//!
//! # Data flow per speaker
//!
//! Every speaker id seen by [`Engine::push`] gets its own state: a [`Prosody`] front end, a
//! [`SpeakerBaseline`], an [`EventDetector`], two step-level baselines (pitch range and pause
//! share), Kalman trackers for stress and arousal, a few short rings of recent frames and a
//! step accumulator.
//!
//! ```text
//! samples of speaker s -> Prosody (one FrameFeatures per 10 ms)
//!   per frame: EventDetector, gated SpeakerBaseline update, rings, step accumulator
//!   every step_ms: aggregate -> deviations vs the baseline -> deviation rules (fuzzy)
//!                  -> Kalman (stress, arousal) -> Frame -> ScoreBuilder
//! ```
//!
//! # One step
//!
//! A step is `step_ms / 10` frames of one speaker (at least 1, at most 1000). From its frames:
//!
//! * **speech share**: frames outside pauses that are voiced or at least -60 dBFS, over all
//!   frames;
//! * **pitch**: the median f0 (semitones) of the voiced frames, when at least a fifth of the
//!   step is voiced;
//! * **alpha ratio, level**: the mean over the voiced frames, or over the speech frames when
//!   none is voiced (so a whisper is still compared with the usual voiced spectrum);
//! * **CPPS**: the mean over the voiced frames;
//! * **pitch range**: p90 minus p10 of the voiced f0 over the last 2 s, at least 20 values;
//! * **pause share**: share of pause frames over the last 3 s;
//! * **envelope modulation**: the share of the 2 to 8 Hz band in the modulation of the frame
//!   level over the last second (a 100 point DFT, seven bins), scaled down when the level
//!   varies by less than 6 dB (a steady tone or hum is not syllabic speech);
//! * **events**: the largest score of each event over the step.
//!
//! # Rule inputs ([`crate::fuzzy::deviation`])
//!
//! | Input | From |
//! |-------|------|
//! | `pitch_dev_st` (and its shouting-range slot) | step median f0 minus the baseline median |
//! | `pitch_range_dev` | robust z of the pitch range against this speaker's range baseline |
//! | `tilt_dev_db` | minus the alpha ratio deviation (alpha is low over high band, the rule input is high over low) |
//! | `loudness_dev_db` | step level minus the median voiced level |
//! | `rate_dev_z` | not measured yet (`None`: its rules are skipped) |
//! | `pause_ratio_dev` | pause share minus this speaker's usual pause share |
//! | `voicing` | voiced frames over speech frames |
//! | `hnr_dev_db` | CPPS deviation |
//! | `speech_mod` | envelope modulation |
//! | `cry`, `scream`, `shout` | event scores |
//!
//! Rules run only once the speaker's baseline is warm and at least a quarter of the step is
//! speech. The fuzzy band comes from [`crate::fuzzy::Engine::infer_band`] with nominal input
//! uncertainties (1 st of pitch, 0.5 of range z, 1 dB of tilt and CPPS, 2 dB of level, 0.05 of
//! pause share).
//!
//! # Tracking
//!
//! Stress is tracked by a random-walk [`Kalman`] (process noise 15 per second, measurement
//! noise 120, on the 0 to 100 scale: the arousal preset scaled by 100 squared, a time constant
//! of about one second), weighted by the speech share of the step. Steps without speech, and
//! the time when the speaker is not heard (other speakers, [`Engine::silence`]), only predict,
//! so the uncertainty grows. The reported band is the tracked stress minus and plus the fuzzy
//! half-widths of the last scored step combined in quadrature with the tracker's standard
//! deviation, clamped to 0..100.
//!
//! Arousal is `0.5 + A / 4` clamped to 0..1, with `A` the weighted mean of the robust z of
//! pitch (weight 0.45), pitch range (0.20), spectral flatness (minus the alpha z, 0.20) and
//! level (0.15, weak because of phone gain control), each z clamped to plus or minus 4 and
//! missing ones left out of the mean. At the speaker's usual voice it is 0.5; it is tracked
//! with [`KalmanConfig::AROUSAL`]. The weights follow the research notes' illustrative recipe,
//! with level standing in for articulation rate.
//!
//! # Baseline policy
//!
//! Baselines learn from voiced frames only (the warm-up of [`crate::baseline`]: 10 s of voiced
//! frames), and only while the tracked stress is below 50 and no event (any score above 0.5) is
//! active. They freeze while stress is at or above 60 or an event is active, and thaw once
//! stress is below 50 again, so a long distressed stretch is not absorbed.
//!
//! # Time and speakers
//!
//! Each push carries its call time. A step's time is that of the end of its last 10 ms frame
//! (frame centre plus 5 ms), mapped through the push that completed it. [`Prosody`] is per
//! stream: when speakers alternate in one channel, each speaker's samples go to that speaker's
//! own front end, which sees its turns joined end to end. The first few frames of a new turn
//! (about 50 ms, the longest analysis frame) therefore mix the end of the previous turn, and
//! the smoothed level and pause detector carry over the turn boundary. The median and mean over
//! a step keep this small; it is the price of not resetting the front end at every turn.
//!
//! # Memory and determinism
//!
//! Per speaker about 50 KB, counted from the buffer sizes: the front end about 35 KB (analysis
//! span, YIN, a 1024 point FFT and the cepstral history), the six cue baselines about 10 KB,
//! the two step baselines about 2 KB, the rings 2.4 KB and the step buffers `4 * frames + 800`
//! bytes. The score builder keeps every scored step (about 41 bytes each, see
//! [`ScoreBuilder`]). Nothing allocates per 10 ms frame; each step allocates its `fired` list.
//! The output depends only on the samples, the times and the speaker ids, never on how the
//! samples were chunked, and nothing panics on empty or non-finite input.

use std::collections::BTreeMap;

use crate::baseline::{Baseline, BaselineConfig, HALVE_AT, SpeakerBaseline, WARMUP};
use crate::energy::SILENCE_DB;
use crate::events::{EventConfig, EventDetector, EventScores};
use crate::frame::{FrameFeatures, HOP_LEN, Prosody, ProsodyConfig, SAMPLE_RATE};
use crate::fuzzy::{Engine as FuzzyEngine, Outcome, deviation};
use crate::score::{CallScore, Reading, ScoreBuilder, Step, VocalEvents};
use crate::track::{Kalman, KalmanConfig};

/// Settings of the engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineConfig {
    /// Output step in milliseconds (one `Frame` per speaker step), default 100.
    pub step_ms: u32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self { step_ms: 100 }
    }
}

/// Deviations of the cues from the speaker's own baseline (None until the baseline is warm).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Cues {
    /// Median pitch over the step minus the baseline median, semitones.
    pub pitch_dev_st: Option<f32>,
    /// Pitch range (spread) over the last seconds relative to the baseline spread, semitones.
    pub pitch_range_dev_st: Option<f32>,
    /// Spectral balance deviation (alpha ratio, eGeMAPS direction, low over high band), dB.
    pub alpha_dev_db: Option<f32>,
    /// Loudness deviation, dB (weak on phones because of automatic gain control).
    pub loudness_dev_db: Option<f32>,
    /// Cepstral peak prominence deviation, dB.
    pub cpps_dev_db: Option<f32>,
    /// Share of voiced frames in the step, 0 to 1.
    pub voicing: f32,
    /// Share of pause frames over the last seconds, 0 to 1.
    pub pause_ratio: f32,
}

/// One analysed step for one speaker.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// Time at the end of the step, milliseconds from the start of the call.
    pub t_ms: u64,
    /// The speaker of this step.
    pub speaker: u32,
    /// Share of the step that was speech, 0 to 1.
    pub speech: f32,
    /// Stress 0 to 100 (tracked); None while the speaker's baseline is warming up, and on a
    /// step with too little speech to be read (the tracker then only predicts).
    pub stress: Option<f32>,
    /// Uncertainty band of stress (low, high). Reported from the tracker as soon as it has a
    /// value, also on steps without speech, where it widens.
    pub band: Option<(f32, f32)>,
    /// Arousal 0 to 1 from the cues (not from a neural network); None when stress is None.
    pub arousal: Option<f32>,
    /// The cue deviations that fed the rules.
    pub cues: Cues,
    /// Vocal event scores, 0 to 1.
    pub events: EventScores,
    /// Possibly restricted speech (whisper, very quiet): never read as calm.
    pub restricted_speech: bool,
    /// Names of the fuzzy rules that fired, strongest first.
    pub fired: Vec<&'static str>,
}

/// Most frames in one step (10 s).
const MAX_STEP_FRAMES: usize = 1000;
/// Frames of voiced f0 history for the pitch range (2 s).
const RANGE_FRAMES: usize = 200;
/// Fewest voiced values for a pitch range.
const MIN_RANGE_VOICED: usize = 20;
/// Frames of pause history for the pause share (3 s).
const PAUSE_FRAMES: usize = 300;
/// Frames of level history for the envelope modulation (1 s, so DFT bin k is k Hz).
const MOD_FRAMES: usize = 100;
/// Lowest modulation bin of the speech band, Hz.
const MOD_LO_BIN: usize = 2;
/// Highest modulation bin of the speech band, Hz.
const MOD_HI_BIN: usize = 8;
/// Level variation (standard deviation, dB) at which the modulation counts fully.
const MOD_DEPTH_DB: f64 = 6.0;
/// Below this level variance (dB squared) the envelope is steady: no modulation.
const MOD_MIN_VAR: f64 = 1.0;
/// Level floor of the envelope, dBFS (digital silence would dominate otherwise).
const MOD_FLOOR_DB: f32 = -90.0;
/// Smallest speech share of a step whose rules run.
const MIN_SPEECH: f32 = 0.25;
/// Tracked stress below which baselines learn.
const UPDATE_BELOW: f32 = 50.0;
/// Tracked stress at or above which baselines freeze.
const FREEZE_AT: f32 = 60.0;
/// Event score above which an event is active.
const EVENT_ON: f32 = 0.5;
/// Stress tracker: the arousal preset scaled from 0..1 to 0..100.
const STRESS_KALMAN: KalmanConfig = KalmanConfig { q: 15.0, r: 120.0 };
/// Arousal weights of the robust z of pitch, pitch range, flatness and level.
const AROUSAL_WEIGHTS: [f64; 4] = [0.45, 0.20, 0.20, 0.15];
/// Each arousal z is clamped to plus or minus this.
const AROUSAL_Z_CAP: f32 = 4.0;
/// Weighted z that moves arousal from 0.5 to 1.
const AROUSAL_Z_SPAN: f64 = 4.0;
/// Nominal uncertainty of the rule inputs for the fuzzy band.
const INPUT_SD: deviation::Inputs = deviation::Inputs {
    pitch_dev_st: Some(1.0),
    pitch_range_dev: Some(0.5),
    tilt_dev_db: Some(1.0),
    loudness_dev_db: Some(2.0),
    rate_dev_z: None,
    pause_ratio_dev: Some(0.05),
    voicing: None,
    hnr_dev_db: Some(1.0),
    speech_mod: None,
    cry: None,
    scream: None,
    shout: None,
};

/// `a / b` as a share (0 when `b` is 0).
#[allow(clippy::cast_precision_loss)] // frame counts are far below 2^24, exact in f32
fn ratio(a: usize, b: usize) -> f32 {
    if b == 0 { 0.0 } else { a as f32 / b as f32 }
}

/// A count as `f64`.
#[allow(clippy::cast_precision_loss)] // frame counts are far below 2^52
fn count_f64(n: usize) -> f64 {
    n as f64
}

/// Milliseconds as seconds.
#[allow(clippy::cast_precision_loss)] // call times stay far below 2^52 ms
fn ms_to_s(ms: u64) -> f64 {
    ms as f64 / 1000.0
}

/// Samples per millisecond at the input rate.
fn samples_per_ms() -> u64 {
    u64::from(SAMPLE_RATE) / 1000
}

/// Linear-interpolated quantile `prob` (0 to 1) of a sorted slice; `None` when empty.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)] // index arithmetic on slices of at most a few hundred values, pos >= 0
fn quantile(sorted: &[f32], prob: f32) -> Option<f32> {
    let last = sorted.len().checked_sub(1)?;
    let pos = prob.clamp(0.0, 1.0) * last as f32;
    let idx = (pos.floor() as usize).min(last);
    let frac = pos - idx as f32;
    let below = *sorted.get(idx)?;
    let above = sorted.get(idx + 1).copied().unwrap_or(below);
    Some(below + (above - below) * frac)
}

/// A fixed ring of the most recent values.
#[derive(Debug, Clone)]
struct Ring {
    buf: Vec<f32>,
    pos: usize,
    filled: usize,
}

impl Ring {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len.max(1)],
            pos: 0,
            filled: 0,
        }
    }

    fn push(&mut self, x: f32) {
        if let Some(slot) = self.buf.get_mut(self.pos) {
            *slot = x;
        }
        self.pos += 1;
        if self.pos >= self.buf.len() {
            self.pos = 0;
        }
        if self.filled < self.buf.len() {
            self.filled += 1;
        }
    }

    fn is_full(&self) -> bool {
        self.filled == self.buf.len()
    }

    /// The values held, in storage order (before the ring is full, `pos == filled`).
    fn held(&self) -> &[f32] {
        &self.buf[..self.filled]
    }

    /// Value `j` of a full ring, 0 being the oldest.
    fn chrono(&self, j: usize) -> f32 {
        let n = self.buf.len();
        self.buf.get((self.pos + j) % n).copied().unwrap_or(0.0)
    }
}

/// What is shared by every speaker of one engine.
#[derive(Debug, Clone)]
struct Shared {
    /// Frames per step.
    frames: usize,
    /// The deviation rule base.
    fuzzy: FuzzyEngine<'static>,
    /// `cos` and `sin` of `2 pi m / MOD_FRAMES`.
    twiddle: [[f32; 2]; MOD_FRAMES],
}

impl Shared {
    fn new(cfg: EngineConfig) -> Self {
        let frames = usize::try_from(cfg.step_ms / 10)
            .unwrap_or(MAX_STEP_FRAMES)
            .clamp(1, MAX_STEP_FRAMES);
        let mut twiddle = [[0.0f32; 2]; MOD_FRAMES];
        for (step, tw) in (0u32..).zip(twiddle.iter_mut()) {
            let angle = std::f64::consts::TAU * f64::from(step) / count_f64(MOD_FRAMES);
            *tw = [crate::narrow(angle.cos()), crate::narrow(angle.sin())];
        }
        Self {
            frames,
            fuzzy: deviation::engine(),
            twiddle,
        }
    }

    /// Step length in seconds.
    fn hop_s(&self) -> f64 {
        count_f64(self.frames) / 100.0
    }
}

/// Sums over the frames of the current step.
#[derive(Debug, Clone)]
struct StepAcc {
    frames: usize,
    voiced: usize,
    /// Frames that count as speech (see [`is_speech`]).
    speech: usize,
    /// Voiced f0 values, semitones (capacity: one step).
    f0: Vec<f32>,
    alpha_voiced: Mean,
    alpha_speech: Mean,
    db_voiced: Mean,
    db_speech: Mean,
    cpps: Mean,
    events: EventScores,
    /// End of the latest frame, in samples from the start of the call.
    end_sample: u64,
}

/// A running mean of finite values.
#[derive(Debug, Clone, Copy, Default)]
struct Mean {
    sum: f64,
    n: usize,
}

impl Mean {
    fn add(&mut self, x: f32) {
        if x.is_finite() {
            self.sum += f64::from(x);
            self.n += 1;
        }
    }

    fn get(self) -> Option<f32> {
        (self.n > 0).then(|| crate::narrow(self.sum / count_f64(self.n)))
    }
}

impl StepAcc {
    fn new(frames: usize) -> Self {
        Self {
            frames: 0,
            voiced: 0,
            speech: 0,
            f0: Vec::with_capacity(frames),
            alpha_voiced: Mean::default(),
            alpha_speech: Mean::default(),
            db_voiced: Mean::default(),
            db_speech: Mean::default(),
            cpps: Mean::default(),
            events: EventScores::default(),
            end_sample: 0,
        }
    }

    fn clear(&mut self) {
        self.frames = 0;
        self.voiced = 0;
        self.speech = 0;
        self.f0.clear();
        self.alpha_voiced = Mean::default();
        self.alpha_speech = Mean::default();
        self.db_voiced = Mean::default();
        self.db_speech = Mean::default();
        self.cpps = Mean::default();
        self.events = EventScores::default();
    }

    fn add(&mut self, f: &FrameFeatures, ev: &EventScores) {
        self.frames += 1;
        if is_speech(f) {
            self.speech += 1;
            self.alpha_speech.add(f.alpha);
            self.db_speech.add(f.db);
        }
        if f.voiced {
            self.voiced += 1;
            self.alpha_voiced.add(f.alpha);
            self.db_voiced.add(f.db);
            if let Some(cpps) = f.cpps {
                self.cpps.add(cpps);
            }
            if let Some(st) = f.f0_st.filter(|value| value.is_finite())
                && self.f0.len() < self.f0.capacity()
            {
                self.f0.push(st);
            }
        }
        let max = &mut self.events;
        max.cry = max.cry.max(ev.cry);
        max.laugh = max.laugh.max(ev.laugh);
        max.shout = max.shout.max(ev.shout);
        max.scream = max.scream.max(ev.scream);
        max.restricted = max.restricted.max(ev.restricted);
    }
}

/// Whether a frame counts as speech: outside a pause, and voiced or at least
/// [`SILENCE_DB`] loud. The level test drops the first 150 ms of a silence, which the causal
/// pause detector cannot flag yet, so digital silence never reads as a hushed voice.
fn is_speech(f: &FrameFeatures) -> bool {
    !f.pause && (f.voiced || f.db >= SILENCE_DB)
}

/// Whether any event score is above [`EVENT_ON`].
fn event_active(e: &EventScores) -> bool {
    [e.cry, e.laugh, e.shout, e.scream, e.restricted]
        .iter()
        .any(|&v| v > EVENT_ON)
}

/// The aggregated measurements of one step, before the baseline.
#[derive(Debug, Clone, Copy)]
struct StepStats {
    speech: f32,
    voicing: f32,
    voicing_speech: f32,
    pause_ratio: f32,
    f0: Option<f32>,
    alpha: Option<f32>,
    db: Option<f32>,
    cpps: Option<f32>,
    range: Option<f32>,
    speech_mod: Option<f32>,
}

/// A step's deviations from the speaker's baselines.
#[derive(Debug, Clone, Copy)]
struct Deviations {
    /// Whether the speaker's anchor baseline (f0) is warm.
    warm: bool,
    cues: Cues,
    range_z: Option<f32>,
    pause_dev: Option<f32>,
    /// Robust z of pitch, pitch range, flatness and level, for arousal.
    arousal_z: [Option<f32>; 4],
}

/// Everything one speaker needs besides the front end.
#[derive(Debug, Clone)]
struct Analysis {
    id: u32,
    /// Samples pushed to this speaker's front end so far.
    samples_in: u64,
    /// Half the front end's analysis span, samples.
    span_half: u64,
    baseline: SpeakerBaseline,
    range_base: Baseline,
    pause_base: Baseline,
    events: EventDetector,
    stress: Kalman,
    arousal: Kalman,
    frozen: bool,
    last_t_ms: Option<u64>,
    half_lo: f32,
    half_hi: f32,
    acc: StepAcc,
    f0_ring: Ring,
    pause_ring: Ring,
    db_ring: Ring,
    scratch: Vec<f32>,
}

/// One speaker: its front end and its analysis (split so both can be borrowed at once).
#[derive(Debug, Clone)]
struct Speaker {
    prosody: Prosody,
    an: Analysis,
}

impl Speaker {
    fn new(id: u32, shared: &Shared) -> Self {
        let prosody = Prosody::new(ProsodyConfig::default());
        let span_half = u64::try_from(prosody.span_len() / 2).unwrap_or(0);
        // step baselines warm after about 10 s of steps, like the frame baselines
        let step_warmup = u32::try_from(MAX_STEP_FRAMES / shared.frames)
            .unwrap_or(10)
            .max(10);
        let range_base = Baseline::new(BaselineConfig {
            lo: 0.0,
            hi: 30.0,
            bin_width: 0.25,
            warmup: step_warmup,
            mad_floor: 0.5,
            halve_at: HALVE_AT,
        });
        let pause_base = Baseline::new(BaselineConfig {
            lo: 0.0,
            hi: 1.0,
            bin_width: 0.01,
            warmup: step_warmup,
            mad_floor: 0.02,
            halve_at: HALVE_AT,
        });
        Self {
            prosody,
            an: Analysis {
                id,
                samples_in: 0,
                span_half,
                baseline: SpeakerBaseline::new(WARMUP),
                range_base,
                pause_base,
                events: EventDetector::new(EventConfig::default()),
                stress: Kalman::new(STRESS_KALMAN),
                arousal: Kalman::new(KalmanConfig::AROUSAL),
                frozen: false,
                last_t_ms: None,
                half_lo: 0.0,
                half_hi: 0.0,
                acc: StepAcc::new(shared.frames),
                f0_ring: Ring::new(RANGE_FRAMES),
                pause_ring: Ring::new(PAUSE_FRAMES),
                db_ring: Ring::new(MOD_FRAMES),
                scratch: Vec::with_capacity(RANGE_FRAMES),
            },
        }
    }
}

impl Analysis {
    /// Applies the baseline policy for the current state; returns whether baselines may learn.
    fn policy(&mut self, event: bool) -> bool {
        let stress = self.stress.value();
        if event || stress.is_some_and(|s| s >= FREEZE_AT) {
            self.frozen = true;
        } else if stress.is_none_or(|s| s < UPDATE_BELOW) {
            self.frozen = false;
        }
        if self.frozen {
            self.baseline.freeze();
            self.range_base.freeze();
            self.pause_base.freeze();
        } else {
            self.baseline.unfreeze();
            self.range_base.unfreeze();
            self.pause_base.unfreeze();
        }
        !self.frozen && !event && stress.is_none_or(|s| s < UPDATE_BELOW)
    }

    /// One 10 ms frame, from the push that started at call time `t_ms` after
    /// `samples_before` samples of this speaker. Returns the frame and score step when it
    /// completes a step.
    fn frame(
        &mut self,
        f: &FrameFeatures,
        t_ms: u64,
        samples_before: u64,
        shared: &Shared,
    ) -> Option<(Frame, Step)> {
        let ev = self.events.push(f, &self.baseline);
        let event = event_active(&ev);
        if self.policy(event) {
            self.baseline.update(f);
        }
        self.f0_ring
            .push(f.f0_st.filter(|_| f.voiced).unwrap_or(f32::NAN));
        self.pause_ring.push(if f.pause { 1.0 } else { 0.0 });
        let db = if f.db.is_finite() {
            f.db.clamp(MOD_FLOOR_DB, 0.0)
        } else {
            MOD_FLOOR_DB
        };
        self.db_ring.push(db);
        self.acc.add(f, &ev);
        let hop = u64::try_from(HOP_LEN).unwrap_or(160);
        let stream_end = f
            .index
            .saturating_mul(hop)
            .saturating_add(self.span_half)
            .saturating_add(hop / 2);
        self.acc.end_sample = t_ms
            .saturating_mul(samples_per_ms())
            .saturating_add(stream_end)
            .saturating_sub(samples_before);
        if self.acc.frames < shared.frames {
            return None;
        }
        let out = self.finish_step(shared);
        self.acc.clear();
        Some(out)
    }

    fn stats(&mut self) -> StepStats {
        let acc = &mut self.acc;
        let frames = acc.frames;
        let speech_frames = acc.speech.min(frames);
        let f0 = if acc.f0.len() >= (frames / 5).max(1) {
            acc.f0.sort_unstable_by(f32::total_cmp);
            quantile(&acc.f0, 0.5)
        } else {
            None
        };
        let pick = |voiced: Mean, speech: Mean| {
            if voiced.n > 0 {
                voiced.get()
            } else {
                speech.get()
            }
        };
        let held = self.pause_ring.held();
        let pauses = held.iter().filter(|&&v| v > 0.5).count();
        StepStats {
            speech: ratio(speech_frames, frames),
            voicing: ratio(acc.voiced, frames),
            voicing_speech: ratio(acc.voiced, speech_frames),
            pause_ratio: ratio(pauses, held.len()),
            f0,
            alpha: pick(acc.alpha_voiced, acc.alpha_speech),
            db: pick(acc.db_voiced, acc.db_speech),
            cpps: acc.cpps.get(),
            range: pitch_range(&self.f0_ring, &mut self.scratch),
            speech_mod: None,
        }
    }

    fn finish_step(&mut self, shared: &Shared) -> (Frame, Step) {
        let t_ms = self.acc.end_sample / samples_per_ms();
        let ev = self.acc.events;
        let mut st = self.stats();
        st.speech_mod = speech_modulation(&self.db_ring, &shared.twiddle);
        let dev = self.deviations(&st);
        // step baselines learn under the same policy as the frame baselines
        if st.voicing > 0.0 && self.policy(event_active(&ev)) {
            if let Some(range) = st.range {
                self.range_base.push(range);
            }
            self.pause_base.push(st.pause_ratio);
        }
        let dt = self
            .last_t_ms
            .map_or(0.0, |last| ms_to_s(t_ms.saturating_sub(last)));
        self.last_t_ms = Some(self.last_t_ms.map_or(t_ms, |last| last.max(t_ms)));
        let outcome = if dev.warm && st.speech >= MIN_SPEECH {
            Some(self.score_step(shared, &st, &dev, &ev, dt))
        } else {
            self.stress.predict(dt);
            self.arousal.predict(dt);
            None
        };
        self.output(t_ms, &st, dev.cues, ev, outcome.as_ref())
    }

    /// The deviations of a step from this speaker's baselines.
    fn deviations(&self, st: &StepStats) -> Deviations {
        let warm = self.baseline.is_warm();
        let base = &self.baseline;
        let diff =
            |cue: &Baseline, value: Option<f32>| value.and_then(|v| cue.diff(v)).filter(|_| warm);
        let range_z = st.range.and_then(|r| self.range_base.z(r)).filter(|_| warm);
        Deviations {
            warm,
            cues: Cues {
                pitch_dev_st: diff(&base.f0_st, st.f0),
                pitch_range_dev_st: diff(&self.range_base, st.range),
                alpha_dev_db: diff(&base.alpha, st.alpha),
                loudness_dev_db: diff(&base.db, st.db),
                cpps_dev_db: diff(&base.cpps, st.cpps),
                voicing: st.voicing,
                pause_ratio: st.pause_ratio,
            },
            range_z,
            pause_dev: diff(&self.pause_base, Some(st.pause_ratio)),
            arousal_z: [
                st.f0.and_then(|v| base.f0_st.z(v)),
                range_z,
                st.alpha.and_then(|v| base.alpha.z(v)).map(|z| -z),
                st.db.and_then(|v| base.db.z(v)),
            ],
        }
    }

    /// Runs the rules on a step with speech and folds the result into the trackers.
    fn score_step(
        &mut self,
        shared: &Shared,
        st: &StepStats,
        dev: &Deviations,
        ev: &EventScores,
        dt: f64,
    ) -> Outcome {
        let cues = &dev.cues;
        let inputs = deviation::Inputs {
            pitch_dev_st: cues.pitch_dev_st,
            pitch_range_dev: dev.range_z,
            tilt_dev_db: cues.alpha_dev_db.map(|alpha| -alpha),
            loudness_dev_db: cues.loudness_dev_db,
            rate_dev_z: None,
            pause_ratio_dev: dev.pause_dev,
            voicing: Some(st.voicing_speech),
            hnr_dev_db: cues.cpps_dev_db,
            speech_mod: st.speech_mod,
            cry: Some(ev.cry),
            scream: Some(ev.scream),
            shout: Some(ev.shout),
        };
        let out = shared
            .fuzzy
            .infer_band(&inputs.to_array(), &INPUT_SD.to_array());
        if let Some(stress) = out.stress {
            self.half_lo = (stress - out.lo.unwrap_or(stress)).max(0.0);
            self.half_hi = (out.hi.unwrap_or(stress) - stress).max(0.0);
        }
        self.stress.step(dt, out.stress, st.speech);
        self.arousal
            .step(dt, arousal_measure(dev.arousal_z), st.speech);
        out
    }

    /// The frame and the score step of a finished step.
    fn output(
        &self,
        t_ms: u64,
        st: &StepStats,
        cues: Cues,
        ev: EventScores,
        outcome: Option<&Outcome>,
    ) -> (Frame, Step) {
        let stress = self.stress.value().filter(|_| outcome.is_some());
        let band = match (self.stress.value(), self.stress.std()) {
            (Some(value), Some(sd)) => Some(widen(value, sd, self.half_lo, self.half_hi)),
            _ => None,
        };
        let arousal = self.arousal.value().filter(|_| stress.is_some());
        let constrained = outcome.map_or(0.0, |out| out.constrained);
        let fired: Vec<&'static str> = match outcome {
            Some(out) => out.fired().iter().map(|rule| rule.name).collect(),
            None => Vec::new(),
        };
        let active = stress.map(|value| Reading {
            speaker: self.id,
            stress: value,
            stress_lo: band.map(|edges| edges.0),
            stress_hi: band.map(|edges| edges.1),
            crying: Some(ev.cry),
            loudness_shift_db: cues.loudness_dev_db,
            arousal,
            constrained: Some(constrained.max(ev.restricted)),
        });
        let frame = Frame {
            t_ms,
            speaker: self.id,
            speech: st.speech,
            stress,
            band,
            arousal,
            cues,
            events: ev,
            restricted_speech: ev.restricted > EVENT_ON || constrained > EVENT_ON,
            fired,
        };
        let step = Step {
            t: ms_to_s(t_ms),
            speech: st.speech,
            active,
            events: VocalEvents {
                cry: ev.cry > EVENT_ON,
                shout: ev.shout > EVENT_ON,
                scream: ev.scream > EVENT_ON,
            },
        };
        (frame, step)
    }

    /// Advances this speaker's trackers to `end_ms` without a measurement.
    fn advance_to(&mut self, end_ms: u64) {
        if let Some(last) = self.last_t_ms {
            let dt = ms_to_s(end_ms.saturating_sub(last));
            self.stress.predict(dt);
            self.arousal.predict(dt);
            self.last_t_ms = Some(last.max(end_ms));
        }
    }
}

/// The tracked stress `x` with the fuzzy half-widths widened by the tracker's deviation.
fn widen(x: f32, sd: f32, half_lo: f32, half_hi: f32) -> (f32, f32) {
    let lo = x - half_lo.hypot(sd);
    let hi = x + half_hi.hypot(sd);
    (lo.clamp(0.0, 100.0), hi.clamp(0.0, 100.0))
}

/// p90 minus p10 of the voiced f0 held in `ring` (non-voiced frames are NaN).
fn pitch_range(ring: &Ring, scratch: &mut Vec<f32>) -> Option<f32> {
    scratch.clear();
    scratch.extend(ring.held().iter().copied().filter(|v| v.is_finite()));
    if scratch.len() < MIN_RANGE_VOICED {
        return None;
    }
    scratch.sort_unstable_by(f32::total_cmp);
    Some(quantile(scratch, 0.9)? - quantile(scratch, 0.1)?)
}

/// Share of the 2 to 8 Hz band in the level modulation of the last second, times the depth.
fn speech_modulation(ring: &Ring, twiddle: &[[f32; 2]; MOD_FRAMES]) -> Option<f32> {
    if !ring.is_full() || ring.buf.len() != MOD_FRAMES {
        return None;
    }
    let len = MOD_FRAMES;
    let mean = ring.buf.iter().map(|&v| f64::from(v)).sum::<f64>() / count_f64(len);
    let energy: f64 = ring
        .buf
        .iter()
        .map(|&v| {
            let dev = f64::from(v) - mean;
            dev * dev
        })
        .sum();
    let var = energy / count_f64(len);
    if var < MOD_MIN_VAR {
        return Some(0.0);
    }
    let mut band = 0.0f64;
    for bin in MOD_LO_BIN..=MOD_HI_BIN {
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for idx in 0..len {
            let dev = f64::from(ring.chrono(idx)) - mean;
            let [cos, sin] = twiddle[(bin * idx) % len];
            re += dev * f64::from(cos);
            im -= dev * f64::from(sin);
        }
        band += re * re + im * im;
    }
    // Parseval: the squared DFT magnitudes over all bins sum to len * energy, and bins k and
    // len - k mirror each other.
    let share = (2.0 * band / (count_f64(len) * energy)).clamp(0.0, 1.0);
    let depth = (var.sqrt() / MOD_DEPTH_DB).min(1.0);
    Some(crate::narrow(share * depth))
}

/// The arousal measurement from the robust z of pitch, range, flatness and level.
fn arousal_measure(z: [Option<f32>; 4]) -> Option<f32> {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (zi, weight) in z.iter().zip(AROUSAL_WEIGHTS) {
        if let Some(value) = zi.filter(|value| value.is_finite()) {
            num += weight * f64::from(value.clamp(-AROUSAL_Z_CAP, AROUSAL_Z_CAP));
            den += weight;
        }
    }
    (den > 0.0).then(|| crate::narrow((0.5 + num / den / AROUSAL_Z_SPAN).clamp(0.0, 1.0)))
}

/// Streaming analysis of one call. Deterministic: same input, same output.
#[derive(Debug)]
pub struct Engine {
    #[allow(dead_code)] // kept as given (Debug output); the derived values live in `shared`
    cfg: EngineConfig,
    shared: Shared,
    speakers: BTreeMap<u32, Speaker>,
    score: ScoreBuilder,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new(EngineConfig::default())
    }
}

impl Engine {
    /// A new engine for one call.
    #[must_use]
    pub fn new(cfg: EngineConfig) -> Self {
        let shared = Shared::new(cfg);
        let score = ScoreBuilder::new(shared.hop_s());
        Self {
            cfg,
            shared,
            speakers: BTreeMap::new(),
            score,
        }
    }

    /// Push 16 kHz mono samples spoken by `speaker`, starting at `t_ms` (time order per call;
    /// speakers come from the caller, e.g. diarization or a separate channel). Calls
    /// `on_frame` for every completed step.
    pub fn push<F: FnMut(&Frame)>(
        &mut self,
        speaker: u32,
        samples: &[f32],
        t_ms: u64,
        mut on_frame: F,
    ) {
        if samples.is_empty() {
            return;
        }
        let Engine {
            shared,
            speakers,
            score,
            ..
        } = self;
        let shared: &Shared = shared;
        let sp = speakers
            .entry(speaker)
            .or_insert_with(|| Speaker::new(speaker, shared));
        let Speaker { prosody, an } = sp;
        let before = an.samples_in;
        prosody.push(samples, |f| {
            if let Some((frame, step)) = an.frame(f, t_ms, before, shared) {
                score.push(&step);
                on_frame(&frame);
            }
        });
        an.samples_in = before.saturating_add(u64::try_from(samples.len()).unwrap_or(u64::MAX));
    }

    /// Mark `ms` milliseconds of silence for every speaker (trackers predict, nothing scored).
    pub fn silence(&mut self, t_ms: u64, ms: u32) {
        let end = t_ms.saturating_add(u64::from(ms));
        for sp in self.speakers.values_mut() {
            sp.an.advance_to(end);
        }
        let step_ms = u64::try_from(self.shared.frames).unwrap_or(1) * 10;
        let steps = u64::from(ms) / step_ms;
        for k in 1..=steps {
            let t = t_ms.saturating_add(k.saturating_mul(step_ms));
            self.score.push(&Step::silence(ms_to_s(t)));
        }
    }

    /// The call severity so far (callable at any time).
    #[must_use]
    pub fn call_score(&self) -> CallScore {
        self.score.finish()
    }
}
