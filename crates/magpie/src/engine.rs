//! The streaming engine: audio in, one analysed frame per speaker step out.
//!
//! # Data flow per speaker
//!
//! Every speaker id seen by [`Engine::push`] gets its own state: a [`Prosody`] front end, a
//! [`ModulationAnalyzer`] on the same samples, a [`RateTracker`], a [`SpeakerBaseline`], an
//! [`EventDetector`], three step-level baselines (pitch range, pause share and log
//! articulation rate), Kalman trackers for stress and arousal, a few short rings of recent
//! frames and a step accumulator.
//!
//! ```text
//! samples of speaker s -> Prosody (one FrameFeatures per 10 ms, f0 kept by hop index)
//!                      -> ModulationAnalyzer (one ModFeatures per 10 ms, same hop index)
//!   per hop (FrameFeatures joined with ModFeatures by index):
//!              EventDetector::push_with, RateTracker, gated SpeakerBaseline update, rings,
//!              step accumulator
//!   every step_ms: aggregate -> deviations vs the baseline -> deviation rules (fuzzy)
//!                  -> Kalman (stress, arousal) -> Frame -> ScoreBuilder
//! ```
//!
//! # Joining the two front ends
//!
//! [`Prosody`] and [`ModulationAnalyzer`] run on the same samples with the same analysis span
//! (the analyzer's `span_len` is set to [`Prosody::span_len`]), so both emit hop `k` when
//! sample `k * 160 + span_len` arrives, with the same `index` and `t_ms`. A push is fed to
//! them in sub-chunks of at most 64 hops: the sub-chunk goes to [`Prosody`] first, whose
//! frames are queued and whose f0 (converted to Hz, voiced frames only) is kept by index in a
//! 64-slot ring; then the same sub-chunk goes to the analyzer, which looks the f0 of each hop
//! up for its roughness (f0 beating is excluded), and each [`ModFeatures`] is paired with the
//! queued frame of the same index. A frame left without a partner (which the shared span
//! rules out) is processed without modulation features, in order. Both rings are fixed
//! arrays, so the join allocates nothing and does not depend on the chunking.
//!
//! # One step
//!
//! A step is `step_ms / 10` frames of one speaker (at least 1, at most 1000). The speech
//! share is measured over the step; the pitch, spectral, level and voicing inputs over the
//! last second of this speaker's frames (the 1 s blocks of research/arousal-stress.md: over
//! 100 ms a stressed syllable swings pitch by up to an octave and one unvoiced consonant
//! looks like a whisper):
//!
//! * **speech share**: frames of the step outside pauses that are voiced or at least
//!   -60 dBFS, over all frames of the step;
//! * **pitch**: the median f0 (semitones) of the voiced frames of the last second, when at
//!   least a fifth of it is voiced;
//! * **alpha ratio, level**: the median over the voiced frames of the last second, or over
//!   its speech frames when none is voiced (so a whisper is still compared with the usual
//!   voiced spectrum); medians, as the baselines they are compared with;
//! * **CPPS**: the median over the voiced frames of the last second;
//! * **voicing**: voiced frames over speech frames (pauses left out) of the last 3 s. A whisper
//!   is unvoiced for at least 2 s of a 3 s window (research/whispering.md: Carlin et al. held
//!   2 to 2.5 s, Diment et al. used 3 s), so the restricted-speech rules, whose "low voicing"
//!   is full at 0.2 and gone at 0.4, need most of 3 s unvoiced. Over one second, ordinary
//!   speech with a few unvoiced consonants, a word end or a breath reads as low as 0.1 and
//!   looked like a whisper; over 3 s it stays near its usual share (the low-arousal detector
//!   keeps the share of the last second);
//! * **pitch range**: p90 minus p10 of the voiced f0 over the last 2 s, at least 20 values;
//! * **pause share**: share of pause frames over the last 3 s;
//! * **articulation rate**: the [`RateTracker`]'s syllable nuclei per second of phonation
//!   over the last 4 s (at least 10 nuclei and 1 s of phonation), as it stands at the end of
//!   the step;
//! * **envelope modulation**: the share of the 2 to 8 Hz band in the modulation of the frame
//!   level over the last second (a 100 point DFT, seven bins), scaled down when the level
//!   varies by less than 6 dB (a steady tone or hum is not syllabic speech). This is kept
//!   rather than [`ModFeatures::syll_strength`]: the latter is a normalised autocorrelation
//!   with no depth gate (a faint but periodic envelope reads as strong), needs 1.5 s of
//!   signal and reads 0 on an irregular syllable train, while the rule input asks "is the
//!   envelope syllabic at all" (whisper versus stationary noise);
//! * **syllable rate**: [`ModFeatures::syll_hz`] of the last hop of the step (reported in
//!   [`Cues::syllable_hz`], not a rule input);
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
//! | `rate_dev_z` | robust z of `ln(articulation rate)` against this speaker's rate baseline (None until both are known: its rules are then skipped) |
//! | `pause_ratio_dev` | pause share minus this speaker's usual pause share |
//! | `voicing` | voiced frames over speech frames (last 3 s) |
//! | `hnr_dev_db` | CPPS deviation |
//! | `speech_mod` | envelope modulation |
//! | `cry`, `scream`, `shout` | event scores |
//!
//! Rules run once the speaker's f0 baseline has its cold start (1 s of voiced speech, see
//! below) and at least a quarter of the step is speech. The fuzzy band comes from
//! [`crate::fuzzy::Engine::infer_band`] with nominal input uncertainties (1 st of pitch, 0.5
//! of range z, 1 dB of tilt and CPPS, 2 dB of level, 0.05 of pause share, 0.5 of rate z: a
//! window of 10 to 20 nuclei carries 22 to 32 % of counting error, about half a z against a
//! log-rate spread near 0.1), each combined in quadrature with the standard error of the
//! baseline that input is measured against ([`Baseline::std_error`]), so the band is wide
//! while the baselines rest on a few seconds and narrows as they grow.
//!
//! The rate baseline holds `ln(articulation rate)` (log space, so 20 % faster and 20 % slower
//! are the same distance) from -1 to 3 (0.37 to 20 nuclei per second) in bins of 0.01 (1 %),
//! with a MAD floor of 0.05 (a spread under 5 % is never taken as the speaker's spread). It
//! starts after as many rated steps as cover 1 s, like the other step baselines.
//!
//! # Tracking
//!
//! Stress is tracked by a random-walk [`Kalman`] (process noise 15 per second, measurement
//! noise 120, on the 0 to 100 scale: the arousal preset scaled by 100 squared, a time constant
//! of about one second), weighted by the speech share of the step. Steps without speech, and
//! the time when the speaker is not heard (other speakers, [`Engine::silence`]), only predict,
//! so the uncertainty grows. So does a step on which the rules ran but none could fire (no
//! usable pitch and no other cue off the speaker's usual, for example): it is not a
//! measurement, so its [`Frame::stress`] is `None` (the band still carries the tracked value),
//! while its score step keeps the tracked value as the speaker's reading (the speaker is
//! talking, and the call score counts speech time and restricted speech from the readings).
//! Nothing defaults to the middle of the scale: a weak restricted-speech degree alone no longer
//! makes a stress of 50 (see [`crate::fuzzy::RuleBase::constrained_floor`]). The reported band
//! is the tracked stress minus and plus the fuzzy half-widths of the last scored step combined
//! in quadrature with the tracker's standard deviation, clamped to 0..100.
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
//! **Cold start.** Staged and real calls give each speaker short turns, often under 10 s of
//! voiced speech in all, so waiting for the stable baseline of [`crate::baseline`] (10 s)
//! left most turns unread. The frame baselines report from [`COLD_START`] (1 s of voiced
//! frames, the least voiced speech research/arousal-stress.md lets carry a reading) and the
//! step baselines from as many steps as cover 1 s. The baseline of a cue is the speaker's own
//! median from the start; what the cold start adds is its uncertainty, the standard error of
//! a median from `n_eff` = 2 values per voiced second, which widens the band (above) and
//! shrinks as `1 / sqrt(n_eff)`. No population prior shifts the location: the literature read
//! gives none for the phone-band spectral cues, and for f0 the spread between speakers (an
//! octave between registers) is far wider than one second of the speaker's own voice.
//!
//! Baselines learn from voiced frames only, and only while the tracked stress is below 50
//! and no event (any score above 0.5) is active. They freeze while stress is at or above 60 or
//! an event is active, and thaw once stress is below 50 again, so a long distressed stretch is
//! not absorbed. While frozen (and no event is active), a voiced frame whose f0 is below the
//! speaker's f0 median is still learned (asymmetric learning, research/arousal-stress.md), so a
//! baseline taken from a caller who started aroused comes down when they calm down.
//!
//! # Low vocal arousal ("possibly dissociated, not necessarily calm")
//!
//! Quiet, flat or frozen speech is not calm in this population (tonic immobility and
//! dissociation can present as a calm or flat voice, research/distress-scoring-psychology.md,
//! proposal 3), so each read step also carries a score `flat`, 0 to 1, reported in
//! [`Frame::low_arousal`] and fed to [`Reading::flat`] (on above 0.5). It is relative to the
//! SAME speaker's earlier speech in this call and fully deterministic. The rule is a first
//! engineering default, to be calibrated; the thresholds below are not measured values.
//!
//! Memberships (piecewise linear, `ramp_down(x, a, b)` is 1 at or below `a` and 0 at or above
//! `b`, `ramp_up` the mirror):
//!
//! | Name | Input | Membership |
//! |------|-------|------------|
//! | narrow | pitch range minus the speaker's range baseline, st | `ramp_down(-3, -1)` (0.5 at -2 st) |
//! | slow | `rate_dev_z` | `ramp_down(-1.5, -0.5)` (0.5 at z = -1) |
//! | paused | pause share minus the speaker's usual pause share | `ramp_up(0.05, 0.20)` |
//! | quiet | level deviation, dB | `0.6 * ramp_down(-10, -4)` (weak: phone gain control) |
//! | voiced | voiced share of the speech frames of the last second | `ramp_up(0.3, 0.6)` |
//! | aroused | tracked arousal | `ramp_up(0.55, 0.70)` |
//!
//! **Sustained evidence** of a step: `min(narrow, max(slow, paused, quiet), voiced,
//! 1 - restricted, 1 - aroused)`, with `restricted` the restricted-speech event score. A
//! whisper is unvoiced and has no pitch range, so it never reads flat: it stays
//! "constrained". Research/arousal-stress.md describes low arousal as lower pitch, slower and
//! narrow range, and research/speaking-rate-pauses.md hesitation with narrow range as
//! withdrawn; a narrow range is required, the other cues may stand in for each other.
//!
//! **Hold.** `held` is the time with evidence above 0.5 over the last `FLAT_WINDOW_S` (5 s)
//! of this speaker's steps, and `flat_sustained = min(gate, level)` with
//! `gate = (held - 1.5 s) / 3 s` clamped to 0..1 (0.5 at exactly 3 s held, 1 at 4.5 s) and
//! `level` the mean evidence of the held steps. So it reads above 0.5 only once about
//! `FLAT_HOLD_S` (3 s) of flat evidence sit within 5 s. A step with too little speech to be
//! read (a pause) carries the evidence of the step before: a pause inside a flat stretch
//! neither breaks it nor builds it from nothing.
//!
//! **Sharp drop after a peak.** `drop = min(ramp_up(peak, 55, 65), ramp_down(now, 30, 40),
//! ramp_down(range dev, -1.5, -0.5), voiced, 1 - restricted, 1 - aroused)`, with `peak` the
//! highest tracked stress of this speaker over the last `FLAT_DROP_WINDOW_S` (10 s) of its
//! steps and `now` the tracked stress after this step: stress fell from about 60 or more to
//! about 35 or less within 10 s and the pitch range narrowed. It counts above 0.5 once it
//! has stayed above 0.5 for `FLAT_DROP_HOLD_S` (1 s); otherwise it is capped at 0.5.
//!
//! `flat = max(flat_sustained, drop)`.
//!
//! **History.** Nothing is inferred from the first seconds alone: the evidence is 0 until the
//! speaker has `FLAT_MIN_SPEECH_S` (10 s) of speech (speech share times step length,
//! summed), and it needs the step baselines (cold start 1 s) for the range deviation. Before
//! that `flat` is `None` (not measured); it is also `None` on steps that are not read.
//!
//! **Baselines.** While the sustained or drop evidence of the previous step is above 0.5, the
//! three step baselines (pitch range, pause share, rate) do not learn, so a long flat stretch
//! is not absorbed into "the speaker's usual" (the frame baselines keep their own policy).
//! A speaker who stays flat for the rest of the call therefore keeps reading flat, which is
//! the intent: the comparison is with how they spoke earlier.
//!
//! # Third voices
//!
//! The engine scores every speaker it is given. An integrator who has a third voice on a
//! separate channel or a diarization id for it (a raised voice in the background of the
//! caller's line, not the caller and not the counsellor) calls [`Engine::mark_third_party`]
//! with that id. That speaker is analysed as usual (its own baselines, so its shouting is
//! measured against its own earlier voice), its frames are still delivered with
//! [`Frame::third_party`] set, but its steps are never scored as a caller: each of its steps
//! goes to the score as a step with no active reading and no call-level vocal events, carrying
//! only its shout score in [`Step::third_party_shout`]. That raises an
//! [`crate::score::AlertKind::ThirdPartyShouting`] alert after 1 s above 0.5 and never changes
//! the score. A separate step (rather than a field on the scored speaker's next step) keeps
//! the alert working while the caller is silent and never counts one shout twice. With several
//! marked speakers, a third-party step whose time does not move past the last third-party step
//! sent is dropped (the alert run needs increasing times). By default no speaker is marked
//! and `third_party_shout` is `None`.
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
//! Per speaker about 128 KB, counted from the buffer sizes: the front end about 44 KB (analysis
//! span, YIN, a 1024 point FFT with its tables and the cepstral history), the modulation
//! analyzer about 56 KB (two modulation spectrum tables, rings, a 128 point FFT), the rate
//! tracker about 5.6 KB (4 s of 12-byte slots and a level histogram), the six cue baselines
//! about 10 KB, the three step baselines about 5 KB, the rings 2.4 KB, the one-second block
//! of rule inputs 2 KB, the join of the two
//! front ends about 6 KB (64 queued frames and 64 f0 slots), the low-arousal detector
//! (5 s and 10 s of step values: 600 bytes at 100 ms steps, 6 KB at 10 ms steps) and the step
//! buffers about 100 bytes. The score builder keeps every scored step (about 41 bytes each,
//! see [`ScoreBuilder`]). Nothing allocates per 10 ms frame; each step allocates its `fired`
//! list.
//! The output depends only on the samples, the times and the speaker ids, never on how the
//! samples were chunked, and nothing panics on empty or non-finite input.

use std::collections::{BTreeMap, BTreeSet};

use crate::baseline::{Baseline, BaselineConfig, COLD_START, HALVE_AT, SpeakerBaseline};
use crate::energy::SILENCE_DB;
use crate::events::{EventConfig, EventDetector, EventScores};
use crate::frame::{FrameFeatures, HOP_LEN, Prosody, ProsodyConfig, SAMPLE_RATE};
use crate::fuzzy::{Engine as FuzzyEngine, Outcome, deviation};
use crate::modulation::{ModFeatures, ModulationAnalyzer, ModulationConfig};
use crate::pitch::st_to_hz;
use crate::rate::{RateConfig, RateTracker};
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
    /// Robust z of the articulation rate (log of syllable nuclei per second of phonation over
    /// the last 4 s) against this speaker's rate baseline; positive is faster than usual.
    /// None until the rate is measurable and its baseline is warm.
    pub rate_dev_z: Option<f32>,
    /// Syllabic rate of the voice envelope at the end of the step, Hz (2 to 8), when the
    /// envelope is periodic enough (from the modulation analysis, not compared with a
    /// baseline).
    pub syllable_hz: Option<f32>,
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
    /// Stress 0 to 100 (tracked); None while the speaker's baseline is warming up, on a step
    /// with too little speech to be read, and on a step where no rule could fire (the tracker
    /// then only predicts; [`Frame::band`] still carries the tracked value).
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
    /// Low vocal arousal, 0 to 1 (on above 0.5): the voice is markedly flatter and slower,
    /// more paused or quieter than this speaker's own earlier speech in the call, or arousal
    /// dropped sharply right after a high-stress stretch. Not necessarily calm (it may be
    /// frozen, exhausted or dissociated). None until the speaker has 10 s of speech, on steps
    /// that are not read (stress None) and for a third-party speaker. Fed to
    /// [`Reading::flat`]; see the module documentation for the rule.
    pub low_arousal: Option<f32>,
    /// The speaker was marked with [`Engine::mark_third_party`]: this frame is analysed but
    /// not scored as a caller (only its shout score reaches the call score, as
    /// [`Step::third_party_shout`]).
    pub third_party: bool,
    /// Names of the fuzzy rules that fired, strongest first.
    pub fired: Vec<&'static str>,
}

/// Most frames in one step (10 s).
const MAX_STEP_FRAMES: usize = 1000;
/// Frames of the block the rule inputs are aggregated over (1 s, research/arousal-stress.md).
const BLOCK_FRAMES: usize = 100;
/// Frames of voiced f0 history for the pitch range (2 s).
const RANGE_FRAMES: usize = 200;
/// Fewest voiced values for a pitch range.
const MIN_RANGE_VOICED: usize = 20;
/// Frames of the voiced share of speech for the voicing rule input (3 s: whisper is unvoiced for
/// at least 2 s of a 3 s window, research/whispering.md, while ordinary speech is voiced for
/// half or more of its speech frames).
const VOICING_FRAMES: usize = 300;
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
/// Hops of the join between the front end and the modulation analyzer: a push is fed to
/// both in sub-chunks of at most this many hops, and the join rings hold this many.
const JOIN_HOPS: usize = 64;
/// [`JOIN_HOPS`] as a hop index modulus.
const JOIN_HOPS_U64: u64 = 64;
/// Samples of one join sub-chunk.
const JOIN_SAMPLES: usize = JOIN_HOPS * HOP_LEN;
/// Rate baseline: lowest `ln(nuclei per second)` (0.37 per second).
const RATE_LN_LO: f32 = -1.0;
/// Rate baseline: highest `ln(nuclei per second)` (20 per second).
const RATE_LN_HI: f32 = 3.0;
/// Rate baseline bin width in log rate (1 % steps).
const RATE_LN_BIN: f32 = 0.01;
/// Rate baseline MAD floor in log rate (a 5 % spread).
const RATE_LN_MAD_FLOOR: f32 = 0.05;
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
/// Low arousal: least speech of the speaker (seconds) before anything is inferred.
const FLAT_MIN_SPEECH_S: f64 = 10.0;
/// Low arousal: frames of the window the sustained evidence is held over (5 s).
const FLAT_WINDOW_FRAMES: usize = 500;
/// Low arousal: seconds of held evidence at which the sustained score reaches 0.5.
const FLAT_HOLD_S: f64 = 3.0;
/// Low arousal: seconds over which the hold gate goes from 0 to 0.5 and from 0.5 to 1.
const FLAT_HOLD_RAMP_S: f64 = 1.5;
/// Low arousal: frames of the window searched for a stress peak before a drop (10 s).
const FLAT_DROP_WINDOW_FRAMES: usize = 1000;
/// Low arousal: seconds the drop evidence stays above 0.5 before it counts above 0.5.
const FLAT_DROP_HOLD_S: f64 = 1.0;
/// Low arousal: pitch range deviation (st) where "narrow" is 1 and 0.
const FLAT_NARROW_ST: (f32, f32) = (-3.0, -1.0);
/// Low arousal: pitch range deviation (st) where "narrowed" (drop path) is 1 and 0.
const FLAT_DROP_NARROW_ST: (f32, f32) = (-1.5, -0.5);
/// Low arousal: rate z where "slow" is 1 and 0.
const FLAT_SLOW_Z: (f32, f32) = (-1.5, -0.5);
/// Low arousal: pause share deviation where "paused" is 0 and 1.
const FLAT_PAUSE_DEV: (f32, f32) = (0.05, 0.20);
/// Low arousal: level deviation (dB) where "quiet" is 1 and 0.
const FLAT_QUIET_DB: (f32, f32) = (-10.0, -4.0);
/// Low arousal: weight of "quiet" (level is weak on phones because of gain control).
const FLAT_QUIET_WEIGHT: f32 = 0.6;
/// Low arousal: voiced share of the speech frames where "voiced" is 0 and 1.
const FLAT_VOICED: (f32, f32) = (0.3, 0.6);
/// Low arousal: tracked arousal where "aroused" is 0 and 1.
const FLAT_AROUSED: (f32, f32) = (0.55, 0.70);
/// Low arousal: stress peak where "was high" is 0 and 1.
const FLAT_PEAK: (f32, f32) = (55.0, 65.0);
/// Low arousal: tracked stress where "is low now" is 1 and 0.
const FLAT_LOW_NOW: (f32, f32) = (30.0, 40.0);
/// Nominal uncertainty of the rule inputs for the fuzzy band.
const INPUT_SD: deviation::Inputs = deviation::Inputs {
    pitch_dev_st: Some(1.0),
    pitch_range_dev: Some(0.5),
    tilt_dev_db: Some(1.0),
    loudness_dev_db: Some(2.0),
    rate_dev_z: Some(0.5),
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

/// 0 at or below `edges.0`, 1 at or above `edges.1`, linear between; 0 for NaN.
fn ramp_up(x: f32, edges: (f32, f32)) -> f32 {
    let (lo, hi) = edges;
    if x.is_nan() || x <= lo {
        0.0
    } else if x >= hi {
        1.0
    } else {
        (x - lo) / (hi - lo)
    }
}

/// 1 at or below `edges.0`, 0 at or above `edges.1`, linear between; 0 for NaN.
fn ramp_down(x: f32, edges: (f32, f32)) -> f32 {
    if x.is_nan() {
        0.0
    } else {
        1.0 - ramp_up(x, edges)
    }
}

/// What the low-arousal detector needs from one step of one speaker.
#[derive(Debug, Clone, Copy, Default)]
struct FlatInputs {
    /// Whether the step was read (warm baseline and enough speech).
    read: bool,
    /// Seconds of speech in the step (speech share times step length).
    speech_s: f64,
    /// Pitch range minus the range baseline, semitones.
    range_dev_st: Option<f32>,
    /// Robust z of the articulation rate.
    rate_z: Option<f32>,
    /// Pause share minus the speaker's usual pause share.
    pause_dev: Option<f32>,
    /// Level deviation, dB.
    loudness_dev_db: Option<f32>,
    /// Voiced share of the speech frames of the last second.
    voicing: f32,
    /// Restricted-speech event score of the step.
    restricted: f32,
    /// Tracked arousal after the step.
    arousal: Option<f32>,
    /// Tracked stress after the step.
    stress: Option<f32>,
}

impl FlatInputs {
    /// The gates shared by both paths: voiced, not a whisper, not aroused.
    fn gates(&self) -> f32 {
        let voiced = ramp_up(self.voicing, FLAT_VOICED);
        let not_restricted = 1.0 - self.restricted.clamp(0.0, 1.0);
        let not_aroused = self.arousal.map_or(1.0, |a| 1.0 - ramp_up(a, FLAT_AROUSED));
        voiced.min(not_restricted).min(not_aroused)
    }

    /// The sustained evidence: narrow range AND (slow OR paused OR quiet), gated.
    fn sustained(&self) -> f32 {
        let Some(range) = self.range_dev_st else {
            return 0.0;
        };
        let narrow = ramp_down(range, FLAT_NARROW_ST);
        let slow = self.rate_z.map_or(0.0, |z| ramp_down(z, FLAT_SLOW_Z));
        let paused = self.pause_dev.map_or(0.0, |d| ramp_up(d, FLAT_PAUSE_DEV));
        let quiet = self
            .loudness_dev_db
            .map_or(0.0, |d| FLAT_QUIET_WEIGHT * ramp_down(d, FLAT_QUIET_DB));
        narrow.min(slow.max(paused).max(quiet)).min(self.gates())
    }

    /// The drop evidence: stress `peak` of the last 10 s high, stress low now, range
    /// narrowed, gated.
    fn drop_evidence(&self, peak: Option<f32>) -> f32 {
        let (Some(range), Some(peak), Some(now)) = (self.range_dev_st, peak, self.stress) else {
            return 0.0;
        };
        ramp_up(peak, FLAT_PEAK)
            .min(ramp_down(now, FLAT_LOW_NOW))
            .min(ramp_down(range, FLAT_DROP_NARROW_ST))
            .min(self.gates())
    }
}

/// The low vocal arousal detector of one speaker (see the module documentation).
#[derive(Debug, Clone)]
struct FlatDetector {
    /// Step length, seconds.
    hop_s: f64,
    /// Seconds of this speaker's speech so far.
    speech_s: f64,
    /// Sustained evidence of the last 5 s of steps.
    evidence: Ring,
    /// Tracked stress of the last 10 s of steps (NaN when the step was not read).
    stress: Ring,
    /// Sustained evidence of the previous step (carried over steps that are not read).
    last: f32,
    /// Drop evidence of the previous step (carried likewise).
    last_drop: f32,
    /// Consecutive steps with the drop evidence above 0.5.
    drop_steps: usize,
}

impl FlatDetector {
    fn new(frames_per_step: usize, hop_s: f64) -> Self {
        let per = frames_per_step.max(1);
        Self {
            hop_s,
            speech_s: 0.0,
            evidence: Ring::new(FLAT_WINDOW_FRAMES.div_ceil(per)),
            stress: Ring::new(FLAT_DROP_WINDOW_FRAMES.div_ceil(per)),
            last: 0.0,
            last_drop: 0.0,
            drop_steps: 0,
        }
    }

    /// Whether the previous step showed low arousal: the step baselines then do not learn.
    fn holds_back(&self) -> bool {
        self.last.max(self.last_drop) > EVENT_ON
    }

    /// The highest tracked stress held, when any step was read.
    fn peak(&self) -> Option<f32> {
        self.stress
            .held()
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .reduce(f32::max)
    }

    /// The sustained score: the hold gate times the mean held evidence.
    fn sustained_score(&self) -> f32 {
        let (mut n, mut sum) = (0usize, 0.0f64);
        for &e in self.evidence.held() {
            if e > EVENT_ON {
                n += 1;
                sum += f64::from(e);
            }
        }
        if n == 0 {
            return 0.0;
        }
        let held_s = count_f64(n) * self.hop_s;
        let gate = ((held_s - (FLAT_HOLD_S - FLAT_HOLD_RAMP_S)) / (2.0 * FLAT_HOLD_RAMP_S))
            .clamp(0.0, 1.0);
        crate::narrow(gate.min(sum / count_f64(n)))
    }

    /// One step; returns the low-arousal score, `None` when not measured (not read, or the
    /// speaker has too little speech so far).
    fn step(&mut self, x: &FlatInputs) -> Option<f32> {
        let history = self.speech_s >= FLAT_MIN_SPEECH_S;
        if x.speech_s.is_finite() && x.speech_s > 0.0 {
            self.speech_s += x.speech_s;
        }
        let peak = self.peak();
        let now = x.stress.filter(|v| x.read && v.is_finite());
        self.stress.push(now.unwrap_or(f32::NAN));
        let (sustained, drop_ev) = if !x.read {
            (self.last, self.last_drop)
        } else if history {
            (x.sustained(), x.drop_evidence(peak))
        } else {
            (0.0, 0.0)
        };
        self.last = sustained;
        self.last_drop = drop_ev;
        self.evidence.push(sustained);
        if drop_ev > EVENT_ON {
            self.drop_steps = self.drop_steps.saturating_add(1);
        } else {
            self.drop_steps = 0;
        }
        // whole steps times the step length (with a tolerance), so 10 steps of 100 ms are 1 s
        let drop_held = count_f64(self.drop_steps) * self.hop_s >= FLAT_DROP_HOLD_S - 1e-9;
        let drop_score = if drop_held {
            drop_ev
        } else {
            drop_ev.min(EVENT_ON)
        };
        let score = self.sustained_score().max(drop_score).clamp(0.0, 1.0);
        (x.read && history).then_some(score)
    }
}

/// Slot of hop `index` in a join ring.
fn join_slot(index: u64) -> usize {
    usize::try_from(index % JOIN_HOPS_U64).unwrap_or(0)
}

/// The f0 of the most recent front-end frames, Hz, by hop index (NaN when unvoiced).
#[derive(Debug, Clone)]
struct HopF0 {
    slots: [(u64, f32); JOIN_HOPS],
}

impl HopF0 {
    fn new() -> Self {
        Self {
            slots: [(u64::MAX, f32::NAN); JOIN_HOPS],
        }
    }

    /// Keeps the f0 of frame `f`.
    fn set(&mut self, f: &FrameFeatures) {
        let hz = f
            .f0_st
            .filter(|st| f.voiced && st.is_finite())
            .map_or(f32::NAN, st_to_hz);
        if let Some(slot) = self.slots.get_mut(join_slot(f.index)) {
            *slot = (f.index, hz);
        }
    }

    /// The f0 of hop `index`, Hz, when that frame is held and voiced.
    fn get(&self, index: u64) -> Option<f32> {
        self.slots
            .get(join_slot(index))
            .filter(|slot| slot.0 == index)
            .map(|slot| slot.1)
            .filter(|hz| hz.is_finite())
    }
}

/// Front-end frames waiting for the modulation features of the same hop, oldest first.
#[derive(Debug, Clone)]
struct FrameQueue {
    buf: [Option<FrameFeatures>; JOIN_HOPS],
    head: usize,
    len: usize,
}

impl FrameQueue {
    fn new() -> Self {
        Self {
            buf: [None; JOIN_HOPS],
            head: 0,
            len: 0,
        }
    }

    /// Queues a frame. A sub-chunk yields at most [`JOIN_HOPS`] frames and the queue is
    /// drained after each, so it never overflows; if it did, the oldest frame would be
    /// dropped rather than panic.
    fn push(&mut self, f: &FrameFeatures) {
        if self.len == JOIN_HOPS {
            let _ = self.pop();
        }
        if let Some(slot) = self.buf.get_mut((self.head + self.len) % JOIN_HOPS) {
            *slot = Some(*f);
            self.len += 1;
        }
    }

    /// Index of the oldest queued frame.
    fn front(&self) -> Option<u64> {
        if self.len == 0 {
            return None;
        }
        self.buf
            .get(self.head)
            .and_then(Option::as_ref)
            .map(|f| f.index)
    }

    /// Takes the oldest queued frame.
    fn pop(&mut self) -> Option<FrameFeatures> {
        if self.len == 0 {
            return None;
        }
        let f = self.buf.get_mut(self.head).and_then(Option::take);
        self.head = (self.head + 1) % JOIN_HOPS;
        self.len -= 1;
        f
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Takes the oldest queued frame when its index is below `index`.
    fn pop_before(&mut self, index: u64) -> Option<FrameFeatures> {
        if self.front().is_some_and(|front| front < index) {
            self.pop()
        } else {
            None
        }
    }

    /// Takes the oldest queued frame when its index is `index`.
    fn pop_at(&mut self, index: u64) -> Option<FrameFeatures> {
        if self.front() == Some(index) {
            self.pop()
        } else {
            None
        }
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
    events: EventScores,
    /// Syllabic rate of the latest hop with modulation features.
    syll_hz: Option<f32>,
    /// End of the latest frame, in samples from the start of the call.
    end_sample: u64,
}

impl StepAcc {
    fn new() -> Self {
        Self {
            frames: 0,
            voiced: 0,
            speech: 0,
            events: EventScores::default(),
            syll_hz: None,
            end_sample: 0,
        }
    }

    fn clear(&mut self) {
        self.frames = 0;
        self.voiced = 0;
        self.speech = 0;
        self.events = EventScores::default();
        self.syll_hz = None;
    }

    fn add(&mut self, f: &FrameFeatures, ev: &EventScores) {
        self.frames += 1;
        if is_speech(f) {
            self.speech += 1;
        }
        if f.voiced {
            self.voiced += 1;
        }
        let max = &mut self.events;
        max.cry = max.cry.max(ev.cry);
        max.laugh = max.laugh.max(ev.laugh);
        max.shout = max.shout.max(ev.shout);
        max.scream = max.scream.max(ev.scream);
        max.restricted = max.restricted.max(ev.restricted);
    }
}

/// One frame as the rule inputs need it.
#[derive(Debug, Clone, Copy)]
struct BlockFrame {
    /// f0 in semitones when voiced, else NaN.
    f0: f32,
    alpha: f32,
    db: f32,
    /// CPPS when voiced and measured, else NaN.
    cpps: f32,
    voiced: bool,
    speech: bool,
}

/// The rule inputs measured over the last second of frames.
#[derive(Debug, Clone, Copy)]
struct BlockSummary {
    f0: Option<f32>,
    alpha: Option<f32>,
    db: Option<f32>,
    cpps: Option<f32>,
    voicing_speech: f32,
}

/// The last [`BLOCK_FRAMES`] frames of one speaker. The level, pitch, spectral and voicing
/// inputs of the rules are aggregated over this block rather than over one step, as the
/// research notes aggregate them (1 s blocks of voiced frames, research/arousal-stress.md):
/// over 100 ms a stressed syllable or a word onset swings pitch by an octave and an unvoiced
/// consonant reads as a whisper.
#[derive(Debug, Clone)]
struct Block {
    buf: Vec<BlockFrame>,
    pos: usize,
}

impl Block {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(BLOCK_FRAMES),
            pos: 0,
        }
    }

    fn push(&mut self, f: &FrameFeatures) {
        let item = BlockFrame {
            f0: f
                .f0_st
                .filter(|st| f.voiced && st.is_finite())
                .unwrap_or(f32::NAN),
            alpha: f.alpha,
            db: f.db,
            cpps: f.cpps.filter(|_| f.voiced).unwrap_or(f32::NAN),
            voiced: f.voiced,
            speech: is_speech(f),
        };
        if self.buf.len() < BLOCK_FRAMES {
            self.buf.push(item);
        } else if let Some(slot) = self.buf.get_mut(self.pos) {
            *slot = item;
        }
        self.pos = (self.pos + 1) % BLOCK_FRAMES;
    }

    /// Median voiced f0 (when at least a fifth of the block is voiced), the median alpha
    /// ratio and level over the voiced frames (over the speech frames when none is voiced),
    /// the median CPPS over the voiced frames and the voiced share of the speech frames.
    /// Medians, because each is compared with the median of the speaker's baseline: the mean
    /// of frame levels in dB sits below their median (the decaying ends of words), which read
    /// as a hushed voice on ordinary speech.
    fn summary(&self, scratch: &mut Vec<f32>) -> BlockSummary {
        let (mut voiced, mut speech) = (0usize, 0usize);
        for b in &self.buf {
            speech += usize::from(b.speech);
            voiced += usize::from(b.voiced);
        }
        let mut median_of = |pick: &dyn Fn(&BlockFrame) -> Option<f32>, min: usize| {
            scratch.clear();
            scratch.extend(self.buf.iter().filter_map(pick).filter(|v| v.is_finite()));
            if scratch.len() < min.max(1) {
                return None;
            }
            scratch.sort_unstable_by(f32::total_cmp);
            quantile(scratch, 0.5)
        };
        let f0 = median_of(&|b| b.voiced.then_some(b.f0), self.buf.len() / 5);
        let (alpha, db) = if voiced > 0 {
            (
                median_of(&|b| b.voiced.then_some(b.alpha), 1),
                median_of(&|b| b.voiced.then_some(b.db), 1),
            )
        } else {
            (
                median_of(&|b| b.speech.then_some(b.alpha), 1),
                median_of(&|b| b.speech.then_some(b.db), 1),
            )
        };
        let cpps = median_of(&|b| b.voiced.then_some(b.cpps), 1);
        BlockSummary {
            f0,
            alpha,
            db,
            cpps,
            voicing_speech: ratio(voiced, speech),
        }
    }
}

/// The voiced share of the speech frames over the last [`VOICING_FRAMES`] frames of one speaker
/// (fixed ring, running counts).
#[derive(Debug, Clone)]
struct VoicedShare {
    /// Per frame: bit 0 speech, bit 1 voiced speech.
    flags: [u8; VOICING_FRAMES],
    pos: usize,
    speech: usize,
    voiced: usize,
}

impl VoicedShare {
    fn new() -> Self {
        Self {
            flags: [0; VOICING_FRAMES],
            pos: 0,
            speech: 0,
            voiced: 0,
        }
    }

    fn push(&mut self, f: &FrameFeatures) {
        let speech = is_speech(f);
        let flag = u8::from(speech) | (u8::from(speech && f.voiced) << 1);
        let old = std::mem::replace(&mut self.flags[self.pos], flag);
        self.speech = self.speech + usize::from(speech) - usize::from(old & 1);
        self.voiced = self.voiced + usize::from(flag >> 1) - usize::from(old >> 1);
        self.pos = (self.pos + 1) % VOICING_FRAMES;
    }

    /// Voiced over speech frames (0 without speech).
    fn share(&self) -> f32 {
        ratio(self.voiced, self.speech)
    }
}

/// Whether a frame counts as speech: outside a pause, and voiced or at least
/// [`SILENCE_DB`] loud. The level test drops the first 150 ms of a silence, which the causal
/// pause detector cannot flag yet, so digital silence never reads as a hushed voice.
fn is_speech(f: &FrameFeatures) -> bool {
    !f.pause && (f.voiced || f.db >= SILENCE_DB)
}

/// Whether the rules measured a stress on a step. On a step whose rules ran but where none could
/// fire (for example no usable pitch and no other cue off the speaker's usual) the tracker only
/// predicts, as on a step without speech, and the frame does not report the held value as a
/// new measurement (its band still carries it). The low-arousal detector still reads the step:
/// it has its own rule and needs no stress rule to fire.
fn measured(outcome: Option<&Outcome>) -> bool {
    outcome.is_some_and(|out| out.stress.is_some())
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
    /// Voiced share of the speech frames over the last 3 s (the voicing rule input).
    voicing_sustained: f32,
    pause_ratio: f32,
    f0: Option<f32>,
    alpha: Option<f32>,
    db: Option<f32>,
    cpps: Option<f32>,
    range: Option<f32>,
    speech_mod: Option<f32>,
    /// Articulation rate, nuclei per second of phonation (finite and positive).
    artic: Option<f32>,
    syll_hz: Option<f32>,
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
    /// Baseline of `ln(articulation rate)`.
    rate_base: Baseline,
    rate: RateTracker,
    events: EventDetector,
    stress: Kalman,
    arousal: Kalman,
    frozen: bool,
    last_t_ms: Option<u64>,
    half_lo: f32,
    half_hi: f32,
    acc: StepAcc,
    /// The last second of frames, for the rule inputs.
    block: Block,
    /// The voiced share of the speech of the last 3 s, for the voicing rule input.
    voiced_share: VoicedShare,
    f0_ring: Ring,
    pause_ring: Ring,
    db_ring: Ring,
    scratch: Vec<f32>,
    /// The low vocal arousal detector.
    flat: FlatDetector,
}

/// One speaker: its two front ends, their join and its analysis (split so all can be
/// borrowed at once).
#[derive(Debug, Clone)]
struct Speaker {
    prosody: Prosody,
    modulation: ModulationAnalyzer,
    f0_hz: HopF0,
    pending: FrameQueue,
    an: Analysis,
}

impl Speaker {
    fn new(id: u32, shared: &Shared) -> Self {
        let prosody = Prosody::new(ProsodyConfig::default());
        let span_half = u64::try_from(prosody.span_len() / 2).unwrap_or(0);
        // step baselines start after as many steps as cover the cold start of the frame
        // baselines (1 s), their standard error widening the band until they settle
        let cold = usize::try_from(COLD_START).unwrap_or(100);
        let step_warmup = u32::try_from(cold.div_ceil(shared.frames))
            .unwrap_or(1)
            .max(1);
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
        let rate_base = Baseline::new(BaselineConfig {
            lo: RATE_LN_LO,
            hi: RATE_LN_HI,
            bin_width: RATE_LN_BIN,
            warmup: step_warmup,
            mad_floor: RATE_LN_MAD_FLOOR,
            halve_at: HALVE_AT,
        });
        let modulation = ModulationAnalyzer::new(ModulationConfig {
            span_len: prosody.span_len(),
            ..ModulationConfig::DEFAULT
        });
        Self {
            prosody,
            modulation,
            f0_hz: HopF0::new(),
            pending: FrameQueue::new(),
            an: Analysis {
                id,
                samples_in: 0,
                span_half,
                baseline: SpeakerBaseline::new(COLD_START),
                range_base,
                pause_base,
                rate_base,
                rate: RateTracker::new(RateConfig::default()),
                events: EventDetector::new(EventConfig::default()),
                stress: Kalman::new(STRESS_KALMAN),
                arousal: Kalman::new(KalmanConfig::AROUSAL),
                frozen: false,
                last_t_ms: None,
                half_lo: 0.0,
                half_hi: 0.0,
                acc: StepAcc::new(),
                block: Block::new(),
                voiced_share: VoicedShare::new(),
                f0_ring: Ring::new(RANGE_FRAMES),
                pause_ring: Ring::new(PAUSE_FRAMES),
                db_ring: Ring::new(MOD_FRAMES),
                scratch: Vec::with_capacity(RANGE_FRAMES),
                flat: FlatDetector::new(shared.frames, shared.hop_s()),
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
            self.rate_base.freeze();
        } else {
            self.baseline.unfreeze();
            self.range_base.unfreeze();
            self.pause_base.unfreeze();
            self.rate_base.unfreeze();
        }
        !self.frozen && !event && stress.is_none_or(|s| s < UPDATE_BELOW)
    }

    /// One 10 ms frame with the modulation features of the same hop, from the push that
    /// started at call time `t_ms` after `samples_before` samples of this speaker. Returns the
    /// frame and score step when it completes a step.
    fn frame(
        &mut self,
        f: &FrameFeatures,
        modf: Option<&ModFeatures>,
        t_ms: u64,
        samples_before: u64,
        shared: &Shared,
    ) -> Option<(Frame, Step)> {
        let ev = self.events.push_with(f, modf, &self.baseline);
        self.rate.push(f);
        if let Some(m) = modf {
            self.acc.syll_hz = m.syll_hz.filter(|hz| hz.is_finite());
        }
        let event = event_active(&ev);
        if self.policy(event) {
            self.baseline.update(f);
        } else if !event && self.frozen && below_median(&self.baseline, f) {
            // Asymmetric learning (research/arousal-stress.md: blocks below the baseline
            // update at the full rate): a freeze keeps raised speech out of the baseline, but a
            // voice below the speaker's usual pitch is still learned, so a baseline taken from a
            // caller who started aroused can come down when they calm down instead of
            // reading their calm voice as hushed for the rest of the call.
            self.baseline.unfreeze();
            self.baseline.update(f);
            self.baseline.freeze();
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
        self.block.push(f);
        self.voiced_share.push(f);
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
        let acc = &self.acc;
        let frames = acc.frames;
        let speech_frames = acc.speech.min(frames);
        let held = self.pause_ring.held();
        let pauses = held.iter().filter(|&&v| v > 0.5).count();
        let block = self.block.summary(&mut self.scratch);
        StepStats {
            speech: ratio(speech_frames, frames),
            voicing: ratio(acc.voiced, frames),
            voicing_speech: block.voicing_speech,
            voicing_sustained: self.voiced_share.share(),
            pause_ratio: ratio(pauses, held.len()),
            f0: block.f0,
            alpha: block.alpha,
            db: block.db,
            cpps: block.cpps,
            range: pitch_range(&self.f0_ring, &mut self.scratch),
            speech_mod: None,
            artic: self
                .rate
                .features()
                .artic_rate
                .filter(|rate| rate.is_finite() && *rate > 0.0),
            syll_hz: acc.syll_hz,
        }
    }

    fn finish_step(&mut self, shared: &Shared) -> (Frame, Step) {
        let t_ms = self.acc.end_sample / samples_per_ms();
        let ev = self.acc.events;
        let mut st = self.stats();
        st.speech_mod = speech_modulation(&self.db_ring, &shared.twiddle);
        let dev = self.deviations(&st);
        // step baselines learn under the same policy as the frame baselines, and not while
        // the previous step read as low arousal (a flat stretch is not absorbed)
        if st.voicing > 0.0 && self.policy(event_active(&ev)) && !self.flat.holds_back() {
            if let Some(range) = st.range {
                self.range_base.push(range);
            }
            self.pause_base.push(st.pause_ratio);
            if let Some(artic) = st.artic {
                self.rate_base.push(artic.ln());
            }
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
        let flat = self.flat.step(&FlatInputs {
            read: outcome.is_some(),
            speech_s: f64::from(st.speech) * shared.hop_s(),
            range_dev_st: dev.cues.pitch_range_dev_st,
            rate_z: dev.cues.rate_dev_z,
            pause_dev: dev.pause_dev,
            loudness_dev_db: dev.cues.loudness_dev_db,
            voicing: st.voicing_speech,
            restricted: ev.restricted,
            arousal: self.arousal.value(),
            stress: self.stress.value(),
        });
        self.output(t_ms, &st, dev.cues, ev, outcome.as_ref(), flat)
    }

    /// The deviations of a step from this speaker's baselines.
    fn deviations(&self, st: &StepStats) -> Deviations {
        let warm = self.baseline.is_warm();
        let base = &self.baseline;
        let diff =
            |cue: &Baseline, value: Option<f32>| value.and_then(|v| cue.diff(v)).filter(|_| warm);
        let range_z = st.range.and_then(|r| self.range_base.z(r)).filter(|_| warm);
        let rate_z = st
            .artic
            .and_then(|artic| self.rate_base.z(artic.ln()))
            .filter(|_| warm);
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
                rate_dev_z: rate_z,
                syllable_hz: st.syll_hz,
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
            rate_dev_z: cues.rate_dev_z,
            pause_ratio_dev: dev.pause_dev,
            voicing: Some(st.voicing_sustained),
            hnr_dev_db: cues.cpps_dev_db,
            speech_mod: st.speech_mod,
            cry: Some(ev.cry),
            scream: Some(ev.scream),
            shout: Some(ev.shout),
        };
        let sd = self.input_sd(shared);
        let out = shared.fuzzy.infer_band(&inputs.to_array(), &sd.to_array());
        if let Some(stress) = out.stress {
            self.half_lo = (stress - out.lo.unwrap_or(stress)).max(0.0);
            self.half_hi = (out.hi.unwrap_or(stress) - stress).max(0.0);
        }
        self.stress.step(dt, out.stress, st.speech);
        self.arousal
            .step(dt, arousal_measure(dev.arousal_z), st.speech);
        out
    }

    /// The input uncertainties for the band: the nominal [`INPUT_SD`] combined in quadrature
    /// with the standard error of the baseline each input is measured against, so the band is
    /// wide while a baseline rests on little speech and narrows as it grows.
    fn input_sd(&self, shared: &Shared) -> deviation::Inputs {
        const FRAMES_PER_S: f32 = 100.0;
        let steps_per_s = crate::narrow(1.0 / shared.hop_s());
        let base = &self.baseline;
        let widen = |nominal: Option<f32>, se: Option<f32>| match (nominal, se) {
            (Some(n), Some(e)) => Some(n.hypot(e)),
            (n, _) => n,
        };
        deviation::Inputs {
            pitch_dev_st: widen(INPUT_SD.pitch_dev_st, base.f0_st.std_error(FRAMES_PER_S)),
            pitch_range_dev: widen(
                INPUT_SD.pitch_range_dev,
                self.range_base.z_std_error(steps_per_s),
            ),
            tilt_dev_db: widen(INPUT_SD.tilt_dev_db, base.alpha.std_error(FRAMES_PER_S)),
            loudness_dev_db: widen(INPUT_SD.loudness_dev_db, base.db.std_error(FRAMES_PER_S)),
            rate_dev_z: widen(INPUT_SD.rate_dev_z, self.rate_base.z_std_error(steps_per_s)),
            pause_ratio_dev: widen(
                INPUT_SD.pause_ratio_dev,
                self.pause_base.std_error(steps_per_s),
            ),
            hnr_dev_db: widen(INPUT_SD.hnr_dev_db, base.cpps.std_error(FRAMES_PER_S)),
            ..INPUT_SD
        }
    }

    /// The frame and the score step of a finished step.
    fn output(
        &self,
        t_ms: u64,
        st: &StepStats,
        cues: Cues,
        ev: EventScores,
        outcome: Option<&Outcome>,
        flat: Option<f32>,
    ) -> (Frame, Step) {
        let flat = flat.filter(|_| outcome.is_some());
        let tracked = self.stress.value().filter(|_| outcome.is_some());
        let stress = tracked.filter(|_| measured(outcome));
        let band = match (self.stress.value(), self.stress.std()) {
            (Some(value), Some(sd)) => Some(widen(value, sd, self.half_lo, self.half_hi)),
            _ => None,
        };
        let arousal = self.arousal.value().filter(|_| tracked.is_some());
        let constrained = outcome.map_or(0.0, |out| out.constrained);
        let fired: Vec<&'static str> = match outcome {
            Some(out) => out.fired().iter().map(|rule| rule.name).collect(),
            None => Vec::new(),
        };
        let active = tracked.map(|value| Reading {
            speaker: self.id,
            stress: value,
            stress_lo: band.map(|edges| edges.0),
            stress_hi: band.map(|edges| edges.1),
            crying: Some(ev.cry),
            loudness_shift_db: cues.loudness_dev_db,
            arousal,
            constrained: Some(constrained.max(ev.restricted)),
            flat,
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
            low_arousal: flat,
            third_party: false,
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
            // a third voice reaches the score through its own steps ([`third_party_step`])
            third_party_shout: None,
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

/// Whether a voiced frame's f0 is below the speaker's f0 baseline median.
fn below_median(base: &SpeakerBaseline, f: &FrameFeatures) -> bool {
    match (f.voiced, f.f0_st, base.f0_st.median()) {
        (true, Some(st), Some(median)) => st < median,
        _ => false,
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

/// The score step of a third-party speaker's step: no active reading, no call-level vocal
/// events, only its shout score.
fn third_party_step(step: &Step, shout: f32) -> Step {
    Step {
        t: step.t,
        speech: 0.0,
        active: None,
        events: VocalEvents::default(),
        third_party_shout: Some(if shout.is_finite() {
            shout.clamp(0.0, 1.0)
        } else {
            0.0
        }),
    }
}

/// Streaming analysis of one call. Deterministic: same input, same output.
#[derive(Debug)]
pub struct Engine {
    #[allow(dead_code)] // kept as given (Debug output); the derived values live in `shared`
    cfg: EngineConfig,
    shared: Shared,
    speakers: BTreeMap<u32, Speaker>,
    score: ScoreBuilder,
    /// Speakers marked as third voices ([`Engine::mark_third_party`]).
    third_party: BTreeSet<u32>,
    /// Time of the last third-party step sent to the score, ms.
    third_party_last_ms: Option<u64>,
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
            third_party: BTreeSet::new(),
            third_party_last_ms: None,
        }
    }

    /// Marks `speaker` as a third voice: a voice on the caller's line that is neither the
    /// caller nor the counsellor (for an integrator with a separate channel or a diarization
    /// id for it). From now on its audio is analysed as usual and its frames are delivered
    /// (with [`Frame::third_party`] set), but its steps are not scored as a caller: each
    /// reaches the call score only as a step with no active reading and no call-level vocal
    /// events, carrying its shout score as [`Step::third_party_shout`]. Shouting above 0.5
    /// for 1 s then raises a [`crate::score::AlertKind::ThirdPartyShouting`] alert; the score
    /// never changes. Its shouting is measured against its own earlier voice, so the voice
    /// needs about 1 s of ordinary (voiced, not shouted) speech first. Steps scored before the
    /// mark stay scored. Marking is idempotent; by default no speaker is marked.
    pub fn mark_third_party(&mut self, speaker: u32) {
        self.third_party.insert(speaker);
    }

    /// Whether `speaker` was marked with [`Engine::mark_third_party`].
    #[must_use]
    pub fn is_third_party(&self, speaker: u32) -> bool {
        self.third_party.contains(&speaker)
    }

    /// Push 16 kHz mono samples spoken by `speaker`, starting at `t_ms` (time order per call;
    /// speakers come from the caller, e.g. diarization or a separate channel). Calls
    /// `on_frame` for every completed step. Steps of a speaker marked with
    /// [`Engine::mark_third_party`] reach the call score only as third-party shouting.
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
            third_party,
            third_party_last_ms,
            ..
        } = self;
        let shared: &Shared = shared;
        let third = third_party.contains(&speaker);
        let sp = speakers
            .entry(speaker)
            .or_insert_with(|| Speaker::new(speaker, shared));
        let Speaker {
            prosody,
            modulation,
            f0_hz,
            pending,
            an,
        } = sp;
        let before = an.samples_in;
        for part in samples.chunks(JOIN_SAMPLES) {
            prosody.push(part, |f| {
                f0_hz.set(f);
                pending.push(f);
            });
            let mut emit = |f: &FrameFeatures, modf: Option<&ModFeatures>| {
                if let Some((mut frame, step)) = an.frame(f, modf, t_ms, before, shared) {
                    if third {
                        frame.third_party = true;
                        frame.low_arousal = None;
                        if third_party_last_ms.is_none_or(|last| frame.t_ms > last) {
                            *third_party_last_ms = Some(frame.t_ms);
                            score.push(&third_party_step(&step, frame.events.shout));
                        }
                    } else {
                        score.push(&step);
                    }
                    on_frame(&frame);
                }
            };
            let lookup: &HopF0 = f0_hz;
            modulation.push(
                part,
                |index| lookup.get(index),
                |m| {
                    while let Some(f) = pending.pop_before(m.index) {
                        emit(&f, None);
                    }
                    if let Some(f) = pending.pop_at(m.index) {
                        emit(&f, Some(m));
                    }
                },
            );
            while !pending.is_empty() {
                if let Some(f) = pending.pop() {
                    emit(&f, None);
                }
            }
        }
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

    /// The memberships behind the latest event scores of `speaker` (see
    /// [`EventDetector::last_reasons`]), for explainability; `None` for an unknown speaker.
    #[must_use]
    pub fn event_reasons(&self, speaker: u32) -> Option<&[(&'static str, f32)]> {
        self.speakers
            .get(&speaker)
            .map(|sp| sp.an.events.last_reasons())
    }

    /// The call severity so far (callable at any time).
    #[must_use]
    pub fn call_score(&self) -> CallScore {
        self.score.finish()
    }

    /// The call severity for a call that ended at `end_ms` (enables the cut-off alert).
    #[must_use]
    pub fn call_score_at(&self, end_ms: u64) -> CallScore {
        self.score.finish_at(ms_to_s(end_ms))
    }
}

#[cfg(test)]
mod tests {
    use super::{FlatDetector, FlatInputs, VOICING_FRAMES, VoicedShare, measured};
    use crate::frame::FrameFeatures;
    use crate::fuzzy::deviation;

    /// 100 ms steps.
    const HOP: f64 = 0.1;

    fn detector() -> FlatDetector {
        FlatDetector::new(10, HOP)
    }

    /// A fully voiced, read step at the speaker's usual voice.
    fn usual() -> FlatInputs {
        FlatInputs {
            read: true,
            speech_s: HOP,
            range_dev_st: Some(0.0),
            rate_z: Some(0.0),
            pause_dev: Some(0.0),
            loudness_dev_db: Some(0.0),
            voicing: 0.9,
            restricted: 0.0,
            arousal: Some(0.5),
            stress: Some(25.0),
        }
    }

    /// Narrow range and many more pauses than usual, low arousal.
    fn flat() -> FlatInputs {
        FlatInputs {
            range_dev_st: Some(-4.0),
            pause_dev: Some(0.3),
            arousal: Some(0.35),
            ..usual()
        }
    }

    fn run(d: &mut FlatDetector, x: &FlatInputs, steps: usize) -> Vec<Option<f32>> {
        (0..steps).map(|_| d.step(x)).collect()
    }

    fn max_of(v: &[Option<f32>]) -> f32 {
        v.iter().flatten().copied().fold(0.0, f32::max)
    }

    #[test]
    fn usual_voice_never_reads_flat() {
        let mut d = detector();
        let out = run(&mut d, &usual(), 400);
        assert!(
            out[..99].iter().all(Option::is_none),
            "measured before 10 s"
        );
        assert!(out[101..].iter().all(Option::is_some));
        assert!(max_of(&out) < 0.01, "{}", max_of(&out));
    }

    #[test]
    fn sustained_flat_needs_history_and_a_hold() {
        // flat from the very first step: nothing until 10 s of speech, then 3 s of hold
        let mut d = detector();
        let out = run(&mut d, &flat(), 200);
        assert!(out[..99].iter().all(Option::is_none));
        assert!(max_of(&out[..129]) <= 0.5, "{}", max_of(&out[..129]));
        assert!(out[150..].iter().all(|v| v.is_some_and(|f| f > 0.9)));
    }

    #[test]
    fn flat_after_usual_voice_rises_after_three_seconds() {
        let mut d = detector();
        run(&mut d, &usual(), 150);
        let out = run(&mut d, &flat(), 60);
        assert!(max_of(&out[..29]) <= 0.5, "{}", max_of(&out[..29]));
        assert!(out[31].is_some_and(|f| f > 0.5), "{:?}", out[31]);
        assert!(out[50..].iter().all(|v| v.is_some_and(|f| f > 0.9)));
        // back to the usual voice: off once fewer than 3 s of the last 5 s are flat
        let back = run(&mut d, &usual(), 60);
        assert!(back[40..].iter().all(|v| v.is_some_and(|f| f < 0.01)));
    }

    #[test]
    fn pauses_carry_the_evidence_and_are_not_measured() {
        let mut d = detector();
        run(&mut d, &usual(), 150);
        run(&mut d, &flat(), 20);
        let pause = FlatInputs {
            read: false,
            speech_s: 0.0,
            ..usual()
        };
        let quiet = run(&mut d, &pause, 15);
        assert!(quiet.iter().all(Option::is_none));
        // 2 s of evidence and 1.5 s of pause carry it: the hold is reached on resuming
        let out = run(&mut d, &flat(), 2);
        assert!(out[1].is_some_and(|f| f > 0.5), "{out:?}");
    }

    #[test]
    fn whisper_and_aroused_voices_are_not_flat() {
        let whisper = FlatInputs {
            voicing: 0.1,
            range_dev_st: None,
            restricted: 0.9,
            ..flat()
        };
        let aroused = FlatInputs {
            arousal: Some(0.8),
            ..flat()
        };
        let wide = FlatInputs {
            range_dev_st: Some(0.5),
            ..flat()
        };
        for x in [whisper, aroused, wide] {
            let mut d = detector();
            run(&mut d, &usual(), 150);
            let out = run(&mut d, &x, 100);
            assert!(max_of(&out) < 0.01, "{x:?}: {}", max_of(&out));
        }
    }

    #[test]
    fn sharp_drop_after_a_peak_reads_flat_within_seconds() {
        let mut d = detector();
        run(&mut d, &usual(), 150);
        let high = FlatInputs {
            stress: Some(75.0),
            arousal: Some(0.5),
            ..usual()
        };
        run(&mut d, &high, 30);
        // abrupt: narrowed range (-1.5 st, not enough for the sustained path), usual rate and
        // pauses, stress tracked down to 30
        let after = FlatInputs {
            stress: Some(30.0),
            range_dev_st: Some(-1.5),
            arousal: Some(0.45),
            ..usual()
        };
        let out = run(&mut d, &after, 40);
        assert!(max_of(&out[..9]) <= 0.5, "{}", max_of(&out[..9]));
        assert!(out[10].is_some_and(|f| f > 0.5), "{:?}", out[10]);
        // the peak leaves the 10 s window: the drop path ends
        let late = run(&mut d, &after, 80);
        assert!(late[70..].iter().all(|v| v.is_some_and(|f| f < 0.01)));
        // no drop without a peak
        let mut calm = detector();
        run(&mut calm, &usual(), 180);
        let out = run(&mut calm, &after, 40);
        assert!(max_of(&out) < 0.01, "{}", max_of(&out));
    }

    fn frame(voiced: bool, pause: bool, db: f32) -> FrameFeatures {
        FrameFeatures {
            index: 0,
            t_ms: 0,
            db,
            loudness_db: db,
            pause,
            voiced,
            voicing_p: if voiced { 0.9 } else { 0.1 },
            f0_st: voiced.then_some(10.0),
            tilt: -6.0,
            alpha: 10.0,
            hammarberg: 15.0,
            hf_ratio: 0.1,
            flatness: 0.1,
            centroid: 1000.0,
            rolloff: 2000.0,
            cpps: voiced.then_some(8.0),
        }
    }

    #[test]
    fn ordinary_speech_keeps_its_voiced_share_over_three_seconds() {
        // per 100 ms: 6 voiced frames, 2 unvoiced consonant frames, 2 pause frames; and one
        // 200 ms unvoiced stretch (a breath or an "s" cluster) per second
        let mut share = VoicedShare::new();
        for k in 0..VOICING_FRAMES {
            let f = if k % 100 >= 80 {
                frame(false, false, -40.0)
            } else {
                match k % 10 {
                    0..=5 => frame(true, false, -25.0),
                    6 | 7 => frame(false, false, -40.0),
                    _ => frame(false, true, -70.0),
                }
            };
            share.push(&f);
        }
        // 48 voiced of 84 speech frames per second (pauses left out): above the 0.4 where
        // "low voicing" of the restricted-speech rules is gone
        let s = share.share();
        assert!((s - 48.0 / 84.0).abs() < 1e-6, "{s}");
        assert!(s > 0.4);
    }

    #[test]
    fn whisper_reads_unvoiced_and_pauses_do_not_count() {
        let mut share = VoicedShare::new();
        for k in 0..VOICING_FRAMES {
            // unvoiced speech-like frames with pauses in between
            share.push(&frame(false, k % 4 == 0, -45.0));
        }
        assert_eq!(share.share(), 0.0);
        // the window forgets: 3 s of voiced speech afterwards reads fully voiced
        for _ in 0..VOICING_FRAMES {
            share.push(&frame(true, false, -25.0));
        }
        assert_eq!(share.share(), 1.0);
        // silence only: no speech, share 0
        let mut quiet = VoicedShare::new();
        quiet.push(&frame(false, true, -200.0));
        assert_eq!(quiet.share(), 0.0);
    }

    #[test]
    fn a_step_where_no_rule_fires_is_not_a_measurement() {
        let fuzzy = deviation::engine();
        assert!(!measured(None));
        let none = fuzzy.infer(&deviation::Inputs::default().to_array());
        assert!(!measured(Some(&none)));
        let calm = fuzzy.infer(
            &deviation::Inputs {
                pitch_dev_st: Some(0.0),
                tilt_dev_db: Some(0.0),
                ..Default::default()
            }
            .to_array(),
        );
        assert!(measured(Some(&calm)));
    }
}
