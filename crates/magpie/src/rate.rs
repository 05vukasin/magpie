//! Speaking rate, articulation rate and pauses from the frame cues, without speech recognition.
//!
//! Syllables are counted as *nuclei*: peaks of the frame level contour that are voiced and
//! stand out from the dips around them. The method follows the published description of
//! de Jong and Wempe (2009, Behavior Research Methods 41(2)): intensity peaks, a dip of at least
//! 2 dB on each side, a silence threshold relative to the 99th percentile of the level, voiced
//! peaks only. It is reimplemented here from that description, not from any script. The
//! pitch-confidence filtering of Wang and Narayanan (2007) is the voiced test; their subband
//! correlation is not used, since [`FrameFeatures`] carries one broadband level.
//!
//! # Exact rule
//!
//! Every 10 ms frame:
//!
//! 1. The level `db` is clamped to -100 to 0 dBFS (non-finite values become -100).
//! 2. It is smoothed by the symmetric 5-point triangular filter `[1, 2, 3, 2, 1] / 9` (zero at
//!    33 Hz, half power near 14 Hz, so up to about 10 syllables per second survive). The
//!    smoothed value of frame `m` is known when frame `m + 2` arrives; the first value is
//!    repeated before the start of the stream.
//! 3. Peaks of the smoothed contour are picked with hysteresis of [`RateConfig::dip_db`]
//!    (2 dB): after a dip, the contour must rise `dip_db` above its lowest value to start a
//!    candidate peak, the candidate follows every new maximum, and it is confirmed once the
//!    contour falls `dip_db` below it. So every confirmed peak is at least `dip_db` above the
//!    lowest point on each side between it and the neighbouring peaks.
//! 4. A confirmed peak counts as a nucleus when its frame is voiced, its smoothed level is at
//!    least the 99th percentile of the smoothed levels in the window minus
//!    [`RateConfig::threshold_db`] (25 dB), and it lies at least [`RateConfig::min_gap_ms`]
//!    (100 ms) after the previous nucleus (otherwise it is skipped; the earlier one stays).
//!
//! # Pauses
//!
//! Pauses are the front end's ([`FrameFeatures::pause`], at least 150 ms of quiet unvoiced
//! frames). That flag is causal and is raised only once the pause has lasted 150 ms, so when a
//! pause starts this tracker also marks the [`RateConfig::pause_lead_ms`] frames before it
//! (150 ms, stopping at a voiced frame or a nucleus) as pause. Phonation time is the window
//! time outside pauses (unvoiced consonants count as phonation, as in de Jong and Wempe).
//!
//! # Features over the window
//!
//! Over the last [`RateConfig::window_ms`] (4 s, fewer frames before the window fills):
//!
//! * `nuclei_per_s`: nuclei over the window time (speech rate, pauses included);
//! * `artic_rate`: nuclei over the phonation time (articulation rate, the primary cue);
//! * `pause_ratio`, `mean_pause_ms`, `pauses_per_min`, `long_pauses` (at least
//!   [`RateConfig::long_pause_ms`], 1 s). A pause cut by the window start counts with its part
//!   inside the window.
//!
//! Both rates are `None` below [`RateConfig::min_nuclei`] nuclei (10) in the window, and the
//! articulation rate also below [`RateConfig::min_phonation_ms`] of phonation. A count of `N`
//! nuclei has a relative error of about `1 / sqrt(N)` (32 % at 10, 22 % at 20), so a single
//! window is noisy: compare rates against the speaker's own baseline and over several windows.
//!
//! * `artic_rate_early`: a provisional articulation rate from [`RateConfig::min_nuclei_early`]
//!   nuclei (4) on, with the same phonation requirement, so a short turn (a 2 to 3 s
//!   utterance holds 6 to 12 syllables) still gives a rate. It equals `artic_rate` once that
//!   exists; below [`RateConfig::min_nuclei`] its relative error is 1 / sqrt(N) (50 % at 4),
//!   so a user should widen its uncertainty by `sqrt(min_nuclei / N)`. The engine does not
//!   use it yet (on the phone evaluation it did not pass the acceptance rule).
//!
//! The most recent one or two nuclei are confirmed only a few frames late, which biases both
//! rates down by at most a few percent.
//!
//! # Memory and determinism
//!
//! One 12-byte slot per frame of the window (4.8 KB for 4 s) plus a 200-bin level histogram,
//! all allocated in [`RateTracker::new`]. [`RateTracker::push`] does not allocate; it scans the
//! window once (400 slots by default). The output depends only on the sequence of frames.
//! Frames are taken as consecutive 10 ms hops; `index` and `t_ms` are not read.

// DSP code: frame counts (far below 2^23, exact in f32) are cast to floats, and non-negative,
// clamped floats are cast back to bin indices. These casts are the arithmetic, not accidents.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::energy::MIN_PAUSE_MS;
use crate::frame::FrameFeatures;

/// Frame hop, ms.
const HOP_MS: u32 = 10;
/// Default window, ms.
pub const WINDOW_MS: u32 = 4000;
/// Shortest window, ms.
pub const MIN_WINDOW_MS: u32 = 1000;
/// Longest window, ms.
pub const MAX_WINDOW_MS: u32 = 60_000;
/// Default dip on each side of a nucleus, dB.
pub const DIP_DB: f32 = 2.0;
/// Default silence threshold below the window's 99th percentile level, dB.
pub const THRESHOLD_DB: f32 = 25.0;
/// Default shortest time between two nuclei, ms.
pub const MIN_GAP_MS: u32 = 100;
/// Default fewest nuclei in the window for a rate.
pub const MIN_NUCLEI: u32 = 10;
/// Default fewest nuclei in the window for a provisional (early) articulation rate.
pub const MIN_NUCLEI_EARLY: u32 = 4;
/// Default least phonation time in the window for an articulation rate, ms.
pub const MIN_PHONATION_MS: u32 = 1000;
/// Default length of a long pause, ms.
pub const LONG_PAUSE_MS: u32 = 1000;
/// Lowest level of the contour, dBFS.
const LEVEL_LO: f32 = -100.0;
/// Highest level of the contour, dBFS.
const LEVEL_HI: f32 = 0.0;
/// Bin width of the level histogram, dB.
const LEVEL_BIN: f32 = 0.5;
/// Bins of the level histogram.
const LEVEL_BINS: usize = 200;
/// Quantile of the level that the silence threshold hangs from.
const TOP_QUANTILE: f32 = 0.99;
/// Smoothing kernel (sums to 9).
const KERNEL: [f32; 5] = [1.0, 2.0, 3.0, 2.0, 1.0];
/// Sum of [`KERNEL`].
const KERNEL_SUM: f32 = 9.0;
/// Frames between a raw frame and its smoothed value (half the kernel).
const SMOOTH_LAG: u64 = 2;

/// Settings of a [`RateTracker`]; [`RateConfig::default`] holds the module constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateConfig {
    /// Sliding window, ms ([`WINDOW_MS`]; clamped to [`MIN_WINDOW_MS`] to [`MAX_WINDOW_MS`]).
    pub window_ms: u32,
    /// Least rise and fall around a nucleus, dB ([`DIP_DB`]).
    pub dip_db: f32,
    /// A nucleus is at most this far below the window's 99th percentile level, dB
    /// ([`THRESHOLD_DB`]).
    pub threshold_db: f32,
    /// Shortest time between two nuclei, ms ([`MIN_GAP_MS`]).
    pub min_gap_ms: u32,
    /// Fewest nuclei in the window for a rate ([`MIN_NUCLEI`], at least 1).
    pub min_nuclei: u32,
    /// Fewest nuclei in the window for the provisional articulation rate
    /// ([`MIN_NUCLEI_EARLY`], clamped to 1 to `min_nuclei`).
    pub min_nuclei_early: u32,
    /// Least phonation time in the window for an articulation rate, ms
    /// ([`MIN_PHONATION_MS`]).
    pub min_phonation_ms: u32,
    /// Frames before the first flagged frame of a pause that also belong to it, ms (the front
    /// end's minimum pause, [`MIN_PAUSE_MS`]).
    pub pause_lead_ms: u32,
    /// Length from which a pause is long, ms ([`LONG_PAUSE_MS`]).
    pub long_pause_ms: u32,
}

impl RateConfig {
    /// The module defaults.
    pub const DEFAULT: RateConfig = RateConfig {
        window_ms: WINDOW_MS,
        dip_db: DIP_DB,
        threshold_db: THRESHOLD_DB,
        min_gap_ms: MIN_GAP_MS,
        min_nuclei: MIN_NUCLEI,
        min_nuclei_early: MIN_NUCLEI_EARLY,
        min_phonation_ms: MIN_PHONATION_MS,
        pause_lead_ms: MIN_PAUSE_MS,
        long_pause_ms: LONG_PAUSE_MS,
    };
}

impl Default for RateConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Rate and pause features over the current window.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RateFeatures {
    /// Nuclei in the window.
    pub nuclei: u32,
    /// Speech rate: nuclei per second of window time, pauses included.
    pub nuclei_per_s: Option<f32>,
    /// Articulation rate: nuclei per second of phonation (window time outside pauses).
    pub artic_rate: Option<f32>,
    /// Provisional articulation rate, from [`RateConfig::min_nuclei_early`] nuclei on (the
    /// same value as `artic_rate` once that exists; check `nuclei` for its reliability).
    pub artic_rate_early: Option<f32>,
    /// Mean length of the pauses in the window, ms (`None` without a pause).
    pub mean_pause_ms: Option<f32>,
    /// Time in pauses over the window time, 0 to 1.
    pub pause_ratio: f32,
    /// Pauses in the window, per minute of window time.
    pub pauses_per_min: f32,
    /// Pauses in the window of at least [`RateConfig::long_pause_ms`].
    pub long_pauses: u32,
    /// Window time covered so far, ms (the full window once it has filled).
    pub window_ms: u32,
}

/// One frame of the window.
#[derive(Debug, Clone, Copy, Default)]
struct Slot {
    /// Smoothed level, dBFS, once known.
    level: Option<f32>,
    voiced: bool,
    pause: bool,
    nucleus: bool,
}

/// Peak picker state.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    /// Following a dip: the lowest level since the last peak.
    Falling { valley: f32 },
    /// Following a candidate peak: its level and frame.
    Rising { peak: f32, frame: u64 },
}

/// Streaming speaking rate and pause tracker: push one [`FrameFeatures`] per 10 ms.
///
/// One tracker per speaker stream. It allocates only in [`RateTracker::new`].
#[derive(Debug, Clone)]
pub struct RateTracker {
    dip: f32,
    threshold: f32,
    min_gap: u64,
    min_nuclei: u32,
    min_nuclei_early: u32,
    min_phonation: usize,
    lead: usize,
    long: usize,
    slots: Vec<Slot>,
    hist: Vec<u32>,
    hist_total: u32,
    /// Last five clamped levels, oldest first.
    raw: [f32; 5],
    /// Frames pushed.
    frames: u64,
    mode: Mode,
    last_nucleus: Option<u64>,
    last: RateFeatures,
}

/// `v` when finite and positive, else `fallback`.
fn positive_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        fallback
    }
}

/// Milliseconds as a whole number of frames.
fn ms_frames(ms: u32) -> usize {
    (ms / HOP_MS) as usize
}

/// Histogram bin of a level in [`LEVEL_LO`] to [`LEVEL_HI`].
fn level_bin(level: f32) -> usize {
    let t = ((level - LEVEL_LO) / LEVEL_BIN).max(0.0);
    (t as usize).min(LEVEL_BINS - 1)
}

impl RateTracker {
    /// A tracker with the given settings (out-of-range settings are clamped or fall back to
    /// the defaults, never panic).
    pub fn new(cfg: RateConfig) -> Self {
        let window = cfg.window_ms.clamp(MIN_WINDOW_MS, MAX_WINDOW_MS);
        let cap = ms_frames(window);
        Self {
            dip: positive_or(cfg.dip_db, DIP_DB),
            threshold: positive_or(cfg.threshold_db, THRESHOLD_DB),
            min_gap: ms_frames(cfg.min_gap_ms) as u64,
            min_nuclei: cfg.min_nuclei.max(1),
            min_nuclei_early: cfg.min_nuclei_early.clamp(1, cfg.min_nuclei.max(1)),
            min_phonation: ms_frames(cfg.min_phonation_ms).max(1),
            lead: ms_frames(cfg.pause_lead_ms).min(cap),
            long: ms_frames(cfg.long_pause_ms).max(1),
            slots: vec![Slot::default(); cap],
            hist: vec![0; LEVEL_BINS],
            hist_total: 0,
            raw: [LEVEL_LO; 5],
            frames: 0,
            mode: Mode::Falling {
                valley: f32::INFINITY,
            },
            last_nucleus: None,
            last: RateFeatures::default(),
        }
    }

    /// Frames of the window.
    pub fn window_frames(&self) -> usize {
        self.slots.len()
    }

    /// Frames pushed since construction or [`RateTracker::reset`].
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// The features after the last push.
    pub fn features(&self) -> RateFeatures {
        self.last
    }

    /// Forgets everything, as if just constructed.
    pub fn reset(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = Slot::default());
        self.hist.iter_mut().for_each(|c| *c = 0);
        self.hist_total = 0;
        self.raw = [LEVEL_LO; 5];
        self.frames = 0;
        self.mode = Mode::Falling {
            valley: f32::INFINITY,
        };
        self.last_nucleus = None;
        self.last = RateFeatures::default();
    }

    /// Slot index of absolute frame `k`, when it is still in the window.
    fn slot_of(&self, k: u64) -> Option<usize> {
        let cap = self.slots.len() as u64;
        (k < self.frames && self.frames - k <= cap).then(|| (k % cap) as usize)
    }

    /// Feeds one 10 ms frame and returns the features over the window ending with it.
    pub fn push(&mut self, f: &FrameFeatures) -> RateFeatures {
        let level = if f.db.is_finite() {
            f.db.clamp(LEVEL_LO, LEVEL_HI)
        } else {
            LEVEL_LO
        };
        if self.frames == 0 {
            self.raw = [level; 5];
        } else {
            self.raw.rotate_left(1);
            self.raw[4] = level;
        }
        let k = self.frames;
        let cap = self.slots.len() as u64;
        let i = (k % cap) as usize;
        let old = self.slots[i];
        if let Some(old_level) = old.level {
            let b = level_bin(old_level);
            self.hist[b] = self.hist[b].saturating_sub(1);
            self.hist_total = self.hist_total.saturating_sub(1);
        }
        let prev_pause = k > 0 && self.slots[((k - 1) % cap) as usize].pause;
        self.slots[i] = Slot {
            level: None,
            voiced: f.voiced,
            pause: f.pause,
            nucleus: false,
        };
        self.frames += 1;
        if f.pause && !prev_pause {
            self.backdate_pause(k);
        }
        if k >= SMOOTH_LAG {
            self.smooth_and_pick(k - SMOOTH_LAG);
        }
        self.last = self.summarise();
        self.last
    }

    /// Marks up to `lead` frames before the pause starting at frame `k` as pause.
    fn backdate_pause(&mut self, k: u64) {
        for back in 1..=self.lead as u64 {
            let Some(j) = k.checked_sub(back).and_then(|m| self.slot_of(m)) else {
                break;
            };
            let s = &mut self.slots[j];
            if s.voiced || s.nucleus || s.pause {
                break;
            }
            s.pause = true;
        }
    }

    /// Smooths frame `m` (its two successors have arrived) and runs the peak picker on it.
    fn smooth_and_pick(&mut self, m: u64) {
        let num: f32 = self.raw.iter().zip(KERNEL).map(|(&v, w)| v * w).sum();
        let s = num / KERNEL_SUM;
        if let Some(j) = self.slot_of(m) {
            self.slots[j].level = Some(s);
            self.hist[level_bin(s)] += 1;
            self.hist_total += 1;
        }
        match self.mode {
            Mode::Falling { valley } => {
                if s >= valley + self.dip {
                    self.mode = Mode::Rising { peak: s, frame: m };
                } else if s < valley {
                    self.mode = Mode::Falling { valley: s };
                }
            }
            Mode::Rising { peak, frame } => {
                if s > peak {
                    self.mode = Mode::Rising { peak: s, frame: m };
                } else if s <= peak - self.dip {
                    self.confirm(peak, frame);
                    self.mode = Mode::Falling { valley: s };
                }
            }
        }
    }

    /// A peak with dips on both sides: marks it as a nucleus when it passes the tests.
    fn confirm(&mut self, peak: f32, frame: u64) {
        let Some(j) = self.slot_of(frame) else {
            return;
        };
        if !self.slots[j].voiced {
            return;
        }
        if self
            .last_nucleus
            .is_some_and(|prev| frame.saturating_sub(prev) < self.min_gap)
        {
            return;
        }
        let gate = self.top_level() - self.threshold;
        if peak < gate {
            return;
        }
        self.slots[j].nucleus = true;
        self.last_nucleus = Some(frame);
    }

    /// The 99th percentile of the smoothed levels in the window (bin centre).
    fn top_level(&self) -> f32 {
        if self.hist_total == 0 {
            return LEVEL_LO;
        }
        let rank =
            ((self.hist_total as f32 * TOP_QUANTILE).ceil() as u32).clamp(1, self.hist_total);
        let mut acc = 0u32;
        for (b, &c) in self.hist.iter().enumerate() {
            acc += c;
            if acc >= rank {
                return LEVEL_LO + (b as f32 + 0.5) * LEVEL_BIN;
            }
        }
        LEVEL_HI
    }

    /// The features over the frames held.
    fn summarise(&self) -> RateFeatures {
        let cap = self.slots.len() as u64;
        let held = self.frames.min(cap);
        let start = self.frames - held;
        let mut nuclei = 0u32;
        let mut pause_frames = 0usize;
        let mut runs = 0u32;
        let mut long = 0u32;
        let mut run = 0usize;
        for k in start..self.frames {
            let s = &self.slots[(k % cap) as usize];
            if s.nucleus {
                nuclei += 1;
            }
            if s.pause {
                pause_frames += 1;
                if run == 0 {
                    runs += 1;
                }
                run += 1;
                if run == self.long {
                    long += 1;
                }
            } else {
                run = 0;
            }
        }
        let held = held as usize;
        if held == 0 {
            return RateFeatures::default();
        }
        let window_s = held as f32 * HOP_MS as f32 / 1000.0;
        let phonation = held - pause_frames.min(held);
        let phonation_s = phonation as f32 * HOP_MS as f32 / 1000.0;
        let enough = nuclei >= self.min_nuclei;
        let phonated = phonation >= self.min_phonation;
        let artic = nuclei as f32 / phonation_s;
        RateFeatures {
            nuclei,
            nuclei_per_s: enough.then(|| nuclei as f32 / window_s),
            artic_rate: (enough && phonated).then_some(artic),
            artic_rate_early: (nuclei >= self.min_nuclei_early && phonated).then_some(artic),
            mean_pause_ms: (runs > 0).then(|| pause_frames as f32 * HOP_MS as f32 / runs as f32),
            pause_ratio: pause_frames as f32 / held as f32,
            pauses_per_min: runs as f32 * 60.0 / window_s,
            long_pauses: long,
            window_ms: held as u32 * HOP_MS,
        }
    }
}
