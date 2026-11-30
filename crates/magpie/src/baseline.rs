//! Per-speaker robust running baseline for any scalar cue.
//!
//! Affect is read as a change relative to the same speaker earlier in the call, so every cue
//! (f0 in semitones, level, alpha, CPPS, ...) needs that speaker's typical value and spread.
//!
//! # Estimator
//!
//! A fixed-size histogram over a range chosen per cue (values outside are counted in the edge
//! bins). The median is the interpolated 50 % point of the histogram; the MAD (median absolute
//! deviation) is found by bisection on the interpolated CDF: the smallest `d` with half of the
//! mass inside `median +- d`. Both are recomputed after every accepted value, in `O(bins)`,
//! so queries are free. The precision is a fraction of a bin (the defaults use 0.25 st or
//! 0.5 dB bins). Memory is `8 * bins` bytes plus about 100 bytes: 1.9 KB for the 240 bins of
//! [`BaselineConfig::SEMITONES`]. A P2 quantile estimator would use less memory but cannot
//! give the MAD without a second pass, and its result depends on the arrival order in ways
//! that are harder to explain.
//!
//! To follow slow drift, all counts are halved once the total reaches
//! [`BaselineConfig::halve_at`] (30 000 values, five minutes of voiced frames): an exponential
//! forgetting in steps.
//!
//! # Warm-up and freezing
//!
//! No deviation is reported before [`BaselineConfig::warmup`] values have been accepted
//! ([`WARMUP`] = 1000, 10 s of voiced 10 ms frames, research/arousal-stress.md after Arantes
//! et al.): the caller must treat that as "unknown", never as "no change". [`Baseline::freeze`]
//! stops updates (deviations are still reported) so a distressed episode is not absorbed into
//! the baseline; [`Baseline::unfreeze`] resumes them.
//!
//! # Deviations
//!
//! [`Baseline::diff`] gives `x - median` in the cue's own unit (semitones, dB), the natural
//! form for f0 and level. [`Baseline::z`] gives the robust z,
//! `(x - median) / (1.4826 * max(MAD, mad_floor))`, for unitless cues.

// DSP code: sample counts, bin indices and lags (all far below 2^23, so exact in f32) are cast
// to floats, f64 accumulators are narrowed to f32 outputs on purpose, and non-negative, clamped
// floats are cast back to indices. These casts are the arithmetic, not accidents.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use crate::frame::FrameFeatures;

/// Values a baseline needs before it is stable (10 s of voiced 10 ms frames, Arantes et al.).
pub const WARMUP: u32 = 1000;
/// Values a cold-start baseline needs before it reports deviations: 1 s of voiced 10 ms
/// frames, the least voiced speech that may carry a reading (research/arousal-stress.md:
/// "unknown when voiced speech in the last 3 s is under 1 s"). Until [`WARMUP`] its
/// [`Baseline::std_error`] is large and must widen any band built on it.
pub const COLD_START: u32 = 100;
/// Seconds over which successive values of a cue are correlated: `n_eff` is two per second of
/// values (research/arousal-stress.md, after a 0.5 s decorrelation of f0).
pub const DECORRELATION_S: f64 = 0.5;
/// Standard error of a sample median over that of a mean for normal data, `sqrt(pi / 2)`
/// (research/arousal-stress.md: `SE_med = 1.253 * sigma / sqrt(n_eff)`).
pub const MEDIAN_SE: f64 = 1.253_314_137_315_500_3;
/// Total count at which all counts are halved.
pub const HALVE_AT: u32 = 30_000;
/// Scale from MAD to a standard deviation for normal data.
pub const MAD_SCALE: f64 = 1.4826;
/// Most bins a histogram may have.
pub const MAX_BINS: usize = 8192;

/// Population prior of a speaker's usual pitch in neutral speech, for the cold start (see
/// [`PITCH_PRIOR_FEMALE`] and [`PITCH_PRIOR_MALE`]). All values are semitones re 100 Hz, as
/// [`crate::frame::FrameFeatures::f0_st`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitchPrior {
    /// Speakers the prior was measured on.
    pub speakers: u32,
    /// Median over speakers of each speaker's median f0.
    pub median_st: f32,
    /// Median absolute deviation of the speaker medians around [`PitchPrior::median_st`]:
    /// how far a typical speaker's usual pitch sits from the population's.
    pub between_mad_st: f32,
    /// 10th percentile of the speaker medians.
    pub p10_st: f32,
    /// 90th percentile of the speaker medians.
    pub p90_st: f32,
    /// Median over speakers of the within-speaker MAD of f0 (a usual spread).
    pub within_mad_st: f32,
    /// Median over speakers of the within-speaker f0 range, 90th minus 10th percentile.
    pub range_st: f32,
}

impl PitchPrior {
    /// Robust z of a speaker's median f0 against the population of speaker medians,
    /// `(median - median_st) / (1.4826 * between_mad_st)`. A speaker whose first second sits
    /// at z of 2 or more is unusually high for the population: possibly raised already.
    pub fn z(&self, speaker_median_st: f32) -> f32 {
        let sigma = (MAD_SCALE * f64::from(self.between_mad_st)) as f32;
        (speaker_median_st - self.median_st) / sigma.max(f32::EPSILON)
    }

    /// The nearer of the two priors to an observed median f0 (the engine is not told the
    /// speaker's sex). The boundary is midway between the two population medians, about 147 Hz.
    pub fn nearest(speaker_median_st: f32) -> &'static PitchPrior {
        let mid = f32::midpoint(PITCH_PRIOR_FEMALE.median_st, PITCH_PRIOR_MALE.median_st);
        if speaker_median_st >= mid {
            &PITCH_PRIOR_FEMALE
        } else {
            &PITCH_PRIOR_MALE
        }
    }
}

/// Pitch prior of adult female speakers in neutral speech: median 10.8 st (186 Hz).
///
/// Measured by `magpie-cli calib priors` (magpie's own pitch tracker, voiced 10 ms frames of
/// every neutral clip) on the FIT speakers of two acted corpora that allow commercial use:
/// CREMA-D (Cao et al. 2014, `ODbL` 1.0 / `DbCL` 1.0; 28 female FIT actors) and Berlin Emo-DB 2.0
/// (Burkhardt et al. 2005, CC BY 4.0; 4 female FIT speakers), 32 speakers in all. Per speaker:
/// median, MAD and 90th minus 10th percentile of f0; then across speakers: the median of the
/// medians, their MAD and percentiles, and the median of the spreads. Read-speech studio
/// recordings: the phone band and real callers may shift these by a semitone or so.
pub const PITCH_PRIOR_FEMALE: PitchPrior = PitchPrior {
    speakers: 32,
    median_st: 10.79,
    between_mad_st: 1.17,
    p10_st: 8.51,
    p90_st: 13.50,
    within_mad_st: 1.83,
    range_st: 8.90,
};

/// Pitch prior of adult male speakers in neutral speech: median 2.5 st (116 Hz). Measured as
/// [`PITCH_PRIOR_FEMALE`] on 39 male FIT speakers (36 CREMA-D, 3 Emo-DB).
pub const PITCH_PRIOR_MALE: PitchPrior = PitchPrior {
    speakers: 39,
    median_st: 2.50,
    between_mad_st: 1.33,
    p10_st: 0.37,
    p90_st: 6.57,
    within_mad_st: 1.57,
    range_st: 7.45,
};

/// Range, resolution and policy of one baseline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaselineConfig {
    /// Lower edge of the histogram.
    pub lo: f32,
    /// Upper edge of the histogram.
    pub hi: f32,
    /// Bin width (the number of bins is `ceil((hi - lo) / bin_width)`, at most [`MAX_BINS`]).
    pub bin_width: f32,
    /// See [`WARMUP`].
    pub warmup: u32,
    /// Smallest MAD used in [`Baseline::z`] (in the cue's unit).
    pub mad_floor: f32,
    /// See [`HALVE_AT`].
    pub halve_at: u32,
}

impl BaselineConfig {
    /// A generic range, -50 to 50 in steps of 0.25.
    pub const DEFAULT: BaselineConfig = BaselineConfig {
        lo: -50.0,
        hi: 50.0,
        bin_width: 0.25,
        warmup: WARMUP,
        mad_floor: 0.1,
        halve_at: HALVE_AT,
    };
    /// f0 in semitones re 100 Hz: -24 to 36 st (25 to 800 Hz), 0.25 st bins, MAD floor 1 st
    /// (research/arousal-stress.md).
    pub const SEMITONES: BaselineConfig = BaselineConfig {
        lo: -24.0,
        hi: 36.0,
        bin_width: 0.25,
        warmup: WARMUP,
        mad_floor: 1.0,
        halve_at: HALVE_AT,
    };
    /// Levels in dBFS: -100 to 0 dB, 0.5 dB bins, MAD floor 1 dB.
    pub const DBFS: BaselineConfig = BaselineConfig {
        lo: -100.0,
        hi: 0.0,
        bin_width: 0.5,
        warmup: WARMUP,
        mad_floor: 1.0,
        halve_at: HALVE_AT,
    };
    /// Level ratios in dB (alpha, Hammarberg): -30 to 60 dB, 0.5 dB bins, MAD floor 0.5 dB.
    pub const RATIO_DB: BaselineConfig = BaselineConfig {
        lo: -30.0,
        hi: 60.0,
        bin_width: 0.5,
        warmup: WARMUP,
        mad_floor: 0.5,
        halve_at: HALVE_AT,
    };
    /// Spectral tilt in dB per kHz: -40 to 20, 0.25 bins, MAD floor 0.5.
    pub const TILT: BaselineConfig = BaselineConfig {
        lo: -40.0,
        hi: 20.0,
        bin_width: 0.25,
        warmup: WARMUP,
        mad_floor: 0.5,
        halve_at: HALVE_AT,
    };
    /// CPPS in dB: -5 to 35 dB, 0.25 dB bins, MAD floor 0.5 dB.
    pub const CPPS: BaselineConfig = BaselineConfig {
        lo: -5.0,
        hi: 35.0,
        bin_width: 0.25,
        warmup: WARMUP,
        mad_floor: 0.5,
        halve_at: HALVE_AT,
    };
}

impl Default for BaselineConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// How a deviation from the baseline is expressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Deviation {
    /// `x - median`, in the cue's unit.
    Diff,
    /// Robust z.
    Z,
}

/// `1 / x` when `x` is a positive, normal power of two (so that `y / x == y * (1 / x)` for
/// every `y`), else `None`.
fn power_of_two_inverse(x: f64) -> Option<f64> {
    let mantissa = x.to_bits() & ((1u64 << 52) - 1);
    let inv = 1.0 / x;
    (x.is_normal() && x > 0.0 && mantissa == 0 && inv.is_normal()).then_some(inv)
}

/// Robust running median and MAD of one scalar cue, bounded memory.
#[derive(Debug, Clone)]
pub struct Baseline {
    lo: f64,
    width: f64,
    /// `1 / width` when the width is a power of two: dividing by it is then exactly a
    /// multiplication by its inverse.
    inv_width: Option<f64>,
    warmup: u32,
    mad_floor: f64,
    halve_at: u32,
    counts: Vec<u32>,
    prefix: Vec<u32>,
    total: u32,
    updates: u64,
    frozen: bool,
    median: f64,
    mad: f64,
}

impl Baseline {
    /// A baseline with the given range and policy; an invalid range or width falls back to
    /// [`BaselineConfig::DEFAULT`]'s, and the bins are capped at [`MAX_BINS`].
    pub fn new(cfg: BaselineConfig) -> Self {
        let ok = cfg.lo.is_finite()
            && cfg.hi.is_finite()
            && cfg.hi > cfg.lo
            && cfg.bin_width.is_finite()
            && cfg.bin_width > 0.0;
        let (lo, hi, w) = if ok {
            (
                f64::from(cfg.lo),
                f64::from(cfg.hi),
                f64::from(cfg.bin_width),
            )
        } else {
            let d = BaselineConfig::DEFAULT;
            (f64::from(d.lo), f64::from(d.hi), f64::from(d.bin_width))
        };
        let bins = (((hi - lo) / w).ceil() as usize).clamp(2, MAX_BINS);
        let width = (hi - lo) / bins as f64;
        let mad_floor = if cfg.mad_floor.is_finite() && cfg.mad_floor > 0.0 {
            f64::from(cfg.mad_floor)
        } else {
            1e-6
        };
        Self {
            lo,
            width,
            inv_width: power_of_two_inverse(width),
            warmup: cfg.warmup,
            mad_floor,
            halve_at: cfg.halve_at.clamp(2, 1 << 30),
            counts: vec![0; bins],
            prefix: vec![0; bins + 1],
            total: 0,
            updates: 0,
            frozen: false,
            median: lo,
            mad: 0.0,
        }
    }

    /// Adds a value unless frozen or non-finite; returns whether it was accepted.
    pub fn push(&mut self, x: f32) -> bool {
        if self.frozen || !x.is_finite() {
            return false;
        }
        let t = self.bin_pos(f64::from(x));
        let last = self.counts.len() - 1;
        let b = if t <= 0.0 {
            0
        } else {
            // t > 0: truncation is the floor (and cheaper than a call to floor)
            (t as usize).min(last)
        };
        self.counts[b] += 1;
        self.total += 1;
        self.updates += 1;
        if self.total >= self.halve_at {
            let mut total = 0u32;
            for c in &mut self.counts {
                *c >>= 1;
                total += *c;
            }
            self.total = total;
            self.rebuild_prefix();
        } else {
            // one more value in bin b: every cumulative count from b + 1 on grows by one
            self.prefix[b + 1..].iter_mut().for_each(|p| *p += 1);
        }
        self.refresh();
        true
    }

    /// Position of `x` in bins from `lo`: `(x - lo) / width`.
    #[inline]
    fn bin_pos(&self, x: f64) -> f64 {
        match self.inv_width {
            Some(inv) => (x - self.lo) * inv,
            None => (x - self.lo) / self.width,
        }
    }

    /// Recomputes the cumulative counts from the counts.
    fn rebuild_prefix(&mut self) {
        let mut acc = 0u32;
        self.prefix[0] = 0;
        for (i, &c) in self.counts.iter().enumerate() {
            acc += c;
            self.prefix[i + 1] = acc;
        }
    }

    /// Median and MAD from the histogram and its cumulative counts.
    fn refresh(&mut self) {
        if self.total == 0 {
            self.median = self.lo;
            self.mad = 0.0;
            return;
        }
        self.median = self.quantile(0.5);
        let half = f64::from(self.total) / 2.0;
        let (mut a, mut b) = (0f64, self.width * self.counts.len() as f64);
        for _ in 0..48 {
            let mid = f64::midpoint(a, b);
            let inside = self.cdf(self.median + mid) - self.cdf(self.median - mid) >= half;
            // a branch-free select (the outcome is unpredictable): b = mid when inside, else
            // a = mid
            let keep = u64::from(inside).wrapping_neg();
            b = f64::from_bits((mid.to_bits() & keep) | (b.to_bits() & !keep));
            a = f64::from_bits((a.to_bits() & keep) | (mid.to_bits() & !keep));
        }
        self.mad = b;
    }

    /// Interpolated count of values below `x`.
    fn cdf(&self, x: f64) -> f64 {
        let n = self.counts.len();
        let t = self.bin_pos(x);
        if t.is_nan() || t <= 0.0 {
            return 0.0;
        }
        if t >= n as f64 {
            return f64::from(self.total);
        }
        // 0 < t < n: truncation is the floor
        let b = (t as usize).min(n - 1);
        f64::from(self.prefix[b]) + f64::from(self.counts[b]) * (t - b as f64)
    }

    /// Interpolated quantile `q` (0 to 1) of the histogram.
    fn quantile(&self, q: f64) -> f64 {
        let r = q * f64::from(self.total);
        // The first bin with a value whose cumulative count reaches r. The cumulative counts
        // never decrease, so for r > 0 the first bin reaching r is found by binary search
        // and holds a value (an empty bin repeats the count of the one before it).
        let b = if r > 0.0 {
            self.prefix[1..].partition_point(|&p| f64::from(p) < r)
        } else {
            self.counts
                .iter()
                .zip(&self.prefix[1..])
                .position(|(&c, &p)| c > 0 && f64::from(p) >= r)
                .unwrap_or(self.counts.len())
        };
        if let Some(&c) = self.counts.get(b) {
            let frac = ((r - f64::from(self.prefix[b])) / f64::from(c)).clamp(0.0, 1.0);
            return self.lo + (b as f64 + frac) * self.width;
        }
        self.lo + self.width * self.counts.len() as f64
    }

    /// Median of the values held, `None` when empty.
    pub fn median(&self) -> Option<f32> {
        (self.total > 0).then_some(self.median as f32)
    }

    /// MAD of the values held (without the 1.4826 scale), `None` when empty.
    pub fn mad(&self) -> Option<f32> {
        (self.total > 0).then_some(self.mad as f32)
    }

    /// Whether the warm-up is over (deviations are reported).
    pub fn is_warm(&self) -> bool {
        self.updates >= u64::from(self.warmup) && self.total > 0
    }

    /// Values accepted since construction or [`Baseline::reset`].
    pub fn updates(&self) -> u64 {
        self.updates
    }

    /// `x - median`, after the warm-up.
    pub fn diff(&self, x: f32) -> Option<f32> {
        (self.is_warm() && x.is_finite()).then_some((f64::from(x) - self.median) as f32)
    }

    /// Robust z of `x`, after the warm-up.
    pub fn z(&self, x: f32) -> Option<f32> {
        let scale = MAD_SCALE * self.mad.max(self.mad_floor);
        (self.is_warm() && x.is_finite()).then(|| ((f64::from(x) - self.median) / scale) as f32)
    }

    /// Standard error of the median, in the cue's unit, once warm:
    /// `MEDIAN_SE * 1.4826 * max(MAD, mad_floor) / sqrt(n_eff)` with `n_eff` two per second of
    /// the values held ([`DECORRELATION_S`]); `values_per_s` is how many values one second of
    /// signal gives (100 for 10 ms frames). It shrinks as evidence grows; a band built on
    /// [`Baseline::diff`] should be widened by it.
    pub fn std_error(&self, values_per_s: f32) -> Option<f32> {
        let rate = f64::from(values_per_s);
        if !(self.is_warm() && rate.is_finite() && rate > 0.0) {
            return None;
        }
        let n_eff = (f64::from(self.total) / rate / DECORRELATION_S).max(1.0);
        let sigma = MAD_SCALE * self.mad.max(self.mad_floor);
        Some((MEDIAN_SE * sigma / n_eff.sqrt()) as f32)
    }

    /// [`Baseline::std_error`] in units of the robust z (the same for every cue):
    /// `MEDIAN_SE / sqrt(n_eff)`.
    pub fn z_std_error(&self, values_per_s: f32) -> Option<f32> {
        let se = self.std_error(values_per_s)?;
        let sigma = MAD_SCALE * self.mad.max(self.mad_floor);
        Some((f64::from(se) / sigma) as f32)
    }

    /// [`Baseline::diff`] or [`Baseline::z`].
    pub fn deviation(&self, x: f32, kind: Deviation) -> Option<f32> {
        match kind {
            Deviation::Diff => self.diff(x),
            Deviation::Z => self.z(x),
        }
    }

    /// Stops updates: pushes are ignored until [`Baseline::unfreeze`].
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Resumes updates.
    pub fn unfreeze(&mut self) {
        self.frozen = false;
    }

    /// Whether updates are stopped.
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Forgets every value (the frozen state is kept).
    pub fn reset(&mut self) {
        self.counts.iter_mut().for_each(|c| *c = 0);
        self.total = 0;
        self.updates = 0;
        self.rebuild_prefix();
        self.refresh();
    }

    /// Bytes held by this baseline (struct plus histogram).
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + 4 * (self.counts.len() + self.prefix.len())
    }
}

/// Deviations of one frame from a speaker's baselines; `None` before the warm-up or when the
/// cue is missing.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CueDeviations {
    /// f0 minus the speaker's median, semitones (voiced frames).
    pub f0_st: Option<f32>,
    /// Level minus the speaker's median voiced level, dB.
    pub db: Option<f32>,
    /// Alpha ratio minus the median, dB.
    pub alpha: Option<f32>,
    /// Hammarberg index minus the median, dB.
    pub hammarberg: Option<f32>,
    /// Robust z of the tilt.
    pub tilt_z: Option<f32>,
    /// Robust z of the CPPS (voiced frames).
    pub cpps_z: Option<f32>,
}

/// The baselines of one speaker for the main front-end cues, fed with voiced frames only.
/// Memory: about 10 KB with the default ranges.
#[derive(Debug, Clone)]
pub struct SpeakerBaseline {
    /// f0, semitones.
    pub f0_st: Baseline,
    /// Level, dBFS.
    pub db: Baseline,
    /// Alpha ratio, dB.
    pub alpha: Baseline,
    /// Hammarberg index, dB.
    pub hammarberg: Baseline,
    /// Tilt, dB per kHz.
    pub tilt: Baseline,
    /// CPPS, dB.
    pub cpps: Baseline,
}

impl Default for SpeakerBaseline {
    fn default() -> Self {
        Self::new(WARMUP)
    }
}

impl SpeakerBaseline {
    /// Baselines with the default ranges and the given warm-up (in voiced frames).
    pub fn new(warmup: u32) -> Self {
        let w = |c: BaselineConfig| Baseline::new(BaselineConfig { warmup, ..c });
        Self {
            f0_st: w(BaselineConfig::SEMITONES),
            db: w(BaselineConfig::DBFS),
            alpha: w(BaselineConfig::RATIO_DB),
            hammarberg: w(BaselineConfig::RATIO_DB),
            tilt: w(BaselineConfig::TILT),
            cpps: w(BaselineConfig::CPPS),
        }
    }

    /// Learns from a frame if it is voiced (ignored while frozen).
    pub fn update(&mut self, f: &FrameFeatures) {
        if !f.voiced {
            return;
        }
        if let Some(st) = f.f0_st {
            self.f0_st.push(st);
        }
        self.db.push(f.db);
        self.alpha.push(f.alpha);
        self.hammarberg.push(f.hammarberg);
        self.tilt.push(f.tilt);
        if let Some(c) = f.cpps {
            self.cpps.push(c);
        }
    }

    /// Deviations of a frame (level and spectral cues on every frame, f0 and CPPS when voiced).
    pub fn deviations(&self, f: &FrameFeatures) -> CueDeviations {
        CueDeviations {
            f0_st: f.f0_st.and_then(|v| self.f0_st.diff(v)),
            db: self.db.diff(f.db),
            alpha: self.alpha.diff(f.alpha),
            hammarberg: self.hammarberg.diff(f.hammarberg),
            tilt_z: self.tilt.z(f.tilt),
            cpps_z: f.cpps.and_then(|v| self.cpps.z(v)),
        }
    }

    /// Whether the f0 baseline (the anchor cue) has finished its warm-up.
    pub fn is_warm(&self) -> bool {
        self.f0_st.is_warm()
    }

    /// Freezes every cue (call when a distressed episode starts).
    pub fn freeze(&mut self) {
        for b in self.all_mut() {
            b.freeze();
        }
    }

    /// Unfreezes every cue.
    pub fn unfreeze(&mut self) {
        for b in self.all_mut() {
            b.unfreeze();
        }
    }

    /// Bytes held by all the baselines.
    pub fn memory_bytes(&self) -> usize {
        [
            &self.f0_st,
            &self.db,
            &self.alpha,
            &self.hammarberg,
            &self.tilt,
            &self.cpps,
        ]
        .iter()
        .map(|b| b.memory_bytes())
        .sum()
    }

    fn all_mut(&mut self) -> [&mut Baseline; 6] {
        [
            &mut self.f0_st,
            &mut self.db,
            &mut self.alpha,
            &mut self.hammarberg,
            &mut self.tilt,
            &mut self.cpps,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_priors_are_ordered_and_pick_the_nearer_register() {
        for p in [PITCH_PRIOR_FEMALE, PITCH_PRIOR_MALE] {
            assert!(p.p10_st < p.median_st && p.median_st < p.p90_st);
            assert!(p.between_mad_st > 0.0 && p.within_mad_st > 0.0 && p.range_st > 0.0);
            assert!(p.z(p.median_st).abs() < 1e-6);
            assert!(p.z(p.p90_st) > 1.0);
        }
        const { assert!(PITCH_PRIOR_FEMALE.median_st - PITCH_PRIOR_MALE.median_st > 6.0) };
        // 220 Hz (13.65 st) is female register, 110 Hz (1.65 st) male
        assert_eq!(PitchPrior::nearest(13.65), &PITCH_PRIOR_FEMALE);
        assert_eq!(PitchPrior::nearest(1.65), &PITCH_PRIOR_MALE);
    }

    #[test]
    fn std_error_needs_warmth_and_shrinks_with_evidence() {
        let mut b = Baseline::new(BaselineConfig {
            warmup: COLD_START,
            ..BaselineConfig::SEMITONES
        });
        for k in 0..99u16 {
            b.push(f32::from(k % 5));
        }
        assert_eq!(b.std_error(100.0), None);
        b.push(2.0);
        let early = b.std_error(100.0).expect("warm after the cold start");
        for k in 0..900u16 {
            b.push(f32::from(k % 5));
        }
        let late = b.std_error(100.0).expect("warm");
        // ten times the values: the error shrinks by sqrt(10)
        assert!((early / late - 10f32.sqrt()).abs() < 0.05, "{early} {late}");
        // 1 s of values gives n_eff = 2: SE = 1.2533 * 1.4826 * max(MAD, 1) / sqrt(2)
        let sigma = (MAD_SCALE * f64::from(b.mad().unwrap_or(0.0)).max(1.0)) as f32;
        let z = b.z_std_error(100.0).expect("warm");
        assert!((z - late / sigma).abs() < 1e-5);
        assert_eq!(b.std_error(0.0), None);
    }
}
