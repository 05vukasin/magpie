//! Envelope modulation: roughness, syllabic rhythm and breathing rhythm, one [`ModFeatures`]
//! per 10 ms hop.
//!
//! These are the cues the frame-level front end ([`crate::frame`]) cannot see, because they
//! live in how the loudness of the voice moves over time: fast amplitude modulation (screams
//! are rough), a regular syllable train near 5 Hz (laughter) and bursts paced by breathing
//! (sobbing). See research/screaming.md, laughing.md and crying.md.
//!
//! # Signal path
//!
//! The input (mono `f32` at [`SAMPLE_RATE`], non-finite samples replaced by zero) is limited
//! to the phone band with a second-order Butterworth high-pass at [`BAND_LO_HZ`] and a
//! second-order Butterworth low-pass at [`BAND_HI_HZ`]. Two envelopes are taken from the
//! band-limited signal `y`:
//!
//! - the **fast envelope**: `|y|` through a fourth-order Butterworth low-pass at
//!   [`ENV_LPF_HZ`] (250 Hz), decimated by [`ENV_DECIM`] to 1 kHz. It carries modulation up to
//!   500 Hz and feeds the roughness.
//! - the **hop envelope**: the RMS of `y` over the 160 samples of each hop (100 values per
//!   second). It feeds the syllabic rhythm directly and, averaged over blocks of
//!   [`BREATH_BLOCK_MS`] (50 ms, which also low-passes it near 10 Hz), the breathing rhythm.
//!
//! All filters run in `f64` on every sample, so the result does not depend on how the
//! samples were chunked.
//!
//! # Roughness (Arnal et al. 2015)
//!
//! Every hop, the last [`ROUGH_WINDOW_MS`] (100 ms, 100 values) of the fast envelope have
//! their mean `m` removed, a Hann window applied and are zero padded to a power of two (128,
//! bins of 7.8 Hz). With `P(k)` the one-sided power of bin `k`:
//!
//! - `total` = sum of `P` from [`ROUGH_TOTAL_LO_HZ`] (10 Hz) up to 500 Hz, all envelope
//!   modulation except the slow syllabic drift;
//! - `rough` = sum of `P` over [`ROUGH_LO_HZ`] to [`ROUGH_HI_HZ`] (30 to 150 Hz), minus the
//!   bins within `max(F0_EXCLUDE_FRAC * h, F0_EXCLUDE_MIN_HZ)` of `h = f0` and `h = 2 f0`
//!   when the caller supplies f0 for the hop. A steady voice with f0 inside 30 to 150 Hz (a
//!   low male voice, vocal fry) beats at f0 in a broadband envelope; that beating is
//!   periodicity, not roughness. The excluded power stays in `total`.
//! - `floor` = the power a sinusoidal modulation of depth [`ROUGH_FLOOR_DEPTH`] (2 %) of `m`
//!   would carry, so an almost steady envelope reads as smooth instead of 0 / 0.
//!
//! `roughness = rough / (total + floor)`, 0 to 1, and
//! `roughness_db = 10 log10((rough + floor) / (total - rough + floor))`, clamped to +-60 dB:
//! positive when the 30 to 150 Hz band dominates, negative when slower or faster modulation
//! dominates, near 0 when there is no modulation at all (read it with `roughness`). Both are
//! 0 until 100 ms of envelope exist, and on silence.
//!
//! This is a single broadband envelope. research/screaming.md proposes 4 to 6 sub-bands
//! (narrow bands beat less at f0); the broadband version plus the f0 exclusion is the first,
//! cheaper step.
//!
//! # Syllabic rhythm (laughter)
//!
//! Over the last [`SYLL_WINDOW_MS`] (1.5 s, 150 hops) of the hop envelope, mean removed:
//!
//! - **`syll_hz`**: the strongest interior local maximum of the Hann-windowed modulation
//!   spectrum on a 25-point grid over [`SYLL_LO_HZ`] to [`SYLL_HI_HZ`] (2 to 8 Hz, steps of
//!   0.25 Hz, with one guard point on each side so a spectrum that only falls or rises across
//!   the band has no peak), refined by parabolic interpolation.
//! - **`syll_strength`**: the normalised autocorrelation (each lag normalised by the energy
//!   of its two overlapping parts, so it is 1 for a perfectly periodic envelope) at the lag
//!   nearest `1 / syll_hz`, best of that lag and its two neighbours, inside 125 to 500 ms;
//!   negative values read as 0. `syll_hz` is reported only when the strength reaches
//!   [`SYLL_MIN_STRENGTH`].
//! - **`syll_regularity`**: the coefficient of variation (standard deviation over mean) of
//!   the intervals between syllable centres, where a syllable is a run of at least two hops
//!   above the window mean that starts and ends inside the window and its centre is the
//!   energy-weighted centroid of the run. LOWER IS MORE REGULAR: a metronomic laugh is below
//!   0.1, speech is usually above 0.3 (research/laughing.md proposes 0.25). `None` with fewer
//!   than three syllables.
//!
//! # Breathing rhythm (sobbing)
//!
//! The hop envelope averaged over 50 ms blocks, over the last [`BREATH_WINDOW_MS`] (4 s, 80
//! blocks), recomputed when a block completes (every 5 hops) and held in between:
//!
//! - **`breath_hz`** and **`breath_strength`**: as the syllabic pair, over
//!   [`BREATH_LO_HZ`] to [`BREATH_HI_HZ`] (0.3 to 1.5 Hz, steps of 0.05 Hz, lags 0.67 to
//!   3.3 s), `breath_hz` reported from [`BREATH_MIN_STRENGTH`].
//! - **`bursts_4s`** and **`burst_mean_ms`**: block levels in dB (floored at
//!   [`SILENCE_DB`]), an adaptive threshold halfway between the lowest and the highest level
//!   of the window, and the runs above it that start and end inside the window and last at
//!   least [`BURST_MIN_MS`] (300 ms): their count and mean length. No bursts are counted when
//!   the window spans less than [`BURST_CONTRAST_DB`] (6 dB), a steady sound has no bursts.
//!
//! The rhythm features are 0 (and `None`) until their window is full (1.5 s and 4 s after
//! the first hop) and whenever the mean level of the window is below [`SILENCE_DB`].
//!
//! # Hops and time
//!
//! Hop `k` is emitted when sample `k * HOP_LEN + span_len` of the stream has arrived, and
//! its `t_ms` is `(k * HOP_LEN + span_len / 2) * 1000 / SAMPLE_RATE` (rounded down): exactly
//! the index and time of [`crate::frame::FrameFeatures`] when
//! [`ModulationConfig::span_len`] equals [`crate::frame::Prosody::span_len`] (the default,
//! [`DEFAULT_SPAN`]), so the two streams join by index. Every window ends at the newest
//! sample of the hop, which is half a span (about 24 ms) after `t_ms`; that offset is
//! negligible next to windows of 0.1 to 4 s.
//!
//! # Cost
//!
//! Memory is fixed at construction (about 56 KB with the defaults, mostly the two spectrum
//! tables); [`ModulationAnalyzer::push`] never allocates. Per hop: 160 samples through six
//! biquads, a 128-point FFT, a 27 by 150 DFT grid and three autocorrelation lags, plus every
//! fifth hop a 27 by 80 grid.

// DSP code: sample counts, bin indices and lags (all far below 2^23, so exact in f32) are cast
// to floats, f64 accumulators are narrowed to f32 outputs on purpose, and non-negative, clamped
// floats are cast back to indices. These casts are the arithmetic, not accidents.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use crate::frame::{HOP_LEN, SAMPLE_RATE, hann};
use crate::spectrum::{BAND_HI_HZ, BAND_LO_HZ, Fft};

/// Default [`ModulationConfig::span_len`]: the span of [`crate::frame::Prosody`] with its
/// default settings (the YIN frame, 512 + 267 + 1 samples), so hops line up with its frames.
pub const DEFAULT_SPAN: usize = 780;
/// Decimation of the fast envelope: 16 kHz / 16 = 1 kHz.
pub const ENV_DECIM: usize = 16;
/// Cut-off of the fast envelope low-pass (fourth-order Butterworth), Hz.
pub const ENV_LPF_HZ: f32 = 250.0;
/// Roughness window, ms (one fast-envelope value per ms).
pub const ROUGH_WINDOW_MS: u32 = 100;
/// Lower edge of the roughness band, Hz.
pub const ROUGH_LO_HZ: f32 = 30.0;
/// Upper edge of the roughness band, Hz.
pub const ROUGH_HI_HZ: f32 = 150.0;
/// Lowest modulation frequency counted in the total modulation power, Hz.
pub const ROUGH_TOTAL_LO_HZ: f32 = 10.0;
/// Modulation depth (relative to the envelope mean) below which an envelope reads as steady.
pub const ROUGH_FLOOR_DEPTH: f32 = 0.02;
/// Half-width of the band excluded around f0 and 2 f0, as a fraction of the frequency.
pub const F0_EXCLUDE_FRAC: f32 = 0.1;
/// Smallest half-width of that band, Hz (about the main lobe of the 100 ms Hann window).
pub const F0_EXCLUDE_MIN_HZ: f32 = 25.0;
/// Syllabic window, ms.
pub const SYLL_WINDOW_MS: u32 = 1500;
/// Lowest syllable rate, Hz.
pub const SYLL_LO_HZ: f32 = 2.0;
/// Highest syllable rate, Hz.
pub const SYLL_HI_HZ: f32 = 8.0;
/// Autocorrelation from which `syll_hz` is reported.
pub const SYLL_MIN_STRENGTH: f32 = 0.2;
/// Breathing window, ms.
pub const BREATH_WINDOW_MS: u32 = 4000;
/// Block over which the hop envelope is averaged for the breathing rhythm, ms (a multiple of
/// the 10 ms hop).
pub const BREATH_BLOCK_MS: u32 = 50;
/// Lowest breathing rate, Hz.
pub const BREATH_LO_HZ: f32 = 0.3;
/// Highest breathing rate, Hz.
pub const BREATH_HI_HZ: f32 = 1.5;
/// Autocorrelation from which `breath_hz` is reported.
pub const BREATH_MIN_STRENGTH: f32 = 0.2;
/// Shortest burst counted, ms.
pub const BURST_MIN_MS: u32 = 300;
/// Smallest level range of the breathing window for bursts to be counted, dB.
pub const BURST_CONTRAST_DB: f32 = 6.0;
/// Level below which a window counts as silence, dBFS (RMS of the band-limited signal).
pub const SILENCE_DB: f32 = -70.0;

/// Points of a rhythm grid: 25 inside the band and one guard point on each side.
const GRID: usize = 27;
/// Hops per second.
const HOP_RATE_HZ: f32 = 100.0;
/// Fast-envelope values per second.
const ENV_RATE_HZ: f32 = 1000.0;
/// Shortest syllable, hops.
const MIN_SYLLABLE_HOPS: usize = 2;
/// Guard against 0 / 0.
const TINY: f64 = 1e-30;

/// Every setting of the modulation analysis; [`ModulationConfig::default`] holds the module
/// constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModulationConfig {
    /// Samples from the start of the stream to the first hop, as the span of
    /// [`crate::frame::Prosody`]; set it to [`crate::frame::Prosody::span_len`] when the
    /// prosody settings are not the defaults. See [`DEFAULT_SPAN`].
    pub span_len: usize,
    /// See [`BAND_LO_HZ`].
    pub band_lo_hz: f32,
    /// See [`BAND_HI_HZ`].
    pub band_hi_hz: f32,
    /// See [`ENV_LPF_HZ`].
    pub env_lpf_hz: f32,
    /// See [`ROUGH_WINDOW_MS`].
    pub rough_window_ms: u32,
    /// See [`ROUGH_LO_HZ`].
    pub rough_lo_hz: f32,
    /// See [`ROUGH_HI_HZ`].
    pub rough_hi_hz: f32,
    /// See [`ROUGH_TOTAL_LO_HZ`].
    pub rough_total_lo_hz: f32,
    /// See [`ROUGH_FLOOR_DEPTH`].
    pub rough_floor_depth: f32,
    /// See [`F0_EXCLUDE_FRAC`].
    pub f0_exclude_frac: f32,
    /// See [`F0_EXCLUDE_MIN_HZ`].
    pub f0_exclude_min_hz: f32,
    /// See [`SYLL_WINDOW_MS`].
    pub syll_window_ms: u32,
    /// See [`SYLL_LO_HZ`].
    pub syll_lo_hz: f32,
    /// See [`SYLL_HI_HZ`].
    pub syll_hi_hz: f32,
    /// See [`SYLL_MIN_STRENGTH`].
    pub syll_min_strength: f32,
    /// See [`BREATH_WINDOW_MS`].
    pub breath_window_ms: u32,
    /// See [`BREATH_BLOCK_MS`].
    pub breath_block_ms: u32,
    /// See [`BREATH_LO_HZ`].
    pub breath_lo_hz: f32,
    /// See [`BREATH_HI_HZ`].
    pub breath_hi_hz: f32,
    /// See [`BREATH_MIN_STRENGTH`].
    pub breath_min_strength: f32,
    /// See [`BURST_MIN_MS`].
    pub burst_min_ms: u32,
    /// See [`BURST_CONTRAST_DB`].
    pub burst_contrast_db: f32,
    /// See [`SILENCE_DB`].
    pub silence_db: f32,
}

impl ModulationConfig {
    /// The module constants, usable in `const` context.
    pub const DEFAULT: ModulationConfig = ModulationConfig {
        span_len: DEFAULT_SPAN,
        band_lo_hz: BAND_LO_HZ,
        band_hi_hz: BAND_HI_HZ,
        env_lpf_hz: ENV_LPF_HZ,
        rough_window_ms: ROUGH_WINDOW_MS,
        rough_lo_hz: ROUGH_LO_HZ,
        rough_hi_hz: ROUGH_HI_HZ,
        rough_total_lo_hz: ROUGH_TOTAL_LO_HZ,
        rough_floor_depth: ROUGH_FLOOR_DEPTH,
        f0_exclude_frac: F0_EXCLUDE_FRAC,
        f0_exclude_min_hz: F0_EXCLUDE_MIN_HZ,
        syll_window_ms: SYLL_WINDOW_MS,
        syll_lo_hz: SYLL_LO_HZ,
        syll_hi_hz: SYLL_HI_HZ,
        syll_min_strength: SYLL_MIN_STRENGTH,
        breath_window_ms: BREATH_WINDOW_MS,
        breath_block_ms: BREATH_BLOCK_MS,
        breath_lo_hz: BREATH_LO_HZ,
        breath_hi_hz: BREATH_HI_HZ,
        breath_min_strength: BREATH_MIN_STRENGTH,
        burst_min_ms: BURST_MIN_MS,
        burst_contrast_db: BURST_CONTRAST_DB,
        silence_db: SILENCE_DB,
    };
}

impl Default for ModulationConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The modulation cues of one 10 ms hop (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ModFeatures {
    /// Hop index from the start of the stream (0, 1, 2, ...), the same as
    /// [`crate::frame::FrameFeatures::index`].
    pub index: u64,
    /// Time of the hop, ms, by the convention of [`crate::frame::FrameFeatures::t_ms`].
    pub t_ms: u64,
    /// Share of the envelope modulation power in 30 to 150 Hz (f0 beating excluded when f0
    /// is supplied), 0 to 1.
    pub roughness: f32,
    /// Roughness band over the rest of the modulation, dB, clamped to +-60.
    pub roughness_db: f32,
    /// Syllable rate in 2 to 8 Hz, when the envelope is periodic enough.
    pub syll_hz: Option<f32>,
    /// Normalised autocorrelation of the envelope at the syllable period, 0 to 1.
    pub syll_strength: f32,
    /// Coefficient of variation of the intervals between syllables (lower is more regular),
    /// with at least three syllables in the window.
    pub syll_regularity: Option<f32>,
    /// Burst rate in 0.3 to 1.5 Hz (breathing pace), when the envelope is periodic enough.
    pub breath_hz: Option<f32>,
    /// Normalised autocorrelation of the block envelope at the breathing period, 0 to 1.
    pub breath_strength: f32,
    /// Bursts of at least 300 ms that start and end inside the last 4 s.
    pub bursts_4s: u8,
    /// Mean length of those bursts, ms (0 when there are none).
    pub burst_mean_ms: f32,
}

/// Replaces a non-finite setting by its default.
fn pick(v: f32, default: f32) -> f32 {
    if v.is_finite() { v } else { default }
}

/// Second-order IIR section, transposed direct form II, in `f64`.
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    s1: f64,
    s2: f64,
}

impl Biquad {
    /// Butterworth-style low-pass (`high` false) or high-pass section at `hz` with quality
    /// `q`, by the bilinear transform at `rate` Hz.
    fn new(hz: f64, q: f64, rate: f64, high: bool) -> Self {
        let w = 2.0 * std::f64::consts::PI * hz / rate;
        let (sin, cos) = w.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        let (b0, b1) = if high {
            (f64::midpoint(1.0, cos), -(1.0 + cos))
        } else {
            (0.5 * (1.0 - cos), 1.0 - cos)
        };
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b0 / a0,
            a1: -2.0 * cos / a0,
            a2: (1.0 - alpha) / a0,
            s1: 0.0,
            s2: 0.0,
        }
    }

    #[inline]
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.s1;
        self.s1 = self.b1 * x - self.a1 * y + self.s2;
        self.s2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// The quality factors of the two sections of a fourth-order Butterworth filter.
fn butterworth4_q() -> [f64; 2] {
    let q = |k: f64| 1.0 / (2.0 * (k * std::f64::consts::PI / 8.0).cos());
    [q(1.0), q(3.0)]
}

/// Fixed-length ring buffer with an oldest-first copy.
#[derive(Debug, Clone)]
struct Ring {
    data: Vec<f32>,
    write: usize,
    filled: usize,
}

impl Ring {
    fn new(len: usize) -> Self {
        Self {
            data: vec![0.0; len.max(1)],
            write: 0,
            filled: 0,
        }
    }

    fn full(&self) -> bool {
        self.filled >= self.data.len()
    }

    fn push(&mut self, v: f32) {
        self.data[self.write] = v;
        self.write += 1;
        if self.write == self.data.len() {
            self.write = 0;
        }
        if self.filled < self.data.len() {
            self.filled += 1;
        }
    }

    /// Copies the values oldest first into the start of `out` (which holds at least as many
    /// values as the ring) and returns their mean.
    fn linearize(&self, out: &mut [f32]) -> f32 {
        let (newer, older) = self.data.split_at(self.write);
        out[..older.len()].copy_from_slice(older);
        out[older.len()..self.data.len()].copy_from_slice(newer);
        let sum: f64 = self.data.iter().map(|&v| f64::from(v)).sum();
        (sum / self.data.len() as f64) as f32
    }
}

/// Roughness from the fast envelope.
#[derive(Debug, Clone)]
struct Roughness {
    ring: Ring,
    hann: Vec<f32>,
    sum_w2: f64,
    buf: Vec<f32>,
    fft: Fft,
    power: Vec<f32>,
    bin_hz: f32,
    lo_hz: f32,
    hi_hz: f32,
    total_lo_hz: f32,
    floor_depth: f32,
    exclude_frac: f32,
    exclude_min_hz: f32,
}

impl Roughness {
    fn new(cfg: &ModulationConfig) -> Self {
        let window = cfg.rough_window_ms.clamp(16, 1024) as usize;
        let fft = Fft::new(window);
        let nfft = fft.size();
        let hann = hann(window);
        let sum_w2 = hann.iter().map(|&w| f64::from(w) * f64::from(w)).sum();
        let bin_hz = ENV_RATE_HZ / nfft as f32;
        let lo_hz = pick(cfg.rough_lo_hz, ROUGH_LO_HZ).clamp(1.0, 400.0);
        let hi_hz = pick(cfg.rough_hi_hz, ROUGH_HI_HZ).clamp(lo_hz + bin_hz, 499.0);
        Self {
            ring: Ring::new(window),
            hann,
            sum_w2,
            buf: vec![0.0; window],
            fft,
            power: vec![0.0; nfft / 2 + 1],
            bin_hz,
            lo_hz,
            hi_hz,
            total_lo_hz: pick(cfg.rough_total_lo_hz, ROUGH_TOTAL_LO_HZ).clamp(0.0, lo_hz),
            floor_depth: pick(cfg.rough_floor_depth, ROUGH_FLOOR_DEPTH).clamp(0.0, 1.0),
            exclude_frac: pick(cfg.f0_exclude_frac, F0_EXCLUDE_FRAC).clamp(0.0, 0.5),
            exclude_min_hz: pick(cfg.f0_exclude_min_hz, F0_EXCLUDE_MIN_HZ).clamp(0.0, 100.0),
        }
    }

    /// Whether modulation at `hz` is explained by a steady `f0` (its first two multiples).
    fn excluded(&self, hz: f32, f0: Option<f32>) -> bool {
        f0.is_some_and(|f0| {
            [f0, 2.0 * f0].iter().any(|&h| {
                let half = (self.exclude_frac * h).max(self.exclude_min_hz);
                (hz - h).abs() <= half
            })
        })
    }

    /// `(roughness, roughness_db)` of the current window; zeros until it is full and on
    /// silence (`silence` is a linear amplitude).
    fn compute(&mut self, f0: Option<f32>, silence: f32) -> (f32, f32) {
        if !self.ring.full() {
            return (0.0, 0.0);
        }
        let mean = self.ring.linearize(&mut self.buf);
        if mean < silence {
            return (0.0, 0.0);
        }
        for (value, &weight) in self.buf.iter_mut().zip(&self.hann) {
            *value = (*value - mean) * weight;
        }
        self.fft.forward_real(&self.buf);
        self.fft.power_into(&mut self.power);
        let f0 = f0.filter(|v| v.is_finite() && *v > 0.0);
        let mut total = 0f64;
        let mut rough = 0f64;
        for (bin, &power) in self.power.iter().enumerate().skip(1) {
            let hz = bin as f32 * self.bin_hz;
            if hz >= self.total_lo_hz {
                total += f64::from(power);
            }
            if (self.lo_hz..=self.hi_hz).contains(&hz) && !self.excluded(hz, f0) {
                rough += f64::from(power);
            }
        }
        let depth = f64::from(self.floor_depth);
        let m = f64::from(mean);
        let floor = self.fft.size() as f64 * depth * depth * m * m * self.sum_w2 / 4.0 + TINY;
        let ratio = (rough / (total + floor)).clamp(0.0, 1.0);
        let rest = (total - rough).max(0.0);
        let db = (10.0 * ((rough + floor) / (rest + floor)).log10()).clamp(-60.0, 60.0);
        (ratio as f32, db as f32)
    }
}

/// A modulation spectrum on a fixed frequency grid: Hann-weighted cosine and sine tables.
#[derive(Debug, Clone)]
struct ModGrid {
    first_hz: f32,
    step_hz: f32,
    len: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
    power: Vec<f32>,
}

impl ModGrid {
    /// A grid of [`GRID`] points with the interior ones spanning `lo_hz` to `hi_hz`, for
    /// windows of `len` values at `rate_hz`.
    fn new(lo_hz: f32, hi_hz: f32, rate_hz: f32, len: usize) -> Self {
        let step_hz = (hi_hz - lo_hz) / (GRID - 3) as f32;
        let first_hz = lo_hz - step_hz;
        let w = hann(len);
        let mut cos = vec![0.0; GRID * len];
        let mut sin = vec![0.0; GRID * len];
        let rows = cos.chunks_mut(len).zip(sin.chunks_mut(len));
        for (point, (cos_row, sin_row)) in rows.enumerate() {
            let hz = f64::from(first_hz + step_hz * point as f32);
            let omega = 2.0 * std::f64::consts::PI * hz / f64::from(rate_hz);
            let cells = cos_row.iter_mut().zip(sin_row.iter_mut()).zip(&w);
            for (n, ((cos_out, sin_out), &weight)) in cells.enumerate() {
                let (sine, cosine) = (omega * n as f64).sin_cos();
                *cos_out = (f64::from(weight) * cosine) as f32;
                *sin_out = (f64::from(weight) * sine) as f32;
            }
        }
        Self {
            first_hz,
            step_hz,
            len,
            cos,
            sin,
            power: vec![0.0; GRID],
        }
    }

    /// The frequency of the strongest interior local maximum of the spectrum of `d` (mean
    /// removed, [`ModGrid::len`] values), refined by parabolic interpolation.
    fn peak_hz(&mut self, d: &[f32]) -> Option<f32> {
        // Three grid points at a time: six independent sums in flight instead of two, each
        // still accumulated in index order (the same values as one point at a time).
        let len = self.len;
        let cos = self.cos.chunks_exact(3 * len);
        let sin = self.sin.chunks_exact(3 * len);
        let (outs, _) = self.power.as_chunks_mut::<3>();
        let done = 3 * outs.len();
        for ((out, cos3), sin3) in outs.iter_mut().zip(cos).zip(sin) {
            let (c0, c12) = cos3.split_at(len);
            let (c1, c2) = c12.split_at(len);
            let (s0, s12) = sin3.split_at(len);
            let (s1, s2) = s12.split_at(len);
            let mut re = [0f64; 3];
            let mut im = [0f64; 3];
            for (j, &value) in d.iter().enumerate().take(len) {
                let v = f64::from(value);
                re[0] += v * f64::from(c0[j]);
                im[0] += v * f64::from(s0[j]);
                re[1] += v * f64::from(c1[j]);
                im[1] += v * f64::from(s1[j]);
                re[2] += v * f64::from(c2[j]);
                im[2] += v * f64::from(s2[j]);
            }
            for (o, (r, i)) in out.iter_mut().zip(re.iter().zip(&im)) {
                *o = (r * r + i * i) as f32;
            }
        }
        let rows = self.cos.chunks(len).zip(self.sin.chunks(len)).skip(done);
        for (out, (cos_row, sin_row)) in self.power[done..].iter_mut().zip(rows) {
            let mut re = 0f64;
            let mut im = 0f64;
            for ((&value, &cosine), &sine) in d.iter().zip(cos_row).zip(sin_row) {
                re += f64::from(value) * f64::from(cosine);
                im += f64::from(value) * f64::from(sine);
            }
            *out = (re * re + im * im) as f32;
        }
        peak_index(&self.power).map(|j| self.first_hz + self.step_hz * j)
    }
}

/// The fractional index of the largest interior local maximum of `p`, refined by a parabola
/// through it and its neighbours.
fn peak_index(p: &[f32]) -> Option<f32> {
    let mut best: Option<(usize, [f32; 3])> = None;
    for (left, triple) in p.windows(3).enumerate() {
        let [before, here, after] = [triple[0], triple[1], triple[2]];
        if here > before && here >= after && best.is_none_or(|(_, kept)| here > kept[1]) {
            best = Some((left + 1, [before, here, after]));
        }
    }
    let (centre, [before, here, after]) = best?;
    let den = before - 2.0 * here + after;
    let offset = if den < 0.0 {
        (0.5 * (before - after) / den).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    Some(centre as f32 + offset)
}

/// Normalised autocorrelation of `d` at `lag`: the products of the overlapping parts over
/// the square root of the product of their energies, negative values read as 0.
fn nccf(d: &[f32], lag: usize) -> f32 {
    if lag == 0 || lag >= d.len() {
        return 0.0;
    }
    let mut num = 0f64;
    let mut energy_head = 0f64;
    let mut energy_tail = 0f64;
    for (&a, &b) in d.iter().zip(&d[lag..]) {
        let (a, b) = (f64::from(a), f64::from(b));
        num += a * b;
        energy_head += a * a;
        energy_tail += b * b;
    }
    let den = (energy_head * energy_tail).sqrt();
    if den > TINY {
        (num / den).clamp(0.0, 1.0) as f32
    } else {
        0.0
    }
}

/// Calls `on_run(start, end)` for every run of indices `start..end` of `0..n` where `above`
/// holds, that starts after index 0 and ends before `n` (complete inside the window), and is
/// at least `min_len` long.
fn complete_runs<A, R>(n: usize, min_len: usize, above: A, mut on_run: R)
where
    A: Fn(usize) -> bool,
    R: FnMut(usize, usize),
{
    let mut start: Option<usize> = None;
    for i in 0..n {
        match (start, above(i)) {
            (None, true) => start = Some(i),
            (Some(s), false) => {
                if s > 0 && i - s >= min_len.max(1) {
                    on_run(s, i);
                }
                start = None;
            }
            _ => {}
        }
    }
}

/// Coefficient of variation of the intervals between the energy centroids of the complete
/// runs of `d > 0`; `None` with fewer than two intervals.
fn regularity(d: &[f32]) -> Option<f32> {
    let mut prev: Option<f64> = None;
    let mut count = 0u32;
    let mut sum = 0f64;
    let mut sum_sq = 0f64;
    complete_runs(
        d.len(),
        MIN_SYLLABLE_HOPS,
        |idx| d[idx] > 0.0,
        |start, end| {
            let mut mass = 0f64;
            let mut moment = 0f64;
            for (offset, &value) in d[start..end].iter().enumerate() {
                mass += f64::from(value);
                moment += (start + offset) as f64 * f64::from(value);
            }
            let centre = moment / mass;
            if let Some(last) = prev {
                let interval = centre - last;
                count += 1;
                sum += interval;
                sum_sq += interval * interval;
            }
            prev = Some(centre);
        },
    );
    if count < 2 {
        return None;
    }
    let intervals = f64::from(count);
    let mean = sum / intervals;
    let var = (sum_sq / intervals - mean * mean).max(0.0);
    Some((var.sqrt() / mean) as f32)
}

/// Rate and strength of the periodicity of an envelope inside a band.
#[derive(Debug, Clone)]
struct Rhythm {
    ring: Ring,
    lin: Vec<f32>,
    d: Vec<f32>,
    grid: ModGrid,
    rate_hz: f32,
    lag_min: usize,
    lag_max: usize,
    min_strength: f32,
}

impl Rhythm {
    /// A window of `len` values at `rate_hz` searched over `lo_hz` to `hi_hz` (already
    /// clamped by the caller); the window is raised so the longest lag still overlaps.
    fn new(len: usize, rate_hz: f32, lo_hz: f32, hi_hz: f32, min_strength: f32) -> Self {
        let lag_min = ((rate_hz / hi_hz).floor() as usize).max(1);
        let lag_max = ((rate_hz / lo_hz).ceil() as usize).max(lag_min + 1);
        let len = len.max(lag_max + 4);
        Self {
            ring: Ring::new(len),
            lin: vec![0.0; len],
            d: vec![0.0; len],
            grid: ModGrid::new(lo_hz, hi_hz, rate_hz, len),
            rate_hz,
            lag_min,
            lag_max,
            min_strength,
        }
    }

    /// `Some((hz, strength))` once the window is full and not silent; afterwards `lin` holds
    /// the window oldest first and `d` the same with its mean removed.
    fn analyse(&mut self, silence: f32) -> Option<(Option<f32>, f32)> {
        if !self.ring.full() {
            return None;
        }
        let mean = self.ring.linearize(&mut self.lin);
        if mean < silence {
            return None;
        }
        for (d, &v) in self.d.iter_mut().zip(&self.lin) {
            *d = v - mean;
        }
        let Some(hz) = self.grid.peak_hz(&self.d) else {
            return Some((None, 0.0));
        };
        let centre = (self.rate_hz / hz).round() as usize;
        let lo = centre.saturating_sub(1).max(self.lag_min);
        let hi = (centre + 1).min(self.lag_max).min(self.d.len() - 1);
        let strength = (lo..=hi).map(|lag| nccf(&self.d, lag)).fold(0.0, f32::max);
        let hz = (strength >= self.min_strength).then_some(hz);
        Some((hz, strength))
    }
}

/// The breathing features held between block updates.
#[derive(Debug, Clone, Copy, Default)]
struct Breath {
    hz: Option<f32>,
    strength: f32,
    bursts: u8,
    burst_mean_ms: f32,
}

/// Streaming modulation analysis: push samples, get [`ModFeatures`] every 10 ms.
///
/// One analyzer per audio stream, next to its [`crate::frame::Prosody`]. It allocates only
/// in [`ModulationAnalyzer::new`].
#[derive(Debug, Clone)]
pub struct ModulationAnalyzer {
    span: usize,
    silence: f32,
    band: [Biquad; 2],
    env_lpf: [Biquad; 2],
    decim: usize,
    hop_acc: f64,
    until_next: usize,
    hops: u64,
    rough: Roughness,
    syll: Rhythm,
    breath: Rhythm,
    block_hops: usize,
    block_ms: f32,
    block_acc: f64,
    block_count: usize,
    burst_min_blocks: usize,
    burst_contrast_db: f32,
    silence_db: f32,
    held: Breath,
}

impl ModulationAnalyzer {
    /// An analyzer with the given settings (non-finite settings take the defaults,
    /// out-of-range ones are clamped, windows to 16 ms to 1 s for the roughness, 0.1 to 20 s
    /// for the syllables and 0.5 to 60 s for the breathing; it never panics).
    pub fn new(cfg: ModulationConfig) -> Self {
        let sr = f64::from(SAMPLE_RATE);
        let band_lo = pick(cfg.band_lo_hz, BAND_LO_HZ).clamp(20.0, 4000.0);
        let band_hi = pick(cfg.band_hi_hz, BAND_HI_HZ).clamp(band_lo * 1.5, 7000.0);
        let env_hz = pick(cfg.env_lpf_hz, ENV_LPF_HZ).clamp(20.0, 450.0);
        let q2 = std::f64::consts::FRAC_1_SQRT_2;
        let q4 = butterworth4_q();
        let silence_db = pick(cfg.silence_db, SILENCE_DB).clamp(-200.0, 0.0);

        let syll_lo = pick(cfg.syll_lo_hz, SYLL_LO_HZ).clamp(0.5, 20.0);
        let syll_hi = pick(cfg.syll_hi_hz, SYLL_HI_HZ).clamp(syll_lo * 1.25, 40.0);
        let syll_len = (cfg.syll_window_ms.clamp(100, 20_000) / 10) as usize;
        let syll_min = pick(cfg.syll_min_strength, SYLL_MIN_STRENGTH).clamp(0.0, 1.0);

        let block_hops = (cfg.breath_block_ms.clamp(10, 500) / 10) as usize;
        let block_ms = (block_hops * 10) as f32;
        let block_rate = HOP_RATE_HZ / block_hops as f32;
        let breath_lo = pick(cfg.breath_lo_hz, BREATH_LO_HZ).clamp(0.05, block_rate * 0.3);
        let breath_hi =
            pick(cfg.breath_hi_hz, BREATH_HI_HZ).clamp(breath_lo * 1.25, block_rate * 0.45);
        let breath_len =
            (cfg.breath_window_ms.clamp(500, 60_000) as usize / (block_hops * 10)).max(2);
        let breath_min = pick(cfg.breath_min_strength, BREATH_MIN_STRENGTH).clamp(0.0, 1.0);

        Self {
            span: cfg.span_len.max(1),
            silence: 10f32.powf(silence_db / 20.0),
            band: [
                Biquad::new(f64::from(band_lo), q2, sr, true),
                Biquad::new(f64::from(band_hi), q2, sr, false),
            ],
            env_lpf: [
                Biquad::new(f64::from(env_hz), q4[0], sr, false),
                Biquad::new(f64::from(env_hz), q4[1], sr, false),
            ],
            decim: 0,
            hop_acc: 0.0,
            until_next: cfg.span_len.max(1),
            hops: 0,
            rough: Roughness::new(&cfg),
            syll: Rhythm::new(syll_len, HOP_RATE_HZ, syll_lo, syll_hi, syll_min),
            breath: Rhythm::new(breath_len, block_rate, breath_lo, breath_hi, breath_min),
            block_hops,
            block_ms,
            block_acc: 0.0,
            block_count: 0,
            burst_min_blocks: cfg.burst_min_ms.div_ceil(block_ms as u32).max(1) as usize,
            burst_contrast_db: pick(cfg.burst_contrast_db, BURST_CONTRAST_DB).clamp(0.0, 60.0),
            silence_db,
            held: Breath::default(),
        }
    }

    /// Feeds samples of any length. For every hop they complete, in order, `f0_hz(index)` is
    /// asked for the f0 of that hop (Hz, `None` when unvoiced or unknown; pass `|_| None`
    /// without a pitch tracker) and `on_hop` receives its features.
    ///
    /// With a [`crate::frame::Prosody`] on the same stream, push the same chunk to it first,
    /// keep the f0 of the frames it produced (converted from semitones with
    /// [`crate::pitch::st_to_hz`]) and look them up by index here: both emit the same hop
    /// indices for the same chunk.
    pub fn push<F0, H>(&mut self, samples: &[f32], mut f0_hz: F0, mut on_hop: H)
    where
        F0: FnMut(u64) -> Option<f32>,
        H: FnMut(&ModFeatures),
    {
        for &x in samples {
            let x = if x.is_finite() { f64::from(x) } else { 0.0 };
            let y0 = self.band[0].run(x);
            let y = self.band[1].run(y0);
            if self.until_next == HOP_LEN {
                self.hop_acc = 0.0;
            }
            self.hop_acc += y * y;
            let e0 = self.env_lpf[0].run(y.abs());
            let e = self.env_lpf[1].run(e0);
            self.decim += 1;
            if self.decim == ENV_DECIM {
                self.decim = 0;
                self.rough.ring.push(e as f32);
            }
            self.until_next -= 1;
            if self.until_next == 0 {
                self.until_next = HOP_LEN;
                let f0 = f0_hz(self.hops);
                let f = self.hop(f0);
                on_hop(&f);
            }
        }
    }

    /// [`ModulationAnalyzer::push`] collecting the hops into a vector (allocates).
    pub fn push_vec<F0: FnMut(u64) -> Option<f32>>(
        &mut self,
        samples: &[f32],
        f0_hz: F0,
    ) -> Vec<ModFeatures> {
        let mut out = Vec::with_capacity(samples.len() / HOP_LEN + 1);
        self.push(samples, f0_hz, |f| out.push(*f));
        out
    }

    /// Samples from the start of the stream to the first hop.
    pub fn span_len(&self) -> usize {
        self.span
    }

    /// Delay between a sample arriving and the hop time centred on it, ms (as
    /// [`crate::frame::Prosody::latency_ms`]).
    pub fn latency_ms(&self) -> u64 {
        (self.span / 2) as u64 * 1000 / u64::from(SAMPLE_RATE)
    }

    /// Hops produced so far.
    pub fn hops(&self) -> u64 {
        self.hops
    }

    /// Closes one hop.
    fn hop(&mut self, f0: Option<f32>) -> ModFeatures {
        let index = self.hops;
        self.hops += 1;
        let rms = (self.hop_acc / HOP_LEN as f64).sqrt() as f32;
        let (roughness, roughness_db) = self.rough.compute(f0, self.silence);

        self.syll.ring.push(rms);
        let (syll_hz, syll_strength, syll_regularity) = match self.syll.analyse(self.silence) {
            Some((hz, strength)) => (hz, strength, regularity(&self.syll.d)),
            None => (None, 0.0, None),
        };

        self.block_acc += f64::from(rms);
        self.block_count += 1;
        if self.block_count == self.block_hops {
            let mean = (self.block_acc / self.block_hops as f64) as f32;
            self.block_acc = 0.0;
            self.block_count = 0;
            self.breath.ring.push(mean);
            self.held = self.breath_update();
        }

        let centre = (self.span / 2) as u64;
        ModFeatures {
            index,
            t_ms: (index * HOP_LEN as u64 + centre) * 1000 / u64::from(SAMPLE_RATE),
            roughness,
            roughness_db,
            syll_hz,
            syll_strength,
            syll_regularity,
            breath_hz: self.held.hz,
            breath_strength: self.held.strength,
            bursts_4s: self.held.bursts,
            burst_mean_ms: self.held.burst_mean_ms,
        }
    }

    /// Recomputes the breathing features after a block.
    fn breath_update(&mut self) -> Breath {
        let Some((hz, strength)) = self.breath.analyse(self.silence) else {
            return Breath::default();
        };
        let (bursts, burst_mean_ms) = self.bursts();
        Breath {
            hz,
            strength,
            bursts,
            burst_mean_ms,
        }
    }

    /// Count and mean length (ms) of the complete bursts in the breathing window.
    fn bursts(&self) -> (u8, f32) {
        let floor = self.silence;
        let lin = &self.breath.lin;
        let level = |i: usize| 20.0 * lin[i].max(floor).log10();
        let (lo, hi) = (0..lin.len())
            .map(level)
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        if hi - lo < self.burst_contrast_db || hi < self.silence_db {
            return (0, 0.0);
        }
        let threshold = f32::midpoint(lo, hi);
        let mut count = 0u32;
        let mut blocks = 0usize;
        complete_runs(
            lin.len(),
            self.burst_min_blocks,
            |i| level(i) > threshold,
            |s, e| {
                count += 1;
                blocks += e - s;
            },
        );
        if count == 0 {
            return (0, 0.0);
        }
        let mean_ms = blocks as f32 * self.block_ms / count as f32;
        (count.min(u32::from(u8::MAX)) as u8, mean_ms)
    }
}

impl Default for ModulationAnalyzer {
    fn default() -> Self {
        Self::new(ModulationConfig::DEFAULT)
    }
}
