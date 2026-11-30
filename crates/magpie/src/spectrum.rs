//! Spectrum: phone-band spectral shape and the smoothed cepstral peak prominence.
//!
//! Every cue is measured inside the phone band, [`BAND_LO_HZ`] to [`BAND_HI_HZ`] (300 to
//! 3400 Hz), because the input is often 8 kHz phone audio upsampled to 16 kHz: below 300 Hz
//! and above 3400 Hz there is only codec filtering and noise.
//!
//! # Spectral shape (25 ms frame)
//!
//! The 400-sample frame has its DC removed, no pre-emphasis by default (eGeMAPS computes alpha
//! and Hammarberg on the plain spectrum), a Hann window, zero padding to [`NFFT`] (1024, bins
//! of 15.6 Hz) and a power spectrum `P(k)`. With `L(k) = 10 log10(P(k) + 1e-12)`:
//!
//! - **tilt**: least-squares slope of `L` against frequency over the band, dB per kHz. A
//!   steeper roll-off (soft, breathy, low effort) is more negative; loud and pressed voices are
//!   flatter.
//! - **alpha**: `10 log10(E[300, 1000) / E[1000, 3400])`, dB. This follows eGeMAPS (low over
//!   high), so it *falls* with vocal effort. Note that research/shouting.md and
//!   research/arousal-stress.md write the inverse ratio (high over low, rising with effort);
//!   research/voice-quality.md writes this one.
//! - **hammarberg**: peak `L` in [300, 2000) minus peak `L` in [2000, 3400], dB (eGeMAPS uses
//!   0 to 2 kHz and 2 to 5 kHz). Falls with effort.
//! - **`hf_ratio`**: `E[2000, 3400] / E[300, 3400]`, 0 to 1.
//! - **flatness**: geometric over arithmetic mean of `P + 1e-12`, 0 to 1 (digital silence is 1).
//! - **centroid**: power-weighted mean frequency, Hz.
//! - **rolloff**: lowest bin frequency at which the cumulative band energy reaches
//!   [`ROLLOFF`] (85 %) of the total, Hz.
//!
//! # CPPS (40 ms frame)
//!
//! Cepstral peak prominence, smoothed (Hillenbrand and Houde style, as in
//! research/voice-quality.md): the 640-sample frame ([`CEPS_LEN`]) with DC removed and a Hann
//! window, zero padded to 1024; its log power spectrum `L(k)` in dB with the bins outside the
//! phone band replaced by the mean in-band level (so the empty upper half of upsampled phone
//! audio adds no structure); the real cepstrum of `L` and its power in dB,
//! `C(q) = 10 log10(c(q)^2 + 1e-12)`; `C` averaged over the last [`CPPS_TIME_FRAMES`] frames
//! (7, the current one included) and over [`CPPS_QUEF_BINS`] (3) neighbouring quefrency bins;
//! then the peak in quefrency 2.5 to 16.7 ms (f0 from 400 down to 60 Hz) minus the value of the
//! least-squares line fitted over that range, at the peak. Higher CPPS means a more periodic,
//! less breathy voice. The cepstrum is computed on every frame (the time smoothing needs the
//! history); the front end reports it on voiced frames only.
//!
//! # FFT
//!
//! [`Fft`] is a small iterative radix-2 complex FFT with precomputed twiddles; real input
//! goes in with a zero imaginary part (simple rather than fastest: two 1024-point transforms
//! per frame cost a few microseconds).

// DSP code: sample counts, bin indices and lags (all far below 2^23, so exact in f32) are cast
// to floats, f64 accumulators are narrowed to f32 outputs on purpose, and non-negative, clamped
// floats are cast back to indices. These casts are the arithmetic, not accidents.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use crate::frame::{FRAME_LEN, SAMPLE_RATE, hann, prepare};

/// FFT size of both analyses.
pub const NFFT: usize = 1024;
/// Cepstral frame: 40 ms at 16 kHz.
pub const CEPS_LEN: usize = 640;
/// Lower edge of the phone band, Hz.
pub const BAND_LO_HZ: f32 = 300.0;
/// Upper edge of the phone band, Hz.
pub const BAND_HI_HZ: f32 = 3400.0;
/// Split of the alpha ratio, Hz.
pub const ALPHA_SPLIT_HZ: f32 = 1000.0;
/// Split of the Hammarberg index, Hz.
pub const HAMMARBERG_SPLIT_HZ: f32 = 2000.0;
/// Lower edge of the high band of [`SpectralFeatures::hf_ratio`], Hz.
pub const HF_HZ: f32 = 2000.0;
/// Share of the energy for the roll-off frequency.
pub const ROLLOFF: f32 = 0.85;
/// Frames averaged by the CPPS time smoothing.
pub const CPPS_TIME_FRAMES: usize = 7;
/// Quefrency bins averaged by the CPPS quefrency smoothing (odd).
pub const CPPS_QUEF_BINS: usize = 3;
/// Lowest f0 of the CPPS peak search, Hz.
pub const CPPS_FMIN_HZ: f32 = 60.0;
/// Highest f0 of the CPPS peak search, Hz.
pub const CPPS_FMAX_HZ: f32 = 400.0;

const EPS: f64 = 1e-12;

/// Every setting of the spectral cues; [`SpectrumConfig::default`] holds the module constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectrumConfig {
    /// See [`BAND_LO_HZ`].
    pub band_lo_hz: f32,
    /// See [`BAND_HI_HZ`].
    pub band_hi_hz: f32,
    /// See [`ALPHA_SPLIT_HZ`].
    pub alpha_split_hz: f32,
    /// See [`HAMMARBERG_SPLIT_HZ`].
    pub hammarberg_split_hz: f32,
    /// See [`HF_HZ`].
    pub hf_hz: f32,
    /// See [`ROLLOFF`].
    pub rolloff: f32,
    /// Pre-emphasis of the 25 ms frame before the spectral shape (0 = none, the default;
    /// [`crate::frame::PRE_EMPHASIS`] for an ASR-like front end). Never applied to the CPPS.
    pub pre_emphasis: f32,
    /// See [`CPPS_TIME_FRAMES`].
    pub cpps_time_frames: usize,
    /// See [`CPPS_QUEF_BINS`].
    pub cpps_quef_bins: usize,
    /// See [`CPPS_FMIN_HZ`].
    pub cpps_fmin_hz: f32,
    /// See [`CPPS_FMAX_HZ`].
    pub cpps_fmax_hz: f32,
}

impl SpectrumConfig {
    /// The module constants, usable in `const` context.
    pub const DEFAULT: SpectrumConfig = SpectrumConfig {
        band_lo_hz: BAND_LO_HZ,
        band_hi_hz: BAND_HI_HZ,
        alpha_split_hz: ALPHA_SPLIT_HZ,
        hammarberg_split_hz: HAMMARBERG_SPLIT_HZ,
        hf_hz: HF_HZ,
        rolloff: ROLLOFF,
        pre_emphasis: 0.0,
        cpps_time_frames: CPPS_TIME_FRAMES,
        cpps_quef_bins: CPPS_QUEF_BINS,
        cpps_fmin_hz: CPPS_FMIN_HZ,
        cpps_fmax_hz: CPPS_FMAX_HZ,
    };
}

impl Default for SpectrumConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Iterative radix-2 complex FFT of a fixed power-of-two size. Allocates only in
/// [`Fft::new`].
#[derive(Debug, Clone)]
pub struct Fft {
    n: usize,
    bits: u32,
    cos: Vec<f32>,
    sin: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Fft {
    /// An FFT of `n` points, rounded up to a power of two between 2 and 2^20.
    pub fn new(n: usize) -> Self {
        let n = n.clamp(2, 1 << 20).next_power_of_two();
        let bits = n.trailing_zeros();
        let half = n / 2;
        let step = 2.0 * std::f64::consts::PI / n as f64;
        Self {
            n,
            bits,
            cos: (0..half).map(|k| (step * k as f64).cos() as f32).collect(),
            sin: (0..half).map(|k| (step * k as f64).sin() as f32).collect(),
            re: vec![0.0; n],
            im: vec![0.0; n],
        }
    }

    /// Number of points.
    pub fn size(&self) -> usize {
        self.n
    }

    /// Forward transform of real `input` (zero padded or truncated to the size); the result is
    /// in [`Fft::re`] and [`Fft::im`].
    pub fn forward_real(&mut self, input: &[f32]) {
        let m = input.len().min(self.n);
        self.re[..m].copy_from_slice(&input[..m]);
        self.re[m..].iter_mut().for_each(|v| *v = 0.0);
        self.im.iter_mut().for_each(|v| *v = 0.0);
        self.run();
    }

    fn run(&mut self) {
        let n = self.n;
        let shift = 32 - self.bits;
        for i in 0..n {
            let j = ((i as u32).reverse_bits() >> shift) as usize;
            if j > i {
                self.re.swap(i, j);
                self.im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let stride = n / len;
            let mut start = 0;
            while start < n {
                for j in 0..half {
                    let wr = self.cos[j * stride];
                    let wi = -self.sin[j * stride];
                    let a = start + j;
                    let b = a + half;
                    let tr = self.re[b] * wr - self.im[b] * wi;
                    let ti = self.re[b] * wi + self.im[b] * wr;
                    self.re[b] = self.re[a] - tr;
                    self.im[b] = self.im[a] - ti;
                    self.re[a] += tr;
                    self.im[a] += ti;
                }
                start += len;
            }
            len <<= 1;
        }
    }

    /// Real part of the last transform.
    pub fn re(&self) -> &[f32] {
        &self.re
    }

    /// Imaginary part of the last transform.
    pub fn im(&self) -> &[f32] {
        &self.im
    }

    /// Writes `re^2 + im^2` of bins `0 ..= n/2` (as many as fit) into `out`.
    pub fn power_into(&self, out: &mut [f32]) {
        for (k, o) in out.iter_mut().enumerate().take(self.n / 2 + 1) {
            *o = self.re[k] * self.re[k] + self.im[k] * self.im[k];
        }
    }
}

/// The spectral-shape cues of one frame (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralFeatures {
    /// dB per kHz.
    pub tilt: f32,
    /// dB, low over high.
    pub alpha: f32,
    /// dB.
    pub hammarberg: f32,
    /// 0 to 1.
    pub hf_ratio: f32,
    /// 0 to 1.
    pub flatness: f32,
    /// Hz.
    pub centroid: f32,
    /// Hz.
    pub rolloff: f32,
}

/// Bin indices of the band edges and splits (all inclusive lower edges).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Bins {
    lo: usize,
    hi: usize,
    alpha: usize,
    hamm: usize,
    hf: usize,
}

const DF: f64 = SAMPLE_RATE as f64 / NFFT as f64;

fn bin_ceil(hz: f32) -> usize {
    let b = (f64::from(hz) / DF).ceil();
    if b.is_finite() && b > 0.0 {
        (b as usize).min(NFFT / 2)
    } else {
        0
    }
}

fn bin_floor(hz: f32) -> usize {
    let b = (f64::from(hz) / DF).floor();
    if b.is_finite() && b > 0.0 {
        (b as usize).min(NFFT / 2)
    } else {
        0
    }
}

/// The spectral-shape cues of a power spectrum with bins of `DF` Hz.
// p, f, l, x, n: power, frequency, level and regression notation of the formulas above
#[allow(clippy::many_single_char_names)]
fn band_features(p: &[f32], b: Bins, rolloff: f64) -> SpectralFeatures {
    let floor_db = 10.0 * EPS.log10();
    let (mut total, mut low_a, mut high_a, mut hf, mut num_c, mut ln_sum) =
        (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    let (mut max_lo, mut max_hi) = (floor_db, floor_db);
    let (mut sx, mut sy, mut sxx, mut sxy) = (0f64, 0f64, 0f64, 0f64);
    let mut n = 0f64;
    let hi = b.hi.min(p.len().saturating_sub(1));
    for (k, &pk) in p.iter().enumerate().take(hi + 1).skip(b.lo) {
        let pk = f64::from(pk).max(0.0);
        let f = k as f64 * DF;
        let l = 10.0 * (pk + EPS).log10();
        total += pk;
        if k < b.alpha {
            low_a += pk;
        } else {
            high_a += pk;
        }
        if k >= b.hf {
            hf += pk;
        }
        if k < b.hamm {
            max_lo = max_lo.max(l);
        } else {
            max_hi = max_hi.max(l);
        }
        num_c += f * pk;
        ln_sum += (pk + EPS).ln();
        let x = f / 1000.0;
        sx += x;
        sy += l;
        sxx += x * x;
        sxy += x * l;
        n += 1.0;
    }
    if n < 2.0 {
        return SpectralFeatures {
            tilt: 0.0,
            alpha: 0.0,
            hammarberg: 0.0,
            hf_ratio: 0.0,
            flatness: 1.0,
            centroid: 0.0,
            rolloff: 0.0,
        };
    }
    let den = n * sxx - sx * sx;
    let tilt = if den.abs() > 0.0 {
        (n * sxy - sx * sy) / den
    } else {
        0.0
    };
    let am = total / n + EPS;
    let gm = (ln_sum / n).exp();
    let target = rolloff * total;
    let mut cum = 0f64;
    let mut roll = hi as f64 * DF;
    for (k, &pk) in p.iter().enumerate().take(hi + 1).skip(b.lo) {
        cum += f64::from(pk).max(0.0);
        if cum >= target {
            roll = k as f64 * DF;
            break;
        }
    }
    SpectralFeatures {
        tilt: tilt as f32,
        alpha: (10.0 * ((low_a + EPS) / (high_a + EPS)).log10()) as f32,
        hammarberg: (max_lo - max_hi) as f32,
        hf_ratio: (hf / (total + EPS)) as f32,
        flatness: (gm / am).clamp(0.0, 1.0) as f32,
        centroid: (num_c / (total + EPS)) as f32,
        rolloff: roll as f32,
    }
}

/// Streaming spectral analysis: shape cues of 25 ms frames and CPPS of 40 ms frames.
/// Allocates only in [`Spectrum::new`] (about 30 KB with the defaults).
#[derive(Debug, Clone)]
pub struct Spectrum {
    pre_emphasis: f32,
    rolloff: f64,
    bins: Bins,
    fft: Fft,
    win_short: Vec<f32>,
    win_long: Vec<f32>,
    buf: Vec<f32>,
    power: Vec<f32>,
    logspec: Vec<f32>,
    q_lo: usize,
    q_hi: usize,
    half_q: usize,
    hist: Vec<f32>,
    hist_rows: usize,
    hist_pos: usize,
    hist_n: usize,
    avg: Vec<f32>,
}

impl Spectrum {
    /// A spectral analyser with the given settings (edges clamped to 0..8000 Hz and ordered).
    pub fn new(cfg: SpectrumConfig) -> Self {
        let mut lo = bin_ceil(cfg.band_lo_hz).max(1);
        let mut hi = bin_floor(cfg.band_hi_hz).min(NFFT / 2);
        if hi < lo + 2 {
            lo = bin_ceil(BAND_LO_HZ);
            hi = bin_floor(BAND_HI_HZ);
        }
        let inside = |b: usize| b.clamp(lo + 1, hi);
        let bins = Bins {
            lo,
            hi,
            alpha: inside(bin_ceil(cfg.alpha_split_hz)),
            hamm: inside(bin_ceil(cfg.hammarberg_split_hz)),
            hf: inside(bin_ceil(cfg.hf_hz)),
        };
        let rolloff = if cfg.rolloff.is_finite() {
            f64::from(cfg.rolloff.clamp(0.01, 1.0))
        } else {
            f64::from(ROLLOFF)
        };
        let sr = SAMPLE_RATE as f32;
        let half_q = cfg.cpps_quef_bins.clamp(1, 15) / 2;
        let fmax = if cfg.cpps_fmax_hz.is_finite() {
            cfg.cpps_fmax_hz.clamp(40.0, 2000.0)
        } else {
            CPPS_FMAX_HZ
        };
        let fmin = if cfg.cpps_fmin_hz.is_finite() {
            cfg.cpps_fmin_hz.clamp(20.0, fmax / 1.5)
        } else {
            CPPS_FMIN_HZ
        };
        let q_lo = ((sr / fmax).floor() as usize).max(half_q + 2);
        let q_hi = ((sr / fmin).ceil() as usize)
            .min(NFFT / 2 - half_q)
            .max(q_lo + 2);
        let width = q_hi - q_lo + 1 + 2 * half_q;
        let rows = cfg.cpps_time_frames.clamp(1, 100);
        Self {
            pre_emphasis: if cfg.pre_emphasis.is_finite() {
                cfg.pre_emphasis
            } else {
                0.0
            },
            rolloff,
            bins,
            fft: Fft::new(NFFT),
            win_short: hann(FRAME_LEN),
            win_long: hann(CEPS_LEN),
            buf: vec![0.0; NFFT],
            power: vec![0.0; NFFT / 2 + 1],
            logspec: vec![0.0; NFFT],
            q_lo,
            q_hi,
            half_q,
            hist: vec![0.0; rows * width],
            hist_rows: rows,
            hist_pos: 0,
            hist_n: 0,
            avg: vec![0.0; width],
        }
    }

    /// Shape cues of one 25 ms frame ([`FRAME_LEN`] samples; other lengths are windowed only
    /// over the first `FRAME_LEN` samples).
    pub fn features(&mut self, frame: &[f32]) -> SpectralFeatures {
        let frame = &frame[..frame.len().min(FRAME_LEN)];
        prepare(frame, self.pre_emphasis, &self.win_short, &mut self.buf);
        self.fft.forward_real(&self.buf);
        self.fft.power_into(&mut self.power);
        band_features(&self.power, self.bins, self.rolloff)
    }

    /// Feeds one 40 ms frame ([`CEPS_LEN`] samples) to the cepstral history and returns the
    /// CPPS of the smoothed cepstrum, dB.
    // m, n, i, s, v, q: window, count, index and regression notation of the CPPS method
    #[allow(clippy::many_single_char_names)]
    pub fn cepstral(&mut self, frame: &[f32]) -> f32 {
        let frame = &frame[..frame.len().min(CEPS_LEN)];
        prepare(frame, 0.0, &self.win_long, &mut self.buf);
        self.fft.forward_real(&self.buf);
        self.fft.power_into(&mut self.power);

        // Log spectrum, out-of-band bins set to the in-band mean, mirrored to a full period.
        let (lo, hi) = (self.bins.lo, self.bins.hi);
        let sum: f64 = self.power[lo..=hi]
            .iter()
            .map(|&p| 10.0 * (f64::from(p) + EPS).log10())
            .sum();
        let mean = (sum / (hi - lo + 1) as f64) as f32;
        let half = NFFT / 2;
        for k in 0..=half {
            let l = if k >= lo && k <= hi {
                (10.0 * (f64::from(self.power[k]) + EPS).log10()) as f32
            } else {
                mean
            };
            self.logspec[k] = l;
            if k > 0 && k < half {
                self.logspec[NFFT - k] = l;
            }
        }

        // Real cepstrum (the log spectrum is real and even, so a forward FFT / N is its
        // inverse), power in dB, stored as one history row.
        self.fft.forward_real(&self.logspec);
        let width = self.avg.len();
        let row = self.hist_pos * width;
        let first = self.q_lo - self.half_q;
        let re = self.fft.re();
        for i in 0..width {
            let c = f64::from(re[first + i]) / NFFT as f64;
            self.hist[row + i] = (10.0 * (c * c + EPS).log10()) as f32;
        }
        self.hist_pos = (self.hist_pos + 1) % self.hist_rows;
        self.hist_n = (self.hist_n + 1).min(self.hist_rows);

        // Time smoothing over the stored rows (rows in storage order: deterministic).
        for i in 0..width {
            let mut s = 0f64;
            for r in 0..self.hist_n {
                s += f64::from(self.hist[r * width + i]);
            }
            self.avg[i] = (s / self.hist_n as f64) as f32;
        }

        // Quefrency smoothing, regression line and peak over q_lo..=q_hi.
        let m = 2 * self.half_q + 1;
        let (mut sx, mut sy, mut sxx, mut sxy, mut n) = (0f64, 0f64, 0f64, 0f64, 0f64);
        let (mut peak_q, mut peak_v) = (self.q_lo as f64, f64::NEG_INFINITY);
        for q in self.q_lo..=self.q_hi {
            let i = q - first;
            let s: f64 = self.avg[(i - self.half_q)..=(i + self.half_q)]
                .iter()
                .map(|&v| f64::from(v))
                .sum();
            let v = s / m as f64;
            let x = q as f64;
            sx += x;
            sy += v;
            sxx += x * x;
            sxy += x * v;
            n += 1.0;
            if v > peak_v {
                peak_v = v;
                peak_q = x;
            }
        }
        let den = n * sxx - sx * sx;
        if den.is_nan() || den == 0.0 || !peak_v.is_finite() {
            return 0.0;
        }
        let slope = (n * sxy - sx * sy) / den;
        let icept = (sy - slope * sx) / n;
        (peak_v - (icept + slope * peak_q)) as f32
    }

    /// Quefrency range of the CPPS peak search, in samples.
    pub fn quefrency_range(&self) -> (usize, usize) {
        (self.q_lo, self.q_hi)
    }
}
