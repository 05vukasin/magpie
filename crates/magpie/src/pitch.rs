//! Pitch: YIN f0, voicing probability, semitones and jitter.
//!
//! # YIN
//!
//! The difference function `d(tau) = sum_j (x[j] - x[j + tau])^2` over a window of [`WIN`]
//! samples, its cumulative mean normalised form `cmnd(tau) = d(tau) tau / sum_{1..tau} d`,
//! the first local minimum of `cmnd` below [`THRESHOLD`] inside the lag range (else the global
//! minimum) and a parabolic refinement: the same steps, window and threshold as the reference implementation's
//! `fast_prosody` (librosa.yin with frame 1024, window 512, threshold 0.1).
//!
//! The range is [`FMIN_HZ`] to [`FMAX_HZ`] (60 to 600 Hz): low male voices down to 60 Hz and
//! raised, shouted or child voices up to 600 Hz (screams above that are left to the event
//! detectors). The reference implementation used 70 to 450 Hz. A lag range of 26 to 267 samples and the
//! 512-sample window make the pitch frame `512 + 267 + 1 = 780` samples (48.75 ms).
//!
//! On phone audio the fundamental itself is attenuated below 300 Hz, but the harmonics keep
//! the period, which is what YIN measures.
//!
//! The difference function is computed four lags at a time and only as far as the search
//! needs: on a voiced frame the first dip below the threshold ends it (about a third of the
//! lags at 180 Hz), with exactly the result of computing every lag first.
//!
//! # Voicing
//!
//! The aperiodicity is the `cmnd` value at the chosen lag (0 for a perfectly periodic frame,
//! about 1 for noise); the voicing probability is `1 - aperiodicity`, clamped to 0..1. A frame
//! is voiced when its aperiodicity is at most [`MAX_APERIODICITY`], its lag is a true interior
//! minimum (not the edge of the range), its f0 lies inside the range and its level is at least
//! [`MIN_DB`]. The reference implementation used a normalised autocorrelation above 0.5 at the YIN period;
//! `cmnd` is close to `1 - autocorrelation`, so 0.35 is a slightly stricter version of it.
//!
//! # Jitter
//!
//! [`Perturbation`] gives the local jitter (mean absolute difference of consecutive periods
//! over the mean period, as Praat's "jitter (local)") over voiced runs. Here a period is the
//! frame-level YIN period every 10 ms, not each glottal cycle, so it also contains slow
//! intonation; it is a frame-level proxy, comparable within a speaker, not with Praat values.

// DSP code: sample counts, bin indices and lags (all far below 2^23, so exact in f32) are cast
// to floats, f64 accumulators are narrowed to f32 outputs on purpose, and non-negative, clamped
// floats are cast back to indices. These casts are the arithmetic, not accidents.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use crate::frame::SAMPLE_RATE;

/// Lowest f0 searched, Hz.
pub const FMIN_HZ: f32 = 60.0;
/// Highest f0 searched, Hz.
pub const FMAX_HZ: f32 = 600.0;
/// YIN integration window, samples (32 ms).
pub const WIN: usize = 512;
/// YIN absolute threshold for the first local minimum.
pub const THRESHOLD: f32 = 0.1;
/// Highest aperiodicity of a voiced frame.
pub const MAX_APERIODICITY: f32 = 0.35;
/// Lowest frame level (dBFS) at which pitch is searched; quieter frames are unvoiced.
pub const MIN_DB: f32 = -60.0;
/// Reference of the semitone scale, Hz.
pub const ST_REF_HZ: f32 = 100.0;

/// f0 in semitones re 100 Hz.
pub fn hz_to_st(hz: f32) -> f32 {
    12.0 * (hz / ST_REF_HZ).log2()
}

/// Semitones re 100 Hz back to Hz.
pub fn st_to_hz(st: f32) -> f32 {
    ST_REF_HZ * (st / 12.0).exp2()
}

/// Every setting of the pitch tracker; [`PitchConfig::default`] holds the module constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitchConfig {
    /// See [`FMIN_HZ`].
    pub fmin_hz: f32,
    /// See [`FMAX_HZ`].
    pub fmax_hz: f32,
    /// See [`WIN`].
    pub win: usize,
    /// See [`THRESHOLD`].
    pub threshold: f32,
    /// See [`MAX_APERIODICITY`].
    pub max_aperiodicity: f32,
    /// See [`MIN_DB`].
    pub min_db: f32,
}

impl PitchConfig {
    /// The module constants, usable in `const` context.
    pub const DEFAULT: PitchConfig = PitchConfig {
        fmin_hz: FMIN_HZ,
        fmax_hz: FMAX_HZ,
        win: WIN,
        threshold: THRESHOLD,
        max_aperiodicity: MAX_APERIODICITY,
        min_db: MIN_DB,
    };
}

impl Default for PitchConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The pitch reading of one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitchFrame {
    /// f0 in Hz when the frame is voiced.
    pub f0_hz: Option<f32>,
    /// The YIN estimate whether voiced or not, Hz (0 when the frame was not analysed).
    pub candidate_hz: f32,
    /// Voiced decision.
    pub voiced: bool,
    /// `1 - aperiodicity`, 0 to 1.
    pub voicing_p: f32,
    /// `cmnd` at the chosen lag (1 when the frame was not analysed).
    pub aperiodicity: f32,
}

impl PitchFrame {
    const UNVOICED: PitchFrame = PitchFrame {
        f0_hz: None,
        candidate_hz: 0.0,
        voiced: false,
        voicing_p: 0.0,
        aperiodicity: 1.0,
    };
}

/// Local perturbation of a positive quantity over runs of consecutive frames: the mean
/// absolute difference between neighbours inside a run over the mean value. Jitter uses
/// periods, shimmer amplitudes. Memory is constant (five numbers).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Perturbation {
    prev: Option<f64>,
    diff_sum: f64,
    diff_n: u64,
    sum: f64,
    n: u64,
}

/// Jitter: [`Perturbation`] of the period.
pub type Jitter = Perturbation;

impl Perturbation {
    /// An empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// The next frame: `Some(value)` inside a run (voiced), `None` ends the run.
    pub fn push(&mut self, value: Option<f64>) {
        match value {
            Some(x) if x.is_finite() && x > 0.0 => {
                if let Some(p) = self.prev {
                    self.diff_sum += (x - p).abs();
                    self.diff_n += 1;
                }
                self.sum += x;
                self.n += 1;
                self.prev = Some(x);
            }
            _ => self.prev = None,
        }
    }

    /// The perturbation, `None` until two consecutive values were seen.
    pub fn value(&self) -> Option<f64> {
        if self.diff_n == 0 || self.n == 0 || self.sum <= 0.0 {
            return None;
        }
        Some((self.diff_sum / self.diff_n as f64) / (self.sum / self.n as f64))
    }

    /// Values pushed inside runs.
    pub fn count(&self) -> u64 {
        self.n
    }

    /// Forgets everything.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Lags of the difference function computed together (and the step of the lazy search).
const LAG_BLOCK: usize = 4;

/// The YIN difference function at `LAG_BLOCK` consecutive lags `tau0 .. tau0 + LAG_BLOCK`:
/// for each lag the sum of squared differences between `frame[..win]` and
/// `frame[tau..tau + win]`, with eight independent accumulators per lag (vectorisable, and
/// the summation order is fixed, so the result is deterministic). The lags share the loads
/// of the window and keep `LAG_BLOCK` independent dependency chains in flight; each lag is
/// summed exactly as on its own. `frame` must hold `tau0 + LAG_BLOCK - 1 + win` samples.
fn sq_diff_block(frame: &[f32], win: usize, tau0: usize) -> [f32; LAG_BLOCK] {
    let head = &frame[..win];
    let lagged: [&[f32]; LAG_BLOCK] = std::array::from_fn(|k| &frame[tau0 + k..tau0 + k + win]);
    let mut acc = [[0f32; 8]; LAG_BLOCK];
    let (chunks, rest) = head.as_chunks::<8>();
    for (c, x) in chunks.iter().enumerate() {
        for (acc_k, y) in acc.iter_mut().zip(&lagged) {
            let y = &y[c * 8..c * 8 + 8];
            for i in 0..8 {
                let d = x[i] - y[i];
                acc_k[i] += d * d;
            }
        }
    }
    let body = chunks.len() * 8;
    std::array::from_fn(|k| {
        let mut tail = 0f32;
        for (x, y) in rest.iter().zip(&lagged[k][body..]) {
            let d = x - y;
            tail += d * d;
        }
        let a = &acc[k];
        ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])) + tail
    })
}

/// Whether point `k` of `ys` (of `n` points) is a local minimum below `threshold` in the
/// sense of the YIN search (strictly below its left neighbour, at most its right one).
fn is_dip(ys: &[f32], n: usize, k: usize, threshold: f32) -> bool {
    let left = k == 0 || ys[k - 1] > ys[k];
    let right = k + 1 >= n || ys[k] <= ys[k + 1];
    left && right && ys[k] < threshold
}

/// One YIN estimate: (lag in samples with parabolic refinement, aperiodicity, whether the
/// lag is an interior local minimum). `frame` must hold `win + max_tau + 1` samples and the
/// scratch slices `max_tau + 1` values; otherwise `None`.
///
/// The difference function is computed lazily, a few lags at a time, and the search stops at
/// the first local minimum below the threshold: lags beyond it cannot change the result
/// (each `cmnd` value depends only on the lags up to its own), so the scratch slices hold
/// valid values only up to a few lags past the chosen one. The result is identical to
/// computing every lag first.
// d, n, k, a, b, c follow the YIN paper and the parabola-fit notation
#[allow(clippy::many_single_char_names)]
pub fn yin(
    frame: &[f32],
    win: usize,
    min_tau: usize,
    max_tau: usize,
    threshold: f32,
    d: &mut [f32],
    cmnd: &mut [f32],
) -> Option<(f32, f32, bool)> {
    if min_tau < 1
        || max_tau < min_tau + 2
        || frame.len() < win + max_tau + 1
        || d.len() <= max_tau
        || cmnd.len() <= max_tau
    {
        return None;
    }
    d[0] = 0.0;
    cmnd[0] = 1.0;
    let n = max_tau - min_tau + 1;
    let mut acc = 0f64;
    // lags 1..=done have d and cmnd; ys index `next` is the next candidate to test
    let mut done = 0usize;
    let mut next = 0usize;
    let mut pick = None;
    while done < max_tau {
        let tau0 = done + 1;
        let end = (tau0 + LAG_BLOCK - 1).min(max_tau);
        // the last block is moved back to end at max_tau (every lag is summed on its own, so
        // recomputing a lag gives the same value)
        let start = tau0.min(max_tau + 1 - LAG_BLOCK);
        let block = sq_diff_block(frame, win, start);
        d[tau0..=end].copy_from_slice(&block[tau0 - start..=end - start]);
        for tau in tau0..=end {
            acc += f64::from(d[tau]);
            cmnd[tau] = if acc > 0.0 {
                (f64::from(d[tau]) * tau as f64 / acc) as f32
            } else {
                1.0
            };
        }
        done = end;
        if done < min_tau {
            continue;
        }
        let ys = &cmnd[min_tau..=done];
        // a candidate can be tested once its right neighbour is known (or it is the last)
        while next < n && (next + 1 < ys.len() || done == max_tau) {
            if is_dip(ys, n, next, threshold) {
                pick = Some(next);
                break;
            }
            next += 1;
        }
        if pick.is_some() {
            break;
        }
    }
    let ys = &cmnd[min_tau..=max_tau];
    let k = pick.unwrap_or_else(|| {
        let mut best = 0;
        for (i, &y) in ys.iter().enumerate() {
            if y < ys[best] {
                best = i;
            }
        }
        best
    });
    let interior = k > 0 && k + 1 < n;
    let mut shift = 0f32;
    let mut ap = ys[k];
    if interior {
        let (a, b, c) = (ys[k - 1], ys[k], ys[k + 1]);
        let den = a - 2.0 * b + c;
        if den.abs() > 1e-12 {
            let p = 0.5 * (a - c) / den;
            if p.abs() <= 1.0 {
                shift = p;
                ap = b - 0.25 * (a - c) * p;
            }
        }
    }
    Some(((k + min_tau) as f32 + shift, ap.max(0.0), interior))
}

/// Streaming YIN pitch tracker with a jitter accumulator. Allocates only in [`Pitch::new`]
/// (two scratch vectors of `max_tau + 1` floats, about 2 KB).
#[derive(Debug, Clone)]
pub struct Pitch {
    fmin: f32,
    fmax: f32,
    win: usize,
    min_tau: usize,
    max_tau: usize,
    threshold: f32,
    max_ap: f32,
    min_db: f32,
    d: Vec<f32>,
    cmnd: Vec<f32>,
    jitter: Jitter,
}

impl Pitch {
    /// A tracker with the given settings; non-finite or out-of-range values are replaced by
    /// the defaults or clamped (f0 range inside 20 to 4000 Hz, window at least 32 samples).
    pub fn new(cfg: PitchConfig) -> Self {
        let sr = SAMPLE_RATE as f32;
        let pick = |v: f32, default: f32| if v.is_finite() { v } else { default };
        let fmin = pick(cfg.fmin_hz, FMIN_HZ).clamp(20.0, 2000.0);
        let fmax = pick(cfg.fmax_hz, FMAX_HZ).clamp(fmin * 1.5, 4000.0);
        let min_tau = ((sr / fmax).floor() as usize).max(2);
        let max_tau = ((sr / fmin).ceil() as usize).max(min_tau + 3);
        Self {
            fmin,
            fmax,
            win: cfg.win.clamp(32, 1 << 14),
            min_tau,
            max_tau,
            threshold: pick(cfg.threshold, THRESHOLD),
            max_ap: pick(cfg.max_aperiodicity, MAX_APERIODICITY),
            min_db: pick(cfg.min_db, MIN_DB),
            d: vec![0.0; max_tau + 1],
            cmnd: vec![1.0; max_tau + 1],
            jitter: Jitter::new(),
        }
    }

    /// Samples the pitch frame needs: `win + max_tau + 1`.
    pub fn frame_len(&self) -> usize {
        self.win + self.max_tau + 1
    }

    /// Lag range searched, samples.
    pub fn lag_range(&self) -> (usize, usize) {
        (self.min_tau, self.max_tau)
    }

    /// Analyses one pitch frame of [`Pitch::frame_len`] samples whose 25 ms level is `db`
    /// (frames below the minimum level are not analysed), and updates the jitter.
    pub fn analyze(&mut self, frame: &[f32], db: f32) -> PitchFrame {
        let out = self.estimate(frame, db);
        self.jitter.push(
            out.f0_hz
                .map(|f| 1.0 / f64::from(f))
                .filter(|p| p.is_finite()),
        );
        out
    }

    fn estimate(&mut self, frame: &[f32], db: f32) -> PitchFrame {
        if db.is_nan() || db < self.min_db {
            return PitchFrame::UNVOICED;
        }
        let Some((tau, ap, interior)) = yin(
            frame,
            self.win,
            self.min_tau,
            self.max_tau,
            self.threshold,
            &mut self.d,
            &mut self.cmnd,
        ) else {
            return PitchFrame::UNVOICED;
        };
        let f0 = if tau > 0.0 {
            SAMPLE_RATE as f32 / tau
        } else {
            0.0
        };
        let voiced = interior && ap <= self.max_ap && f0 >= self.fmin && f0 <= self.fmax;
        PitchFrame {
            f0_hz: if voiced { Some(f0) } else { None },
            candidate_hz: f0,
            voiced,
            voicing_p: (1.0 - ap).clamp(0.0, 1.0),
            aperiodicity: ap,
        }
    }

    /// Jitter since the start or the last [`Pitch::reset_jitter`].
    pub fn jitter(&self) -> &Jitter {
        &self.jitter
    }

    /// Starts a new jitter measurement.
    pub fn reset_jitter(&mut self) {
        self.jitter.reset();
    }
}
