//! Energy: frame level, short-term loudness, shimmer and pauses.
//!
//! # Level
//!
//! [`frame_rms_db`] gives `20 log10(rms + 1e-10)` over the raw 25 ms frame, in dBFS (the same
//! formula as the reference implementation, which used 64 ms frames): a full-scale sine is -3 dB, digital
//! silence -200 dB. Phone audio passes an AGC, so absolute level means little; use it
//! relative to the speaker's baseline ([`crate::baseline`]) or to the noise floor.
//!
//! # Loudness
//!
//! Short-term loudness is the frame power smoothed by a one-pole exponential with a time
//! constant of [`LOUDNESS_TAU_MS`] (400 ms, the EBU "momentary" span), reported in dBFS. No
//! K-weighting: on phone-band audio it changes little.
//!
//! # Pauses
//!
//! The noise floor is a minimum statistic: the lowest frame level over the last
//! [`FLOOR_WINDOW_MS`] (kept as ten 500 ms block minima, so memory is fixed). A frame is a
//! pause candidate when it is unvoiced and below `floor + margin` ([`MARGIN_DB`]), or below
//! [`SILENCE_DB`] whatever the floor; during the first 500 ms, before any floor exists, only
//! the second test applies. A run of candidates becomes a pause once it lasts
//! [`MIN_PAUSE_MS`] (150 ms); the frames of that first 150 ms then count towards the pause
//! ratio too, but a frame is flagged `pause` only from that moment on (the detector is
//! causal). The pause ratio is the time in pauses over all time. The reference implementation used a simpler,
//! non-streaming rule (frames 35 dB below the loudest frame of the window, no minimum
//! length), so the numbers are not comparable.
//!
//! Limits: a talker who never pauses for 5 s lets the floor rise to the quietest speech
//! frames; unvoiced consonants then become candidates, but runs shorter than 150 ms do not
//! make pauses. A steady unvoiced noise (fan, line hiss) correctly reads as pause.
//!
//! # Shimmer
//!
//! [`Shimmer`] is the local perturbation of the frame RMS over voiced runs (frame-level,
//! like the jitter of [`crate::pitch`]; comparable within a speaker, not with Praat).

// DSP code: sample counts, bin indices and lags (all far below 2^23, so exact in f32) are cast
// to floats, f64 accumulators are narrowed to f32 outputs on purpose, and non-negative, clamped
// floats are cast back to indices. These casts are the arithmetic, not accidents.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use crate::frame::{HOP_LEN, SAMPLE_RATE};
pub use crate::pitch::Perturbation;

/// Shimmer: [`Perturbation`] of the frame amplitude.
pub type Shimmer = Perturbation;

/// Time constant of the short-term loudness, ms.
pub const LOUDNESS_TAU_MS: f32 = 400.0;
/// Span of the minimum statistic of the noise floor, ms.
pub const FLOOR_WINDOW_MS: u32 = 5000;
/// Length of one block of the minimum statistic, ms.
pub const FLOOR_BLOCK_MS: u32 = 500;
/// A pause candidate is below `floor + MARGIN_DB`.
pub const MARGIN_DB: f32 = 9.0;
/// Frames below this level (dBFS) are pause candidates whatever the floor.
pub const SILENCE_DB: f32 = -60.0;
/// Shortest pause, ms.
pub const MIN_PAUSE_MS: u32 = 150;

/// Every setting of the energy cues; [`EnergyConfig::default`] holds the module constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyConfig {
    /// See [`LOUDNESS_TAU_MS`].
    pub loudness_tau_ms: f32,
    /// See [`FLOOR_WINDOW_MS`].
    pub floor_window_ms: u32,
    /// See [`FLOOR_BLOCK_MS`].
    pub floor_block_ms: u32,
    /// See [`MARGIN_DB`].
    pub margin_db: f32,
    /// See [`SILENCE_DB`].
    pub silence_db: f32,
    /// See [`MIN_PAUSE_MS`].
    pub min_pause_ms: u32,
}

impl EnergyConfig {
    /// The module constants, usable in `const` context.
    pub const DEFAULT: EnergyConfig = EnergyConfig {
        loudness_tau_ms: LOUDNESS_TAU_MS,
        floor_window_ms: FLOOR_WINDOW_MS,
        floor_block_ms: FLOOR_BLOCK_MS,
        margin_db: MARGIN_DB,
        silence_db: SILENCE_DB,
        min_pause_ms: MIN_PAUSE_MS,
    };
}

impl Default for EnergyConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Duration of one hop, ms.
fn hop_ms() -> f64 {
    HOP_LEN as f64 * 1000.0 / f64::from(SAMPLE_RATE)
}

/// Milliseconds to a whole number of hops (at least 1).
fn ms_to_frames(ms: u32) -> u32 {
    ((f64::from(ms) / hop_ms()).ceil() as u32).max(1)
}

/// RMS of a frame and its level `20 log10(rms + 1e-10)` in dBFS.
pub fn frame_rms_db(frame: &[f32]) -> (f32, f32) {
    if frame.is_empty() {
        return (0.0, -200.0);
    }
    let ms = frame
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / frame.len() as f64;
    let rms = ms.sqrt();
    (rms as f32, (20.0 * (rms + 1e-10).log10()) as f32)
}

/// What the pause detector said about one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PauseState {
    /// Current noise floor, dBFS (`None` during the first block).
    pub floor_db: Option<f32>,
    /// The frame is quiet enough and unvoiced.
    pub candidate: bool,
    /// The frame belongs to a run of candidates at least the minimum pause long.
    pub in_pause: bool,
}

/// Adaptive-floor pause detector. Memory is fixed: one `f32` per floor block (ten by
/// default) plus counters.
#[derive(Debug, Clone)]
pub struct PauseDetector {
    margin: f32,
    silence: f32,
    min_frames: u32,
    block_len: u32,
    blocks: Vec<f32>,
    blocks_done: usize,
    block_pos: usize,
    cur_min: f32,
    cur_count: u32,
    run: u32,
    frames: u64,
    pause_frames: u64,
    pauses: u64,
}

impl PauseDetector {
    /// A detector with the pause settings of `cfg`.
    pub fn new(cfg: &EnergyConfig) -> Self {
        let block_len = ms_to_frames(cfg.floor_block_ms);
        let n_blocks = (cfg.floor_window_ms / cfg.floor_block_ms.max(1)).clamp(1, 1000) as usize;
        Self {
            margin: if cfg.margin_db.is_finite() {
                cfg.margin_db
            } else {
                MARGIN_DB
            },
            silence: if cfg.silence_db.is_finite() {
                cfg.silence_db
            } else {
                SILENCE_DB
            },
            min_frames: ms_to_frames(cfg.min_pause_ms),
            block_len,
            blocks: vec![f32::INFINITY; n_blocks],
            blocks_done: 0,
            block_pos: 0,
            cur_min: f32::INFINITY,
            cur_count: 0,
            run: 0,
            frames: 0,
            pause_frames: 0,
            pauses: 0,
        }
    }

    fn floor(&self) -> Option<f32> {
        if self.blocks_done == 0 {
            return None;
        }
        let mut f = self.cur_min;
        for &b in &self.blocks[..self.blocks_done] {
            f = f.min(b);
        }
        Some(f)
    }

    /// The next frame's level and voicing.
    pub fn push(&mut self, db: f32, voiced: bool) -> PauseState {
        let db = if db.is_nan() { -200.0 } else { db };
        self.cur_min = self.cur_min.min(db);
        self.cur_count += 1;
        if self.cur_count >= self.block_len {
            self.blocks[self.block_pos] = self.cur_min;
            self.block_pos = (self.block_pos + 1) % self.blocks.len();
            self.blocks_done = (self.blocks_done + 1).min(self.blocks.len());
            self.cur_min = f32::INFINITY;
            self.cur_count = 0;
        }
        let floor = self.floor();
        let candidate =
            db < self.silence || (!voiced && floor.is_some_and(|f| db < f + self.margin));
        self.frames += 1;
        if candidate {
            self.run = self.run.saturating_add(1);
            if self.run == self.min_frames {
                self.pauses += 1;
                self.pause_frames += u64::from(self.min_frames);
            } else if self.run > self.min_frames {
                self.pause_frames += 1;
            }
        } else {
            self.run = 0;
        }
        PauseState {
            floor_db: floor,
            candidate,
            in_pause: candidate && self.run >= self.min_frames,
        }
    }

    /// Time in pauses over all frames, `None` before the first frame.
    pub fn pause_ratio(&self) -> Option<f64> {
        if self.frames == 0 {
            None
        } else {
            Some((self.pause_frames as f64 / self.frames as f64).min(1.0))
        }
    }

    /// Pauses counted.
    pub fn pauses(&self) -> u64 {
        self.pauses
    }

    /// Frames counted.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Starts new pause statistics, keeping the floor and the current run.
    pub fn reset_stats(&mut self) {
        self.frames = 0;
        self.pause_frames = 0;
        self.pauses = 0;
    }
}

/// The energy cues of one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyFrame {
    /// RMS of the 25 ms frame.
    pub rms: f32,
    /// Level, dBFS.
    pub db: f32,
    /// Short-term loudness, dBFS.
    pub loudness_db: f32,
    /// Pause decision (see [`PauseState`]).
    pub pause: bool,
    /// Noise floor, dBFS.
    pub floor_db: Option<f32>,
}

/// Streaming energy cues: level, loudness, pauses and shimmer.
#[derive(Debug, Clone)]
pub struct Energy {
    alpha: f64,
    loud: Option<f64>,
    pauses: PauseDetector,
    shimmer: Shimmer,
}

impl Energy {
    /// Energy cues with the given settings.
    pub fn new(cfg: EnergyConfig) -> Self {
        let tau = if cfg.loudness_tau_ms.is_finite() && cfg.loudness_tau_ms > 0.0 {
            f64::from(cfg.loudness_tau_ms)
        } else {
            f64::from(LOUDNESS_TAU_MS)
        };
        Self {
            alpha: 1.0 - (-hop_ms() / tau).exp(),
            loud: None,
            pauses: PauseDetector::new(&cfg),
            shimmer: Shimmer::new(),
        }
    }

    /// The next frame, from its RMS (see [`frame_rms_db`]) and voicing.
    pub fn push(&mut self, rms: f32, voiced: bool) -> EnergyFrame {
        let rms = if rms.is_finite() { rms.max(0.0) } else { 0.0 };
        let db = (20.0 * (f64::from(rms) + 1e-10).log10()) as f32;
        let power = f64::from(rms) * f64::from(rms);
        let l = match self.loud {
            Some(l) => l + self.alpha * (power - l),
            None => power,
        };
        self.loud = Some(l);
        let p = self.pauses.push(db, voiced);
        self.shimmer
            .push(if voiced { Some(f64::from(rms)) } else { None });
        EnergyFrame {
            rms,
            db,
            loudness_db: (10.0 * (l + 1e-20).log10()) as f32,
            pause: p.in_pause,
            floor_db: p.floor_db,
        }
    }

    /// The pause detector.
    pub fn pauses(&self) -> &PauseDetector {
        &self.pauses
    }

    /// Shimmer since the start or the last [`Energy::reset_stats`].
    pub fn shimmer(&self) -> &Shimmer {
        &self.shimmer
    }

    /// Starts new shimmer and pause statistics.
    pub fn reset_stats(&mut self) {
        self.shimmer.reset();
        self.pauses.reset_stats();
    }
}
