//! Framing and the prosody front end: from raw samples to one [`FrameFeatures`] every 10 ms.
//!
//! # Input
//!
//! Mono `f32` samples at [`SAMPLE_RATE`] (16 kHz), nominally in -1 to 1. Phone audio is often
//! 8 kHz upsampled to 16 kHz, so every spectral cue is measured inside the phone band
//! (300 to 3400 Hz, see [`crate::spectrum`]). Non-finite samples are replaced by zero.
//!
//! # Framing
//!
//! A [`Framer`] keeps the last `len` samples in a ring buffer and calls back every `hop`
//! samples, whatever the length of each push (one sample, a 10 ms packet or a whole file).
//! It allocates only in [`Framer::new`], and the frames it produces depend only on the sample
//! sequence, never on how the samples were chunked, so streaming and batch give bit-identical
//! features.
//!
//! The analysis frames are 25 ms ([`FRAME_LEN`]) for energy and the spectrum, 40 ms
//! ([`crate::spectrum::CEPS_LEN`]) for the cepstrum and about 49 ms for YIN pitch (two
//! periods of the lowest f0 plus the YIN integration window, see [`crate::pitch`]), all every
//! 10 ms ([`HOP_LEN`]) and all centred on the same instant. The [`Prosody`] framer therefore
//! holds the longest of them; its latency is half of it (24 ms with the defaults).
//!
//! # Window and pre-emphasis
//!
//! [`hann`] is the symmetric Hann window. [`prepare`] removes the frame's DC, applies
//! pre-emphasis inside the frame (Kaldi style: the first sample is multiplied by `1 - coef`,
//! so a frame never depends on the sample before it) and the window.

// DSP code: sample counts, bin indices and lags (all far below 2^23, so exact in f32) are cast
// to floats, f64 accumulators are narrowed to f32 outputs on purpose, and non-negative, clamped
// floats are cast back to indices. These casts are the arithmetic, not accidents.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use crate::energy::{Energy, EnergyConfig, Shimmer, frame_rms_db};
use crate::pitch::{Jitter, Pitch, PitchConfig, hz_to_st};
use crate::spectrum::{CEPS_LEN, Spectrum, SpectrumConfig};

/// Sample rate of the input, in Hz.
pub const SAMPLE_RATE: u32 = 16_000;
/// Energy and spectrum frame: 25 ms at 16 kHz.
pub const FRAME_LEN: usize = 400;
/// Hop between frames: 10 ms at 16 kHz.
pub const HOP_LEN: usize = 160;
/// Pre-emphasis coefficient of Kaldi and of most ASR front ends (not applied by default to
/// the prosody cues, see [`crate::spectrum::SpectrumConfig::pre_emphasis`]).
pub const PRE_EMPHASIS: f32 = 0.97;

/// Frame length and hop of a [`Framer`], in samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameConfig {
    /// Samples per frame (at least 1).
    pub len: usize,
    /// Samples between the starts of two frames (at least 1).
    pub hop: usize,
}

impl FrameConfig {
    /// 25 ms frames every 10 ms at 16 kHz.
    pub const DEFAULT: FrameConfig = FrameConfig {
        len: FRAME_LEN,
        hop: HOP_LEN,
    };
}

impl Default for FrameConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Streaming framer over a ring buffer.
///
/// Frame `k` holds the samples `k * hop .. k * hop + len` of the stream; the first frame is
/// produced once `len` samples have arrived. No allocation happens after [`Framer::new`].
#[derive(Debug, Clone)]
pub struct Framer {
    len: usize,
    hop: usize,
    ring: Vec<f32>,
    write: usize,
    until_next: usize,
    frames: u64,
    linear: Vec<f32>,
}

impl Framer {
    /// A framer with the given length and hop (each raised to at least 1).
    pub fn new(cfg: FrameConfig) -> Self {
        let len = cfg.len.max(1);
        let hop = cfg.hop.max(1);
        Self {
            len,
            hop,
            ring: vec![0.0; len],
            write: 0,
            until_next: len,
            frames: 0,
            linear: vec![0.0; len],
        }
    }

    /// Samples per frame.
    pub fn frame_len(&self) -> usize {
        self.len
    }

    /// Samples between frames.
    pub fn hop(&self) -> usize {
        self.hop
    }

    /// Frames produced so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Feeds samples; `on_frame(k, frame)` is called for every frame completed by them, in
    /// order, with the frame index `k` and the `len` samples oldest first.
    pub fn push<F: FnMut(u64, &[f32])>(&mut self, samples: &[f32], mut on_frame: F) {
        for &x in samples {
            self.ring[self.write] = if x.is_finite() { x } else { 0.0 };
            self.write += 1;
            if self.write == self.len {
                self.write = 0;
            }
            self.until_next -= 1;
            if self.until_next == 0 {
                // The ring is full here, so its oldest sample sits at `write`.
                let (newer, older) = self.ring.split_at(self.write);
                self.linear[..older.len()].copy_from_slice(older);
                self.linear[older.len()..].copy_from_slice(newer);
                on_frame(self.frames, &self.linear);
                self.frames += 1;
                self.until_next = self.hop;
            }
        }
    }

    /// Forgets every sample, as if just constructed.
    pub fn reset(&mut self) {
        self.ring.iter_mut().for_each(|v| *v = 0.0);
        self.write = 0;
        self.until_next = self.len;
        self.frames = 0;
    }
}

/// The symmetric Hann window of `n` points, `0.5 - 0.5 cos(2 pi i / (n - 1))`.
pub fn hann(n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let den = (n - 1) as f64;
    (0..n)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / den).cos()) as f32)
        .collect()
}

/// Removes the mean of a frame.
pub fn remove_dc(frame: &mut [f32]) {
    if frame.is_empty() {
        return;
    }
    let mean = (frame.iter().map(|&v| f64::from(v)).sum::<f64>() / frame.len() as f64) as f32;
    for v in frame.iter_mut() {
        *v -= mean;
    }
}

/// Pre-emphasis inside one frame, `y[j] = x[j] - coef * x[j - 1]` and
/// `y[0] = (1 - coef) * x[0]` (Kaldi's convention, also the reference implementation's fbank).
pub fn pre_emphasis(frame: &mut [f32], coef: f32) {
    if frame.is_empty() || coef == 0.0 {
        return;
    }
    for j in (1..frame.len()).rev() {
        frame[j] -= coef * frame[j - 1];
    }
    frame[0] -= coef * frame[0];
}

/// Copies `src` into the start of `dst`, removes its DC, applies pre-emphasis (none when
/// `coef` is 0) and `window` (expected to have `src.len()` points), and zero-fills the rest of
/// `dst` (FFT padding).
pub fn prepare(src: &[f32], coef: f32, window: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    dst[..n].copy_from_slice(&src[..n]);
    dst[n..].iter_mut().for_each(|v| *v = 0.0);
    let head = &mut dst[..n];
    remove_dc(head);
    pre_emphasis(head, coef);
    for (v, w) in head.iter_mut().zip(window) {
        *v *= *w;
    }
}

/// Every setting of the front end; [`ProsodyConfig::default`] holds the module defaults.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ProsodyConfig {
    /// YIN pitch and voicing.
    pub pitch: PitchConfig,
    /// Level, loudness, pauses.
    pub energy: EnergyConfig,
    /// Spectral shape and CPPS.
    pub spectrum: SpectrumConfig,
}

/// The cues of one 10 ms frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameFeatures {
    /// Frame index from the start of the stream (0, 1, 2, ...).
    pub index: u64,
    /// Time of the centre of the analysis frames, in ms from the start of the stream
    /// (rounded down): `index * 10 + latency`.
    pub t_ms: u64,
    /// Level of the 25 ms frame, `20 log10(rms + 1e-10)` in dBFS (a full-scale sine is -3 dB,
    /// digital silence -200 dB).
    pub db: f32,
    /// Short-term loudness: the frame power smoothed with a 400 ms exponential, in dBFS.
    pub loudness_db: f32,
    /// The frame is inside a pause of at least 150 ms (known once 150 ms of it have passed).
    pub pause: bool,
    /// The frame is voiced (periodic, f0 inside the range, loud enough).
    pub voiced: bool,
    /// Voicing probability, `1 - aperiodicity` of YIN, 0 to 1.
    pub voicing_p: f32,
    /// f0 in semitones re 100 Hz, on voiced frames.
    pub f0_st: Option<f32>,
    /// Spectral tilt, dB per kHz over 300 to 3400 Hz (more negative is steeper).
    pub tilt: f32,
    /// Alpha ratio, dB: energy 300 to 1000 Hz over 1000 to 3400 Hz (higher is steeper).
    pub alpha: f32,
    /// Hammarberg-like index, dB: peak 300 to 2000 Hz minus peak 2000 to 3400 Hz.
    pub hammarberg: f32,
    /// Share of the 300 to 3400 Hz energy above 2 kHz, 0 to 1.
    pub hf_ratio: f32,
    /// Energy ratio, dB: 2500 to 3400 Hz over 300 to 1000 Hz (whisper raises it).
    pub er: f32,
    /// Spectral flatness over 300 to 3400 Hz, 0 (tonal) to 1 (flat).
    pub flatness: f32,
    /// Spectral centroid over 300 to 3400 Hz, Hz.
    pub centroid: f32,
    /// Frequency below which 85 % of the 300 to 3400 Hz energy lies, Hz.
    pub rolloff: f32,
    /// Smoothed cepstral peak prominence, dB, on voiced frames.
    pub cpps: Option<f32>,
    /// The same smoothed cepstral peak prominence on every frame, voiced or not, dB: the
    /// periodicity of the spectrally whitened signal (whisper keeps it low even where the
    /// pitch tracker reports a weak f0).
    pub cpps_all: f32,
}

/// Perturbation and pause statistics accumulated since the start or the last
/// [`Prosody::reset_stats`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceStats {
    /// Local jitter over voiced runs, frame-level (see [`crate::pitch::Perturbation`]).
    pub jitter: Option<f64>,
    /// Local shimmer over voiced runs, frame-level.
    pub shimmer: Option<f64>,
    /// Time in pauses over all time, 0 to 1.
    pub pause_ratio: Option<f64>,
    /// Pauses of at least the minimum length.
    pub pauses: u64,
}

/// The prosody front end: push samples, get [`FrameFeatures`] every 10 ms.
///
/// One `Prosody` per audio stream (per channel or per diarised speaker stream). It allocates
/// only in [`Prosody::new`]; [`Prosody::push`] reports each frame through a callback.
#[derive(Debug, Clone)]
pub struct Prosody {
    framer: Framer,
    analyzer: Analyzer,
}

#[derive(Debug, Clone)]
struct Analyzer {
    pitch_len: usize,
    pitch: Pitch,
    energy: Energy,
    spectrum: Spectrum,
}

/// The `len` samples in the middle of `span` (all of it when it is shorter).
fn centred(span: &[f32], len: usize) -> &[f32] {
    let len = len.min(span.len());
    let start = span.len() / 2 - len / 2;
    span.get(start..start + len).unwrap_or(span)
}

impl Analyzer {
    fn process(&mut self, index: u64, span: &[f32]) -> FrameFeatures {
        let short = centred(span, FRAME_LEN);
        let (rms, db) = frame_rms_db(short);
        let p = self.pitch.analyze(centred(span, self.pitch_len), db);
        let e = self.energy.push(rms, p.voiced);
        let s = self.spectrum.features(short);
        let cpps = self.spectrum.cepstral(centred(span, CEPS_LEN));
        let centre = (span.len() / 2) as u64;
        FrameFeatures {
            index,
            t_ms: (index * HOP_LEN as u64 + centre) * 1000 / u64::from(SAMPLE_RATE),
            db: e.db,
            loudness_db: e.loudness_db,
            pause: e.pause,
            voiced: p.voiced,
            voicing_p: p.voicing_p,
            f0_st: p.f0_hz.map(hz_to_st),
            tilt: s.tilt,
            alpha: s.alpha,
            hammarberg: s.hammarberg,
            hf_ratio: s.hf_ratio,
            er: s.er,
            flatness: s.flatness,
            centroid: s.centroid,
            rolloff: s.rolloff,
            cpps: if p.voiced { Some(cpps) } else { None },
            cpps_all: cpps,
        }
    }
}

impl Prosody {
    /// A front end with the given settings (out-of-range settings are clamped, never panic).
    pub fn new(cfg: ProsodyConfig) -> Self {
        let pitch = Pitch::new(cfg.pitch);
        let pitch_len = pitch.frame_len();
        let span = pitch_len.max(FRAME_LEN).max(CEPS_LEN);
        Self {
            framer: Framer::new(FrameConfig {
                len: span,
                hop: HOP_LEN,
            }),
            analyzer: Analyzer {
                pitch_len,
                pitch,
                energy: Energy::new(cfg.energy),
                spectrum: Spectrum::new(cfg.spectrum),
            },
        }
    }

    /// Feeds samples of any length; `on_frame` is called for every completed frame, in order.
    pub fn push<F: FnMut(&FrameFeatures)>(&mut self, samples: &[f32], mut on_frame: F) {
        let Prosody { framer, analyzer } = self;
        framer.push(samples, |index, span| {
            let f = analyzer.process(index, span);
            on_frame(&f);
        });
    }

    /// [`Prosody::push`] collecting the frames into a vector (allocates).
    pub fn push_vec(&mut self, samples: &[f32]) -> Vec<FrameFeatures> {
        let mut out = Vec::with_capacity(samples.len() / HOP_LEN + 1);
        self.push(samples, |f| out.push(*f));
        out
    }

    /// Samples held per analysis span (the longest analysis frame).
    pub fn span_len(&self) -> usize {
        self.framer.frame_len()
    }

    /// Delay between a sample arriving and the frame centred on it, in ms.
    pub fn latency_ms(&self) -> u64 {
        (self.framer.frame_len() / 2) as u64 * 1000 / u64::from(SAMPLE_RATE)
    }

    /// Frames produced so far.
    pub fn frames(&self) -> u64 {
        self.framer.frames()
    }

    /// Jitter, shimmer and pauses since the start or the last [`Prosody::reset_stats`].
    pub fn voice_stats(&self) -> VoiceStats {
        let a = &self.analyzer;
        VoiceStats {
            jitter: a.pitch.jitter().value(),
            shimmer: a.energy.shimmer().value(),
            pause_ratio: a.energy.pauses().pause_ratio(),
            pauses: a.energy.pauses().pauses(),
        }
    }

    /// Starts new jitter, shimmer and pause statistics (the noise floor and the smoothing
    /// state are kept).
    pub fn reset_stats(&mut self) {
        self.analyzer.pitch.reset_jitter();
        self.analyzer.energy.reset_stats();
    }

    /// The jitter accumulator.
    pub fn jitter(&self) -> &Jitter {
        self.analyzer.pitch.jitter()
    }

    /// The shimmer accumulator.
    pub fn shimmer(&self) -> &Shimmer {
        self.analyzer.energy.shimmer()
    }
}
