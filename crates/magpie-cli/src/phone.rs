//! A simulated telephone channel for the evaluation harness, so every evaluation can also be
//! run as if the audio came over a phone line.
//!
//! A [`PhoneProfile`] is a channel model plus optional added noise. The chain, in order:
//!
//! 1. **noise** (optional): deterministic pseudo-random white or pink noise at a given SNR
//!    against the active level of the clean signal, added at the 16 kHz input (background noise
//!    reaches the handset microphone before anything else);
//! 2. **band-pass** 300 to 3400 Hz: a 4th-order Butterworth high-pass and a 4th-order
//!    Butterworth low-pass, each two cascaded biquads, at 16 kHz;
//! 3. **16 kHz to 8 kHz**: a linear-phase windowed-sinc low-pass (Blackman window) and every
//!    second sample kept;
//! 4. **AGC** (profiles `agc` and `phone`): a simple deterministic gain control model at 8 kHz,
//!    see [`agc`];
//! 5. **G.711 mu-law** (profiles `g711` and `phone`): every 8 kHz sample encoded to 8 bits and
//!    decoded again, see [`mulaw_encode`] and [`mulaw_decode`];
//! 6. **8 kHz to 16 kHz**: zero insertion and the same windowed-sinc low-pass, cut to the input
//!    length.
//!
//! Profiles: `none` (the default, the audio is untouched), `narrowband` (steps 2, 3 and 6),
//! `g711` (narrowband and step 5), `agc` (narrowband and step 4) and `phone` (all of them, the
//! realistic default for comparison). Noise is added with `noise=<snr_db>`, optionally `pink`
//! (default `white`) and `seed=<n>`, for example `phone,noise=20,pink`.
//!
//! The output always has the length of the input, the resampling filters are centred (zero
//! phase), so turn times in the labels still hold; the biquads are causal like a real channel
//! and delay the band by about a millisecond. The whole chain is deterministic: the same input
//! and profile give the same samples on the same platform.
//!
//! This is a model of the channel, not a measurement of real networks. It has no lossy speech
//! codec (AMR, GSM, Opus), no packet loss, no echo and no handset frequency response other
//! than the band edges.

// Sample counts and indices are converted to floats, f64 arithmetic is narrowed to f32 samples
// and i16 codes, and bounded non-negative values are cast to indices. These casts are the
// arithmetic, not accidents.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use std::f64::consts::PI;
use std::fmt::{self, Write as _};
use std::str::FromStr;

use serde::Serialize;

use crate::wav::{Audio, TARGET_RATE};

/// The narrowband rate of the simulated channel, Hz.
pub const NARROW_RATE: u32 = 8_000;

/// Lower edge of the telephone band, Hz.
pub const BAND_LOW_HZ: f64 = 300.0;

/// Upper edge of the telephone band, Hz.
pub const BAND_HIGH_HZ: f64 = 3_400.0;

/// Cut-off of the resampling low-pass, Hz (below the 4 kHz Nyquist frequency of 8 kHz).
pub const RESAMPLE_CUTOFF_HZ: f64 = 3_700.0;

/// Taps of the resampling low-pass at 16 kHz (odd, so it has a centre tap).
pub const RESAMPLE_TAPS: usize = 127;

/// The AGC aims the level of its input at this, dBFS (RMS, a full-scale sine is -3 dB).
pub const AGC_TARGET_DBFS: f64 = -20.0;

/// The AGC gain falls (the signal got louder) with this time constant, seconds.
pub const AGC_ATTACK_S: f64 = 0.010;

/// The AGC gain rises (the signal got quieter) with this time constant, seconds.
pub const AGC_RELEASE_S: f64 = 0.500;

/// Largest AGC gain, dB.
pub const AGC_MAX_GAIN_DB: f64 = 24.0;

/// Largest AGC cut, dB.
pub const AGC_MAX_CUT_DB: f64 = 24.0;

/// Noise gate of the AGC: blocks below this level (dBFS) keep the gain where it was.
pub const AGC_GATE_DBFS: f64 = -50.0;

/// Length of the AGC level blocks, seconds.
pub const AGC_BLOCK_S: f64 = 0.010;

/// Seed of the noise generator when the profile names none.
pub const DEFAULT_SEED: u64 = 1;

/// Largest mu-law input magnitude on the 16-bit scale (larger magnitudes are clipped).
pub const MULAW_CLIP: i32 = 32_635;

/// The mu-law bias on the 16-bit scale (33 on the 14-bit scale of G.711, times 4).
pub const MULAW_BIAS: i32 = 0x84;

/// The largest biased magnitude of each of the eight mu-law segments, on the 16-bit scale.
/// Segment `s` covers biased magnitudes `2^(s + 7)` to `2^(s + 8) - 1` in 16 equal steps of
/// `2^(s + 3)`; segment 0 also takes everything below.
pub const MULAW_SEGMENT_END: [i32; 8] = [
    0x00FF, 0x01FF, 0x03FF, 0x07FF, 0x0FFF, 0x1FFF, 0x3FFF, 0x7FFF,
];

/// What the channel does to the audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    /// Nothing: the audio is analysed as it is.
    #[default]
    None,
    /// Band-pass 300 to 3400 Hz and resampling to 8 kHz and back.
    Narrowband,
    /// Narrowband and G.711 mu-law coding at 8 kHz.
    G711,
    /// Narrowband and the AGC model.
    Agc,
    /// Narrowband, the AGC model and G.711 mu-law: the realistic default for comparison.
    Phone,
}

impl Channel {
    /// Every channel, in the order of the documentation.
    pub const ALL: [Channel; 5] = [
        Channel::None,
        Channel::Narrowband,
        Channel::G711,
        Channel::Agc,
        Channel::Phone,
    ];

    /// The name used on the command line.
    pub fn name(self) -> &'static str {
        match self {
            Channel::None => "none",
            Channel::Narrowband => "narrowband",
            Channel::G711 => "g711",
            Channel::Agc => "agc",
            Channel::Phone => "phone",
        }
    }

    /// What the channel models, in a few words.
    pub fn describe(self) -> &'static str {
        match self {
            Channel::None => "no channel simulation",
            Channel::Narrowband => "band-pass 300-3400 Hz, 16k -> 8k -> 16k",
            Channel::G711 => "band-pass 300-3400 Hz, 8 kHz, G.711 mu-law",
            Channel::Agc => "band-pass 300-3400 Hz, 8 kHz, AGC model",
            Channel::Phone => "band-pass 300-3400 Hz, 8 kHz, AGC model, G.711 mu-law",
        }
    }

    /// Whether the channel band-limits and resamples.
    pub fn is_narrowband(self) -> bool {
        self != Channel::None
    }

    /// Whether the channel codes with G.711 mu-law.
    pub fn has_g711(self) -> bool {
        matches!(self, Channel::G711 | Channel::Phone)
    }

    /// Whether the channel runs the AGC model.
    pub fn has_agc(self) -> bool {
        matches!(self, Channel::Agc | Channel::Phone)
    }
}

/// The spectrum of the added noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum NoiseColor {
    /// Flat spectrum.
    #[default]
    White,
    /// About -3 dB per octave (the Voss algorithm: a sum of random rows that change at octave
    /// rates, plus white noise).
    Pink,
}

/// Noise added before the channel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Noise {
    /// Active level of the clean signal over the noise level, dB.
    pub snr_db: f64,
    /// Spectrum of the noise.
    pub color: NoiseColor,
    /// Seed of the pseudo-random generator.
    pub seed: u64,
}

/// A channel and optional noise, parsed from the `--phone` option.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct PhoneProfile {
    /// What the channel does.
    pub channel: Channel,
    /// Noise added before the channel, if any.
    pub noise: Option<Noise>,
}

impl PhoneProfile {
    /// Whether the profile leaves the audio untouched.
    pub fn is_none(&self) -> bool {
        self.channel == Channel::None && self.noise.is_none()
    }

    /// The profile and what it models, for the head of a results table.
    pub fn describe(&self) -> String {
        let mut text = format!("{self} ({}", self.channel.describe());
        if let Some(n) = self.noise {
            let color = match n.color {
                NoiseColor::White => "white",
                NoiseColor::Pink => "pink",
            };
            let _ = write!(
                text,
                "; {color} noise at {} dB SNR, seed {}",
                n.snr_db, n.seed
            );
        }
        text.push(')');
        text
    }

    /// The profile as recorded in a JSON report.
    pub fn record(&self) -> PhoneRecord {
        PhoneRecord {
            profile: self.to_string(),
            description: self.describe(),
            channel: self.channel,
            noise: self.noise,
        }
    }

    /// Runs `samples` (16 kHz, nominally in -1..=1) through the profile. The output has the
    /// same length as the input.
    pub fn apply(&self, samples: &[f32]) -> Vec<f32> {
        let mut x = samples.to_vec();
        if let Some(n) = self.noise {
            add_noise(&mut x, n);
        }
        if !self.channel.is_narrowband() {
            return x;
        }
        band_pass(&mut x);
        let mut narrow = decimate_2(&x);
        if self.channel.has_agc() {
            agc(&mut narrow, NARROW_RATE);
        }
        if self.channel.has_g711() {
            mulaw_roundtrip(&mut narrow);
        }
        interpolate_2(&narrow, x.len())
    }

    /// Runs decoded audio through the profile; everything but the samples is kept.
    pub fn apply_audio(&self, audio: Audio) -> Audio {
        if self.is_none() {
            return audio;
        }
        Audio {
            samples: self.apply(&audio.samples),
            ..audio
        }
    }
}

/// The simulated channel of a run, as written to a JSON report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PhoneRecord {
    /// The canonical `--phone` value (`none` when nothing was simulated).
    pub profile: String,
    /// What the profile models, in words.
    pub description: String,
    /// What the channel does.
    pub channel: Channel,
    /// Noise added before the channel, if any.
    pub noise: Option<Noise>,
}

impl fmt::Display for PhoneProfile {
    /// The canonical form of the option, which parses back to the same profile.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.channel.name())?;
        if let Some(n) = self.noise {
            write!(f, ",noise={}", n.snr_db)?;
            if n.color == NoiseColor::Pink {
                f.write_str(",pink")?;
            }
            if n.seed != DEFAULT_SEED {
                write!(f, ",seed={}", n.seed)?;
            }
        }
        Ok(())
    }
}

impl FromStr for PhoneProfile {
    type Err = String;

    /// Parses `<channel>[,noise=<snr_db>][,white|pink][,seed=<n>]`; the channel may be left
    /// out when noise is given (`noise=20` is noise alone).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let names: Vec<&str> = Channel::ALL.into_iter().map(Channel::name).collect();
        let usage = format!(
            "expected <channel>[,noise=<snr_db>][,white|pink][,seed=<n>] with a channel of {}",
            names.join(", ")
        );
        let mut channel: Option<Channel> = None;
        let mut snr: Option<f64> = None;
        let mut color: Option<NoiseColor> = None;
        let mut seed: Option<u64> = None;
        for raw in s.split(',') {
            let token = raw.trim().to_ascii_lowercase();
            if token.is_empty() {
                return Err(format!("empty part in '{s}': {usage}"));
            }
            if let Some(c) = Channel::ALL.into_iter().find(|c| c.name() == token) {
                if channel.replace(c).is_some() {
                    return Err(format!("more than one channel in '{s}'"));
                }
            } else if let Some(v) = token.strip_prefix("noise=") {
                let db: f64 = v
                    .parse()
                    .map_err(|_| format!("bad noise SNR '{v}': give it in dB, for example 20"))?;
                if !(-20.0..=100.0).contains(&db) {
                    return Err(format!("noise SNR {db} dB is outside -20 to 100 dB"));
                }
                snr = Some(db);
            } else if let Some(v) = token.strip_prefix("seed=") {
                seed = Some(
                    v.parse()
                        .map_err(|_| format!("bad seed '{v}': give a whole number"))?,
                );
            } else if token == "white" {
                color = Some(NoiseColor::White);
            } else if token == "pink" {
                color = Some(NoiseColor::Pink);
            } else {
                return Err(format!("unknown part '{token}' in '{s}': {usage}"));
            }
        }
        let noise = match snr {
            Some(snr_db) => Some(Noise {
                snr_db,
                color: color.unwrap_or_default(),
                seed: seed.unwrap_or(DEFAULT_SEED),
            }),
            None if color.is_some() || seed.is_some() => {
                return Err(format!(
                    "'{s}' sets a noise colour or seed without noise=<snr_db>"
                ));
            }
            None => None,
        };
        if channel.is_none() && noise.is_none() {
            return Err(format!("no channel in '{s}': {usage}"));
        }
        Ok(PhoneProfile {
            channel: channel.unwrap_or_default(),
            noise,
        })
    }
}

/// The RMS level of `x` in dBFS, `20 log10(rms)` (a full-scale sine is -3 dB); -200 dB for
/// silence or no samples.
pub fn level_dbfs(x: &[f32]) -> f64 {
    if x.is_empty() {
        return -200.0;
    }
    let power = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    power_db(power)
}

fn power_db(power: f64) -> f64 {
    if power > 1e-20 {
        10.0 * power.log10()
    } else {
        -200.0
    }
}

/// One second-order section, transposed direct form II, in f64.
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    /// A low-pass (`high == false`) or high-pass section at `f0` Hz with quality `q`, by the
    /// bilinear transform with the frequency prewarped at `f0`.
    fn new(high: bool, f0: f64, q: f64, rate: f64) -> Self {
        let w0 = 2.0 * PI * f0 / rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        let (b0, b1) = if high {
            let h = f64::midpoint(1.0, cos);
            (h, -2.0 * h)
        } else {
            let l = (1.0 - cos) / 2.0;
            (l, 2.0 * l)
        };
        Self {
            b: [b0 / a0, b1 / a0, b0 / a0],
            a: [-2.0 * cos / a0, (1.0 - alpha) / a0],
            z: [0.0; 2],
        }
    }

    fn step(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// Quality factors of the two sections of a 4th-order Butterworth filter.
const BUTTERWORTH_4_Q: [f64; 2] = [0.541_196_100_146_197, 1.306_562_964_876_376_7];

/// Band-pass `x` (16 kHz) to the telephone band in place: a 4th-order Butterworth high-pass at
/// [`BAND_LOW_HZ`] and a 4th-order Butterworth low-pass at [`BAND_HIGH_HZ`], four cascaded
/// biquads starting from rest.
pub fn band_pass(x: &mut [f32]) {
    let rate = f64::from(TARGET_RATE);
    let mut sections = [
        Biquad::new(true, BAND_LOW_HZ, BUTTERWORTH_4_Q[0], rate),
        Biquad::new(true, BAND_LOW_HZ, BUTTERWORTH_4_Q[1], rate),
        Biquad::new(false, BAND_HIGH_HZ, BUTTERWORTH_4_Q[0], rate),
        Biquad::new(false, BAND_HIGH_HZ, BUTTERWORTH_4_Q[1], rate),
    ];
    for v in x {
        let mut y = f64::from(*v);
        for s in &mut sections {
            y = s.step(y);
        }
        *v = y as f32;
    }
}

/// The resampling low-pass: [`RESAMPLE_TAPS`] taps of a sinc cut at [`RESAMPLE_CUTOFF_HZ`]
/// for 16 kHz, Blackman windowed and scaled to a gain of exactly 1 at DC.
pub fn resample_taps() -> Vec<f64> {
    let n = RESAMPLE_TAPS;
    let centre = (n / 2) as f64;
    let fc = RESAMPLE_CUTOFF_HZ / f64::from(TARGET_RATE);
    let mut h: Vec<f64> = (0..n)
        .map(|k| {
            let t = k as f64 - centre;
            let sinc = if k == n / 2 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * t).sin() / (PI * t)
            };
            let phase = 2.0 * PI * k as f64 / (n - 1) as f64;
            let window = 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos();
            sinc * window
        })
        .collect();
    let sum: f64 = h.iter().sum();
    for v in &mut h {
        *v /= sum;
    }
    h
}

/// Halves the rate of `x` (16 kHz to 8 kHz): the centred resampling low-pass (samples outside
/// `x` count as zero), then every second sample from the first. The output has
/// `ceil(len / 2)` samples.
#[allow(
    clippy::many_single_char_names,
    reason = "x, h, n, m, i follow the FIR formula"
)]
pub fn decimate_2(x: &[f32]) -> Vec<f32> {
    let h = resample_taps();
    let centre = h.len() / 2;
    let n = x.len();
    (0..n.div_ceil(2))
        .map(|m| {
            let i = 2 * m;
            let mut acc = 0.0f64;
            for (k, &hk) in h.iter().enumerate() {
                // x index i + k - centre, inside 0..n
                let Some(j) = (i + k).checked_sub(centre) else {
                    continue;
                };
                if j >= n {
                    break;
                }
                acc += hk * f64::from(x[j]);
            }
            acc as f32
        })
        .collect()
}

/// Doubles the rate of `x` (8 kHz to 16 kHz): a zero after every sample, then the centred
/// resampling low-pass with a gain of 2. The output has exactly `len` samples (`len` is at most
/// twice the input length; missing samples are zero).
pub fn interpolate_2(x: &[f32], len: usize) -> Vec<f32> {
    let h = resample_taps();
    let centre = h.len() / 2;
    let stuffed_len = 2 * x.len();
    (0..len)
        .map(|i| {
            let mut acc = 0.0f64;
            for (k, &hk) in h.iter().enumerate() {
                let Some(j) = (i + k).checked_sub(centre) else {
                    continue;
                };
                if j >= stuffed_len {
                    break;
                }
                if j.is_multiple_of(2) {
                    acc += hk * f64::from(x[j / 2]);
                }
            }
            (2.0 * acc) as f32
        })
        .collect()
}

/// Encodes one 16-bit linear sample to a G.711 mu-law code (ITU-T G.711, mu = 255, the
/// 14-bit decision levels of the standard scaled by 4).
///
/// The magnitude is clipped to [`MULAW_CLIP`] and biased by [`MULAW_BIAS`]; the segment is the
/// first entry of [`MULAW_SEGMENT_END`] at or above it and the 4-bit step is the next four bits
/// below the segment's leading one. The code is sign (1 for positive), segment and step with
/// every bit inverted, as transmitted: 0 encodes to `0xFF`, the largest positive value to
/// `0x80` and the largest negative value to `0x00`.
pub fn mulaw_encode(pcm: i16) -> u8 {
    let v = i32::from(pcm);
    let positive = v >= 0;
    let magnitude = v.abs().min(MULAW_CLIP) + MULAW_BIAS;
    let segment = MULAW_SEGMENT_END
        .iter()
        .position(|&end| magnitude <= end)
        .unwrap_or(7);
    let step = (magnitude >> (segment + 3)) & 0x0F;
    let code = ((segment as i32) << 4) | step;
    let sign_mask = if positive { 0xFF } else { 0x7F };
    (code ^ sign_mask) as u8
}

/// Decodes a G.711 mu-law code to a 16-bit linear sample: the middle of the code's step,
/// minus the bias. `0xFF` and `0x7F` decode to 0, `0x80` to 32124 and `0x00` to -32124.
pub fn mulaw_decode(code: u8) -> i16 {
    let c = i32::from(!code);
    let segment = (c >> 4) & 0x07;
    let step = c & 0x0F;
    let biased = ((step << 3) + MULAW_BIAS) << segment;
    let magnitude = biased - MULAW_BIAS;
    let v = if c & 0x80 == 0 { magnitude } else { -magnitude };
    v as i16
}

/// A float sample (nominally -1..=1) as 16-bit linear PCM, rounded and clipped.
pub fn to_pcm16(x: f32) -> i16 {
    (f64::from(x) * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16
}

/// G.711 mu-law encode and decode of every sample in place (the samples go through 16-bit
/// linear PCM first).
pub fn mulaw_roundtrip(x: &mut [f32]) {
    for v in x {
        *v = f32::from(mulaw_decode(mulaw_encode(to_pcm16(*v)))) / 32_768.0;
    }
}

/// The AGC model in place on `x` at `rate` Hz. A model, not a measurement of any network or
/// handset (their time constants are not published):
///
/// - the level is the RMS of blocks of [`AGC_BLOCK_S`] (the last block may be shorter);
/// - the wanted gain of a block is [`AGC_TARGET_DBFS`] minus its level, limited to
///   [`AGC_MAX_GAIN_DB`] up and [`AGC_MAX_CUT_DB`] down;
/// - the gain moves toward the wanted gain with the time constant [`AGC_ATTACK_S`] when it has
///   to fall and [`AGC_RELEASE_S`] when it has to rise;
/// - blocks below [`AGC_GATE_DBFS`] (pauses, line noise) keep the gain where it was, so
///   silence is never boosted; the gain starts at 0 dB;
/// - within a block the linear gain ramps from the previous block's value to the new one, and
///   the output is clipped to -1..=1.
pub fn agc(x: &mut [f32], rate: u32) {
    let block = ((AGC_BLOCK_S * f64::from(rate)).round() as usize).max(1);
    let block_s = block as f64 / f64::from(rate);
    let attack = 1.0 - (-block_s / AGC_ATTACK_S).exp();
    let release = 1.0 - (-block_s / AGC_RELEASE_S).exp();
    let mut gain_db = 0.0f64;
    let mut prev_lin = 1.0f64;
    for chunk in x.chunks_mut(block) {
        let level = level_dbfs(chunk);
        if level >= AGC_GATE_DBFS {
            let wanted = (AGC_TARGET_DBFS - level).clamp(-AGC_MAX_CUT_DB, AGC_MAX_GAIN_DB);
            let coef = if wanted < gain_db { attack } else { release };
            gain_db += coef * (wanted - gain_db);
        }
        let lin = 10f64.powf(gain_db / 20.0);
        let len = chunk.len() as f64;
        for (i, v) in chunk.iter_mut().enumerate() {
            let g = prev_lin + (lin - prev_lin) * (i + 1) as f64 / len;
            *v = (f64::from(*v) * g).clamp(-1.0, 1.0) as f32;
        }
        prev_lin = lin;
    }
}

/// `SplitMix64`: a small, fast, well-mixed 64-bit generator, bit-exact on every platform.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// About normal with mean 0 and variance 1: the sum of four uniforms, centred and scaled
    /// (only additions, so bit-exact everywhere).
    fn normalish(&mut self) -> f64 {
        let s = self.uniform() + self.uniform() + self.uniform() + self.uniform();
        (s - 2.0) * 3f64.sqrt()
    }
}

/// Rows of the Voss pink noise generator (row `r` changes every `2^r` samples).
const PINK_ROWS: usize = 16;

/// `len` samples of deterministic noise of the given colour from `seed`, before any scaling
/// (about unit variance per row).
pub fn noise(len: usize, color: NoiseColor, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64(seed);
    match color {
        NoiseColor::White => (0..len).map(|_| rng.normalish() as f32).collect(),
        NoiseColor::Pink => {
            let mut rows = [0.0f64; PINK_ROWS];
            for r in &mut rows {
                *r = rng.normalish();
            }
            let mut sum: f64 = rows.iter().sum();
            (0..len)
                .map(|i| {
                    let row = (i + 1).trailing_zeros() as usize;
                    if row < PINK_ROWS {
                        let new = rng.normalish();
                        sum += new - rows[row];
                        rows[row] = new;
                    }
                    (sum + rng.normalish()) as f32
                })
                .collect()
        }
    }
}

/// Blocks of this length (seconds) measure the active level for the noise SNR.
const ACTIVE_BLOCK_S: f64 = 0.020;

/// Blocks this far (dB) below the loudest block do not count as active.
const ACTIVE_RANGE_DB: f64 = 40.0;

/// The active power of `x` (16 kHz): the mean power of the 20 ms blocks within 40 dB of the
/// loudest one, a simple stand-in for the ITU-T P.56 active speech level. Zero for silence.
pub fn active_power(x: &[f32]) -> f64 {
    let block = (ACTIVE_BLOCK_S * f64::from(TARGET_RATE)) as usize;
    let powers: Vec<f64> = x
        .chunks(block)
        .map(|c| c.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / c.len() as f64)
        .collect();
    let loudest = powers.iter().copied().fold(0.0, f64::max);
    if loudest <= 1e-20 {
        return 0.0;
    }
    let floor = loudest * 10f64.powf(-ACTIVE_RANGE_DB / 10.0);
    let active: Vec<f64> = powers.into_iter().filter(|&p| p >= floor).collect();
    active.iter().sum::<f64>() / active.len() as f64
}

/// Adds noise to `x` (16 kHz) in place so that the active power of `x` over the mean power of
/// the noise is `noise.snr_db`. Silence (no active power) is left untouched, because an SNR
/// has no meaning there.
pub fn add_noise(x: &mut [f32], noise_spec: Noise) {
    let signal = active_power(x);
    if signal <= 0.0 || x.is_empty() {
        return;
    }
    let n = noise(x.len(), noise_spec.color, noise_spec.seed);
    let noise_power = n.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n.len() as f64;
    if noise_power <= 0.0 {
        return;
    }
    let wanted = signal * 10f64.powf(-noise_spec.snr_db / 10.0);
    let scale = (wanted / noise_power).sqrt();
    for (v, &e) in x.iter_mut().zip(&n) {
        *v = (f64::from(*v) + scale * f64::from(e)) as f32;
    }
}
