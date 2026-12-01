//! A small WAV reader: 16-bit PCM or 32-bit float, any number of channels (averaged to mono),
//! at any sample rate from [`MIN_RATE`] to [`MAX_RATE`], converted to 16 kHz. 16 kHz is kept as
//! it is, 8 kHz is doubled by linear interpolation ([`upsample_2x`]) and every other rate goes
//! through a deterministic windowed-sinc resampler ([`resample`]). Other sample formats are an
//! error, never a silent guess.

use std::fmt;
use std::path::Path;

/// The sample rate the engine expects, in Hz.
pub const TARGET_RATE: u32 = 16_000;

/// Lowest sample rate the reader accepts, Hz.
pub const MIN_RATE: u32 = 4_000;

/// Highest sample rate the reader accepts, Hz.
pub const MAX_RATE: u32 = 384_000;

/// Zero crossings of the resampling kernel on each side of its centre (at the lower of the two
/// rates): the kernel spans `2 * RESAMPLE_ZEROS` periods of the cut-off.
pub const RESAMPLE_ZEROS: usize = 16;

/// Cut-off of the resampling low-pass as a share of the lower Nyquist frequency (0.94: 7.52 kHz
/// for a 16 kHz output, so the transition band ends near 8 kHz).
pub const RESAMPLE_ROLLOFF: f64 = 0.94;

/// Largest number of polyphase branches kept as a table; rarer rate pairs compute the kernel
/// for each output sample instead (same values, slower).
pub const MAX_PHASES: usize = 4_096;

/// Why a WAV file could not be read.
#[derive(Debug)]
pub enum WavError {
    /// The file could not be read.
    Io(std::io::Error),
    /// The bytes are not a RIFF/WAVE file.
    NotWave,
    /// A required chunk (`fmt ` or `data`) is missing or too short.
    MissingChunk(&'static str),
    /// The sample format is neither 16-bit PCM nor 32-bit float.
    UnsupportedFormat {
        /// The WAVE format tag (1 PCM, 3 float, 0xFFFE extensible).
        tag: u16,
        /// Bits per sample.
        bits: u16,
    },
    /// The file declares zero channels.
    NoChannels,
    /// The sample rate is outside [`MIN_RATE`] to [`MAX_RATE`].
    UnsupportedRate(u32),
}

impl fmt::Display for WavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WavError::Io(e) => write!(f, "cannot read the file: {e}"),
            WavError::NotWave => f.write_str("not a RIFF/WAVE file"),
            WavError::MissingChunk(id) => write!(f, "missing or short '{id}' chunk"),
            WavError::UnsupportedFormat { tag, bits } => write!(
                f,
                "unsupported sample format (tag {tag}, {bits} bits): use 16-bit PCM or 32-bit float"
            ),
            WavError::NoChannels => f.write_str("the file declares zero channels"),
            WavError::UnsupportedRate(rate) => write!(
                f,
                "unsupported sample rate {rate} Hz: use {MIN_RATE} to {MAX_RATE} Hz \
                 (for example: ffmpeg -i IN -ar 16000 -ac 1 OUT.wav)"
            ),
        }
    }
}

impl std::error::Error for WavError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            WavError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for WavError {
    fn from(e: std::io::Error) -> Self {
        WavError::Io(e)
    }
}

/// Decoded audio, mono, at [`TARGET_RATE`].
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    /// Mono samples at 16 kHz, nominally in -1..=1.
    pub samples: Vec<f32>,
    /// The sample rate of the file before resampling, Hz.
    pub source_rate: u32,
    /// The number of channels in the file (averaged into `samples`).
    pub channels: u16,
}

impl Audio {
    /// Duration of the audio in seconds.
    pub fn duration_s(&self) -> f64 {
        crate::count_f64(self.samples.len()) / f64::from(TARGET_RATE)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Pcm16,
    Float32,
}

impl Encoding {
    fn bytes(self) -> usize {
        match self {
            Encoding::Pcm16 => 2,
            Encoding::Float32 => 4,
        }
    }

    fn decode(self, b: &[u8]) -> f32 {
        match self {
            Encoding::Pcm16 => f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0,
            Encoding::Float32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        }
    }
}

/// Reads a WAV file into 16 kHz mono samples.
pub fn read_wav(path: &Path) -> Result<Audio, WavError> {
    let bytes = std::fs::read(path)?;
    parse_wav(&bytes)
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// Parses the bytes of a WAV file into 16 kHz mono samples.
///
/// Chunks other than `fmt ` and `data` are skipped. A `data` chunk whose declared size runs
/// past the end of the file (a recording that was cut off, or a streamed header) is read up
/// to the end of the file; a trailing partial sample frame is dropped.
pub fn parse_wav(bytes: &[u8]) -> Result<Audio, WavError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(WavError::NotWave);
    }
    let mut fmt_chunk: Option<&[u8]> = None;
    let mut data_chunk: Option<&[u8]> = None;
    let mut pos = 12usize;
    while bytes.len().saturating_sub(pos) >= 8 {
        let id = &bytes[pos..pos + 4];
        let size = usize::try_from(u32_at(bytes, pos + 4)).unwrap_or(usize::MAX);
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(bytes.len());
        let body = &bytes[body_start..body_end];
        match id {
            b"fmt " => fmt_chunk = Some(body),
            b"data" => data_chunk = Some(body),
            _ => {}
        }
        // Chunks are padded to an even size.
        pos = body_start.saturating_add(size).saturating_add(size & 1);
    }
    let fmt_body = fmt_chunk
        .filter(|b| b.len() >= 16)
        .ok_or(WavError::MissingChunk("fmt "))?;
    let data = data_chunk.ok_or(WavError::MissingChunk("data"))?;

    let mut tag = u16_at(fmt_body, 0);
    let channels = u16_at(fmt_body, 2);
    let rate = u32_at(fmt_body, 4);
    let bits = u16_at(fmt_body, 14);
    if tag == 0xFFFE && fmt_body.len() >= 26 {
        // WAVE_FORMAT_EXTENSIBLE: the real tag is the first two bytes of the sub-format GUID.
        tag = u16_at(fmt_body, 24);
    }
    let encoding = match (tag, bits) {
        (1, 16) => Encoding::Pcm16,
        (3, 32) => Encoding::Float32,
        _ => return Err(WavError::UnsupportedFormat { tag, bits }),
    };
    if channels == 0 {
        return Err(WavError::NoChannels);
    }
    if !(MIN_RATE..=MAX_RATE).contains(&rate) {
        return Err(WavError::UnsupportedRate(rate));
    }

    let frame_bytes = encoding.bytes() * usize::from(channels);
    let n_ch = f32::from(channels);
    let mono: Vec<f32> = data
        .chunks_exact(frame_bytes)
        .map(|frame| {
            let sum: f32 = frame
                .chunks_exact(encoding.bytes())
                .map(|s| encoding.decode(s))
                .sum();
            sum / n_ch
        })
        .collect();
    let samples = if rate == TARGET_RATE {
        mono
    } else if rate == TARGET_RATE / 2 {
        upsample_2x(&mono)
    } else {
        resample(&mono, rate, TARGET_RATE)
    };
    Ok(Audio {
        samples,
        source_rate: rate,
        channels,
    })
}

/// Doubles the sample rate by linear interpolation: every input sample is kept and a midpoint
/// is inserted after it (the last sample is repeated). The output has exactly twice as many
/// samples as the input.
///
/// Linear interpolation is enough for the cues magpie reads from 8 kHz phone audio, which
/// carries nothing above 4 kHz anyway; the images it leaves above 4 kHz are small.
pub fn upsample_2x(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len() * 2);
    for (i, &v) in x.iter().enumerate() {
        out.push(v);
        let next = x.get(i + 1).copied().unwrap_or(v);
        out.push(f32::midpoint(v, next));
    }
    out
}

/// Greatest common divisor.
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The Blackman window at `x` in -1..=1 (0 outside).
fn blackman(x: f64) -> f64 {
    if x.abs() >= 1.0 {
        return 0.0;
    }
    let a = std::f64::consts::PI * (x + 1.0);
    0.42 - 0.5 * a.cos() + 0.08 * (2.0 * a).cos()
}

/// The resampling kernel at a distance `tau` (input samples) from the output instant: a
/// windowed sinc with cut-off `fc` (cycles per input sample) and half-width `half` samples.
fn kernel(tau: f64, fc: f64, half: f64) -> f64 {
    let x = 2.0 * fc * tau;
    let sinc = if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    };
    2.0 * fc * sinc * blackman(tau / half)
}

/// The taps of one polyphase branch: kernel values at `frac - j` for `j` in `1 - half ..= half`
/// (`frac` in 0..1), scaled to sum to 1 so a constant signal passes unchanged.
#[allow(
    clippy::cast_precision_loss,
    reason = "tap offsets are a few hundred at most"
)]
fn branch(frac: f64, fc: f64, half: usize, out: &mut [f64]) {
    let h = half as f64;
    let mut sum = 0.0;
    for (slot, j) in out.iter_mut().zip(1 - half.cast_signed()..) {
        let v = kernel(frac - j as f64, fc, h);
        *slot = v;
        sum += v;
    }
    if sum.abs() > 1e-12 {
        for v in out.iter_mut() {
            *v /= sum;
        }
    }
}

/// Converts `x` from `from_hz` to `to_hz` with a band-limited (windowed-sinc) interpolator.
///
/// Output sample `n` is the input interpolated at input time `n * from_hz / to_hz`: the filter
/// is centred (zero phase), so times are kept exactly and the output has
/// `ceil(len * to_hz / from_hz)` samples. The kernel is a sinc with its cut-off at
/// [`RESAMPLE_ROLLOFF`] of the lower Nyquist frequency, under a Blackman window spanning
/// [`RESAMPLE_ZEROS`] zero crossings on each side, so it also low-passes before decimation
/// (about 58 dB of stop-band rejection). The ratio is reduced to `up / down`; each of the `up`
/// fractional positions has its own branch of taps, normalised to unit DC gain, computed once
/// when `up` is at most [`MAX_PHASES`]. Samples outside the input count as zero. Everything runs
/// in `f64` in a fixed order: the same input and rates give the same output on every platform
/// with IEEE arithmetic. Equal rates return a copy; a zero rate returns an empty signal.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "sample indices and phase counts stay far below 2^52; output samples are narrowed \
              to f32 on purpose"
)]
pub fn resample(x: &[f32], from_hz: u32, to_hz: u32) -> Vec<f32> {
    if from_hz == to_hz {
        return x.to_vec();
    }
    if from_hz == 0 || to_hz == 0 || x.is_empty() {
        return Vec::new();
    }
    let g = gcd(u64::from(from_hz), u64::from(to_hz));
    let up = u64::from(to_hz) / g;
    let down = u64::from(from_hz) / g;
    // Cut-off in cycles per INPUT sample.
    let fc = 0.5 * RESAMPLE_ROLLOFF * (f64::from(to_hz) / f64::from(from_hz)).min(1.0);
    let half = (RESAMPLE_ZEROS as f64 / (2.0 * fc)).ceil() as usize;
    let taps = 2 * half;
    let len = x.len() as u64;
    let n_out = (len * up).div_ceil(down);
    let table: Option<Vec<f64>> = (up <= MAX_PHASES as u64).then(|| {
        let mut t = vec![0.0; up as usize * taps];
        for (p, row) in t.chunks_exact_mut(taps).enumerate() {
            branch(p as f64 / up as f64, fc, half, row);
        }
        t
    });
    let mut scratch = vec![0.0; taps];
    let mut out = Vec::with_capacity(n_out as usize);
    for n in 0..n_out {
        let pos = n * down;
        // Tap k reads input sample (pos / up) + 1 + k - half.
        let base = pos / up + 1;
        let phase = pos % up;
        let row: &[f64] = if let Some(t) = &table {
            &t[phase as usize * taps..(phase as usize + 1) * taps]
        } else {
            branch(phase as f64 / up as f64, fc, half, &mut scratch);
            &scratch
        };
        let mut acc = 0.0f64;
        for (k, &c) in row.iter().enumerate() {
            let Some(j) = (base + k as u64).checked_sub(half as u64) else {
                continue;
            };
            if j < len {
                acc += c * f64::from(x[j as usize]);
            }
        }
        out.push(acc as f32);
    }
    out
}
