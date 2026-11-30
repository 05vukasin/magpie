//! A small WAV reader: 16-bit PCM or 32-bit float, any number of channels (averaged to mono),
//! at 16 kHz or 8 kHz (upsampled to 16 kHz). Nothing else is accepted: other formats and rates
//! are an error, never a silent guess.

use std::fmt;
use std::path::Path;

/// The sample rate the engine expects, in Hz.
pub const TARGET_RATE: u32 = 16_000;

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
    /// The sample rate is neither 16 kHz nor 8 kHz.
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
                "unsupported sample rate {rate} Hz: use 16000 or 8000 Hz \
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
    if rate != TARGET_RATE && rate != TARGET_RATE / 2 {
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
    } else {
        upsample_2x(&mono)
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
