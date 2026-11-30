//! The WAV reader: round trips through tiny files written here with the standard library only.

#![allow(
    clippy::float_cmp,
    reason = "decoded samples are exact: k / 32768 and small binary fractions"
)]

use std::path::PathBuf;

use magpie_cli::wav::{Audio, TARGET_RATE, WavError, parse_wav, read_wav, upsample_2x};

/// A fresh temporary directory for one test.
fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("magpie-cli-wav-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// The bytes of a WAV file: a `fmt ` chunk, optional extra chunks, then `data`.
fn wav_bytes(tag: u16, channels: u16, rate: u32, bits: u16, extra: &[u8], data: &[u8]) -> Vec<u8> {
    let block = channels * (bits / 8);
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&tag.to_le_bytes());
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&rate.to_le_bytes());
    fmt.extend_from_slice(&(rate * u32::from(block)).to_le_bytes());
    fmt.extend_from_slice(&block.to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());

    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&u32::try_from(fmt.len()).unwrap().to_le_bytes());
    body.extend_from_slice(&fmt);
    body.extend_from_slice(extra);
    body.extend_from_slice(b"data");
    body.extend_from_slice(&u32::try_from(data.len()).unwrap().to_le_bytes());
    body.extend_from_slice(data);

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn pcm16(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn float32(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn write_and_read(tag: &str, bytes: &[u8]) -> Result<Audio, WavError> {
    let dir = temp_dir(tag);
    let path = dir.join("tone.wav");
    std::fs::write(&path, bytes).expect("write wav");
    let result = read_wav(&path);
    let _ = std::fs::remove_dir_all(&dir);
    result
}

#[test]
fn pcm16_mono_round_trip() {
    let bytes = wav_bytes(1, 1, 16_000, 16, &[], &pcm16(&[0, 16_384, -32_768, 32_767]));
    let audio = write_and_read("pcm16", &bytes).expect("read");
    assert_eq!(audio.source_rate, TARGET_RATE);
    assert_eq!(audio.channels, 1);
    assert_eq!(audio.samples, vec![0.0, 0.5, -1.0, 32_767.0 / 32_768.0]);
}

#[test]
fn float_stereo_is_averaged() {
    let data = float32(&[0.5, -0.5, 1.0, 0.0, 0.25, 0.25]);
    let bytes = wav_bytes(3, 2, 16_000, 32, &[], &data);
    let audio = write_and_read("float", &bytes).expect("read");
    assert_eq!(audio.channels, 2);
    assert_eq!(audio.samples, vec![0.0, 0.5, 0.25]);
}

#[test]
fn eight_khz_is_upsampled_to_twice_the_length() {
    let input: Vec<i16> = (0..100).map(|k| k * 100).collect();
    let bytes = wav_bytes(1, 1, 8_000, 16, &[], &pcm16(&input));
    let audio = write_and_read("8k", &bytes).expect("read");
    assert_eq!(audio.source_rate, 8_000);
    assert_eq!(audio.samples.len(), 200);
    // Originals are kept, midpoints inserted.
    assert_eq!(audio.samples[0], 0.0);
    assert_eq!(audio.samples[2], 100.0 / 32_768.0);
    assert!((audio.samples[1] - 50.0 / 32_768.0).abs() < 1e-7);
    assert!((audio.duration_s() - 100.0 / 8_000.0).abs() < 1e-12);
}

#[test]
fn upsample_keeps_samples_and_inserts_midpoints() {
    assert_eq!(
        upsample_2x(&[0.0, 1.0, 0.0]),
        vec![0.0, 0.5, 1.0, 0.5, 0.0, 0.0]
    );
    assert_eq!(upsample_2x(&[]), Vec::<f32>::new());
}

#[test]
fn unknown_chunks_with_odd_size_are_skipped() {
    // A 3-byte chunk is followed by one pad byte.
    let extra = [b'L', b'I', b'S', b'T', 3, 0, 0, 0, 1, 2, 3, 0];
    let bytes = wav_bytes(1, 1, 16_000, 16, &extra, &pcm16(&[16_384]));
    let audio = parse_wav(&bytes).expect("parse");
    assert_eq!(audio.samples, vec![0.5]);
}

#[test]
fn other_rates_and_formats_are_errors() {
    let rate = wav_bytes(1, 1, 22_050, 16, &[], &pcm16(&[0, 0]));
    assert!(matches!(
        parse_wav(&rate),
        Err(WavError::UnsupportedRate(22_050))
    ));
    let bits = wav_bytes(1, 1, 16_000, 8, &[], &[0, 0]);
    assert!(matches!(
        parse_wav(&bits),
        Err(WavError::UnsupportedFormat { tag: 1, bits: 8 })
    ));
    assert!(matches!(
        parse_wav(b"not a wave file"),
        Err(WavError::NotWave)
    ));
}

#[test]
fn truncated_data_is_read_to_the_end() {
    let mut bytes = wav_bytes(1, 1, 16_000, 16, &[], &pcm16(&[16_384, 16_384, 16_384]));
    // Cut the last sample in half: the partial frame is dropped.
    bytes.truncate(bytes.len() - 1);
    let audio = parse_wav(&bytes).expect("parse");
    assert_eq!(audio.samples, vec![0.5, 0.5]);
}
