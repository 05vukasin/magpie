//! The WAV reader: round trips through tiny files written here with the standard library only.

#![allow(
    clippy::float_cmp,
    reason = "decoded samples are exact: k / 32768 and small binary fractions"
)]

use std::path::PathBuf;

use magpie_cli::wav::{
    Audio, MAX_RATE, MIN_RATE, TARGET_RATE, WavError, parse_wav, read_wav, resample, upsample_2x,
};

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
    let rate = wav_bytes(1, 1, MIN_RATE - 1, 16, &[], &pcm16(&[0, 0]));
    assert!(matches!(
        parse_wav(&rate),
        Err(WavError::UnsupportedRate(r)) if r == MIN_RATE - 1
    ));
    let rate = wav_bytes(1, 1, MAX_RATE + 1, 16, &[], &pcm16(&[0, 0]));
    assert!(matches!(
        parse_wav(&rate),
        Err(WavError::UnsupportedRate(r)) if r == MAX_RATE + 1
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

/// A sine of `hz` at `rate`, `n` samples, amplitude `amp`.
fn sine(hz: f64, rate: u32, n: usize, amp: f64) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let t = f64::from(u32::try_from(i).unwrap()) / f64::from(rate);
            #[allow(clippy::cast_possible_truncation, reason = "test signal")]
            let v = (amp * (std::f64::consts::TAU * hz * t).sin()) as f32;
            v
        })
        .collect()
}

/// RMS of the middle of a signal (the edges see the zero padding).
fn mid_rms(x: &[f32]) -> f64 {
    let a = x.len() / 4;
    let b = x.len() - a;
    let sum: f64 = x[a..b].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    (sum / f64::from(u32::try_from(b - a).unwrap())).sqrt()
}

#[test]
fn resample_lengths_follow_the_ratio() {
    for &(from, n) in &[
        (44_100u32, 44_100usize),
        (48_000, 4_801),
        (22_050, 1),
        (11_025, 7),
    ] {
        let out = resample(&vec![0.25; n], from, TARGET_RATE);
        let want = (u64::try_from(n).unwrap() * u64::from(TARGET_RATE)).div_ceil(u64::from(from));
        assert_eq!(
            u64::try_from(out.len()).unwrap(),
            want,
            "{from} Hz, {n} samples"
        );
    }
    assert_eq!(resample(&[1.0, 2.0], 16_000, 16_000), vec![1.0, 2.0]);
    assert_eq!(resample(&[], 44_100, 16_000), Vec::<f32>::new());
    assert_eq!(resample(&[1.0], 0, 16_000), Vec::<f32>::new());
}

#[test]
fn resample_keeps_a_constant_and_its_timing() {
    // Unit DC gain on every branch: a constant passes unchanged away from the edges.
    let out = resample(&vec![0.5; 48_000], 48_000, TARGET_RATE);
    for &v in &out[200..out.len() - 200] {
        assert!((v - 0.5).abs() < 1e-5, "{v}");
    }
    // A single step stays centred: output sample n is input time n * 3 at 48 kHz.
    let mut step = vec![0.0f32; 4_800];
    step[2_400..].fill(1.0);
    let out = resample(&step, 48_000, TARGET_RATE);
    assert!((out[800] - 0.5).abs() < 0.2, "{}", out[800]);
    assert!(out[790] < 0.1 && out[810] > 0.9);
}

#[test]
fn resample_passes_speech_band_tones_and_rejects_aliases() {
    for &from in &[22_050u32, 44_100, 48_000] {
        let n = usize::try_from(from).unwrap();
        // 1 kHz and 6 kHz pass with their level (amplitude 0.5: RMS 0.354).
        for &hz in &[1_000.0, 6_000.0] {
            let out = resample(&sine(hz, from, n, 0.5), from, TARGET_RATE);
            let rms = mid_rms(&out);
            assert!(
                (rms - 0.5 / 2f64.sqrt()).abs() < 0.01,
                "{from} Hz in, {hz} Hz: {rms}"
            );
            // And stay at their frequency: correlate with the expected tone at 16 kHz.
            let want = sine(hz, TARGET_RATE, out.len(), 0.5);
            let a = out.len() / 4;
            let dot: f64 = out[a..out.len() - a]
                .iter()
                .zip(&want[a..out.len() - a])
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            let norm = f64::from(u32::try_from(out.len() - 2 * a).unwrap()) * 0.125;
            assert!(
                (dot / norm - 1.0).abs() < 0.02,
                "{from} Hz in, {hz} Hz: corr {}",
                dot / norm
            );
        }
        // A tone above 8 kHz would alias into the band: it must be at least 50 dB down.
        if from > 20_000 {
            let out = resample(&sine(10_000.0, from, n, 0.5), from, TARGET_RATE);
            let rms = mid_rms(&out);
            assert!(
                rms < 0.354 * 10f64.powf(-50.0 / 20.0),
                "{from} Hz in, 10 kHz: {rms}"
            );
        }
    }
}

#[test]
fn resample_is_deterministic_and_reads_through_parse_wav() {
    let x = sine(440.0, 44_100, 4_410, 0.3);
    assert_eq!(
        resample(&x, 44_100, TARGET_RATE),
        resample(&x, 44_100, TARGET_RATE)
    );
    let pcm: Vec<i16> = x
        .iter()
        .map(|&v| {
            #[allow(clippy::cast_possible_truncation, reason = "test signal in range")]
            let s = (v * 32_768.0).round() as i16;
            s
        })
        .collect();
    let audio = parse_wav(&wav_bytes(1, 1, 44_100, 16, &[], &pcm16(&pcm))).expect("parse");
    assert_eq!(audio.source_rate, 44_100);
    assert_eq!(audio.samples.len(), 1_600);
    let direct: Vec<f32> = pcm.iter().map(|&s| f32::from(s) / 32_768.0).collect();
    assert_eq!(audio.samples, resample(&direct, 44_100, TARGET_RATE));
}

#[test]
fn resample_upsamples_odd_rates_too() {
    // 11.025 kHz to 16 kHz (up 640, down 441: a table of 640 branches).
    let out = resample(&sine(1_000.0, 11_025, 11_025, 0.5), 11_025, TARGET_RATE);
    assert!((mid_rms(&out) - 0.5 / 2f64.sqrt()).abs() < 0.01);
    // A rate pair with more branches than the table holds takes the slow path, same result
    // shape: 16 001 Hz to 16 kHz has 16 000 branches.
    let x = sine(500.0, 16_001, 16_001, 0.5);
    let out = resample(&x, 16_001, TARGET_RATE);
    assert_eq!(out.len(), 16_000);
    assert!((mid_rms(&out) - 0.5 / 2f64.sqrt()).abs() < 0.01);
}
