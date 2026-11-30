//! Prosody front end: synthetic signals only, generated here (sines, harmonic series, seeded
//! noise, silence). No recorded audio.

// Synthetic signal generation: sample indices and counts (all small) are cast to floats and
// back, f64 phases are narrowed to f32 samples, and determinism is checked with exact
// comparisons. Single-letter names follow the signal notation.
#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use magpie::baseline::{Baseline, BaselineConfig, SpeakerBaseline};
use magpie::frame::{FrameConfig, FrameFeatures, Framer, Prosody, ProsodyConfig, SAMPLE_RATE};
use magpie::pitch::st_to_hz;
use magpie::spectrum::Fft;

const SR: f64 = SAMPLE_RATE as f64;

fn sine(hz: f64, secs: f64, amp: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    (0..n)
        .map(|i| (amp * (2.0 * std::f64::consts::PI * hz * i as f64 / SR).sin()) as f32)
        .collect()
}

/// Harmonic series on `f0` up to 8 kHz with amplitudes `h^-power`, peak scaled to 0.5.
fn harmonic(f0: f64, power: f64, secs: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    let mut x: Vec<f64> = vec![0.0; n];
    let mut h = 1;
    while f64::from(h) * f0 < SR / 2.0 {
        let a = f64::from(h).powf(-power);
        let w = 2.0 * std::f64::consts::PI * f0 * f64::from(h) / SR;
        for (i, v) in x.iter_mut().enumerate() {
            *v += a * (w * i as f64).sin();
        }
        h += 1;
    }
    let peak = x.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-9);
    x.iter().map(|v| (0.5 * v / peak) as f32).collect()
}

/// Seeded uniform noise in -amp..amp.
fn noise(secs: f64, amp: f32, seed: u64) -> Vec<f32> {
    lcg_uniform((secs * SR).round() as usize, amp, seed)
}

/// `n` seeded uniform values in -amp..amp (a 64-bit LCG, top 24 bits).
fn lcg_uniform(n: usize, amp: f32, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            amp * (2.0 * u - 1.0)
        })
        .collect()
}

fn run(x: &[f32]) -> Vec<FrameFeatures> {
    Prosody::new(ProsodyConfig::default()).push_vec(x)
}

fn mean(v: impl Iterator<Item = f32>) -> f64 {
    let (mut s, mut n) = (0f64, 0usize);
    for x in v {
        s += f64::from(x);
        n += 1;
    }
    s / n.max(1) as f64
}

#[test]
fn sine_f0_within_two_percent() {
    for hz in [150.0, 220.0] {
        let frames = run(&sine(hz, 1.0, 0.5));
        assert!(frames.len() > 80, "{} frames", frames.len());
        for f in frames.iter().skip(2) {
            assert!(f.voiced, "{hz} Hz frame {} unvoiced: {f:?}", f.index);
            assert!(f.voicing_p > 0.9, "{hz} Hz voicing_p {}", f.voicing_p);
            let st = f.f0_st.expect("voiced frames carry f0");
            let est = f64::from(st_to_hz(st));
            assert!(
                (est - hz).abs() / hz < 0.02,
                "{hz} Hz estimated {est} Hz at frame {}",
                f.index
            );
        }
    }
}

#[test]
fn sine_has_near_zero_jitter() {
    let mut p = Prosody::new(ProsodyConfig::default());
    p.push(&sine(150.0, 1.0, 0.5), |_| {});
    let j = p.voice_stats().jitter.expect("voiced runs give jitter");
    assert!(j < 0.01, "jitter {j}");
    let s = p.voice_stats().shimmer.expect("voiced runs give shimmer");
    // Frame RMS of a sine wobbles slightly with the phase (3.75 periods per frame).
    assert!(s < 0.05, "shimmer {s}");
}

#[test]
fn white_noise_is_unvoiced() {
    let frames = run(&noise(2.0, 0.3, 7));
    let voiced = frames.iter().filter(|f| f.voiced).count();
    assert!(
        voiced * 100 <= frames.len(),
        "{voiced} of {} noise frames voiced",
        frames.len()
    );
    assert!(frames.iter().all(|f| f.cpps.is_none() || f.voiced));
    // White noise is spectrally flat inside the band.
    let flat = mean(frames.iter().map(|f| f.flatness));
    assert!(flat > 0.3, "flatness {flat}");
}

#[test]
fn silence_is_very_low_and_a_pause() {
    let mut p = Prosody::new(ProsodyConfig::default());
    let frames = p.push_vec(&vec![0.0f32; SAMPLE_RATE as usize]);
    assert!(frames.len() > 80);
    for f in &frames {
        assert!(f.db < -100.0, "db {}", f.db);
        assert!(!f.voiced);
        assert!(f.f0_st.is_none() && f.cpps.is_none());
    }
    // A pause is confirmed after 150 ms (15 frames) and lasts to the end.
    assert!(!frames[0].pause);
    assert!(frames[20..].iter().all(|f| f.pause));
    let stats = p.voice_stats();
    assert_eq!(stats.pauses, 1);
    assert!(stats.pause_ratio.expect("frames were seen") > 0.95);
}

#[test]
fn speech_like_bursts_are_not_pauses_but_gaps_are() {
    // 400 ms of a harmonic tone, 400 ms of silence, twice: two pauses.
    let tone = harmonic(180.0, 1.0, 0.4);
    let mut x = Vec::new();
    for _ in 0..2 {
        x.extend_from_slice(&tone);
        x.extend(std::iter::repeat_n(0.0f32, 6400));
    }
    let mut p = Prosody::new(ProsodyConfig::default());
    let frames = p.push_vec(&x);
    assert!(frames.iter().any(|f| f.voiced && !f.pause));
    assert_eq!(p.voice_stats().pauses, 2);
}

fn avg(v: &[FrameFeatures], g: fn(&FrameFeatures) -> f32) -> f64 {
    mean(v.iter().map(g))
}

#[test]
fn steeper_rolloff_gives_more_negative_tilt_and_higher_alpha() {
    let steep = run(&harmonic(200.0, 2.0, 0.6));
    let flat = run(&harmonic(200.0, 0.5, 0.6));
    let m = avg;
    let (t_s, t_f) = (
        m(&steep, |f: &FrameFeatures| f.tilt),
        m(&flat, |f: &FrameFeatures| f.tilt),
    );
    let (a_s, a_f) = (
        m(&steep, |f: &FrameFeatures| f.alpha),
        m(&flat, |f: &FrameFeatures| f.alpha),
    );
    let (h_s, h_f) = (
        m(&steep, |f: &FrameFeatures| f.hammarberg),
        m(&flat, |f: &FrameFeatures| f.hammarberg),
    );
    let (r_s, r_f) = (
        m(&steep, |f: &FrameFeatures| f.hf_ratio),
        m(&flat, |f: &FrameFeatures| f.hf_ratio),
    );
    let (c_s, c_f) = (
        m(&steep, |f: &FrameFeatures| f.centroid),
        m(&flat, |f: &FrameFeatures| f.centroid),
    );
    assert!(t_s < t_f, "tilt steep {t_s} flat {t_f}");
    assert!(a_s > a_f, "alpha steep {a_s} flat {a_f}");
    assert!(h_s > h_f, "hammarberg steep {h_s} flat {h_f}");
    assert!(r_s < r_f, "hf_ratio steep {r_s} flat {r_f}");
    assert!(c_s < c_f, "centroid steep {c_s} flat {c_f}");
    // Both are periodic: voiced, with a CPPS.
    assert!(steep.iter().skip(2).all(|f| f.voiced && f.cpps.is_some()));
}

#[test]
fn harmonic_voice_has_higher_cpps_than_noisy_voice() {
    let clean = harmonic(200.0, 1.0, 0.8);
    let hiss = noise(0.8, 0.12, 3);
    let noisy: Vec<f32> = clean.iter().zip(&hiss).map(|(a, b)| a + b).collect();
    let c = mean(run(&clean).iter().skip(10).filter_map(|f| f.cpps));
    let n = mean(run(&noisy).iter().skip(10).filter_map(|f| f.cpps));
    assert!(c > n, "cpps clean {c} noisy {n}");
}

#[test]
fn streaming_chunks_give_identical_features() {
    let mut x = harmonic(170.0, 1.2, 0.7);
    x.extend(noise(0.3, 0.05, 11));
    x.extend(sine(240.0, 0.5, 0.3));
    let whole = format!("{:?}", run(&x));
    for chunk in [1usize, 160, 1000] {
        let mut p = Prosody::new(ProsodyConfig::default());
        let mut out = Vec::new();
        for c in x.chunks(chunk) {
            p.push(c, |f| out.push(*f));
        }
        assert_eq!(format!("{out:?}"), whole, "chunk {chunk}");
    }
}

#[test]
fn frame_times_advance_by_ten_ms() {
    let p = Prosody::new(ProsodyConfig::default());
    let latency = p.latency_ms();
    let frames = run(&sine(200.0, 0.5, 0.2));
    for (k, f) in frames.iter().enumerate() {
        assert_eq!(f.index, k as u64);
        assert_eq!(
            f.t_ms,
            (k as u64 * 160 + p.span_len() as u64 / 2) * 1000 / 16_000
        );
    }
    assert!((20..=30).contains(&latency), "latency {latency}");
}

#[test]
fn framer_counts_and_contents() {
    let x: Vec<f32> = (0..16_000).map(|i| i as f32).collect();
    let mut fr = Framer::new(FrameConfig::default());
    let mut firsts = Vec::new();
    for c in x.chunks(37) {
        fr.push(c, |k, frame| {
            assert_eq!(frame.len(), 400);
            assert_eq!(frame[0], (k * 160) as f32);
            assert_eq!(frame[399], (k * 160 + 399) as f32);
            firsts.push(frame[0]);
        });
    }
    assert_eq!(firsts.len(), 1 + (16_000 - 400) / 160);
    assert_eq!(fr.frames(), firsts.len() as u64);
}

#[test]
fn fft_of_a_bin_centred_sine_peaks_at_its_bin() {
    let mut fft = Fft::new(1024);
    let x: Vec<f32> = (0..1024)
        .map(|i| (2.0 * std::f64::consts::PI * 64.0 * f64::from(i) / 1024.0).cos() as f32)
        .collect();
    fft.forward_real(&x);
    let mut p = vec![0f32; 513];
    fft.power_into(&mut p);
    let (best, _) = p
        .iter()
        .enumerate()
        .fold((0, 0f32), |b, (k, &v)| if v > b.1 { (k, v) } else { b });
    assert_eq!(best, 64);
    assert!((fft.re()[64] - 512.0).abs() < 0.5, "re {}", fft.re()[64]);
}

fn cfg(warmup: u32) -> BaselineConfig {
    BaselineConfig {
        lo: 0.0,
        hi: 20.0,
        bin_width: 0.05,
        warmup,
        mad_floor: 0.01,
        halve_at: 1_000_000,
    }
}

/// Seeded values uniform in 4..6 (median 5, MAD 0.5).
fn uniform_4_6(n: usize, seed: u64) -> Vec<f32> {
    lcg_uniform(n, 1.0, seed).iter().map(|u| 5.0 + u).collect()
}

#[test]
fn baseline_converges_to_median_and_ignores_outliers() {
    let mut b = Baseline::new(cfg(100));
    let values = uniform_4_6(10_000, 5);
    for (i, &v) in values.iter().enumerate() {
        // One value in twenty is a wild outlier (far above the range).
        let v = if i % 20 == 0 { 1000.0 } else { v };
        assert!(b.push(v));
    }
    let med = b.median().expect("values were pushed");
    let mad = b.mad().expect("values were pushed");
    // 5 % outliers move the 50 % point of a uniform 4..6 to about 5.05; the mean would be 55.
    assert!((med - 5.0).abs() < 0.15, "median {med}");
    assert!(mad > 0.4 && mad < 0.7, "mad {mad}");
    assert!(b.z(med).expect("warm").abs() < 0.05);
    assert!(b.z(1000.0).expect("warm") > 10.0);
    let d = b.diff(6.0).expect("warm");
    assert!((d - (6.0 - med)).abs() < 1e-4);
}

#[test]
fn baseline_reports_nothing_during_warm_up() {
    let mut b = Baseline::new(cfg(100));
    for v in uniform_4_6(99, 9) {
        b.push(v);
        assert!(b.z(5.0).is_none() && b.diff(5.0).is_none());
    }
    assert!(!b.is_warm());
    b.push(5.0);
    assert!(b.is_warm());
    assert!(b.z(5.0).is_some());
}

#[test]
fn freeze_stops_updates() {
    let mut b = Baseline::new(cfg(10));
    for v in uniform_4_6(2000, 2) {
        b.push(v);
    }
    let before = (b.median(), b.mad(), b.updates());
    b.freeze();
    for _ in 0..5000 {
        assert!(!b.push(15.0));
    }
    assert_eq!((b.median(), b.mad(), b.updates()), before);
    // A deviation is still reported while frozen.
    assert!(b.diff(15.0).expect("warm") > 9.0);
    b.unfreeze();
    for _ in 0..5000 {
        assert!(b.push(15.0));
    }
    assert!(b.median().expect("values") > 10.0);
}

#[test]
fn baseline_memory_is_bounded() {
    let mut b = Baseline::new(BaselineConfig::SEMITONES);
    let m0 = b.memory_bytes();
    for v in uniform_4_6(50_000, 4) {
        b.push(v);
    }
    assert_eq!(b.memory_bytes(), m0);
    assert!(m0 < 4096, "{m0} bytes");
}

#[test]
fn speaker_baseline_warms_on_voiced_frames_only() {
    let mut sb = SpeakerBaseline::new(50);
    for f in run(&vec![0.0f32; 16_000]) {
        sb.update(&f);
    }
    assert!(!sb.is_warm());
    let voice = run(&sine(150.0, 1.0, 0.5));
    for f in &voice {
        sb.update(f);
    }
    assert!(sb.is_warm());
    let last = voice.last().expect("frames");
    let d = sb.deviations(last).f0_st.expect("warm and voiced");
    assert!(d.abs() < 0.3, "f0 deviation {d} st");
    // An octave up is +12 st.
    let high = run(&sine(300.0, 0.3, 0.5));
    let f = high.last().expect("frames");
    let d = sb.deviations(f).f0_st.expect("voiced");
    assert!((d - 12.0).abs() < 0.5, "octave deviation {d} st");
}
