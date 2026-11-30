//! Envelope modulation: synthetic signals only, generated here (tones, amplitude-modulated
//! tones, harmonic pulse trains, seeded noise bursts, silence). No recorded audio.

// Synthetic signal generation: sample indices and counts (all small) are cast to floats and
// back, f64 phases are narrowed to f32 samples, and determinism is checked with exact
// comparisons.
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use magpie::frame::{Prosody, ProsodyConfig, SAMPLE_RATE};
use magpie::modulation::{DEFAULT_SPAN, ModFeatures, ModulationAnalyzer, ModulationConfig};
use std::f64::consts::PI;

const SR: f64 = SAMPLE_RATE as f64;

/// A `fc` Hz tone, amplitude-modulated at `fm` Hz with depth `depth` (0 = steady), peak 0.5.
fn am_tone(fc: f64, fm: f64, depth: f64, secs: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / SR;
            let env = (1.0 + depth * (2.0 * PI * fm * t).cos()) / (1.0 + depth);
            (0.5 * env * (2.0 * PI * fc * t).sin()) as f32
        })
        .collect()
}

/// A voice-like pulse train: cosine harmonics of `f0` up to 3.4 kHz with amplitudes `1 / h`.
fn pulse_train(f0: f64, secs: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    let harmonics = (3400.0 / f0) as u32;
    (0..n)
        .map(|i| {
            let t = i as f64 / SR;
            let sum: f64 = (1..=harmonics)
                .map(|h| (2.0 * PI * f0 * f64::from(h) * t).cos() / f64::from(h))
                .sum();
            (0.1 * sum) as f32
        })
        .collect()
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

/// Noise bursts: `on_secs` of seeded noise at the start of every period of `1 / rate_hz`,
/// digital silence in between.
fn noise_bursts(rate_hz: f64, on_secs: f64, secs: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    let period = SR / rate_hz;
    let on = on_secs * SR;
    let noise = lcg_uniform(n, 0.3, 7);
    noise
        .iter()
        .enumerate()
        .map(|(i, &v)| if (i as f64) % period < on { v } else { 0.0 })
        .collect()
}

fn run(samples: &[f32], f0: Option<f32>) -> Vec<ModFeatures> {
    ModulationAnalyzer::default().push_vec(samples, |_| f0)
}

fn last(hops: &[ModFeatures]) -> ModFeatures {
    *hops.last().expect("at least one hop")
}

fn assert_finite(f: &ModFeatures) {
    let values = [
        f.roughness,
        f.roughness_db,
        f.syll_hz.unwrap_or(0.0),
        f.syll_strength,
        f.syll_regularity.unwrap_or(0.0),
        f.breath_hz.unwrap_or(0.0),
        f.breath_strength,
        f.burst_mean_ms,
    ];
    assert!(
        values.iter().all(|v| v.is_finite()),
        "non-finite feature in {f:?}"
    );
}

#[test]
fn amplitude_modulation_at_70_hz_is_rough() {
    let hops = run(&am_tone(300.0, 70.0, 0.8, 1.0), None);
    for f in &hops[20..] {
        let (r, db) = (f.roughness, f.roughness_db);
        assert!(r > 0.8, "roughness {r}");
        assert!(db > 6.0, "roughness_db {db}");
    }
}

#[test]
fn steady_carrier_is_smooth() {
    let hops = run(&am_tone(300.0, 0.0, 0.0, 1.0), None);
    for f in &hops[20..] {
        let r = f.roughness;
        assert!(r < 0.1, "roughness {r}");
    }
}

#[test]
fn low_voice_is_not_rough_when_its_f0_is_known() {
    let x = pulse_train(100.0, 1.0);
    let blind = last(&run(&x, None)).roughness;
    let informed = last(&run(&x, Some(100.0))).roughness;
    // Without f0 the 100 Hz beating of the harmonics reads as roughness ...
    assert!(blind > 0.4, "without f0: {blind}");
    // ... with f0 supplied it is periodicity and is excluded.
    assert!(informed < 0.1, "with f0: {informed}");
    // An f0 outside the roughness band changes nothing for a smooth tone.
    let tone = last(&run(&am_tone(300.0, 0.0, 0.0, 1.0), Some(300.0))).roughness;
    assert!(tone < 0.1, "tone with f0: {tone}");
}

#[test]
fn bursts_at_5_hz_are_a_regular_syllable_train() {
    let f = last(&run(&noise_bursts(5.0, 0.1, 3.0), None));
    let hz = f.syll_hz.expect("syllable rate");
    assert!((4.5..=5.5).contains(&hz), "syll_hz {hz}");
    let strength = f.syll_strength;
    assert!(strength > 0.7, "syll_strength {strength}");
    let cv = f.syll_regularity.expect("regularity");
    assert!(cv < 0.15, "syll_regularity {cv}");
}

#[test]
fn bursts_at_0_8_hz_are_breathing_paced() {
    let hops = run(&noise_bursts(0.8, 0.6, 8.0), None);
    let f = last(&hops);
    let hz = f.breath_hz.expect("breathing rate");
    assert!((0.65..=0.95).contains(&hz), "breath_hz {hz}");
    let strength = f.breath_strength;
    assert!(strength > 0.6, "breath_strength {strength}");
    let syll = f.syll_strength;
    assert!(syll < 0.35, "syll_strength {syll}");
    let bursts = f.bursts_4s;
    assert!((2..=4).contains(&bursts), "bursts_4s {bursts}");
    let mean = f.burst_mean_ms;
    assert!((450.0..=800.0).contains(&mean), "burst_mean_ms {mean}");
}

#[test]
fn steady_sound_has_no_bursts() {
    let f = last(&run(&am_tone(300.0, 0.0, 0.0, 5.0), None));
    assert_eq!(f.bursts_4s, 0);
    assert_eq!(f.burst_mean_ms, 0.0);
}

#[test]
fn silence_gives_zeros() {
    let hops = run(&vec![0.0; (6.0 * SR) as usize], Some(120.0));
    assert!(hops.len() > 500);
    for f in &hops {
        assert_finite(f);
        let expected = ModFeatures {
            index: f.index,
            t_ms: f.t_ms,
            ..ModFeatures::default()
        };
        assert_eq!(*f, expected);
    }
}

#[test]
fn non_finite_samples_never_give_nan() {
    let mut x = noise_bursts(5.0, 0.1, 5.0);
    for (i, v) in x.iter_mut().enumerate().step_by(997) {
        *v = match i % 3 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        };
    }
    let hops = ModulationAnalyzer::default().push_vec(&x, |k| Some(80.0 + (k % 50) as f32));
    hops.iter().for_each(assert_finite);
}

/// A mixed signal: noise bursts, then a rough tone, then a pulse train, then silence.
fn mixed() -> Vec<f32> {
    let mut x = noise_bursts(4.0, 0.12, 2.5);
    x.extend(am_tone(500.0, 60.0, 0.7, 1.0));
    x.extend(pulse_train(120.0, 1.0));
    x.resize(x.len() + (1.5 * SR) as usize, 0.0);
    x
}

/// The f0 input used by the chunking tests: voiced on even hops only.
fn f0_of(index: u64) -> Option<f32> {
    if index.is_multiple_of(2) {
        Some(120.0)
    } else {
        None
    }
}

#[test]
fn chunk_size_does_not_change_the_result() {
    let x = mixed();
    let whole = ModulationAnalyzer::default().push_vec(&x, f0_of);
    assert_eq!(whole.len(), (x.len() - DEFAULT_SPAN) / 160 + 1);
    for chunk in [1usize, 160, 1000] {
        let mut a = ModulationAnalyzer::default();
        let mut hops = Vec::new();
        for part in x.chunks(chunk) {
            a.push(part, f0_of, |f| hops.push(*f));
        }
        assert_eq!(hops, whole, "chunk size {chunk}");
    }
}

#[test]
fn deterministic() {
    let x = mixed();
    let a = ModulationAnalyzer::default().push_vec(&x, f0_of);
    let b = ModulationAnalyzer::default().push_vec(&x, f0_of);
    assert_eq!(a, b);
    for (k, f) in a.iter().enumerate() {
        assert_eq!(f.index, k as u64);
    }
}

#[test]
fn hops_join_the_prosody_frames_by_index() {
    let mut prosody = Prosody::new(ProsodyConfig::default());
    let analyzer = ModulationAnalyzer::new(ModulationConfig::DEFAULT);
    assert_eq!(prosody.span_len(), DEFAULT_SPAN);
    assert_eq!(analyzer.span_len(), DEFAULT_SPAN);
    assert_eq!(analyzer.latency_ms(), prosody.latency_ms());

    let x = am_tone(300.0, 70.0, 0.5, 0.7);
    let frames = prosody.push_vec(&x);
    let hops = run(&x, None);
    assert_eq!(frames.len(), hops.len());
    for (frame, hop) in frames.iter().zip(&hops) {
        assert_eq!(frame.index, hop.index);
        assert_eq!(frame.t_ms, hop.t_ms);
    }
}

#[test]
fn out_of_range_settings_never_panic() {
    let cfg = ModulationConfig {
        span_len: 0,
        band_lo_hz: f32::NAN,
        band_hi_hz: -5.0,
        env_lpf_hz: 1e9,
        rough_window_ms: 0,
        rough_lo_hz: 1e6,
        rough_hi_hz: 0.0,
        rough_total_lo_hz: f32::INFINITY,
        syll_window_ms: 0,
        syll_lo_hz: 0.0,
        syll_hi_hz: 0.0,
        breath_window_ms: u32::MAX,
        breath_block_ms: 0,
        breath_lo_hz: 100.0,
        breath_hi_hz: f32::NAN,
        burst_min_ms: 0,
        silence_db: f32::NEG_INFINITY,
        ..ModulationConfig::DEFAULT
    };
    let mut a = ModulationAnalyzer::new(cfg);
    let hops = a.push_vec(&noise_bursts(5.0, 0.1, 1.0), |_| Some(f32::NAN));
    assert_ne!(hops.len(), 0);
    hops.iter().for_each(assert_finite);
}
