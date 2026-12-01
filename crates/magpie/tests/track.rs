//! Trackers: the reference tests with the same numbers, plus edge cases (long silence, weight
//! zero, determinism, invalid input).

// Exact comparisons on purpose (reference numbers, determinism); short single-letter names
// follow the tracker notation; step counts are small, so the casts are exact.
#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::cast_precision_loss
)]

use magpie::track::{Beta, BetaConfig, Dirichlet, DirichletConfig, Kalman, KalmanConfig};
use magpie::{EMOTION_LABELS, EmotionTracker};

fn kalman(q: f32, r: f32) -> Kalman {
    Kalman::new(KalmanConfig { q, r })
}

// ---------------------------------------------------------------- reference tests

#[test]
fn kalman_smooths_noise_and_keeps_value_in_silence() {
    let mut k = kalman(0.01, 0.04);
    for z in [0.6f32, 0.8, 0.5, 0.7, 0.6, 0.75] {
        k.predict(0.5);
        k.update(z, 1.0);
    }
    let x = k.value().expect("measured");
    let sd = k.std().expect("measured");
    assert!(0.6 < x && x < 0.72, "x = {x}");
    for _ in 0..20 {
        // 10 s of silence: no measurement
        k.predict(0.5);
    }
    assert_eq!(k.value(), Some(x), "no jump");
    assert!(k.std().expect("measured") > sd, "but less certain");
}

#[test]
fn kalman_weights_partial_speech_less() {
    let mut a = kalman(0.01, 0.04);
    let mut b = kalman(0.01, 0.04);
    for k in [&mut a, &mut b] {
        k.update(0.2, 1.0);
    }
    a.update(0.8, 1.0);
    b.update(0.8, 0.2);
    assert!(a.value().unwrap() > b.value().unwrap());
}

#[test]
fn dirichlet_blend_moves_smoothly_and_keeps_mean_in_silence() {
    // labels: [calm, fear]
    const FEAR: usize = 1;
    let mut d = Dirichlet::<2>::new(DirichletConfig {
        prior: 0.3,
        strength: 3.0,
        tau: 4.0,
    });
    for _ in 0..4 {
        d.predict(0.5);
        d.update(&[0.9, 0.1], 1.0);
    }
    d.predict(0.5);
    d.update(&[0.0, 1.0], 1.0); // one fearful window does not flip the mix
    let m = d.mean();
    assert!(0.3 < m[FEAR] && m[FEAR] < 0.6, "fear = {}", m[FEAR]);
    let before = d.mean();
    let sd = d.std()[FEAR];
    d.predict(10.0);
    assert!((d.mean()[FEAR] - before[FEAR]).abs() < 1e-9);
    assert!(d.std()[FEAR] > sd);
}

#[test]
fn beta_crying_fades_after_it_stops() {
    let mut b = Beta::default();
    for _ in 0..3 {
        b.update(1.0, 1.0);
    }
    let high = b.p();
    assert!(high > 0.6, "high = {high}");
    b.predict(20.0);
    assert!(b.p() < 0.2, "p = {}", b.p());
}

// ---------------------------------------------------------------- defaults

#[test]
fn defaults_match_the_reference() {
    let d = DirichletConfig::default();
    assert_eq!((d.prior, d.strength, d.tau), (0.03, 3.0, 4.0));
    let b = BetaConfig::default();
    assert_eq!(
        (b.prior_yes, b.prior_no, b.strength, b.tau),
        (0.1, 1.9, 2.0, 6.0)
    );
    let e = EmotionTracker::default();
    assert_eq!(e.alpha(), &[0.03; 9]);
    assert_eq!(EMOTION_LABELS.len(), 9);
    assert!(!e.seen());
    // prior 0.1 / (0.1 + 1.9)
    assert!((Beta::default().p() - 0.05).abs() < 1e-6);
}

#[test]
fn kalman_has_no_value_before_the_first_measurement() {
    let mut k = Kalman::default();
    k.predict(5.0);
    assert_eq!(k.value(), None);
    assert_eq!(k.std(), None);
    k.update(0.4, 0.5);
    assert_eq!(k.value(), Some(0.4));
    // the first measurement has variance r / w
    let r = KalmanConfig::DEFAULT.r;
    assert!((k.variance() - r / 0.5).abs() < 1e-7);
}

#[test]
fn step_is_predict_then_update() {
    let mut a = kalman(0.01, 0.04);
    let mut b = a;
    a.update(0.3, 1.0);
    b.update(0.3, 1.0);
    a.step(0.5, Some(0.7), 0.6);
    b.predict(0.5);
    b.update(0.7, 0.6);
    assert_eq!(a, b);
    a.step(0.5, None, 1.0);
    b.predict(0.5);
    assert_eq!(a, b);

    let mut d = EmotionTracker::default();
    let mut e = d;
    let p = [0.1f32, 0.0, 0.5, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0];
    d.step(0.5, Some(&p), 1.0);
    e.predict(0.5);
    e.update(&p, 1.0);
    assert_eq!(d, e);

    let mut x = Beta::default();
    let mut y = x;
    x.step(0.5, Some(0.8), 0.5);
    y.predict(0.5);
    y.update(0.8, 0.5);
    assert_eq!(x, y);
}

// ---------------------------------------------------------------- long silence

#[test]
fn kalman_std_grows_monotonically_in_long_silence() {
    let mut k = kalman(0.01, 0.04);
    k.update(0.5, 1.0);
    let mut last = k.std().unwrap();
    for _ in 0..200 {
        // 100 s without a measurement
        k.predict(0.5);
        let sd = k.std().unwrap();
        assert!(sd > last, "{sd} <= {last}");
        last = sd;
    }
    assert_eq!(k.value(), Some(0.5));
}

#[test]
fn dirichlet_std_grows_monotonically_in_long_silence() {
    let mut d = EmotionTracker::default();
    let p = [0.6f32, 0.0, 0.3, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0];
    for _ in 0..10 {
        d.step(0.5, Some(&p), 1.0);
    }
    let mean = d.mean();
    let first = d.std();
    let mut last = first;
    for _ in 0..40 {
        d.predict(0.5);
        let sd = d.std();
        let now = d.mean();
        for (i, ((s, l), (m, m0))) in sd
            .iter()
            .zip(last.iter())
            .zip(now.iter().zip(mean.iter()))
            .enumerate()
        {
            assert!(s >= l, "label {i}: {s} < {l}");
            assert!((m - m0).abs() < 1e-9);
        }
        last = sd;
    }
    assert!(last[0] > first[0]);
    // the evidence never decays below the prior total
    assert!(d.total() >= 0.03 * 9.0 - 1e-12);
}

#[test]
fn huge_gap_does_not_overflow() {
    let mut k = kalman(0.01, 0.04);
    k.update(0.5, 1.0);
    k.predict(1e300);
    assert!(k.variance().is_finite());
    k.update(0.9, 1.0);
    let x = k.value().unwrap();
    // after an unbounded gap the new measurement is taken almost as is
    assert!((x - 0.9).abs() < 1e-3, "x = {x}");
    assert!(k.variance().is_finite() && k.variance() > 0.0);

    let mut b = Beta::default();
    b.update(1.0, 1.0);
    b.predict(1e300);
    assert!((b.p() - 0.05).abs() < 1e-6);
}

// ---------------------------------------------------------------- weight zero

#[test]
fn weight_zero_is_a_no_op() {
    let mut k = kalman(0.01, 0.04);
    k.update(0.5, 0.0);
    assert_eq!(k, kalman(0.01, 0.04));
    k.update(0.5, 1.0);
    let before = k;
    k.update(0.9, 0.0);
    k.update(0.9, -1.0);
    assert_eq!(k, before);

    let mut d = EmotionTracker::default();
    let fresh = d;
    let p = [0.0f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    d.update(&p, 0.0);
    assert_eq!(d, fresh);
    assert!(!d.seen());
    d.update(&p, 1.0);
    let before = d;
    d.update(&p, 0.0);
    d.update(&p, -0.5);
    assert_eq!(d, before);

    let mut b = Beta::default();
    let before = b;
    b.update(1.0, 0.0);
    b.update(1.0, -2.0);
    assert_eq!(b, before);
}

// ---------------------------------------------------------------- determinism

/// A small fixed pseudo-random sequence in `0..1` (64-bit LCG, top bits).
fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 40) as f32 / (1u64 << 24) as f32
}

fn run_all() -> (Kalman, EmotionTracker, Beta) {
    let mut s = 42u64;
    let mut k = kalman(0.0015, 0.012);
    let mut d = EmotionTracker::default();
    let mut b = Beta::default();
    for i in 0..500 {
        let z = lcg(&mut s);
        let w = lcg(&mut s);
        let mut p = [0.0f32; 9];
        for v in &mut p {
            *v = lcg(&mut s);
        }
        // every fourth window is silent
        let speech = i % 4 != 0;
        k.step(0.1, speech.then_some(z), w);
        d.step(0.1, speech.then_some(&p), w);
        b.step(0.1, speech.then_some(z), w);
    }
    (k, d, b)
}

#[test]
fn same_input_gives_same_output() {
    let (k1, d1, b1) = run_all();
    let (k2, d2, b2) = run_all();
    assert_eq!(k1, k2);
    assert_eq!(d1, d2);
    assert_eq!(b1, b2);
    assert_eq!(k1.value().unwrap().to_bits(), k2.value().unwrap().to_bits());
    for (a, b) in d1.mean().iter().zip(d2.mean().iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(b1.p().to_bits(), b2.p().to_bits());
    // and the result is sane
    assert!(k1.value().unwrap().is_finite());
    assert!((d1.mean().iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert!((0.0..=1.0).contains(&b1.p()));
}

// ---------------------------------------------------------------- invalid input

#[test]
fn kalman_ignores_nan_and_bad_dt() {
    let mut k = kalman(0.01, 0.04);
    k.update(f32::NAN, 1.0);
    assert_eq!(k.value(), None);
    k.update(0.5, 1.0);
    let before = k;
    k.update(f32::NAN, 1.0);
    k.update(f32::INFINITY, 1.0);
    k.update(f32::NEG_INFINITY, 1.0);
    k.update(0.9, f32::NAN);
    k.update(0.9, f32::INFINITY);
    k.update(0.9, 1e-45); // r / w overflows: no-op
    k.predict(f64::NAN);
    k.predict(-1.0);
    k.predict(f64::INFINITY);
    k.predict(f64::NEG_INFINITY);
    k.step(f64::NAN, Some(f32::NAN), 1.0);
    assert_eq!(k, before);
}

#[test]
fn dirichlet_ignores_nan_and_bad_input() {
    let mut d = Dirichlet::<3>::default();
    d.update(&[0.5, 0.5, 0.0], 1.0);
    let before = d;
    d.update(&[f32::NAN, 0.5, 0.5], 1.0);
    d.update(&[f32::INFINITY, 0.0, 0.0], 1.0);
    d.update(&[-0.2, 0.6, 0.6], 1.0);
    d.update(&[0.0, 0.0, 0.0], 1.0);
    d.update(&[0.2, 0.3, 0.5], f32::NAN);
    d.predict(f64::NAN);
    d.predict(-3.0);
    d.predict(f64::INFINITY);
    assert_eq!(d, before);
    for v in d.mean().iter().chain(d.std().iter()) {
        assert!(v.is_finite());
    }
}

#[test]
fn dirichlet_does_not_forget_before_any_evidence() {
    let mut d = Dirichlet::<4>::default();
    let fresh = d;
    d.predict(10.0);
    assert_eq!(d, fresh);
    for m in d.mean() {
        assert!((m - 0.25).abs() < 1e-12);
    }
}

#[test]
fn dirichlet_probabilities_need_not_sum_to_one() {
    let mut a = Dirichlet::<2>::default();
    let mut b = Dirichlet::<2>::default();
    a.update(&[0.2, 0.6], 1.0);
    b.update(&[0.25, 0.75], 1.0);
    for (x, y) in a.alpha().iter().zip(b.alpha().iter()) {
        assert!((x - y).abs() < 1e-7);
    }
    // the window adds `strength * w` in total
    assert!((a.total() - (0.06 + 3.0)).abs() < 1e-6);
}

#[test]
fn beta_ignores_nan_and_bad_input() {
    let mut b = Beta::default();
    b.update(0.7, 1.0);
    let before = b;
    b.update(f32::NAN, 1.0);
    b.update(1.5, 1.0);
    b.update(-0.1, 1.0);
    b.update(0.5, f32::NAN);
    b.update(0.5, f32::INFINITY);
    b.predict(f64::NAN);
    b.predict(-1.0);
    b.predict(f64::NEG_INFINITY);
    assert_eq!(b, before);
    assert!(b.p().is_finite() && b.std().is_finite());
}

#[test]
fn kalman_revert_moves_the_value_and_keeps_the_variance() {
    let mut k = kalman(15.0, 120.0);
    k.revert(40.0, 0.5);
    assert_eq!(k.value(), None);
    k.update(80.0, 1.0);
    let p = k.variance();
    k.revert(40.0, 0.5);
    assert_eq!(k.value(), Some(60.0));
    assert_eq!(k.variance(), p);
    k.revert(40.0, 2.0);
    assert_eq!(k.value(), Some(60.0));
    k.revert(f32::NAN, 0.5);
    k.revert(40.0, f32::NAN);
    assert_eq!(k.value(), Some(60.0));
    k.revert(40.0, 0.0);
    assert_eq!(k.value(), Some(40.0));
}
