//! Fuzzy stress model: the reference tests with the same numbers on the legacy base, the
//! deviation base on synthetic deviations, and the engine itself.

// Exact comparisons on purpose: the expected numbers are those of the reference
// implementation, and the port must match them bit for bit.
#![allow(clippy::float_cmp, clippy::assert_is_empty)]

use magpie::fuzzy::{
    Engine, Expr, GUARD_NAME, HIGH, INF, LOW, MEDIUM, Mf, Outcome, Rule, RuleBase, STRESS_TERMS,
    Then, Var, VarDef, deviation, legacy, trap, tri,
};

/// The calm, discrete centroid of the low stress term alone on the 0..100 grid (step 0.5):
/// 933.25 / 60.5.
const LOW_ONLY: f32 = 15.425_62;

fn names(o: &Outcome) -> Vec<&'static str> {
    o.fired().iter().map(|f| f.name).collect()
}

// ---------------------------------------------------------------- legacy (reference tests)

fn calm() -> legacy::Inputs {
    legacy::Inputs {
        neg_emotion: Some(0.05),
        arousal: Some(0.25),
        valence: Some(0.55),
        pitch_shift: Some(0.0),
        loudness_shift: Some(0.0),
        rate_shift: Some(0.0),
        pause_ratio: Some(0.15),
        crying: Some(0.0),
        whisper: Some(0.1),
    }
}

fn infer(i: legacy::Inputs) -> Outcome {
    legacy::engine().infer(&i.to_array())
}

#[test]
fn calm_speech_is_low_stress() {
    let r = infer(calm());
    let s = r.stress.expect("stress");
    assert!(s < 35.0);
    assert!(r.degrees.low > r.degrees.high);
    assert!(r.constrained < 0.5);
    // only the low term is active: the centroid of the low term alone
    assert!((s - LOW_ONLY).abs() < 1e-3, "{s}");
}

#[test]
fn fear_with_high_arousal_is_high_stress() {
    let r = infer(legacy::Inputs {
        neg_emotion: Some(0.8),
        arousal: Some(0.8),
        valence: Some(0.2),
        pitch_shift: Some(4.0),
        ..calm()
    });
    assert!(r.stress.expect("stress") > 65.0);
    let n = names(&r);
    assert!(n.contains(&"R1") && n.contains(&"R5"), "{n:?}");
    assert_eq!(r.strength("R1"), Some(1.0));
}

#[test]
fn crying_alone_raises_stress() {
    let crying = infer(legacy::Inputs {
        crying: Some(1.0),
        ..calm()
    });
    let calm = infer(calm());
    assert!(crying.stress.expect("stress") > calm.stress.expect("stress") + 20.0);
}

#[test]
fn withdrawn_sad_voice_is_not_calm() {
    let r = infer(legacy::Inputs {
        arousal: Some(0.15),
        valence: Some(0.2),
        neg_emotion: Some(0.35),
        ..calm()
    });
    assert!(r.stress.expect("stress") > 40.0);
}

#[test]
fn whispering_is_flagged_separately_not_as_low_stress() {
    let r = infer(legacy::Inputs {
        whisper: Some(0.9),
        ..calm()
    });
    assert!(r.constrained > 0.9);
    assert!(r.fired().iter().any(|f| f.name == "C1"));
}

#[test]
fn quiet_with_pauses_is_flagged() {
    let r = infer(legacy::Inputs {
        loudness_shift: Some(-8.0),
        pause_ratio: Some(0.7),
        ..calm()
    });
    assert!(r.constrained > 0.9);
}

#[test]
fn missing_models_skip_rules_instead_of_failing() {
    let r = infer(legacy::Inputs {
        pitch_shift: Some(4.0),
        loudness_shift: Some(7.0),
        ..Default::default()
    });
    assert!(r.stress.expect("stress") > 60.0);
    assert_eq!(infer(legacy::Inputs::default()).stress, None);
}

#[test]
fn degrees_are_gradients_between_zero_and_one() {
    let r = infer(legacy::Inputs {
        neg_emotion: Some(0.4),
        ..calm()
    });
    for d in [r.degrees.low, r.degrees.medium, r.degrees.high] {
        assert!((0.0..=1.0).contains(&d));
    }
    assert!(r.degrees.medium > 0.5);
}

#[test]
fn legacy_nan_counts_as_missing() {
    let r = infer(legacy::Inputs {
        pitch_shift: Some(f32::NAN),
        loudness_shift: Some(7.0),
        ..Default::default()
    });
    assert_eq!(r.stress, None);
}

#[test]
fn legacy_without_stress_keeps_rule_order() {
    // only constrained rules can run: no stress, and the fired list stays in rule order
    // (C1 at 0.5 before C2 at 1.0), as in the reference
    let r = infer(legacy::Inputs {
        whisper: Some(0.6),
        loudness_shift: Some(-8.0),
        pause_ratio: Some(0.6),
        ..Default::default()
    });
    assert_eq!(r.stress, None);
    assert_eq!(names(&r), vec!["C1", "C2"]);
}

#[test]
fn legacy_band_without_deviations_is_the_stress() {
    let e = legacy::engine();
    let r = e.infer_band(&calm().to_array(), &legacy::Inputs::default().to_array());
    assert_eq!(r.lo, r.stress);
    assert_eq!(r.hi, r.stress);
}

// ---------------------------------------------------------------- deviation base

fn neutral() -> deviation::Inputs {
    deviation::Inputs {
        pitch_dev_st: Some(0.0),
        pitch_range_dev: Some(0.0),
        tilt_dev_db: Some(0.0),
        loudness_dev_db: Some(0.0),
        rate_dev_z: Some(0.0),
        pause_ratio_dev: Some(0.0),
        voicing: Some(0.85),
        hnr_dev_db: Some(0.0),
        speech_mod: Some(0.7),
        cry: Some(0.0),
        scream: Some(0.0),
        shout: Some(0.0),
    }
}

fn dev(i: deviation::Inputs) -> Outcome {
    deviation::engine().infer(&i.to_array())
}

#[test]
fn both_bases_are_valid() {
    assert_eq!(legacy::BASE.validate(), Ok(()));
    assert_eq!(deviation::BASE.validate(), Ok(()));
}

#[test]
fn neutral_voice_is_low_stress() {
    let r = dev(neutral());
    let s = r.stress.expect("stress");
    assert!(s < 30.0, "{s}");
    assert!((s - LOW_ONLY).abs() < 1e-3, "{s}");
    assert_eq!(r.degrees.high, 0.0);
    assert!(r.degrees.low > 0.99);
    assert_eq!(r.constrained, 0.0);
    assert!(!r.has_fired(GUARD_NAME));
}

#[test]
fn pitch_up_ten_semitones_with_flatter_tilt_is_high_stress() {
    // tilt +6 dB: fully "flatter"
    let r = dev(deviation::Inputs {
        pitch_dev_st: Some(10.0),
        tilt_dev_db: Some(6.0),
        ..neutral()
    });
    let s = r.stress.expect("stress");
    assert!(s > 75.0, "{s}");
    assert!(r.degrees.high > 0.99);
    assert!(r.degrees.low < 0.01);
    let n = names(&r);
    assert!(n.contains(&"D1") && n.contains(&"D3"), "{n:?}");
    assert!(!n.contains(&"D14"));
    assert_eq!(n[0], "D1"); // strongest first
}

#[test]
fn moderate_pitch_rise_is_medium() {
    let r = dev(deviation::Inputs {
        pitch_dev_st: Some(3.0),
        ..neutral()
    });
    assert!(r.has_fired("D9"));
    assert_eq!(r.degrees.top(), MEDIUM);
}

#[test]
fn whisper_is_constrained_and_never_calm() {
    // unvoiced: no pitch, a brighter spectrum, quieter, syllables still present
    let r = dev(deviation::Inputs {
        pitch_dev_st: None,
        pitch_range_dev: None,
        hnr_dev_db: None,
        voicing: Some(0.1),
        speech_mod: Some(0.8),
        tilt_dev_db: Some(4.0),
        loudness_dev_db: Some(-10.0),
        ..neutral()
    });
    assert!(r.constrained > 0.9);
    assert!(r.has_fired("C1"));
    assert!(r.has_fired(GUARD_NAME));
    let s = r.stress.expect("restricted speech has a stress");
    assert!((s - 50.0).abs() < 1e-3, "{s}");
    assert!(r.degrees.low < 0.1);
    assert!(r.degrees.medium > 0.9);
}

#[test]
fn whisper_with_usual_pitch_is_still_not_calm() {
    // the calm rules fire fully, the guard still keeps stress out of low
    let r = dev(deviation::Inputs {
        voicing: Some(0.1),
        speech_mod: Some(0.8),
        ..neutral()
    });
    assert!(r.constrained > 0.9);
    assert!(r.degrees.low < 0.1);
    assert!(r.stress.expect("stress") > 40.0);
}

#[test]
fn weak_restricted_evidence_alone_makes_no_stress() {
    // voicing 0.35: "low" at 0.25, so C1 = 0.25, under the guard's start (0.3); no stress rule
    // can run, so there is no stress at all (not a forced 50)
    let r = dev(deviation::Inputs {
        voicing: Some(0.35),
        speech_mod: Some(0.8),
        ..Default::default()
    });
    assert!((r.constrained - 0.25).abs() < 1e-6, "{}", r.constrained);
    assert_eq!(r.stress, None);
    assert_eq!(r.degrees.medium, 0.0);
    assert!(!r.has_fired(GUARD_NAME));
}

#[test]
fn weak_restricted_evidence_still_caps_calm() {
    // the calm rules fire fully; constrained 0.25 caps "low" at 0.75 and adds no medium
    let r = dev(deviation::Inputs {
        voicing: Some(0.35),
        speech_mod: Some(0.8),
        ..neutral()
    });
    assert!((r.degrees.low - 0.75).abs() < 1e-6, "{:?}", r.degrees);
    assert_eq!(r.degrees.medium, 0.0);
    assert!(r.has_fired(GUARD_NAME));
    let s = r.stress.expect("stress");
    assert!((s - LOW_ONLY).abs() < 2.0, "{s}");
}

#[test]
fn guard_medium_floor_ramps_in_between_0_3_and_0_6() {
    // voicing 0.29: "low" at 0.55, so C1 = 0.55 and the medium floor is 0.55 * 25 / 30
    let r = dev(deviation::Inputs {
        voicing: Some(0.29),
        speech_mod: Some(0.8),
        ..Default::default()
    });
    assert!((r.constrained - 0.55).abs() < 1e-6, "{}", r.constrained);
    let want = 0.55 * (0.55 - 0.3) / 0.3;
    assert!(
        (f64::from(r.degrees.medium) - want).abs() < 1e-6,
        "{:?}",
        r.degrees
    );
    // medium alone defuzzifies to the middle of the scale
    assert!((r.stress.expect("stress") - 50.0).abs() < 1e-3);
}

#[test]
fn hushed_voice_is_partly_constrained_and_not_calm() {
    let r = dev(deviation::Inputs {
        loudness_dev_db: Some(-10.0),
        ..neutral()
    });
    assert!(r.has_fired("C3"));
    assert!((r.constrained - 0.7).abs() < 1e-6);
    assert!(r.degrees.low <= 0.3 + 1e-6);
    assert!(r.stress.expect("stress") > 35.0);
}

#[test]
fn deviation_missing_inputs_skip_rules() {
    let r = dev(deviation::Inputs {
        pitch_dev_st: Some(10.0),
        ..Default::default()
    });
    // only the rules on pitch alone can run; D9 runs at 0 (shouting range)
    assert_eq!(names(&r), vec!["D3"]);
    assert_eq!(r.strength("D3"), Some(0.8));
    assert!(r.stress.expect("stress") > 65.0);

    let none = dev(deviation::Inputs::default());
    assert_eq!(none.stress, None);
    assert_eq!(none.constrained, 0.0);
    assert!(none.fired().is_empty());
}

#[test]
fn deviation_events_raise_stress() {
    let calm = dev(neutral()).stress.expect("stress");
    for i in [
        deviation::Inputs {
            cry: Some(0.9),
            ..neutral()
        },
        deviation::Inputs {
            scream: Some(0.9),
            ..neutral()
        },
        deviation::Inputs {
            shout: Some(0.9),
            ..neutral()
        },
    ] {
        assert!(dev(i).stress.expect("stress") > calm + 20.0);
    }
}

#[test]
fn deviation_band_brackets_the_stress() {
    let e = deviation::engine();
    let x = deviation::Inputs {
        pitch_dev_st: Some(2.0),
        ..neutral()
    };
    let sd = deviation::Inputs {
        pitch_dev_st: Some(1.0),
        ..Default::default()
    };
    let r = e.infer_band(&x.to_array(), &sd.to_array());
    let (lo, s, hi) = (r.lo.expect("lo"), r.stress.expect("s"), r.hi.expect("hi"));
    assert!(lo < s && s < hi, "{lo} {s} {hi}");
    assert!((lo - LOW_ONLY).abs() < 1e-3, "{lo}"); // pitch 1 st: usual
    assert!((hi - 50.0).abs() < 1e-3, "{hi}"); // pitch 3 st: medium only
    // the band does not change the point result
    let plain = e.infer(&x.to_array());
    assert_eq!(plain.stress, r.stress);
    assert_eq!(plain.degrees, r.degrees);
}

#[test]
fn deterministic() {
    let e = deviation::engine();
    let x = deviation::Inputs {
        pitch_dev_st: Some(5.5),
        tilt_dev_db: Some(1.7),
        rate_dev_z: Some(0.9),
        voicing: Some(0.33),
        ..neutral()
    }
    .to_array();
    let a = e.infer(&x);
    for _ in 0..10 {
        assert_eq!(e.infer(&x), a);
        assert_eq!(deviation::engine().infer(&x), a);
    }
    let l = infer(calm());
    assert_eq!(infer(calm()), l);
}

// ---------------------------------------------------------------- engine

#[test]
fn trap_matches_the_reference_semantics() {
    let left = trap(-INF, -INF, 0.15, 0.30);
    assert_eq!(left.eval(-2e9), 1.0); // x <= a with a == b: the open shoulder
    assert_eq!(left.eval(-1e9), 1.0);
    assert_eq!(left.eval(0.0), 1.0);
    assert!((left.eval(0.2) - (0.30 - 0.2) / (0.30 - f64::from(0.15f32))).abs() < 1e-6);
    assert_eq!(left.eval(f64::from(0.30f32)), 0.0);
    let right = trap(0.45, 0.65, INF, INF);
    assert_eq!(right.eval(2e9), 1.0); // x >= d with c == d
    assert_eq!(right.eval(f64::from(0.45f32)), 0.0);
    let t = tri(0.20, 0.40, 0.60);
    assert_eq!(t.eval(f64::from(0.4f32)), 1.0);
    assert_eq!(t.eval(f64::from(0.2f32)), 0.0);
    assert_eq!(t.eval(f64::from(0.6f32)), 0.0);
    let closed = trap(0.0, 1.0, 2.0, 3.0);
    assert_eq!(closed.eval(0.0), 0.0);
    assert_eq!(closed.eval(3.0), 0.0);
    assert_eq!(closed.eval(0.5), 0.5);
    assert_eq!(closed.eval(2.5), 0.5);
    assert_eq!(Mf::Zero.eval(1.0), 0.0);
}

const A: Var = Var(0);
const B: Var = Var(1);

static AB_VARS: [VarDef; 2] = [
    VarDef {
        name: "a",
        terms: [
            trap(-INF, -INF, 0.0, 1.0),
            Mf::Zero,
            trap(0.0, 1.0, INF, INF),
        ],
        direction: 1,
    },
    VarDef {
        name: "b",
        terms: [
            trap(-INF, -INF, 0.0, 1.0),
            Mf::Zero,
            trap(0.0, 1.0, INF, INF),
        ],
        direction: 1,
    },
];

static AB_RULES: [Rule<'static>; 3] = [
    magpie::rule!("or", or(A.is(HIGH), B.is(HIGH)) => stress.is(HIGH)),
    magpie::rule!("not", not(A.is(HIGH)) => stress.is(LOW)),
    magpie::rule!("both high", and(A.is(HIGH), B.is(HIGH)) => constrained, weight = 0.5),
];

static AB: RuleBase<'static> = RuleBase {
    name: "ab",
    vars: &AB_VARS,
    rules: &AB_RULES,
    stress_terms: STRESS_TERMS,
    constrained_floor: 0.0,
};

#[test]
fn macro_builds_the_expected_rules() {
    assert_eq!(AB_RULES[0].when, Expr::Any(&[A.is(HIGH), B.is(HIGH)]));
    assert_eq!(AB_RULES[1].when, Expr::Not(&Expr::Is(A, HIGH)));
    assert_eq!(AB_RULES[2].then, Then::Constrained);
    assert_eq!(AB_RULES[2].weight, 0.5);
    assert_eq!(AB_RULES[2].name, "both high");
    assert_eq!(AB_RULES[2].text, "both high");
    assert_eq!(AB.validate(), Ok(()));
}

#[test]
fn and_or_not_with_missing_inputs() {
    let e = Engine::new(AB);
    let r = e.infer(&[Some(0.25), None]);
    // OR skips only the missing branch, NOT is 1 - x, AND with a missing input is skipped
    assert_eq!(r.strength("or"), Some(0.25));
    assert_eq!(r.strength("not"), Some(0.75));
    assert!(!r.has_fired("both high"));
    assert_eq!(r.constrained, 0.0);
    assert_eq!(names(&r), vec!["not", "or"]); // strongest first
    assert_eq!(r.degrees.high, 0.25);
    assert_eq!(r.degrees.low, 0.75);

    let both = e.infer(&[Some(1.0), Some(1.0)]);
    assert_eq!(both.constrained, 0.5); // weight
    assert_eq!(both.degrees.low, 0.0);

    // a short input slice means missing
    assert_eq!(e.infer(&[]).stress, None);
}

#[test]
fn unknown_variables_are_reported_and_never_panic() {
    const NOWHERE: Var = Var(7);
    static BAD_RULES: [Rule<'static>; 1] =
        [magpie::rule!("bad", NOWHERE.is(HIGH) => stress.is(HIGH))];
    let bad = RuleBase {
        rules: &BAD_RULES,
        ..AB
    };
    assert!(bad.validate().is_err());
    assert_eq!(Engine::new(bad).infer(&[Some(1.0); 8]).stress, None);
}

/// Monotonic constraints of the calibration (docs/calibration.md), in a neutral context: more
/// pitch, a wider pitch range, a flatter spectrum, more loudness or a faster rate above the
/// speaker's usual never lower stress, and a rougher voice never lowers it.
#[test]
fn deviation_is_monotonic_in_a_neutral_context() {
    type Setter = fn(&mut deviation::Inputs, f32);
    let sweeps: [(Setter, f32, f32, bool); 6] = [
        (|i, v| i.pitch_dev_st = Some(v), 0.0, 20.0, false),
        (|i, v| i.pitch_range_dev = Some(v), 0.0, 6.0, false),
        (|i, v| i.tilt_dev_db = Some(v), 0.0, 10.0, false),
        (|i, v| i.loudness_dev_db = Some(v), 0.0, 15.0, false),
        (|i, v| i.rate_dev_z = Some(v), 0.0, 4.0, false),
        (|i, v| i.hnr_dev_db = Some(v), -10.0, 0.0, true),
    ];
    for (k, (set, from, to, down)) in sweeps.iter().enumerate() {
        let mut prev: Option<f32> = None;
        for step in 0..=200u16 {
            let mut inputs = neutral();
            set(&mut inputs, from + (to - from) * f32::from(step) / 200.0);
            let s = dev(inputs).stress.expect("stress");
            if let Some(p) = prev {
                let ok = if *down { s <= p + 0.05 } else { s >= p - 0.05 };
                assert!(ok, "sweep {k} step {step}: {p} -> {s}");
            }
            prev = Some(s);
        }
    }
}
