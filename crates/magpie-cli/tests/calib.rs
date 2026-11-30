//! Tests of the calibration tooling (built with the `calib` feature).
#![cfg(feature = "calib")]

use magpie::fuzzy::{Engine as Fuzzy, INF, Mf, deviation, trap};
use magpie_cli::calib::{
    CalibTurn, CallDump, Class, Logistic, Model, Params, StepRec, TurnInfo, auc, calib_class,
    fit_logistic, group_of, lr_features, metrics, metrics_settled, replay, scale_mf, solve,
    spearman, violations,
};
use magpie_cli::run::SpeakerKey;

fn turn(emotion: &str, level: Option<&str>, opening: bool) -> CalibTurn {
    CalibTurn {
        start: 0.0,
        end: 1.0,
        speaker: SpeakerKey::default(),
        emotion: Some(emotion.to_owned()),
        intensity: None,
        level: level.map(str::to_owned),
        ordinal: None,
        opening,
    }
}

#[test]
fn spearman_and_auc_on_known_values() {
    let up: Vec<(f64, f64)> = (0..5).map(|i| (f64::from(i), f64::from(i * i))).collect();
    assert!((spearman(&up).expect("rho") - 1.0).abs() < 1e-12);
    let down: Vec<(f64, f64)> = (0..5).map(|i| (f64::from(i), -f64::from(i))).collect();
    assert!((spearman(&down).expect("rho") + 1.0).abs() < 1e-12);
    // ties get average ranks; a constant side has no correlation
    assert_eq!(spearman(&[(0.0, 1.0), (1.0, 1.0), (2.0, 1.0)]), None);
    assert_eq!(spearman(&[(0.0, 1.0), (1.0, 2.0)]), None);
    assert_eq!(auc(&[1.0, 2.0], &[3.0, 4.0]), Some(1.0));
    assert_eq!(auc(&[1.0], &[1.0]), Some(0.5));
    assert_eq!(auc(&[], &[1.0]), None);
}

#[test]
fn classes_follow_the_calibration_definition() {
    assert_eq!(
        calib_class(&turn("neutral", Some("XX"), false), false),
        Class::Calm
    );
    assert_eq!(
        calib_class(&turn("neutral", Some("XX"), true), false),
        Class::Other
    );
    assert_eq!(
        calib_class(&turn("happy", Some("LO"), false), false),
        Class::Calm
    );
    assert_eq!(
        calib_class(&turn("happy", Some("HI"), false), false),
        Class::Other
    );
    assert_eq!(
        calib_class(&turn("anger", Some("HI"), false), false),
        Class::Strong
    );
    assert_eq!(
        calib_class(&turn("anger", Some("XX"), false), false),
        Class::Other
    );
    assert_eq!(
        calib_class(&turn("anger", Some("XX"), false), true),
        Class::Strong
    );
    // no corpus level: the harness definition (anger at normal intensity is strong)
    assert_eq!(
        calib_class(&turn("anger", None, false), false),
        Class::Strong
    );
    assert_eq!(group_of("crema-1001-a"), "crema-1001");
    assert_eq!(group_of("emodb-03"), "emodb-03");
}

#[test]
fn scaling_keeps_shoulders_and_order() {
    let m = scale_mf(trap(-INF, -INF, -3.0, -1.5), 2.0, 0.5);
    assert_eq!(m, trap(-INF, -INF, -1.5, -0.75));
    let m = scale_mf(trap(1.5, 3.0, INF, INF), 2.0, 0.5);
    assert_eq!(m, trap(3.0, 6.0, INF, INF));
    assert_eq!(scale_mf(Mf::Zero, 2.0, 2.0), Mf::Zero);
    // the shipped parameters give the shipped variables
    let p = Params::default();
    assert_eq!(p.vars(), deviation::VARS.to_vec());
    assert_eq!(p.rules(), deviation::RULES.to_vec());
}

#[test]
fn solve_and_logistic_are_deterministic_and_sensible() {
    let x = solve(vec![vec![2.0, 1.0], vec![1.0, 3.0]], vec![3.0, 5.0]).expect("regular");
    assert!((x[0] - 0.8).abs() < 1e-12 && (x[1] - 1.4).abs() < 1e-12);
    assert!(solve(vec![vec![1.0, 2.0], vec![2.0, 4.0]], vec![1.0, 2.0]).is_none());
    // strong steps have higher pitch: the pitch weight must come out positive
    let mut samples = Vec::new();
    for k in 0..40u8 {
        let pitch = f32::from(k % 10);
        let inputs = vec![Some(pitch); deviation::N_VARS];
        samples.push((lr_features(&inputs), if k % 10 >= 5 { 1.0 } else { 0.0 }));
    }
    let a: Logistic = fit_logistic(&samples).expect("model");
    let b = fit_logistic(&samples).expect("model");
    assert_eq!(a, b);
    let lo = a.prob(&[Some(0.0); deviation::N_VARS]);
    let hi = a.prob(&[Some(9.0); deviation::N_VARS]);
    assert!(hi > 0.9 && lo < 0.1, "{lo} {hi}");
}

#[test]
fn replay_tracks_like_the_engine_and_metrics_count_turns() {
    let neutral = deviation::Inputs {
        pitch_dev_st: Some(0.0),
        tilt_dev_db: Some(0.0),
        rate_dev_z: Some(0.0),
        ..Default::default()
    };
    let raised = deviation::Inputs {
        pitch_dev_st: Some(10.0),
        tilt_dev_db: Some(6.0),
        ..Default::default()
    };
    let mut steps = Vec::new();
    for k in 1..=40u16 {
        let i = if k <= 20 { neutral } else { raised };
        steps.push(StepRec {
            t: f64::from(k) * 0.1,
            speaker: 0,
            speech: 1.0,
            inputs: Some(i.to_array().to_vec()),
            stress: None,
            ev: [0.0; 3],
        });
    }
    let turn = |start: f64, end: f64, emotion: &str, class: Class, ordinal: u8| TurnInfo {
        start,
        end,
        speaker: 0,
        emotion: Some(emotion.to_owned()),
        ordinal: Some(ordinal),
        opening: false,
        class,
    };
    let call = CallDump {
        name: "x-a".to_owned(),
        group: "x".to_owned(),
        sex: None,
        audio_s: 4.0,
        turns: vec![
            turn(0.0, 1.0, "neutral", Class::Calm, 0),
            turn(1.0, 2.0, "neutral", Class::Calm, 0),
            turn(2.0, 3.0, "anger", Class::Strong, 3),
            turn(3.0, 4.0, "anger", Class::Strong, 3),
        ],
        steps,
    };
    let model = Model::Fuzzy(Box::new(deviation::engine()));
    let track = replay(&call, &model);
    assert_eq!(track.len(), 40);
    let first = track[0].stress.expect("scored");
    let last = track[39].stress.expect("scored");
    assert!(last > first + 20.0, "{first} {last}");
    let m = metrics(std::slice::from_ref(&call), std::slice::from_ref(&track));
    assert_eq!((m.calm.n, m.strong.n, m.neutral), (2, 2, 2));
    assert_eq!(m.auc, Some(1.0));
    assert!(m.separation.expect("both classes") > 20.0);
    // two tied ordinals per level against four distinct stresses: rho = 0.894
    assert!((m.ordinal.expect("one speaker") - 0.894_427).abs() < 1e-5);
    // the lag-aware read leaves out the tracker's carry-over from the calm turns
    let settled = metrics_settled(
        std::slice::from_ref(&call),
        std::slice::from_ref(&track),
        0.5,
    );
    assert_eq!((settled.calm.n, settled.strong.n), (2, 2));
    assert!(settled.separation > m.separation, "{settled:?} {m:?}");
    let zero = metrics_settled(std::slice::from_ref(&call), &[track], 0.0);
    assert_eq!(zero.separation, m.separation);
}

#[test]
fn monotonic_check_finds_a_reversed_term() {
    let neutral = deviation::Inputs {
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
    };
    let ctx = vec![neutral.to_array().to_vec()];
    let shipped = Fuzzy::new(deviation::BASE);
    let base_count = violations(&shipped, &ctx);
    // pitch "high" at low values and "normal" at high values: stress falls as pitch rises
    let mut vars = deviation::VARS.to_vec();
    vars[0].terms = [
        Mf::Zero,
        trap(5.0, 8.0, INF, INF),
        trap(-INF, -INF, 1.0, 3.0),
    ];
    let rules = deviation::RULES.to_vec();
    let reversed = Fuzzy::new(magpie_cli::calib::base(&vars, &rules));
    assert!(violations(&reversed, &ctx) > base_count);
}
