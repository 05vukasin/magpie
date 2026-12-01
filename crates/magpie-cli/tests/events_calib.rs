//! Tests of the event evaluation and calibration tooling (built with the `calib` feature).
//! Every clip here is made up: ids, groups and file names are placeholders.
#![cfg(feature = "calib")]

use std::path::PathBuf;

use magpie::events::{EventConfig, EventInput};
use magpie::modulation::ModFeatures;
use magpie_cli::events_calib::{
    ClipDump, ClipRow, ClipSummary, StepOut, auc, coords, csv_fields, decode, det_metrics, encode,
    previous, read_dump, replay_summary, valid, with_sets, write_dump,
};

#[test]
fn csv_fields_handle_quotes() {
    assert_eq!(csv_fields("a,b,,c"), vec!["a", "b", "", "c"]);
    assert_eq!(
        csv_fields(r#"x,"one, two","say ""hi""",z"#),
        vec!["x", "one, two", r#"say "hi""#, "z"]
    );
}

fn sample_input(k: u32) -> EventInput {
    let x = f32::from(u16::try_from(k).unwrap());
    EventInput {
        voiced: !k.is_multiple_of(3),
        pause: k.is_multiple_of(7),
        db: -20.0 - x * 0.1,
        voicing_p: 0.8,
        f0_st: (!k.is_multiple_of(3)).then_some(9.0 + x * 0.01),
        hf_ratio: 0.15,
        er: -20.0,
        flatness: 0.12,
        has_cpps: !k.is_multiple_of(3),
        cpps_all: 6.0,
        warm: k > 100,
        level: (k > 100).then_some(1.5),
        cpps_z: None,
        f0_dev: (k > 100).then_some(0.5),
        alpha_dev: (k > 100).then_some(-0.5),
        hammarberg_dev: None,
        f0_base: (k > 100).then_some(9.0),
        modf: (k > 50).then(|| ModFeatures {
            roughness: 0.3,
            roughness_db: -3.0,
            syll_hz: Some(4.5),
            syll_strength: 0.45,
            syll_regularity: None,
            breath_hz: Some(0.5),
            breath_strength: 0.25,
            bursts_4s: 2,
            burst_mean_ms: 600.0,
            ..ModFeatures::default()
        }),
    }
}

#[test]
fn records_round_trip() {
    for k in 0..300 {
        let x = sample_input(k);
        assert_eq!(decode(&encode(&x)), x);
    }
    // A NaN value is kept apart from a missing one.
    let x = EventInput {
        f0_st: Some(f32::NAN),
        ..sample_input(200)
    };
    assert!(decode(&encode(&x)).f0_st.is_some_and(f32::is_nan));
}

fn clip(id: &str, split: &str, classes: &[&str], frames: u32) -> ClipDump {
    ClipDump {
        row: ClipRow {
            id: id.to_owned(),
            corpus: "test".to_owned(),
            split: split.to_owned(),
            group: "group-a".to_owned(),
            classes: classes.iter().map(|c| (*c).to_owned()).collect(),
            sentence: String::new(),
            ..ClipRow::default()
        },
        target_frame: 20,
        steps: vec![
            StepOut {
                events: [0.0, 0.6, 0.0, 0.0, 0.0],
                stress: 40.0,
                arousal: f32::NAN,
                low_arousal: f32::NAN,
            };
            3
        ],
        frames: (0..frames).map(|k| encode(&sample_input(k))).collect(),
    }
}

#[test]
fn dumps_round_trip_and_filter_by_split() {
    let dir = std::env::temp_dir().join(format!("magpie-evdump-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path: PathBuf = dir.join("t.dump");
    let clips = vec![
        clip("c1", "fit", &["laugh"], 120),
        clip("c2", "heldout", &["speech"], 80),
    ];
    write_dump(&path, "none", &clips).unwrap();
    let (phone, all) = read_dump(&path, &|_| true).unwrap();
    assert_eq!(phone, "none");
    assert_eq!(all.len(), 2);
    // Bit for bit (the missing-value marker is a NaN, which never compares equal).
    let bits =
        |c: &ClipDump| -> Vec<u32> { c.frames.iter().flatten().map(|x| x.to_bits()).collect() };
    assert_eq!(bits(&all[0]), bits(&clips[0]));
    assert_eq!(all[0].steps.len(), 3);
    assert_eq!(all[1].row.classes, vec!["speech"]);
    let (_, held) = read_dump(&path, &|s| s == "heldout").unwrap();
    assert_eq!(held.len(), 1);
    assert_eq!(held[0].row.id, "c2");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn metrics_count_positives_negatives_and_speech_minutes() {
    let a = clip("p", "fit", &["laugh"], 120);
    let b = clip("n", "fit", &["speech"], 6020);
    let c = clip("x", "fit", &["scream"], 50);
    let fired = ClipSummary {
        max: [0.0, 0.9, 0.0, 0.0, 0.0],
        onsets: [0, 1, 0, 0, 0],
        speech_min: 1.0,
        ..ClipSummary::default()
    };
    let quiet = ClipSummary {
        speech_min: 1.0,
        ..ClipSummary::default()
    };
    let m = det_metrics(&[&a, &b, &c], &[fired, fired, quiet]);
    // Laugh: one positive caught; the speech clip and the scream clip are negatives.
    assert_eq!(
        (m[1].pos, m[1].hits, m[1].neg, m[1].false_clips),
        (1, 1, 2, 1)
    );
    assert!((m[1].fa_per_min() - 1.0).abs() < 1e-9);
    assert!((m[1].balanced() - 0.75).abs() < 1e-9);
    // Shout: the scream clip is neither a positive nor a negative (the laugh and the speech
    // clips are negatives).
    assert_eq!((m[2].pos, m[2].neg), (0, 2));
}

#[test]
fn auc_counts_ties_half() {
    assert!((auc(&mut [0.1, 0.2], &[0.3, 0.4]) - 1.0).abs() < 1e-12);
    assert!((auc(&mut [0.5, 0.5], &[0.5]) - 0.5).abs() < 1e-12);
    assert!((auc(&mut [], &[0.5]) - 0.5).abs() < 1e-12);
}

#[test]
fn replay_with_the_compiled_settings_is_deterministic() {
    let c = clip("r", "fit", &["speech"], 400);
    let a = replay_summary(&c, EventConfig::default());
    let b = replay_summary(&c, EventConfig::default());
    assert_eq!(a.max, b.max);
    assert_eq!(a.onsets, b.onsets);
}

#[test]
fn settings_parse_and_keep_memberships_monotonic() {
    let cfg = with_sets(&["cry_enter=0.5".to_owned()]).unwrap();
    assert!((cfg.cry_enter - 0.5).abs() < f32::EPSILON);
    assert!(with_sets(&["nope=1".to_owned()]).is_err());
    // A lo at or above its hi breaks the shape of a membership: refused.
    assert!(with_sets(&["laugh_cv_lo=0.9".to_owned()]).is_err());
    assert!(valid(&EventConfig::default()));
    assert!(valid(&previous()));
    let p = with_sets(&["previous".to_owned()]).unwrap();
    assert_eq!(p, previous());
    // Every searched setting reads back what it wrote.
    for c in coords() {
        let mut cfg = EventConfig::default();
        let v = c.values[0];
        (c.set)(&mut cfg, v);
        assert_eq!((c.get)(&cfg).to_bits(), v.to_bits(), "{}", c.name);
    }
}
