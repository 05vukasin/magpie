//! The evaluation harness: label parsing, turn classes, metric functions on synthetic numbers,
//! the expected score and audio file matching. All data here is made up.

#![allow(
    clippy::float_cmp,
    reason = "the synthetic numbers are chosen so the results are exact"
)]

use std::path::{Path, PathBuf};

use magpie::events::EventScores;
use magpie::score::{Band, Reading, Step, call_score};
use magpie_cli::eval::{
    AudioMatch, Cost, HOP_S, Resolution, Stats, StressPoint, TurnClass, TurnResult, affect,
    classify, count_event_onsets, expected_call_score, find_audio, is_calm, is_strong, label_files,
    label_speaker_ids, labelled_events, matches_name, parse_label, resolve_audio, truth_steps,
    turn_mean_stress, turn_settled_stress,
};
use magpie_cli::run::{SpeakerKey, assign_ids, parse_turns, sample_index, whole_call};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("magpie-cli-eval-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn touch(path: &Path) {
    std::fs::write(path, b"x").expect("write file");
}

const LABEL: &str = r#"{
  "source": "a made-up staged call",
  "duration": 9.5,
  "notes": "extra fields are ignored",
  "turns": [
    {"start": 0.0, "end": 2.0, "role": "op", "speaker": "speaker 1", "emotion": "calm",
     "intensity": "normal", "expected_stress": 8, "text": "hello"},
    {"start": 2.5, "end": 6.0, "speaker": "speaker 2", "emotion": "fear",
     "expected_stress": 70, "scream": true},
    {"start": 6.5, "end": 9.5, "speaker": "speaker 1", "emotion": "neutral"}
  ]
}"#;

#[test]
fn label_with_missing_optional_fields_parses() {
    let label = parse_label(LABEL).expect("parse");
    assert_eq!(label.duration, Some(9.5));
    assert_eq!(label.turns.len(), 3);
    let fear = &label.turns[1];
    assert_eq!(fear.role, None);
    assert_eq!(fear.intensity, None);
    assert_eq!(fear.expected_stress, Some(70.0));
    assert_eq!(fear.scream, Some(true));
    assert_eq!(label.turns[2].expected_stress, None);
    assert_eq!(
        label.turns[0].speaker,
        SpeakerKey::Name("speaker 1".to_owned())
    );
    assert_eq!(label_speaker_ids(&label), vec![0, 1, 0]);
}

#[test]
fn label_without_source_or_duration_parses() {
    let label = parse_label(r#"{"turns": [{"start": 0, "end": 1, "speaker": 4}]}"#).unwrap();
    assert_eq!(label.source, None);
    assert_eq!(label.turns[0].speaker, SpeakerKey::Id(4));
    assert_eq!(label.turns[0].emotion, None);
}

#[test]
fn speaker_ids_follow_order_of_appearance_or_numbers() {
    let names = [
        SpeakerKey::Name("b".to_owned()),
        SpeakerKey::Name("a".to_owned()),
        SpeakerKey::Name("b".to_owned()),
    ];
    assert_eq!(assign_ids(&names), vec![0, 1, 0]);
    assert_eq!(
        assign_ids(&[SpeakerKey::Id(3), SpeakerKey::Id(1)]),
        vec![3, 1]
    );
    let mixed = [SpeakerKey::Id(7), SpeakerKey::Name("x".to_owned())];
    assert_eq!(assign_ids(&mixed), vec![0, 1]);
}

#[test]
fn turns_file_parses_names_and_numbers() {
    let segs = parse_turns(
        r#"[{"start": 0.0, "end": 1.5, "speaker": "op"},
            {"start": 1.5, "end": 3.0, "speaker": "caller"},
            {"start": 3.0, "end": 4.0}]"#,
    )
    .unwrap();
    let ids: Vec<u32> = segs.iter().map(|s| s.speaker).collect();
    assert_eq!(ids, vec![0, 1, 2]);
    assert_eq!(segs[1].start_s, 1.5);
}

#[test]
fn sample_indices_are_clamped() {
    assert_eq!(sample_index(-1.0, 100), 0);
    assert_eq!(sample_index(f64::NAN, 100), 0);
    assert_eq!(sample_index(0.001, 100), 16);
    assert_eq!(sample_index(10.0, 100), 100);
    let call = whole_call(&vec![0.0; 8_000]);
    assert_eq!(call.len(), 1);
    assert_eq!(call[0].end_s, 0.5);
}

#[test]
fn calm_and_strong_classes() {
    assert!(is_calm("calm"));
    assert!(is_calm("Neutral"));
    assert!(is_calm("joy"));
    assert!(!is_calm("surprise"));

    assert!(is_strong("anger", None));
    assert!(is_strong("sadness", Some("normal")));
    assert!(!is_strong("angry", Some("normal")));
    assert!(is_strong("angry", Some("strong")));
    assert!(is_strong("crying", Some("peak")));
    assert!(!is_strong("fear", Some("low")));
    assert!(!is_strong("fear", Some("moderate")));
    assert!(!is_strong("surprise", Some("strong")));
    assert!(!is_strong("calm", Some("strong")));

    assert_eq!(classify(Some("happy"), None), TurnClass::Calm);
    assert_eq!(classify(Some("fearful"), Some("strong")), TurnClass::Strong);
    assert_eq!(classify(Some("disgust"), Some("strong")), TurnClass::Other);
    assert_eq!(classify(None, None), TurnClass::Other);
}

fn point(t: f64, speaker: u32, stress: Option<f32>) -> StressPoint {
    StressPoint { t, speaker, stress }
}

#[test]
fn turn_stress_uses_the_turn_speaker_inside_the_window() {
    let points = [
        point(1.0, 0, Some(99.0)), // at the start: excluded
        point(1.5, 0, Some(10.0)),
        point(1.6, 1, Some(90.0)), // other speaker: excluded
        point(1.7, 0, None),       // warming up: excluded
        point(2.0, 0, Some(20.0)),
        point(2.2, 0, Some(30.0)), // end + 0.2: included
        point(2.3, 0, Some(99.0)), // past the tail: excluded
    ];
    assert_eq!(turn_mean_stress(&points, 1.0, 2.0, 0), Some(20.0));
    assert_eq!(turn_mean_stress(&points, 1.0, 2.0, 2), None);
}

#[test]
fn settled_turn_stress_skips_the_first_settle_seconds() {
    let points = [
        point(1.2, 0, Some(90.0)), // tracker still on the previous turn: excluded
        point(2.0, 0, Some(90.0)), // at start + settle: excluded
        point(2.5, 0, Some(20.0)),
        point(3.0, 0, Some(40.0)),
        point(3.2, 0, Some(60.0)), // end + 0.2: included
    ];
    assert_eq!(turn_settled_stress(&points, 1.0, 3.0, 0, 1.0), Some(40.0));
    // settle 0 (or a bad value) is the plain turn stress
    let plain = turn_mean_stress(&points, 1.0, 3.0, 0);
    assert_eq!(turn_settled_stress(&points, 1.0, 3.0, 0, 0.0), plain);
    assert_eq!(turn_settled_stress(&points, 1.0, 3.0, 0, f64::NAN), plain);
    assert_eq!(turn_settled_stress(&points, 1.0, 3.0, 0, -1.0), plain);
    // a turn too short for a reading after the settle time keeps its plain turn stress
    assert_eq!(turn_settled_stress(&points, 2.6, 2.9, 0, 1.0), Some(40.0));
}

fn turn(class: TurnClass, stress: Option<f64>) -> TurnResult {
    TurnResult {
        start: 0.0,
        end: 1.0,
        speaker: "speaker 1".to_owned(),
        speaker_id: 0,
        role: None,
        emotion: None,
        intensity: None,
        class,
        expected_stress: None,
        stress,
        stress_settled: stress,
        stress_max: stress,
    }
}

#[test]
fn affect_separates_calm_from_strong() {
    let turns = [
        turn(TurnClass::Calm, Some(10.0)),
        turn(TurnClass::Calm, Some(20.0)),
        turn(TurnClass::Strong, Some(25.0)),
        turn(TurnClass::Strong, Some(80.0)),
        turn(TurnClass::Strong, None),
        turn(TurnClass::Other, Some(60.0)),
    ];
    let a = affect(&turns);
    assert_eq!(a.calm.n, 2);
    assert_eq!(a.calm.mean, Some(15.0));
    assert_eq!((a.calm.min, a.calm.max), (Some(10.0), Some(20.0)));
    assert_eq!(a.strong.n, 2);
    assert_eq!(a.strong.mean, Some(52.5));
    assert_eq!((a.strong.min, a.strong.max), (Some(25.0), Some(80.0)));
    assert_eq!(a.separation, Some(37.5));
    assert_eq!(a.strong_read_calm, 1);
    assert_eq!(a.strong_unread, 1);

    let empty = affect(&[]);
    assert_eq!(empty.calm, Stats::default());
    assert_eq!(empty.separation, None);
}

#[test]
fn truth_steps_mirror_a_ten_hz_track() {
    let label = parse_label(
        r#"{"turns": [{"start": 0.0, "end": 1.0, "speaker": "a", "expected_stress": 40},
                      {"start": 1.5, "end": 2.0, "speaker": "b", "expected_stress": 10},
                      {"start": 2.0, "end": 3.0, "speaker": "a"}]}"#,
    )
    .unwrap();
    let ids = label_speaker_ids(&label);
    let steps = truth_steps(&label.turns, &ids, HOP_S);
    assert_eq!(steps.len(), 15);
    assert_eq!(steps[0].t, 0.1);
    assert_eq!(steps[9].t, 1.0);
    assert_eq!(steps[10].t, 1.6);
    assert_eq!(steps[14].t, 2.0);
    assert_eq!(steps[10].active.map(|r| r.speaker), Some(1));
    assert_eq!(steps[0].active.map(|r| r.stress), Some(40.0));
}

#[test]
fn expected_score_is_call_score_of_the_labels() {
    // 60 s calm at 20, then a 20 s outburst at 85, one speaker.
    let label = parse_label(
        r#"{"turns": [{"start": 0.0, "end": 60.0, "speaker": "caller", "expected_stress": 20},
                      {"start": 60.0, "end": 80.0, "speaker": "caller", "expected_stress": 85}]}"#,
    )
    .unwrap();
    let expected = expected_call_score(&label).expect("score");

    let manual: Vec<Step> = (1..=800)
        .map(|k| {
            let stress = if k <= 600 { 20.0 } else { 85.0 };
            Step::voiced(f64::from(k) / 10.0, Reading::new(0, stress))
        })
        .collect();
    assert_eq!(expected, call_score(&manual, HOP_S));
    assert!(expected.score > 70.0);
    assert!(matches!(expected.band, Band::Marked | Band::Severe));

    let no_expectation = parse_label(r#"{"turns": [{"start": 0, "end": 5, "speaker": "a"}]}"#);
    assert!(expected_call_score(&no_expectation.unwrap()).is_none());
}

#[test]
fn event_onsets_are_counted_per_speaker() {
    let cry = |v: f32| EventScores {
        cry: v,
        ..EventScores::default()
    };
    let shout = EventScores {
        shout: 0.8,
        ..EventScores::default()
    };
    let frames = [
        (0, cry(0.2)),
        (0, cry(0.6)),
        (1, shout),
        (0, cry(0.7)),
        (1, shout),
        (0, cry(0.1)),
        (0, cry(0.9)),
    ];
    let counts = count_event_onsets(frames.iter().map(|(s, e)| (*s, e)));
    assert_eq!((counts.cry, counts.shout, counts.scream), (2, 1, 0));

    // a score held at exactly 0.5 (a shout or scream whose hold time runs) is not an event
    let scream = |v: f32| EventScores {
        scream: v,
        ..EventScores::default()
    };
    let pending = [
        (0, scream(0.5)),
        (0, scream(0.2)),
        (0, scream(0.5)),
        (0, scream(0.7)),
    ];
    let counts = count_event_onsets(pending.iter().map(|(s, e)| (*s, e)));
    assert_eq!(counts.scream, 1);

    let label = parse_label(LABEL).unwrap();
    let labelled = labelled_events(&label.turns);
    assert_eq!((labelled.cry, labelled.shout, labelled.scream), (0, 0, 1));
}

#[test]
fn cost_per_second_of_audio() {
    let c = Cost::new(10.0, 0.5);
    assert_eq!(c.ms_per_audio_second, Some(50.0));
    assert_eq!(Cost::new(0.0, 0.1).ms_per_audio_second, None);
}

#[test]
fn audio_names_match_by_prefix() {
    assert!(matches_name("call-a-take1.wav", "call-a"));
    assert!(matches_name("call-a.wav", "call-a"));
    assert!(matches_name("call-a.mp3", "call-a"));
    assert!(!matches_name("call-ab.wav", "call-a"));
    assert!(!matches_name("call-a_take1.wav", "call-a"));
    assert!(!matches_name("other-call-a.wav", "call-a"));
}

#[test]
fn audio_files_are_found_and_resolved() {
    let audio = temp_dir("audio");
    let cache = temp_dir("cache");
    touch(&audio.join("call-b-take1.mp3"));
    touch(&audio.join("call-c-take1.mp3"));
    touch(&audio.join("call-c-take1.wav"));
    touch(&audio.join("call-d.txt"));

    assert_eq!(
        find_audio(&audio, "call-c").unwrap(),
        AudioMatch::Wav(audio.join("call-c-take1.wav"))
    );
    assert_eq!(
        find_audio(&audio, "call-b").unwrap(),
        AudioMatch::Encoded(audio.join("call-b-take1.mp3"))
    );
    assert_eq!(find_audio(&audio, "call-d").unwrap(), AudioMatch::Missing);

    let needs = resolve_audio(&audio, Some(&cache), "call-b").unwrap();
    assert_eq!(
        needs,
        Resolution::NeedsWav {
            source: audio.join("call-b-take1.mp3"),
            target: cache.join("call-b.wav"),
        }
    );
    assert!(
        needs
            .skip_reason()
            .unwrap()
            .starts_with("needs WAV: run ffmpeg -i ")
    );
    let no_cache = resolve_audio(&audio, None, "call-b").unwrap();
    assert!(
        matches!(no_cache, Resolution::NeedsWav { target, .. } if target == audio.join("call-b.wav"))
    );

    touch(&cache.join("call-b.wav"));
    assert_eq!(
        resolve_audio(&audio, Some(&cache), "call-b").unwrap(),
        Resolution::Ready(cache.join("call-b.wav"))
    );
    assert_eq!(
        resolve_audio(&audio, Some(&cache), "call-z").unwrap(),
        Resolution::Missing
    );

    let _ = std::fs::remove_dir_all(&audio);
    let _ = std::fs::remove_dir_all(&cache);
}

#[test]
fn label_files_are_sorted_and_skip_the_template() {
    let dir = temp_dir("labels");
    touch(&dir.join("call-b.json"));
    touch(&dir.join("call-a.json"));
    touch(&dir.join("TEMPLATE.json"));
    touch(&dir.join("readme.txt"));
    let names: Vec<String> = label_files(&dir)
        .unwrap()
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(names, vec!["call-a".to_owned(), "call-b".to_owned()]);
    let _ = std::fs::remove_dir_all(&dir);
}
