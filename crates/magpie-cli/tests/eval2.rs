//! The second primary evaluation: labels in the eval2 format, the restricted and low-arousal
//! counts, the per-source totals and the acceptance rule. All data here is made up: labels
//! are written by hand and the audio is a synthetic tone.

#![allow(
    clippy::float_cmp,
    reason = "the synthetic numbers are chosen so the results are exact"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the synthetic tone is scaled into the i16 range and its lengths are positive"
)]

use std::path::{Path, PathBuf};

use magpie_cli::eval::{
    ACCEPT_TOLERANCE, AcceptMetrics, CallBrief, FlagPoint, Flags, SetRun, TurnClass, TurnResult,
    accept_line, accept_metrics, by_source, classify, compare, eval2_calls_dir, evaluate_set,
    flag_line, parse_baseline, parse_label, source_rows, totals, turn_errors, turn_flagged,
    turn_flags, turn_line, verdict_lines,
};
use magpie_cli::phone::PhoneProfile;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("magpie-cli-eval2-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// A label as `train/build_eval2.py` writes it (made-up clips and speakers).
const EVAL2_LABEL: &str = r#"{
  "source": "made-up corpus (synthetic call)",
  "corpus": "made-up",
  "pattern": "escalation",
  "speakers": {"speaker 1": {"role": "op", "id": "made-up 1", "sex": "female"},
               "speaker 2": {"role": "caller", "id": "made-up 2", "sex": "male"}},
  "duration": 30.0,
  "turns": [
    {"start": 0.0, "end": 2.0, "role": "op", "speaker": "speaker 1", "emotion": "neutral",
     "intensity": "normal", "expected_stress": 15, "level": "XX", "clips": ["a1"]},
    {"start": 2.6, "end": 8.0, "role": "caller", "speaker": "speaker 2", "emotion": "neutral",
     "intensity": "normal", "expected_stress": 15, "level": "XX", "opening": true,
     "clips": ["b1", "b2"]},
    {"start": 8.6, "end": 10.0, "role": "caller", "speaker": "speaker 2", "emotion": "happy",
     "intensity": "low", "expected_stress": 20, "level": "LO", "clips": ["b3"]},
    {"start": 10.6, "end": 12.0, "role": "caller", "speaker": "speaker 2", "emotion": "fear",
     "intensity": "low", "expected_stress": 45, "level": "LO", "clips": ["b4"]},
    {"start": 12.6, "end": 14.0, "role": "caller", "speaker": "speaker 2", "emotion": "anger",
     "intensity": "medium", "expected_stress": 60, "level": "MD", "clips": ["b5"]},
    {"start": 14.6, "end": 16.0, "role": "caller", "speaker": "speaker 2", "emotion": "sadness",
     "intensity": "normal", "expected_stress": 60, "level": "XX", "clips": ["b6"]},
    {"start": 16.6, "end": 18.0, "role": "caller", "speaker": "speaker 2", "emotion": "anger",
     "intensity": "strong", "expected_stress": 75, "level": "HI", "clips": ["b7"]},
    {"start": 18.6, "end": 20.0, "role": "caller", "speaker": "speaker 2", "emotion": "fear",
     "intensity": "strong", "expected_stress": 80, "level": "shout", "shout": true,
     "clips": ["b8"]},
    {"start": 20.6, "end": 22.0, "role": "caller", "speaker": "speaker 2", "emotion": "shout",
     "intensity": "strong", "expected_stress": 80, "level": "shout", "shout": true,
     "affect": "neutral", "clips": ["b9"]},
    {"start": 22.6, "end": 26.0, "role": "caller", "speaker": "speaker 2", "emotion": "whisper",
     "intensity": "normal", "expected_stress": 45, "level": "XX", "restricted": true,
     "clips": ["b10"]},
    {"start": 26.6, "end": 30.0, "role": "caller", "speaker": "speaker 2", "emotion": "sleepy",
     "intensity": "normal", "expected_stress": 15, "level": "XX", "low_arousal": true,
     "clips": ["b11"]}
  ]
}"#;

#[test]
fn eval2_label_parses_and_its_mapping_gives_the_documented_classes() {
    use TurnClass::{Calm, Other, Strong};
    let label = parse_label(EVAL2_LABEL).expect("parse");
    assert_eq!(label.turns.len(), 11);
    let classes: Vec<TurnClass> = label
        .turns
        .iter()
        .map(|t| classify(t.emotion.as_deref(), t.intensity.as_deref()))
        .collect();
    assert_eq!(
        classes,
        vec![
            Calm, Calm, Calm, // neutral op, neutral opening, happy at low intensity
            Other, Other, // distress at low and medium intensity
            Strong, Strong, // unspecified intensity, high intensity
            Strong, // shouted distress
            Other,  // shouted with a non-distress affect
            Other, Other, // whispered, sleepy
        ]
    );
    let stress: Vec<f32> = label
        .turns
        .iter()
        .map(|t| t.expected_stress.expect("every eval2 turn has one"))
        .collect();
    assert_eq!(
        stress,
        vec![
            15.0, 15.0, 20.0, 45.0, 60.0, 60.0, 75.0, 80.0, 80.0, 45.0, 15.0
        ]
    );
    assert_eq!(label.turns[9].restricted, Some(true));
    assert_eq!(label.turns[10].low_arousal, Some(true));
    assert_eq!(label.turns[0].restricted, None);
    assert_eq!(label.turns[7].shout, Some(true));
}

fn flag(t: f64, speaker: u32, restricted: bool, low_arousal: bool) -> FlagPoint {
    FlagPoint {
        t,
        speaker,
        restricted,
        low_arousal,
    }
}

#[test]
fn a_turn_is_flagged_by_any_frame_of_its_speaker_inside_its_window() {
    let points = [
        flag(1.0, 0, true, false), // at the start: excluded
        flag(2.0, 1, true, true),  // other speaker
        flag(3.2, 0, false, true), // end + 0.2: included
        flag(3.3, 0, true, false), // after the tail
    ];
    assert!(!turn_flagged(&points, 1.0, 3.0, 0, |p| p.restricted));
    assert!(turn_flagged(&points, 1.0, 3.0, 0, |p| p.low_arousal));
    assert!(turn_flagged(&points, 1.0, 3.0, 1, |p| p.restricted));
    assert!(!turn_flagged(&[], 1.0, 3.0, 0, |p| p.restricted));
}

fn result(start: f64, end: f64, class: TurnClass, stress: Option<f64>) -> TurnResult {
    TurnResult {
        start,
        end,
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
fn turn_flags_count_hits_misses_and_flags_on_calm_turns() {
    let label = parse_label(
        r#"{"turns": [
          {"start": 0.0, "end": 2.0, "emotion": "neutral"},
          {"start": 2.0, "end": 4.0, "emotion": "whisper", "restricted": true},
          {"start": 4.0, "end": 6.0, "emotion": "whisper", "restricted": true},
          {"start": 6.0, "end": 8.0, "emotion": "sleepy", "low_arousal": true},
          {"start": 8.0, "end": 10.0, "emotion": "neutral"}
        ]}"#,
    )
    .expect("parse");
    let results = [
        result(0.0, 2.0, TurnClass::Calm, Some(20.0)),
        result(2.0, 4.0, TurnClass::Other, Some(50.0)),
        result(4.0, 6.0, TurnClass::Other, Some(25.0)),
        result(6.0, 8.0, TurnClass::Other, Some(20.0)),
        result(8.0, 10.0, TurnClass::Calm, Some(20.0)),
    ];
    let points = [
        flag(1.0, 0, true, false),  // calm turn flagged restricted
        flag(3.0, 0, true, false),  // the first whisper: hit
        flag(5.0, 0, false, false), // the second whisper: missed, read calm
        flag(7.0, 0, false, true),  // sleepy: hit
        flag(9.5, 0, false, true),  // calm turn flagged low arousal
    ];
    let f = turn_flags(&label.turns, &results, &points);
    assert_eq!(
        f,
        Flags {
            restricted_turns: 2,
            restricted_hits: 1,
            restricted_read_calm: 1,
            low_arousal_turns: 1,
            low_arousal_hits: 1,
            calm_turns: 2,
            calm_restricted: 1,
            calm_low_arousal: 1,
        }
    );
    let line = flag_line(&f);
    assert!(
        line.contains("restricted 1/2 flagged (1 read calm)"),
        "{line}"
    );
    assert!(line.contains("low arousal 1/1 flagged"), "{line}");
}

fn metrics(set: &str, sep: f64, mae: f64, strong_read_calm: usize) -> AcceptMetrics {
    AcceptMetrics {
        set: set.to_owned(),
        channel: "phone".to_owned(),
        calls: 10,
        turns: 100,
        sep: Some(sep),
        sep_lag: Some(sep + 1.0),
        mae: Some(mae),
        band_hits: 5,
        band_total: 10,
        strong_read_calm,
        strong_read_calm_lag: strong_read_calm,
        strong_turns: 40,
        flags: Flags::default(),
        turn_mae: Some(20.0),
        turn_mae_lag: Some(18.0),
        false_peaks: Some(10),
        calm_turns: 50,
        per_call: Vec::new(),
    }
}

#[test]
fn the_same_numbers_are_accepted() {
    let before = [
        metrics("staged", 20.0, 15.0, 4),
        metrics("eval2", 10.0, 30.0, 8),
    ];
    let v = compare(&before, &before);
    assert!(v.accepted, "{:?}", v.reasons);
    assert!(verdict_lines(&v).ends_with("VERDICT accepted (both evals agree)"));
    assert_eq!(v.changes.len(), 14);
}

#[test]
fn a_change_within_two_percent_is_accepted_and_beyond_is_rejected() {
    assert!((ACCEPT_TOLERANCE - 0.02).abs() < 1e-12);
    let before = [
        metrics("staged", 20.0, 15.0, 4),
        metrics("eval2", 10.0, 30.0, 8),
    ];
    // separation -1.5 % on eval2, error +1.5 % on staged: within the rule
    let small = [
        metrics("staged", 20.0, 15.225, 4),
        metrics("eval2", 9.85, 30.0, 8),
    ];
    assert!(compare(&before, &small).accepted);
    // separation -3 % on eval2 only: the evals disagree, rejected
    let sep = [
        metrics("staged", 22.0, 14.0, 3),
        metrics("eval2", 9.7, 30.0, 8),
    ];
    let v = compare(&before, &sep);
    assert!(!v.accepted);
    assert_eq!(v.reasons.len(), 1);
    assert!(
        v.reasons[0].starts_with("eval2: separation fell"),
        "{:?}",
        v.reasons
    );
    // call-score error +2.5 % on staged only: rejected
    let mae = [
        metrics("staged", 20.0, 15.375, 4),
        metrics("eval2", 12.0, 25.0, 6),
    ];
    let v = compare(&before, &mae);
    assert!(!v.accepted);
    assert!(
        v.reasons[0].starts_with("staged: call-score error rose"),
        "{:?}",
        v.reasons
    );
}

#[test]
fn more_distressed_turns_read_as_calm_on_either_set_is_rejected() {
    let before = [
        metrics("staged", 20.0, 15.0, 4),
        metrics("eval2", 10.0, 30.0, 8),
    ];
    let after = [
        metrics("staged", 25.0, 10.0, 4),
        metrics("eval2", 12.0, 25.0, 9),
    ];
    let v = compare(&before, &after);
    assert!(!v.accepted);
    assert_eq!(
        v.reasons,
        vec!["eval2: more strong turns read as calm (8 -> 9)"]
    );
}

#[test]
fn sets_that_differ_cannot_be_compared() {
    let before = [
        metrics("staged", 20.0, 15.0, 4),
        metrics("eval2", 10.0, 30.0, 8),
    ];
    // eval2 alone: the staged set is missing
    let v = compare(&before, &before[1..]);
    assert!(!v.accepted);
    assert!(v.reasons[0].starts_with("staged: in the baseline but not run"));
    // another channel
    let mut other = before.clone();
    other[1].channel = "none".to_owned();
    assert!(!compare(&before, &other).accepted);
    // another set
    let mut bigger = before.clone();
    bigger[1].turns += 1;
    assert!(!compare(&before, &bigger).accepted);
    // a set the baseline does not have
    assert!(!compare(&before[1..], &before).accepted);
    // a separation that can no longer be measured
    let mut gone = before.clone();
    gone[0].sep = None;
    assert!(!compare(&before, &gone).accepted);
}

#[test]
fn a_baseline_is_read_from_an_earlier_report() {
    let m = [
        metrics("staged", 20.0, 15.0, 4),
        metrics("eval2", 10.0, 30.0, 8),
    ];
    let report = serde_json::json!({
        "eval2": {"calls": [], "note": "other fields are ignored"},
        "acceptance": m,
        "verdict": null
    });
    let parsed = parse_baseline(&report.to_string()).expect("parse");
    assert_eq!(parsed, m.to_vec());
    assert!(parse_baseline("{}").is_err());
}

#[test]
fn the_accept_line_names_every_metric() {
    let line = accept_line(&metrics("eval2", 10.0, 30.0, 8));
    assert_eq!(
        line,
        "ACCEPT eval2  sep 10.0 (lag 11.0)  MAE 30.0  bands 5/10  strong<30 8/40 (lag 8)  \
         restricted 0/0 (read calm 0)  low-arousal 0/0  calm flagged 0+0/0  \
         turnMAE 20.0 (lag 18.0)  false peaks 10/50"
    );
}

fn brief(name: &str, score: f64, abs_error: f64, false_peaks: usize) -> CallBrief {
    CallBrief {
        name: name.to_owned(),
        score: Some(score),
        abs_error: Some(abs_error),
        false_peaks,
        calm_peak: Some(if false_peaks > 0 { 65.0 } else { 40.0 }),
    }
}

#[test]
fn turn_error_and_false_peaks_are_part_of_the_rule() {
    let before = [
        metrics("staged", 20.0, 15.0, 4),
        metrics("eval2", 10.0, 30.0, 8),
    ];
    // turn stress error +2.5 % on eval2: rejected
    let mut worse = before.clone();
    worse[1].turn_mae = Some(20.5);
    let v = compare(&before, &worse);
    assert_eq!(
        v.reasons,
        vec!["eval2: turn stress error rose by more than 2 % (20.00 -> 20.50)"]
    );
    // +1.5 %: within the rule
    worse[1].turn_mae = Some(20.3);
    assert!(compare(&before, &worse).accepted);
    // one more false peak on staged: rejected
    let mut peaks = before.clone();
    peaks[0].false_peaks = Some(11);
    let v = compare(&before, &peaks);
    assert_eq!(
        v.reasons,
        vec!["staged: more calm turns with a false peak (10 -> 11)"]
    );
    // a baseline recorded before the turn metrics existed cannot judge them
    let mut old = before.clone();
    old[0].turn_mae = None;
    old[0].false_peaks = None;
    let v = compare(&old, &before);
    assert_eq!(v.reasons.len(), 2, "{:?}", v.reasons);
}

#[test]
fn a_worse_call_error_passes_only_when_false_peaks_were_removed() {
    let mut before = [
        metrics("staged", 20.0, 15.0, 4),
        metrics("eval2", 10.0, 30.0, 8),
    ];
    before[0].per_call = vec![
        brief("angry-caller", 67.8, 18.2, 2),
        brief("calm-call", 20.0, 5.0, 1),
        brief("loud-call", 80.0, 4.0, 0),
    ];
    let mut after = before.clone();
    after[0].mae = Some(16.0);
    after[0].turn_mae = Some(19.0);
    after[0].false_peaks = Some(8);
    after[0].per_call = vec![
        brief("angry-caller", 47.0, 39.0, 0),
        brief("calm-call", 15.0, 0.0, 0),
        brief("loud-call", 79.0, 5.0, 0),
    ];
    let v = compare(&before, &after);
    assert!(v.accepted, "{:?}", v.reasons);
    assert_eq!(v.exceptions.len(), 1);
    assert_eq!(
        v.exception_calls,
        vec![
            "staged: angry-caller score 67.8 -> 47.0, error 18.2 -> 39.0, false peaks 2 -> 0, \
             calm-turn peak 65.0 -> 40.0"
        ]
    );
    let text = verdict_lines(&v);
    assert!(
        text.contains("VERDICT accepted with call-MAE exception (false peaks removed)"),
        "{text}"
    );
    assert!(
        text.contains("call-MAE exception: staged: angry-caller"),
        "{text}"
    );
    // the turn stress error did not improve: the call error rule applies
    let mut flat = after.clone();
    flat[0].turn_mae = Some(20.0);
    let v = compare(&before, &flat);
    assert!(!v.accepted);
    assert!(
        v.reasons[0].starts_with("staged: call-score error rose"),
        "{:?}",
        v.reasons
    );
    // false peaks did not fall: the call error rule applies
    let mut same_peaks = after.clone();
    same_peaks[0].false_peaks = Some(10);
    assert!(!compare(&before, &same_peaks).accepted);
}

#[test]
fn turn_errors_measure_turns_against_their_expected_stress() {
    let mut a = result(0.0, 2.0, TurnClass::Calm, Some(30.0));
    a.expected_stress = Some(15.0);
    a.stress_settled = Some(20.0);
    a.stress_max = Some(61.0);
    let mut b = result(2.0, 4.0, TurnClass::Strong, Some(50.0));
    b.expected_stress = Some(60.0);
    b.stress_max = Some(90.0);
    let mut c = result(4.0, 6.0, TurnClass::Calm, Some(20.0));
    c.expected_stress = None;
    c.stress_max = Some(60.0);
    let e = turn_errors(&[a, b, c]);
    assert_eq!(e.n, 2);
    assert_eq!(e.mae, Some(12.5));
    assert_eq!(e.mae_lag, Some(7.5));
    assert_eq!(e.calm_turns, 2);
    assert_eq!(e.false_peaks, 1);
    assert!(turn_line(&e).contains("turn MAE 12.5 (lag 7.5) over 2 turns; false peaks 1/2"));
}

#[test]
fn the_calls_directory_is_found_inside_the_set() {
    let dir = temp_dir("calls-dir");
    assert_eq!(eval2_calls_dir(&dir), dir);
    std::fs::create_dir_all(dir.join("calls")).expect("mkdir");
    assert_eq!(eval2_calls_dir(&dir), dir.join("calls"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A 16 kHz mono 16-bit WAV: `tone_s` seconds of a 180 Hz tone with a slow vibrato, then
/// `silence_s` seconds of silence.
fn write_tone(path: &Path, tone_s: f64, silence_s: f64) {
    let rate = 16_000_u32;
    let n_tone = (tone_s * f64::from(rate)) as usize;
    let n_silence = (silence_s * f64::from(rate)) as usize;
    let mut phase = 0.0_f64;
    let mut data = Vec::with_capacity(2 * (n_tone + n_silence));
    for i in 0..n_tone {
        let t = f64::from(u32::try_from(i).expect("short")) / f64::from(rate);
        let f0 = 180.0 + 15.0 * (2.0 * std::f64::consts::PI * 3.0 * t).sin();
        phase += 2.0 * std::f64::consts::PI * f0 / f64::from(rate);
        let x = 0.3 * phase.sin() + 0.1 * (2.0 * phase).sin() + 0.05 * (3.0 * phase).sin();
        data.extend_from_slice(&((x * 32_000.0) as i16).to_le_bytes());
    }
    data.resize(data.len() + 2 * n_silence, 0);
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&u32::try_from(36 + data.len()).expect("small").to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&u32::try_from(data.len()).expect("small").to_le_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).expect("write wav");
}

#[test]
fn a_set_is_evaluated_and_broken_down_by_source() {
    let dir = temp_dir("set");
    let calls = dir.join("calls");
    std::fs::create_dir_all(&calls).expect("mkdir");
    let label_a = r#"{"source": "made-up A", "turns": [
        {"start": 0.0, "end": 3.0, "speaker": "speaker 1", "emotion": "neutral",
         "expected_stress": 15},
        {"start": 3.0, "end": 6.0, "speaker": "speaker 1", "emotion": "whisper",
         "expected_stress": 45, "restricted": true}]}"#;
    let label_b = r#"{"source": "made-up B", "turns": [
        {"start": 0.0, "end": 3.0, "speaker": "speaker 1", "emotion": "neutral",
         "expected_stress": 15},
        {"start": 3.0, "end": 6.0, "speaker": "speaker 1", "emotion": "sleepy",
         "expected_stress": 15, "low_arousal": true}]}"#;
    std::fs::write(calls.join("a-call.json"), label_a).expect("write");
    std::fs::write(calls.join("b-call.json"), label_b).expect("write");
    std::fs::write(calls.join("c-no-audio.json"), label_b).expect("write");
    write_tone(&calls.join("a-call.wav"), 5.0, 1.0);
    write_tone(&calls.join("b-call.wav"), 5.0, 1.0);

    let phone = PhoneProfile::default();
    let calls_dir = eval2_calls_dir(&dir);
    let run = SetRun {
        labels: &calls_dir,
        audio: &calls_dir,
        wav_cache: None,
        phone: &phone,
        settle: 1.0,
    };
    let mut lines = Vec::new();
    let (reports, skipped) = evaluate_set(&run, |l| lines.push(l.to_owned())).expect("run");
    assert_eq!(reports.len(), 2);
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].name, "c-no-audio");
    assert_eq!(lines.len(), 3);
    assert!(lines[2].contains("skipped"), "{}", lines[2]);
    assert_eq!(reports[0].source.as_deref(), Some("made-up A"));

    let total = totals(&reports, skipped.len());
    assert_eq!(total.flags.restricted_turns, 1);
    assert_eq!(total.flags.low_arousal_turns, 1);
    assert_eq!(total.flags.calm_turns, 2);

    let groups = by_source(&reports);
    let keys: Vec<&str> = groups.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["made-up A", "made-up B"]);
    assert_eq!(groups["made-up A"].calls, 1);
    assert_eq!(groups["made-up A"].flags.restricted_turns, 1);
    assert_eq!(groups["made-up B"].flags.low_arousal_turns, 1);
    let rows = source_rows(&groups);
    assert_eq!(rows.lines().count(), 2);
    assert!(
        rows.lines()
            .next()
            .is_some_and(|l| l.starts_with("made-up A"))
    );
    assert!(rows.contains(" restricted "), "{rows}");
    assert!(rows.contains(" low-arousal "), "{rows}");

    let m = accept_metrics("eval2", &phone.describe(), &total);
    assert_eq!(m.calls, 2);
    assert_eq!(m.turns, 4);
    assert_eq!(m.flags.restricted_turns, 1);
    let _ = std::fs::remove_dir_all(&dir);
}
