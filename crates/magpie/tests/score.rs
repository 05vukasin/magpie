//! Call severity: the reference tests with the same numbers, plus edge cases.
//! Every fixture is a synthetic stress track at 10 Hz.

// Exact comparisons on purpose: the expected numbers are those of the reference
// implementation, and the port must match them bit for bit. Fixture tracks are built from
// small step counts, so the index/float casts are exact.
#![allow(
    clippy::assert_is_empty, // assert!(x.is_empty()) reads like the reference tests
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use magpie::score::{
    BETA, Band, CallScore, Reading, ReasonKind, ScoreBuilder, Step, VocalEvents, call_score,
    combine,
};

const HOP: f64 = 0.1;

/// Optional per-speaker cues of a span.
#[derive(Clone, Copy, Default)]
struct Cues {
    crying: Option<f32>,
    loudness_shift_db: Option<f32>,
    arousal: Option<f32>,
    constrained: Option<f32>,
}

/// `secs` seconds of one speaker at a constant stress, band +-5.
#[derive(Clone, Copy)]
struct Span {
    speaker: u32,
    secs: f64,
    stress: f32,
    cues: Cues,
}

fn sp(speaker: u32, secs: f64, stress: f32) -> Span {
    Span {
        speaker,
        secs,
        stress,
        cues: Cues::default(),
    }
}

fn sp_cues(speaker: u32, secs: f64, stress: f32, cues: Cues) -> Span {
    Span {
        speaker,
        secs,
        stress,
        cues,
    }
}

/// A track at 10 Hz, all speech; the step k (from 1) ends at k / 10 s.
fn track(spans: &[Span]) -> Vec<Step> {
    let mut out: Vec<Step> = Vec::new();
    for span in spans {
        let steps = (span.secs / HOP).round() as usize;
        for _ in 0..steps {
            let t = (out.len() + 1) as f64 / 10.0;
            let mut r = Reading::new(span.speaker, span.stress)
                .with_band(span.stress - 5.0, span.stress + 5.0);
            r.crying = span.cues.crying;
            r.loudness_shift_db = span.cues.loudness_shift_db;
            r.arousal = span.cues.arousal;
            r.constrained = span.cues.constrained;
            out.push(Step::voiced(t, r));
        }
    }
    out
}

fn has_reason(r: &CallScore, word: &str) -> bool {
    r.reasons.iter().any(|x| x.text.contains(word))
}

// ---- the reference tests ----

#[test]
fn calm_call_stays_calm() {
    let r = call_score(&track(&[sp(0, 60.0, 20.0), sp(1, 60.0, 25.0)]), HOP);
    assert!(r.score < 30.0);
    assert_eq!(r.band, Band::Calm);
    assert!(r.episodes.is_empty());
}

#[test]
fn half_second_spike_is_not_an_episode() {
    let r = call_score(
        &track(&[sp(0, 60.0, 20.0), sp(0, 0.5, 95.0), sp(0, 60.0, 20.0)]),
        HOP,
    );
    assert!(r.episodes.is_empty());
    assert!(r.score < 50.0);
}

#[test]
fn one_outburst_makes_the_call_serious_whatever_the_rest() {
    // 3 minutes calm, 3 seconds of high distress: an average would say "calm".
    let r = call_score(
        &track(&[sp(0, 90.0, 20.0), sp(0, 3.0, 88.0), sp(0, 90.0, 20.0)]),
        HOP,
    );
    assert_eq!(r.episodes.len(), 1);
    assert!(r.score >= 85.0);
    assert_eq!(r.band, Band::AcuteCrisis);
}

#[test]
fn two_outbursts_count_more_than_one() {
    let one = call_score(
        &track(&[sp(0, 60.0, 20.0), sp(0, 3.0, 80.0), sp(0, 60.0, 20.0)]),
        HOP,
    );
    let two = call_score(
        &track(&[
            sp(0, 60.0, 20.0),
            sp(0, 3.0, 80.0),
            sp(0, 20.0, 20.0),
            sp(0, 3.0, 80.0),
            sp(0, 60.0, 20.0),
        ]),
        HOP,
    );
    assert_eq!(two.episodes.len(), 2);
    assert!(two.score > one.score);
    assert!(one.score >= 78.0);
    assert!(two.score <= 100.0);
}

#[test]
fn crying_sets_a_floor() {
    let crying = Cues {
        crying: Some(0.9),
        ..Cues::default()
    };
    let r = call_score(
        &track(&[
            sp(0, 60.0, 30.0),
            sp_cues(0, 2.0, 45.0, crying),
            sp(0, 30.0, 30.0),
        ]),
        HOP,
    );
    assert!(r.score >= 90.0);
    assert!(has_reason(&r, "crying"));
}

#[test]
fn yelling_sets_a_floor() {
    let yelling = Cues {
        loudness_shift_db: Some(8.0),
        arousal: Some(0.8),
        ..Cues::default()
    };
    let r = call_score(
        &track(&[
            sp(0, 60.0, 30.0),
            sp_cues(0, 2.0, 55.0, yelling),
            sp(0, 30.0, 30.0),
        ]),
        HOP,
    );
    assert!(r.score >= 85.0);
    assert!(has_reason(&r, "shouting"));
}

#[test]
fn short_ghost_speaker_cannot_raise_the_score() {
    let crying = Cues {
        crying: Some(1.0),
        ..Cues::default()
    };
    let r = call_score(
        &track(&[sp(0, 60.0, 20.0), sp_cues(1, 2.0, 95.0, crying)]),
        HOP,
    );
    assert!(r.score < 40.0);
    assert!(r.episodes.is_empty());
}

#[test]
fn range_and_reasons() {
    let r = call_score(
        &track(&[sp(0, 30.0, 20.0), sp(0, 4.0, 75.0), sp(0, 30.0, 20.0)]),
        HOP,
    );
    assert!(r.lo <= r.score && r.score <= r.hi);
    assert!(r.reasons[0].text.contains("episode"));
    assert!(r.reasons[0].t.is_some());
    assert_eq!(r.reasons[0].kind, ReasonKind::Episodes);
}

#[test]
fn bands() {
    let got: Vec<Band> = [10.0, 35.0, 55.0, 75.0, 90.0]
        .iter()
        .map(|&x| Band::from_score(x))
        .collect();
    assert_eq!(
        got,
        [
            Band::Calm,
            Band::Tense,
            Band::Distressed,
            Band::HighlyDistressed,
            Band::AcuteCrisis
        ]
    );
    let labels: Vec<&str> = got.iter().map(|b| b.label()).collect();
    assert_eq!(
        labels,
        [
            "calm",
            "tense",
            "distressed",
            "highly distressed",
            "acute crisis"
        ]
    );
    assert_eq!(Band::NoSpeech.label(), "-");
}

#[test]
fn uncertain_peak_is_only_possible_and_counts_at_its_confident_level() {
    // A 2.5 s reading of 72 whose lower edge is only 42: a false alarm must not make the call
    // "highly distressed".
    let mut steps = track(&[sp(0, 60.0, 20.0), sp(0, 2.5, 72.0), sp(0, 60.0, 20.0)]);
    for step in &mut steps {
        if let Some(r) = step.active.as_mut()
            && r.stress == 72.0
        {
            r.stress_lo = Some(42.0);
        }
    }
    let r = call_score(&steps, HOP);
    assert_eq!(r.episodes.len(), 1);
    assert!(!r.episodes[0].confirmed);
    assert!(r.score < 50.0);
    assert!(has_reason(&r, "possible"));
}

#[test]
fn vocal_events_set_floors_at_call_level() {
    let mut steps = track(&[sp(0, 30.0, 25.0), sp(1, 30.0, 20.0)]);
    // 1.5 s of persistent crying, whoever was talking.
    for step in &mut steps[100..115] {
        step.events = VocalEvents {
            cry: true,
            shout: false,
            scream: false,
        };
    }
    // 0.6 s of screaming.
    for step in &mut steps[400..406] {
        step.events = VocalEvents {
            cry: false,
            shout: false,
            scream: true,
        };
    }
    let r = call_score(&steps, HOP);
    assert!(r.score >= 92.0);
    assert!(r.crying_s >= 1.0);
    assert!(r.screaming_s >= 0.5);
    assert!(has_reason(&r, "screaming"));
    assert!(has_reason(&r, "crying"));
}

#[test]
fn a_single_event_window_sets_no_floor() {
    let mut steps = track(&[sp(0, 30.0, 25.0)]);
    // 0.4 s: below the persistence needed for crying or shouting.
    for step in &mut steps[100..104] {
        step.events = VocalEvents {
            cry: true,
            shout: true,
            scream: false,
        };
    }
    assert!(call_score(&steps, HOP).score < 40.0);
}

// ---- the noisy-OR numbers from the design ----

#[test]
fn noisy_or_gives_85_91_95_and_never_exceeds_100() {
    assert!((combine(&[85.0], BETA) - 85.0).abs() < 1e-9);
    assert!((combine(&[85.0, 85.0], BETA) - 91.375).abs() < 1e-9);
    assert!((combine(&[85.0, 85.0, 85.0], BETA) - 95.040_625).abs() < 1e-9);
    assert_eq!(combine(&[85.0, 85.0], BETA).round(), 91.0);
    assert_eq!(combine(&[85.0, 85.0, 85.0], BETA).round(), 95.0);
    assert_eq!(combine(&[], BETA), 0.0);
    assert!(combine(&[100.0; 6], BETA) <= 100.0);
    assert!(combine(&[150.0, 90.0], BETA) <= 100.0);
    // the order of the input does not matter: the strongest always counts fully
    assert!((combine(&[40.0, 85.0], BETA) - combine(&[85.0, 40.0], BETA)).abs() < 1e-12);
}

// ---- edge cases ----

#[test]
fn empty_input_has_no_score_and_does_not_panic() {
    let r = call_score(&[], HOP);
    assert_eq!(r.band, Band::NoSpeech);
    assert_eq!(r.score, 0.0);
    assert!(r.episodes.is_empty() && r.reasons.is_empty() && r.speakers.is_empty());
    assert_eq!(r.speaker, None);
    assert_eq!(r.end_level, None);
}

#[test]
fn single_step_is_calm_without_episodes() {
    let r = call_score(&track(&[sp(0, 0.1, 90.0)]), HOP);
    assert!(r.episodes.is_empty());
    assert_eq!(r.score, 0.0);
    assert_eq!(r.band, Band::Calm);
    assert_eq!(r.speaker, Some(0));
    assert_eq!(r.end_level, Some(90.0));
    assert_eq!(r.reasons.len(), 1);
    assert_eq!(r.reasons[0].kind, ReasonKind::NoEpisode);
    assert_eq!(r.reasons[0].t, None);
}

#[test]
fn all_silence_has_no_score() {
    let steps: Vec<Step> = (1..=600)
        .map(|k| Step::silence(f64::from(k) / 10.0))
        .collect();
    let r = call_score(&steps, HOP);
    assert_eq!(r.band, Band::NoSpeech);
    assert_eq!(r.score, 0.0);
    assert!(r.reasons.is_empty());
}

#[test]
fn events_without_any_speech_give_no_score_like_the_reference() {
    let mut steps: Vec<Step> = (1..=100)
        .map(|k| Step::silence(f64::from(k) / 10.0))
        .collect();
    for step in &mut steps[10..30] {
        step.events.scream = true;
    }
    let r = call_score(&steps, HOP);
    assert_eq!(r.band, Band::NoSpeech);
    assert_eq!(r.screaming_s, 0.0);
}

#[test]
fn one_speaker_under_min_speaker_s_counts_for_nothing() {
    let crying = Cues {
        crying: Some(1.0),
        ..Cues::default()
    };
    let r = call_score(&track(&[sp_cues(0, 3.9, 95.0, crying)]), HOP);
    assert!(r.episodes.is_empty());
    assert_eq!(r.score, 0.0);
    assert_eq!(r.band, Band::Calm);
    assert_eq!(r.crying_s, 0.0);
    assert!(!has_reason(&r, "crying"));
    // the speaker is still described
    assert_eq!(r.speakers.len(), 1);
    assert!((r.speakers[0].crying_s - 3.9).abs() < 1e-9);
    assert!((r.speakers[0].speech_s - 3.9).abs() < 1e-9);
}

#[test]
fn episodes_exactly_gap_apart_merge() {
    // First outburst ends at 31.5 s, the next starts at 33.5 s: exactly 2 s apart.
    let r = call_score(
        &track(&[
            sp(0, 30.0, 20.0),
            sp(0, 1.5, 80.0),
            sp(0, 1.9, 20.0),
            sp(0, 1.5, 80.0),
            sp(0, 30.0, 20.0),
        ]),
        HOP,
    );
    assert_eq!(r.episodes.len(), 1);
    assert_eq!(r.episodes[0].start, 30.0);
    assert_eq!(r.episodes[0].end, 34.9);
}

#[test]
fn episodes_just_over_gap_apart_stay_separate() {
    // 0.1 s more of calm: 2.1 s apart.
    let r = call_score(
        &track(&[
            sp(0, 30.0, 20.0),
            sp(0, 1.5, 80.0),
            sp(0, 2.0, 20.0),
            sp(0, 1.5, 80.0),
            sp(0, 30.0, 20.0),
        ]),
        HOP,
    );
    assert_eq!(r.episodes.len(), 2);
}

#[test]
fn exactly_one_second_of_speech_makes_an_episode() {
    // Ten steps of 0.1 s sum to exactly 1.0 with the reference's pairwise summation.
    let r = call_score(
        &track(&[sp(0, 30.0, 20.0), sp(0, 1.0, 80.0), sp(0, 30.0, 20.0)]),
        HOP,
    );
    assert_eq!(r.episodes.len(), 1);
    assert!(r.episodes[0].confirmed);
    assert_eq!(r.episodes[0].peak, 80.0);
    let short = call_score(
        &track(&[sp(0, 30.0, 20.0), sp(0, 0.9, 80.0), sp(0, 30.0, 20.0)]),
        HOP,
    );
    assert!(short.episodes.is_empty());
}

#[test]
fn end_level_and_seconds_high_are_reported_beside() {
    let r = call_score(
        &track(&[sp(0, 60.0, 20.0), sp(0, 3.0, 88.0), sp(0, 30.0, 20.0)]),
        HOP,
    );
    assert_eq!(r.end_level, Some(20.0));
    assert!((r.seconds_high - 3.0).abs() < 1e-9);
    assert!(r.score >= 85.0);
}

#[test]
fn restricted_speech_is_reported_but_never_folded_in() {
    let quiet = Cues {
        constrained: Some(0.9),
        ..Cues::default()
    };
    let plain = call_score(&track(&[sp(0, 30.0, 20.0), sp(0, 5.0, 20.0)]), HOP);
    let r = call_score(
        &track(&[sp(0, 30.0, 20.0), sp_cues(0, 5.0, 20.0, quiet)]),
        HOP,
    );
    assert_eq!(r.score, plain.score);
    assert!((r.restricted_s - 5.0).abs() < 1e-9);
    assert!(
        r.reasons
            .iter()
            .any(|x| x.kind == ReasonKind::RestrictedSpeech)
    );
}

#[test]
fn builder_streams_the_same_result() {
    let steps = track(&[
        sp(0, 30.0, 20.0),
        sp(1, 10.0, 30.0),
        sp(0, 4.0, 75.0),
        sp(0, 30.0, 20.0),
    ]);
    let mut b = ScoreBuilder::new(HOP);
    for (i, step) in steps.iter().enumerate() {
        b.push(step);
        if i == 300 {
            assert_eq!(b.finish(), call_score(&steps[..=i], HOP));
        }
    }
    assert_eq!(b.finish(), call_score(&steps, HOP));
}

#[test]
fn degenerate_inputs_do_not_panic() {
    let steps = track(&[sp(0, 10.0, 70.0), sp(1, 10.0, 20.0)]);
    let _ = call_score(&steps, 0.0);
    let _ = call_score(&steps, -0.1);
    let _ = call_score(&steps, f64::NAN);
    let mut odd = steps.clone();
    for step in &mut odd {
        step.speech = -1.0;
        step.t = f64::NAN;
        if let Some(r) = step.active.as_mut() {
            r.stress = f32::NAN;
        }
    }
    let _ = call_score(&odd, HOP);
}
