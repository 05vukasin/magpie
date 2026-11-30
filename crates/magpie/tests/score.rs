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
    AlertKind, BETA, Band, CallScore, Config, Direction, NOT_NECESSARILY_CALM, Reading, ReasonKind,
    ScoreBuilder, Step, VocalEvents, call_score, call_score_with, combine,
};

const HOP: f64 = 0.1;

/// Optional per-speaker cues of a span.
#[derive(Clone, Copy, Default)]
struct Cues {
    crying: Option<f32>,
    loudness_shift_db: Option<f32>,
    arousal: Option<f32>,
    constrained: Option<f32>,
    flat: Option<f32>,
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
    append(&mut out, spans);
    out
}

/// Appends `secs` of silence (no active speaker) to a track.
fn append_silence(out: &mut Vec<Step>, secs: f64) {
    let steps = (secs / HOP).round() as usize;
    for _ in 0..steps {
        let t = (out.len() + 1) as f64 / 10.0;
        out.push(Step::silence(t));
    }
}

/// Appends spans of speech to a track.
fn append(out: &mut Vec<Step>, spans: &[Span]) {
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
            r.flat = span.cues.flat;
            out.push(Step::voiced(t, r));
        }
    }
}

fn has_reason(r: &CallScore, word: &str) -> bool {
    r.reasons.iter().any(|x| x.text.contains(word))
}

// ---- the reference tests ----

#[test]
fn calm_call_stays_calm() {
    let r = call_score(&track(&[sp(0, 60.0, 20.0), sp(1, 60.0, 25.0)]), HOP);
    assert!(r.score < 30.0);
    assert_eq!(r.band, Band::CalmMild);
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
    assert_eq!(r.band, Band::Severe);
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
            Band::CalmMild,
            Band::Noticeable,
            Band::Moderate,
            Band::Marked,
            Band::Severe
        ]
    );
    let labels: Vec<&str> = got.iter().map(|b| b.label()).collect();
    assert_eq!(
        labels,
        [
            "calm / mild",
            "noticeable",
            "moderate",
            "marked",
            "severe (vocal)"
        ]
    );
    assert_eq!(Band::NoSpeech.label(), "-");
}

#[test]
fn uncertain_peak_is_only_possible_and_counts_at_its_confident_level() {
    // A 2.5 s reading of 72 whose lower edge is only 42: a false alarm must not make the call
    // "marked".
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
    assert_eq!(r.band, Band::CalmMild);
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
    assert_eq!(r.band, Band::CalmMild);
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
            // a slice is a whole call: it ends at its last step
            assert_eq!(b.finish_at(step.t), call_score(&steps[..=i], HOP));
        }
    }
    let end = steps[steps.len() - 1].t;
    let whole = call_score(&steps, HOP);
    assert_eq!(b.finish_at(end), whole);
    assert_eq!(whole.call_end, Some(end));
    // the live score is the same, only without a known end
    let live = b.finish();
    assert_eq!(live.call_end, None);
    assert_eq!(live.score, whole.score);
    assert_eq!(live.episodes, whole.episodes);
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

// ---- bands in distress language (P1) ----

#[test]
fn bands_speak_of_distress_and_never_of_crisis_or_risk() {
    let cases = [
        (0.0, Band::CalmMild),
        (29.9, Band::CalmMild),
        (30.0, Band::Noticeable),
        (49.9, Band::Noticeable),
        (50.0, Band::Moderate),
        (70.0, Band::Marked),
        (84.9, Band::Marked),
        (85.0, Band::Severe),
        (100.0, Band::Severe),
        (f64::NAN, Band::CalmMild),
    ];
    for (score, band) in cases {
        assert_eq!(Band::from_score(score), band, "score {score}");
    }
    for band in [
        Band::NoSpeech,
        Band::CalmMild,
        Band::Noticeable,
        Band::Moderate,
        Band::Marked,
        Band::Severe,
    ] {
        let label = band.label();
        assert!(
            !label.contains("crisis") && !label.contains("risk"),
            "{label}"
        );
        assert_eq!(band.to_string(), label);
    }
    assert_eq!(Band::Severe.label(), "severe (vocal)");
}

// ---- safety alerts (P2) ----

#[test]
fn a_scream_raises_a_timestamped_alert_and_keeps_its_provisional_floor() {
    let mut steps = track(&[sp(0, 30.0, 25.0), sp(1, 30.0, 20.0)]);
    // 0.6 s of screaming, the steps ending at 40.1 to 40.6 s.
    for step in &mut steps[400..406] {
        step.events.scream = true;
    }
    let r = call_score(&steps, HOP);
    assert!(r.score >= 92.0);
    let screams: Vec<_> = r
        .alerts
        .iter()
        .filter(|a| a.kind == AlertKind::Scream)
        .collect();
    assert_eq!(screams.len(), 1);
    assert_eq!(screams[0].t_start, 40.0);
    assert_eq!(screams[0].t_end, 40.6);
    assert_eq!(screams[0].confidence, 1.0);
}

#[test]
fn scream_detections_close_together_form_one_alert_with_lower_confidence() {
    let mut steps = track(&[sp(0, 60.0, 25.0)]);
    // 0.3 s, a pause of 0.6 s, 0.3 s: one alert over 40.0 to 41.2 s, half of it detected.
    for i in (400..403).chain(409..412) {
        steps[i].events.scream = true;
    }
    let r = call_score(&steps, HOP);
    let screams: Vec<_> = r
        .alerts
        .iter()
        .filter(|a| a.kind == AlertKind::Scream)
        .collect();
    assert_eq!(screams.len(), 1);
    assert_eq!(screams[0].t_start, 40.0);
    assert_eq!(screams[0].t_end, 41.2);
    assert_eq!(screams[0].confidence, 0.5);
}

#[test]
fn a_too_short_scream_raises_no_alert() {
    let mut steps = track(&[sp(0, 30.0, 25.0)]);
    for step in &mut steps[100..104] {
        step.events.scream = true;
    }
    let r = call_score(&steps, HOP);
    assert!(r.alerts.iter().all(|a| a.kind != AlertKind::Scream));
}

#[test]
fn alerts_are_kept_when_nobody_spoke() {
    // 20 s of silence with a scream early on (long before the end: no cut-off)
    let mut steps: Vec<Step> = (1..=200)
        .map(|k| Step::silence(f64::from(k) / 10.0))
        .collect();
    for step in &mut steps[10..30] {
        step.events.scream = true;
    }
    let r = call_score(&steps, HOP);
    assert_eq!(r.band, Band::NoSpeech);
    assert_eq!(r.screaming_s, 0.0);
    assert_eq!(r.alerts.len(), 1);
    assert_eq!(r.alerts[0].kind, AlertKind::Scream);
    assert_eq!(r.alerts[0].t_start, 1.0);
    assert_eq!(r.alerts[0].t_end, 3.0);
}

#[test]
fn third_party_shouting_is_an_alert_and_never_changes_the_score() {
    let plain_steps = track(&[sp(0, 60.0, 25.0)]);
    let mut steps = plain_steps.clone();
    for step in &mut steps[100..120] {
        step.third_party_shout = Some(0.8);
    }
    // below the cue threshold: nothing
    for step in &mut steps[300..320] {
        step.third_party_shout = Some(0.3);
    }
    let plain = call_score(&plain_steps, HOP);
    let r = call_score(&steps, HOP);
    assert_eq!(r.score, plain.score);
    assert_eq!(r.reasons, plain.reasons);
    let shouts: Vec<_> = r
        .alerts
        .iter()
        .filter(|a| a.kind == AlertKind::ThirdPartyShouting)
        .collect();
    assert_eq!(shouts.len(), 1);
    assert_eq!(shouts[0].t_start, 10.0);
    assert_eq!(shouts[0].t_end, 12.0);
    assert_eq!(shouts[0].confidence, 0.8);
}

#[test]
fn a_call_cut_off_right_after_a_peak_raises_an_alert_once_it_has_ended() {
    // 60 s calm, 3 s at 88, then only 2 s before the call ends.
    let steps = track(&[sp(0, 60.0, 20.0), sp(0, 3.0, 88.0), sp(0, 2.0, 20.0)]);
    let r = call_score(&steps, HOP);
    assert_eq!(r.call_end, Some(65.0));
    let cut: Vec<_> = r
        .alerts
        .iter()
        .filter(|a| a.kind == AlertKind::CutOffAfterPeak)
        .collect();
    assert_eq!(cut.len(), 1);
    assert_eq!(cut[0].t_start, r.episodes[0].peak_at);
    assert_eq!(cut[0].t_end, 65.0);
    assert_eq!(cut[0].confidence, 1.0);

    // while the call goes on, no cut-off
    let mut b = ScoreBuilder::new(HOP);
    for step in &steps {
        b.push(step);
    }
    let live = b.finish();
    assert!(
        live.alerts
            .iter()
            .all(|a| a.kind != AlertKind::CutOffAfterPeak)
    );
    assert_eq!(live.score, r.score);

    // a call that went on for 30 s after the peak was not cut off
    let settled = call_score(
        &track(&[sp(0, 60.0, 20.0), sp(0, 3.0, 88.0), sp(0, 30.0, 20.0)]),
        HOP,
    );
    assert!(
        settled
            .alerts
            .iter()
            .all(|a| a.kind != AlertKind::CutOffAfterPeak)
    );
}

#[test]
fn restricted_speech_is_also_an_alert() {
    let quiet = Cues {
        constrained: Some(0.9),
        ..Cues::default()
    };
    let r = call_score(
        &track(&[sp(0, 30.0, 20.0), sp_cues(0, 5.0, 20.0, quiet)]),
        HOP,
    );
    assert_eq!(r.alerts.len(), 1);
    assert_eq!(r.alerts[0].kind, AlertKind::RestrictedSpeech);
    assert_eq!(r.alerts[0].t_start, 30.0);
    assert_eq!(r.alerts[0].t_end, 35.0);
    assert_eq!(r.alerts[0].confidence, 0.9);
    assert_eq!(AlertKind::RestrictedSpeech.label(), "restricted speech");
}

// ---- low vocal arousal (P3) ----

#[test]
fn flat_voice_suspends_the_calm_rule_and_is_not_called_calm() {
    let flat = Cues {
        flat: Some(0.9),
        ..Cues::default()
    };
    let plain = call_score(&track(&[sp(0, 40.0, 20.0), sp(0, 20.0, 20.0)]), HOP);
    let r = call_score(
        &track(&[sp(0, 40.0, 20.0), sp_cues(0, 20.0, 20.0, flat)]),
        HOP,
    );
    // plain: the confident level (lower edge 15); flat: the stress itself (20)
    assert_eq!(plain.score, 15.0);
    assert!(!plain.low_arousal);
    assert_eq!(plain.label(), "calm / mild");
    assert_eq!(r.score, 20.0);
    assert!(r.low_arousal);
    assert!((r.low_arousal_s - 20.0).abs() < 1e-9);
    assert_eq!(r.band, Band::CalmMild);
    assert_eq!(r.label(), NOT_NECESSARILY_CALM);
    assert!(r.reasons.iter().any(|x| x.kind == ReasonKind::LowArousal));
    let no_episode = r
        .reasons
        .iter()
        .find(|x| x.kind == ReasonKind::NoEpisode)
        .expect("no-episode reason");
    assert!(!no_episode.text.contains("confident"));
}

#[test]
fn a_short_flat_stretch_keeps_the_calm_rule() {
    // 5 s of 60: under the 20 % share
    let flat = Cues {
        flat: Some(0.9),
        ..Cues::default()
    };
    let plain = call_score(&track(&[sp(0, 55.0, 20.0), sp(0, 5.0, 20.0)]), HOP);
    let r = call_score(
        &track(&[sp(0, 55.0, 20.0), sp_cues(0, 5.0, 20.0, flat)]),
        HOP,
    );
    assert!(!r.low_arousal);
    assert_eq!(r.score, plain.score);
    assert!((r.low_arousal_s - 5.0).abs() < 1e-9);
    assert_eq!(r.label(), "calm / mild");
    // the share is tunable
    let cfg = Config {
        low_arousal_share: 0.05,
        ..Config::default()
    };
    let tuned = call_score_with(
        &track(&[sp(0, 55.0, 20.0), sp_cues(0, 5.0, 20.0, flat)]),
        HOP,
        cfg,
    );
    assert!(tuned.low_arousal);
}

#[test]
fn low_arousal_only_relabels_a_calm_looking_call() {
    let flat = Cues {
        flat: Some(0.9),
        ..Cues::default()
    };
    let r = call_score(
        &track(&[
            sp_cues(0, 30.0, 20.0, flat),
            sp(0, 3.0, 88.0),
            sp(0, 30.0, 20.0),
        ]),
        HOP,
    );
    assert!(r.low_arousal);
    assert_eq!(r.band, Band::Severe);
    assert_eq!(r.label(), "severe (vocal)");
}

// ---- start versus end (P4) ----

#[test]
fn trajectory_reports_settled_unchanged_and_rose() {
    let settled = call_score(&track(&[sp(0, 20.0, 70.0), sp(0, 40.0, 20.0)]), HOP);
    let tr = settled.trajectory.expect("trajectory");
    assert_eq!((tr.start, tr.end), (70.0, 20.0));
    assert_eq!(tr.change, -50.0);
    assert_eq!(tr.direction, Direction::Settled);
    assert!(
        settled
            .reasons
            .iter()
            .all(|x| x.kind != ReasonKind::EndedHigher)
    );

    let flat = call_score(&track(&[sp(0, 60.0, 20.0)]), HOP);
    let tr = flat.trajectory.expect("trajectory");
    assert_eq!((tr.start, tr.end, tr.change), (20.0, 20.0, 0.0));
    assert_eq!(tr.direction, Direction::Unchanged);

    let rose = call_score(&track(&[sp(0, 40.0, 20.0), sp(0, 20.0, 70.0)]), HOP);
    let tr = rose.trajectory.expect("trajectory");
    assert_eq!((tr.start, tr.end), (20.0, 70.0));
    assert_eq!(tr.direction, Direction::Rose);
    assert_eq!(Direction::Rose.label(), "rose");
    assert!(
        rose.reasons
            .iter()
            .any(|x| x.kind == ReasonKind::EndedHigher)
    );
}

#[test]
fn trajectory_counts_seconds_of_speech_and_is_tunable() {
    // 15 s at 20, 20 s of silence, 15 s at 35: the windows are the two stretches of speech.
    let mut steps = track(&[sp(0, 15.0, 20.0)]);
    append_silence(&mut steps, 20.0);
    append(&mut steps, &[sp(0, 15.0, 35.0)]);
    let r = call_score(&steps, HOP);
    let tr = r.trajectory.expect("trajectory");
    assert_eq!((tr.start, tr.end), (20.0, 35.0));
    assert_eq!(tr.direction, Direction::Rose);
    // a larger threshold calls the same change unchanged
    let cfg = Config {
        trajectory_delta: 20.0,
        ..Config::default()
    };
    let tuned = call_score_with(&steps, HOP, cfg);
    assert_eq!(
        tuned.trajectory.expect("trajectory").direction,
        Direction::Unchanged
    );
    // and a shorter window reads only the last 5 s
    let cfg = Config {
        trajectory_s: 5.0,
        ..Config::default()
    };
    let short = call_score_with(&track(&[sp(0, 30.0, 20.0), sp(0, 5.0, 45.0)]), HOP, cfg);
    let tr = short.trajectory.expect("trajectory");
    assert_eq!((tr.start, tr.end), (20.0, 45.0));
    assert_eq!(call_score(&[], HOP).trajectory, None);
}

// ---- tunable timing (P5) ----

/// 30 s calm, four 2 s bursts of 80 separated by 3, 4 and 5 s of pause, 30 s calm. The pauses
/// are calm speech, or silence when `silent`.
fn sobbing(silent: bool) -> Vec<Step> {
    let mut steps = track(&[sp(0, 30.0, 20.0)]);
    for (k, pause) in [3.0, 4.0, 5.0, 0.0].into_iter().enumerate() {
        append(&mut steps, &[sp(0, 2.0, 80.0)]);
        if k < 3 {
            if silent {
                append_silence(&mut steps, pause);
            } else {
                append(&mut steps, &[sp(0, pause, 20.0)]);
            }
        }
    }
    append(&mut steps, &[sp(0, 30.0, 20.0)]);
    steps
}

#[test]
fn a_longer_merge_gap_makes_sobbing_with_pauses_one_episode() {
    let long_gap = Config {
        gap_s: 8.0,
        ..Config::default()
    };
    for silent in [false, true] {
        let steps = sobbing(silent);
        let default = call_score(&steps, HOP);
        assert_eq!(default.episodes.len(), 4, "silent pauses: {silent}");
        let merged = call_score_with(&steps, HOP, long_gap);
        assert_eq!(merged.episodes.len(), 1, "silent pauses: {silent}");
        assert_eq!(merged.episodes[0].start, 30.0);
        assert_eq!(merged.episodes[0].end, 50.0);
        assert_eq!(merged.config.gap_s, 8.0);
    }
}

#[test]
fn every_constant_is_a_config_field_with_its_default() {
    let c = Config::default();
    assert_eq!(c, Config::DEFAULT);
    assert_eq!(c.gap_s, magpie::score::GAP);
    assert_eq!(c.min_episode_s, magpie::score::MIN_EPISODE_S);
    assert_eq!(c.cry_floor, magpie::score::CRY_FLOOR);
    assert_eq!(c.scream_floor, magpie::score::SCREAM_FLOOR);
    assert_eq!(c.yell_floor, magpie::score::YELL_FLOOR);
    assert_eq!(c.low_arousal_share, magpie::score::LOW_AROUSAL_SHARE);
    assert_eq!(c.trajectory_s, 15.0);
    assert_eq!(c.trajectory_delta, 10.0);
    assert_eq!(c.share_level, 50.0);
    assert_eq!(c.alert_gap_s, magpie::score::ALERT_GAP);
    assert_eq!(c.cutoff_s, magpie::score::CUTOFF_S);
}

// ---- duration-weighted companions (P6) ----

#[test]
fn duration_weighted_figures_are_reported_beside_a_peak_based_score() {
    // 30 s at 20, 10 s at 55, 10 s at 65: 20 of 50 s at or above 50, 10 s above 60.
    let r = call_score(
        &track(&[sp(0, 30.0, 20.0), sp(0, 10.0, 55.0), sp(0, 10.0, 65.0)]),
        HOP,
    );
    assert_eq!(r.speech_above_pct, Some(40.0));
    assert!((r.seconds_high - 10.0).abs() < 1e-9);
    assert_eq!(r.speakers[0].speech_above_pct, 40.0);
    // the headline is still the episode, not a mean (the mean is 36)
    assert!(r.score >= 60.0);
    assert!(r.speakers[0].mean < 40.0);
    assert_eq!(call_score(&[], HOP).speech_above_pct, None);
}

// ---- whose voice (P8) ----

#[test]
fn magpie_scores_whatever_speaker_it_is_given() {
    let r = call_score(&track(&[sp(7, 30.0, 20.0), sp(7, 4.0, 75.0)]), HOP);
    assert_eq!(r.speaker, Some(7));
    assert_eq!(r.speakers.len(), 1);
    assert_eq!(r.speakers[0].speaker, 7);
}
