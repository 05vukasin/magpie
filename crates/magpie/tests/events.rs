//! Vocal event detectors on synthetic, hand-built frame features (no audio). Every value is
//! fictional: a "normal voice" around 170 Hz with fixed spectral cues and a small repeating
//! wobble, warmed into a speaker baseline, then shouted, whispered, screamed or paused frames.

// Frame indices (small) are cast to floats for the wobble pattern, scores that must be exactly
// zero are compared exactly, and single-letter names follow the detector notation.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

use magpie::baseline::SpeakerBaseline;
use magpie::events::{EventConfig, EventDetector, EventScores, REASON_NAMES};
use magpie::frame::FrameFeatures;

/// Median f0 of the fictional speaker, semitones re 100 Hz (about 168 Hz).
const F0: f32 = 9.0;
/// Median voiced level, dBFS.
const DB: f32 = -20.0;
/// Median alpha ratio, dB (low band over high band).
const ALPHA: f32 = 8.0;
/// Median Hammarberg index, dB.
const HAMMARBERG: f32 = 12.0;
/// Median CPPS, dB.
const CPPS: f32 = 12.0;

/// A small deterministic wobble in -1..1 so the baselines have a spread.
fn wobble(k: u64) -> f32 {
    ((k % 7) as f32 - 3.0) / 3.0
}

/// One frame of the fictional speaker's normal voiced speech.
fn normal(k: u64) -> FrameFeatures {
    let j = wobble(k);
    FrameFeatures {
        index: k,
        t_ms: k * 10,
        db: DB + 1.5 * j,
        loudness_db: DB,
        pause: false,
        voiced: true,
        voicing_p: 0.9,
        f0_st: Some(F0 + 0.9 * j),
        tilt: -6.0 + 0.3 * j,
        alpha: ALPHA + 0.9 * j,
        hammarberg: HAMMARBERG + 0.9 * j,
        hf_ratio: 0.15 + 0.01 * j,
        flatness: 0.12 + 0.01 * j,
        centroid: 1200.0,
        rolloff: 2400.0,
        cpps: Some(CPPS + 0.6 * j),
    }
}

/// An unvoiced consonant inside normal speech.
fn consonant(k: u64) -> FrameFeatures {
    FrameFeatures {
        voiced: false,
        voicing_p: 0.3,
        f0_st: None,
        cpps: None,
        db: DB - 6.0,
        flatness: 0.3,
        hf_ratio: 0.4,
        ..normal(k)
    }
}

/// A silent frame inside a pause.
fn pause(k: u64) -> FrameFeatures {
    FrameFeatures {
        pause: true,
        voiced: false,
        voicing_p: 0.05,
        f0_st: None,
        cpps: None,
        db: -70.0,
        loudness_db: -60.0,
        flatness: 0.9,
        ..normal(k)
    }
}

/// Shouted: f0 +10 st, alpha 6 dB below the median, Hammarberg down, more high band, still
/// periodic, and at the usual level (the phone AGC took the loudness away).
fn shouted(k: u64) -> FrameFeatures {
    let f = normal(k);
    FrameFeatures {
        f0_st: Some(F0 + 10.0),
        alpha: ALPHA - 6.0,
        hammarberg: HAMMARBERG - 4.0,
        hf_ratio: 0.25,
        ..f
    }
}

/// Whispered: unvoiced but above the noise floor, flat spectrum, 12 dB under the voiced level.
fn whispered(k: u64) -> FrameFeatures {
    FrameFeatures {
        voiced: false,
        voicing_p: 0.15,
        f0_st: None,
        cpps: None,
        db: DB - 12.0,
        loudness_db: DB - 12.0,
        flatness: 0.45,
        hf_ratio: 0.35,
        ..normal(k)
    }
}

/// Scream-like: f0 +15 st, barely periodic, CPPS collapsed, flatter and brighter spectrum.
fn screamed(k: u64) -> FrameFeatures {
    FrameFeatures {
        f0_st: Some(F0 + 15.0),
        voicing_p: 0.66,
        cpps: Some(4.0),
        flatness: 0.4,
        hf_ratio: 0.45,
        alpha: ALPHA - 8.0,
        db: DB + 3.0,
        ..normal(k)
    }
}

/// A baseline warmed with 15 s of normal voice.
fn warm_baseline() -> SpeakerBaseline {
    let mut b = SpeakerBaseline::default();
    for k in 0..1500 {
        b.update(&normal(k));
    }
    assert!(b.is_warm());
    b
}

/// A detector that has heard 3 s of normal voice (its running spectral means are ready).
fn primed(b: &SpeakerBaseline) -> (EventDetector, u64) {
    let mut d = EventDetector::new(EventConfig::default());
    let mut k = 0;
    while k < 300 {
        d.push(&normal(k), b);
        k += 1;
    }
    (d, k)
}

/// Pushes `n` frames made by `make`, returning the scores of each.
fn run(
    d: &mut EventDetector,
    b: &SpeakerBaseline,
    k: &mut u64,
    n: u64,
    make: fn(u64) -> FrameFeatures,
) -> Vec<EventScores> {
    let mut out = Vec::new();
    for _ in 0..n {
        out.push(d.push(&make(*k), b));
        *k += 1;
    }
    out
}

fn max_of(s: &[EventScores], pick: fn(&EventScores) -> f32) -> f32 {
    s.iter().map(pick).fold(0.0, f32::max)
}

#[test]
fn normal_voice_scores_stay_low() {
    let b = warm_baseline();
    let mut d = EventDetector::new(EventConfig::default());
    let mut out = Vec::new();
    // 20 s of speech: mostly voiced, an unvoiced consonant every tenth frame, and a 300 ms
    // pause every 2 s.
    for k in 0..2000u64 {
        let f = if k % 200 >= 170 {
            pause(k)
        } else if k % 10 == 0 {
            consonant(k)
        } else {
            normal(k)
        };
        out.push(d.push(&f, &b));
    }
    assert!(max_of(&out, |s| s.shout) < 0.2);
    assert!(max_of(&out, |s| s.scream) < 0.2);
    assert!(max_of(&out, |s| s.restricted) < 0.2);
    assert!(out.iter().all(|s| s.cry == 0.0 && s.laugh == 0.0));
}

#[test]
fn one_second_shout_is_detected() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let out = run(&mut d, &b, &mut k, 100, shouted);
    let last = out.last().copied().unwrap_or_default();
    assert!(last.shout > 0.5, "shout {}", last.shout);
    // Shouting is periodic: it is not a scream.
    assert!(max_of(&out, |s| s.scream) < 0.2);
    // The hold: no value above 0.5 in the first 300 ms.
    assert!(out.iter().take(30).all(|s| s.shout <= 0.5));
}

#[test]
fn shout_blip_of_100_ms_is_not_a_shout() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let mut out = run(&mut d, &b, &mut k, 10, shouted);
    out.extend(run(&mut d, &b, &mut k, 100, normal));
    assert!(max_of(&out, |s| s.shout) <= 0.5);
}

#[test]
fn no_shout_before_the_baseline_is_warm() {
    let b = SpeakerBaseline::default();
    let mut d = EventDetector::default();
    let mut k = 0;
    let out = run(&mut d, &b, &mut k, 200, shouted);
    assert!(out.iter().all(|s| s.shout == 0.0));
}

#[test]
fn three_seconds_of_whisper_is_restricted() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let out = run(&mut d, &b, &mut k, 300, whispered);
    // Not before 2 s of whisper-like frames.
    assert!(out.iter().take(200).all(|s| s.restricted <= 0.5));
    let last = out.last().copied().unwrap_or_default();
    assert!(last.restricted > 0.5, "restricted {}", last.restricted);
    assert!(max_of(&out, |s| s.shout) < 0.2);
    assert!(max_of(&out, |s| s.scream) < 0.2);
}

#[test]
fn three_seconds_of_pause_is_not_restricted() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let out = run(&mut d, &b, &mut k, 300, pause);
    assert!(out.iter().all(|s| s.restricted == 0.0));
}

#[test]
fn whisper_before_warm_up_is_weaker() {
    let cold = SpeakerBaseline::default();
    let mut d = EventDetector::default();
    let mut k = 0;
    let out = run(&mut d, &cold, &mut k, 300, whispered);
    let last = out.last().copied().unwrap_or_default();
    assert!(last.restricted > 0.5, "restricted {}", last.restricted);
    assert!(last.restricted < 0.7, "restricted {}", last.restricted);
}

#[test]
fn voiced_speech_releases_restricted() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    run(&mut d, &b, &mut k, 300, whispered);
    let out = run(&mut d, &b, &mut k, 300, normal);
    let last = out.last().copied().unwrap_or_default();
    assert!(last.restricted < 0.2, "restricted {}", last.restricted);
}

#[test]
fn scream_burst_of_400_ms_is_detected() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let out = run(&mut d, &b, &mut k, 40, screamed);
    let peak = max_of(&out, |s| s.scream);
    assert!(peak > 0.5, "scream {peak}");
    // The hold: no value above 0.5 in the first 150 ms.
    assert!(out.iter().take(15).all(|s| s.scream <= 0.5));
}

#[test]
fn five_semitone_rise_is_not_a_scream() {
    fn raised(k: u64) -> FrameFeatures {
        FrameFeatures {
            f0_st: Some(F0 + 5.0),
            ..normal(k)
        }
    }
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let out = run(&mut d, &b, &mut k, 100, raised);
    assert!(max_of(&out, |s| s.scream) < 0.2);
}

#[test]
fn reasons_name_the_memberships() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    run(&mut d, &b, &mut k, 50, shouted);
    let reasons = d.last_reasons();
    assert_eq!(reasons.len(), REASON_NAMES.len());
    for ((name, value), expected) in reasons.iter().zip(REASON_NAMES) {
        assert_eq!(*name, expected);
        assert!((0.0..=1.0).contains(value), "{name} {value}");
    }
    let get = |n: &str| {
        reasons
            .iter()
            .find(|(name, _)| *name == n)
            .map_or(-1.0, |r| r.1)
    };
    assert!(get("shout.pitch") > 0.99);
    assert!(get("shout.spectral") > 0.99);
    assert!(get("shout.periodic") > 0.99);
    assert!(get("restricted.frame") < 0.01);
}

#[test]
fn reset_clears_state() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    run(&mut d, &b, &mut k, 100, shouted);
    run(&mut d, &b, &mut k, 300, whispered);
    d.reset();
    let mut fresh = EventDetector::default();
    for j in 0..200 {
        let f = if j < 100 { normal(j) } else { whispered(j) };
        assert_eq!(d.push(&f, &b), fresh.push(&f, &b));
    }
}

#[test]
fn same_input_gives_same_output() {
    let b = warm_baseline();
    let make = |k: u64| match (k / 50) % 6 {
        0 => normal(k),
        1 => shouted(k),
        2 => consonant(k),
        3 => whispered(k),
        4 => screamed(k),
        _ => pause(k),
    };
    let mut a = EventDetector::default();
    let mut c = EventDetector::default();
    let xs: Vec<EventScores> = (0..1200).map(|k| a.push(&make(k), &b)).collect();
    let ys: Vec<EventScores> = (0..1200).map(|k| c.push(&make(k), &b)).collect();
    assert_eq!(xs, ys);
}
