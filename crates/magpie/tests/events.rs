//! Vocal event detectors on synthetic, hand-built frame features (no audio). Every value is
//! fictional: a "normal voice" around 170 Hz with fixed spectral cues and a small repeating
//! wobble, warmed into a speaker baseline, then shouted, whispered, screamed or paused frames.
//! The crying, laughing and roughness tests also build the envelope modulation cues of each
//! hop by hand, as the modulation analyzer would report them.

// Frame indices (small) are cast to floats for the wobble pattern, scores that must be exactly
// zero are compared exactly, and single-letter names follow the detector notation.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

use magpie::baseline::SpeakerBaseline;
use magpie::events::{EventConfig, EventDetector, EventInput, EventScores, REASON_NAMES};
use magpie::frame::FrameFeatures;
use magpie::modulation::ModFeatures;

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
/// Median energy ratio (2.5 to 3.4 kHz over 0.3 to 1 kHz) of the voiced frames, dB.
const ER: f32 = -25.0;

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
        er: ER + 0.9 * j,
        flatness: 0.12 + 0.01 * j,
        centroid: 1200.0,
        rolloff: 2400.0,
        cpps: Some(CPPS + 0.6 * j),
        cpps_all: CPPS + 0.6 * j,
    }
}

/// An unvoiced consonant inside normal speech.
fn consonant(k: u64) -> FrameFeatures {
    FrameFeatures {
        voiced: false,
        voicing_p: 0.3,
        f0_st: None,
        cpps: None,
        cpps_all: 5.0,
        er: -5.0,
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

/// Whispered at the speaker's usual level (phone AGC or loudness normalisation took the level
/// cue away), with a spectrum that is not flat: only the missing periodicity and the brighter
/// spectrum remain. The pitch tracker still reports a weak f0 on one frame in five.
fn whispered_level(k: u64) -> FrameFeatures {
    let voiced = k.is_multiple_of(5);
    FrameFeatures {
        voiced,
        voicing_p: if voiced { 0.55 } else { 0.45 },
        f0_st: voiced.then_some(F0),
        cpps: voiced.then_some(6.5),
        cpps_all: 6.5,
        er: -8.0,
        flatness: 0.15,
        hf_ratio: 0.35,
        ..normal(k)
    }
}

/// Breathy but phonated voice: a little less periodic and a little brighter than usual.
fn breathy_voice(k: u64) -> FrameFeatures {
    FrameFeatures {
        voicing_p: 0.7,
        cpps: Some(CPPS - 1.5),
        cpps_all: CPPS - 1.5,
        er: ER + 3.0,
        flatness: 0.2,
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
fn level_whisper_is_restricted_by_the_whisper_cue() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let out = run(&mut d, &b, &mut k, 300, whispered_level);
    assert!(out.iter().take(200).all(|s| s.restricted <= 0.5));
    let last = out.last().copied().unwrap_or_default();
    assert!(last.restricted > 0.5, "restricted {}", last.restricted);
    assert!(reason(&d, "restricted.whisper") > 0.99);
    // Without the whisper cue the unvoiced, quiet and flat cues miss it.
    let off = EventConfig {
        whisper_er_rise_lo_db: f32::INFINITY,
        ..EventConfig::default()
    };
    let mut d = EventDetector::new(off);
    let mut k = 0;
    run(&mut d, &b, &mut k, 300, normal);
    let out = run(&mut d, &b, &mut k, 300, whispered_level);
    assert!(max_of(&out, |s| s.restricted) < 0.2);
}

#[test]
fn level_whisper_needs_the_speakers_usual_voice_first() {
    // Cold start: no running periodicity or energy ratio of the speaker yet.
    let cold = SpeakerBaseline::default();
    let mut d = EventDetector::default();
    let mut k = 0;
    let out = run(&mut d, &cold, &mut k, 300, whispered_level);
    assert!(max_of(&out, |s| s.restricted) < 0.2);
}

#[test]
fn breathy_voice_and_consonants_are_not_whisper() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let out = run(&mut d, &b, &mut k, 500, breathy_voice);
    assert!(max_of(&out, |s| s.restricted) < 0.2);
    // A third of the frames unvoiced, bright and aperiodic (fricatives): far from 2 s in 3 s.
    let out = run(&mut d, &b, &mut k, 500, |k| {
        if k % 3 == 0 { consonant(k) } else { normal(k) }
    });
    assert!(max_of(&out, |s| s.restricted) < 0.5);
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
fn scream_burst_of_500_ms_is_detected() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let out = run(&mut d, &b, &mut k, 50, screamed);
    let peak = max_of(&out, |s| s.scream);
    assert!(peak > 0.5, "scream {peak}");
    // Persistence: 300 ms of high frame scores before anything passes 0.5.
    assert!(out.iter().take(29).all(|s| s.scream <= 0.5));
}

#[test]
fn scream_needs_persistence_not_a_spike() {
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    // 200 ms of scream-like frames between normal voice: shorter than the 300 ms needed
    run(&mut d, &b, &mut k, 100, normal);
    let out = run(&mut d, &b, &mut k, 20, screamed);
    let tail = run(&mut d, &b, &mut k, 100, normal);
    let peak = max_of(&out, |s| s.scream).max(max_of(&tail, |s| s.scream));
    assert!(peak <= 0.5, "scream {peak}");
}

#[test]
fn harmonic_jump_of_the_f0_tracker_is_not_a_scream() {
    // the tracker jumps to the third harmonic (+19 st) for 80 ms out of every 200 ms, with a
    // barely periodic voice: each jump is shorter than the 300 ms a scream needs
    fn jumpy(k: u64) -> FrameFeatures {
        let jump = k % 20 < 8;
        FrameFeatures {
            f0_st: Some(if jump { F0 + 19.0 } else { F0 }),
            voicing_p: 0.66,
            ..normal(k)
        }
    }
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let out = run(&mut d, &b, &mut k, 300, jumpy);
    assert!(max_of(&out, |s| s.scream) <= 0.5);
}

#[test]
fn unvoiced_frames_after_high_pitch_are_not_irregular_phonation() {
    // raised (not screamed) pitch alternating with unvoiced, flat, noisy consonants
    fn speech(k: u64) -> FrameFeatures {
        if k % 10 < 6 {
            FrameFeatures {
                f0_st: Some(F0 + 13.0),
                ..normal(k)
            }
        } else {
            FrameFeatures {
                voiced: false,
                voicing_p: 0.1,
                f0_st: None,
                cpps: None,
                flatness: 0.5,
                hf_ratio: 0.5,
                ..normal(k)
            }
        }
    }
    let b = warm_baseline();
    let (mut d, mut k) = primed(&b);
    let out = run(&mut d, &b, &mut k, 300, speech);
    assert!(max_of(&out, |s| s.scream) <= 0.5);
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

/// Modulation cues of ordinary speech: a weak, irregular syllable rhythm near 4.5 Hz, no clear
/// breathing rhythm, one burst in the last 4 s, a smooth envelope.
fn speech_mod(k: u64) -> ModFeatures {
    ModFeatures {
        index: k,
        t_ms: k * 10,
        roughness: 0.3,
        roughness_db: -3.0,
        syll_hz: Some(4.5),
        syll_strength: 0.45,
        syll_regularity: Some(0.45),
        breath_hz: Some(0.5),
        breath_strength: 0.25,
        bursts_4s: 1,
        burst_mean_ms: 600.0,
    }
}

/// Modulation cues of a laugh: a strong, metronomic syllable train at 5 Hz.
fn laugh_mod(k: u64) -> ModFeatures {
    ModFeatures {
        syll_hz: Some(5.0),
        syll_strength: 0.75,
        syll_regularity: Some(0.08),
        breath_hz: None,
        breath_strength: 0.05,
        bursts_4s: 0,
        burst_mean_ms: 0.0,
        ..speech_mod(k)
    }
}

/// Modulation cues of sobbing: bursts paced at 0.8 Hz, three long bursts in the last 4 s, no
/// syllable train.
fn sob_mod(k: u64) -> ModFeatures {
    ModFeatures {
        syll_hz: None,
        syll_strength: 0.1,
        syll_regularity: None,
        breath_hz: Some(0.8),
        breath_strength: 0.6,
        bursts_4s: 3,
        burst_mean_ms: 750.0,
        ..speech_mod(k)
    }
}

/// A breathy, unvoiced but audible frame (aspiration or inhalation): noisy and quieter.
fn breathy(k: u64) -> FrameFeatures {
    FrameFeatures {
        voiced: false,
        voicing_p: 0.2,
        f0_st: None,
        cpps: None,
        db: DB - 8.0,
        flatness: 0.4,
        hf_ratio: 0.3,
        ..normal(k)
    }
}

/// Laughing, frame `j` of the laugh: 200 ms syllables, 120 ms of aspiration then 80 ms of a
/// vowel 6 st above the speaker's median.
fn laughing(k: u64, j: u64) -> (FrameFeatures, ModFeatures) {
    let f = if j % 20 < 12 {
        breathy(k)
    } else {
        FrameFeatures {
            f0_st: Some(F0 + 6.0),
            voicing_p: 0.8,
            ..normal(k)
        }
    };
    (f, laugh_mod(k))
}

/// Raise of the crying voice over the speaker's median, semitones: about 340 Hz for the
/// fictional speaker, high for the population too (crying clips sit near 400 Hz).
const CRY_RISE: f32 = 12.0;

/// Sobbing, frame `j` of the cry: cycles of 1.25 s (0.8 Hz), a 750 ms voiced burst
/// [`CRY_RISE`] above the median with low voicing probability and collapsed CPPS, then a
/// 500 ms noisy inhalation.
fn crying(k: u64, j: u64) -> (FrameFeatures, ModFeatures) {
    let f = if j % 125 < 75 {
        FrameFeatures {
            f0_st: Some(F0 + CRY_RISE),
            voicing_p: 0.6,
            cpps: Some(6.0),
            ..normal(k)
        }
    } else {
        breathy(k)
    };
    (f, sob_mod(k))
}

/// Ordinary speech with its modulation cues (consonants, a pause every 2 s).
fn speaking(k: u64, j: u64) -> (FrameFeatures, ModFeatures) {
    let f = if j % 200 >= 170 {
        pause(k)
    } else if j.is_multiple_of(10) {
        consonant(k)
    } else {
        normal(k)
    };
    (f, speech_mod(k))
}

/// High-pitched (+15 st), slightly less periodic voice with a smooth envelope.
fn high_smooth(k: u64, _j: u64) -> (FrameFeatures, ModFeatures) {
    let f = FrameFeatures {
        f0_st: Some(F0 + 15.0),
        voicing_p: 0.75,
        ..normal(k)
    };
    (f, speech_mod(k))
}

/// The same voice with a rough envelope (30 to 150 Hz modulation well above the speaker's).
fn high_rough(k: u64, j: u64) -> (FrameFeatures, ModFeatures) {
    let (f, m) = high_smooth(k, j);
    (
        f,
        ModFeatures {
            roughness: 0.6,
            roughness_db: 4.0,
            ..m
        },
    )
}

/// A detector that has heard 3 s of normal voice with its modulation cues (its running
/// spectral and roughness levels are ready).
fn primed_mod(b: &SpeakerBaseline) -> (EventDetector, u64) {
    let mut d = EventDetector::new(EventConfig::default());
    let mut k = 0;
    while k < 300 {
        d.push_with(&normal(k), Some(&speech_mod(k)), b);
        k += 1;
    }
    (d, k)
}

/// Pushes `n` frames made by `make(k, j)` (`j` counts from 0 in this segment) with their
/// modulation cues, returning the scores of each.
fn run_mod(
    d: &mut EventDetector,
    b: &SpeakerBaseline,
    k: &mut u64,
    n: u64,
    make: fn(u64, u64) -> (FrameFeatures, ModFeatures),
) -> Vec<EventScores> {
    let mut out = Vec::new();
    for j in 0..n {
        let (f, m) = make(*k, j);
        out.push(d.push_with(&f, Some(&m), b));
        *k += 1;
    }
    out
}

fn reason(d: &EventDetector, n: &str) -> f32 {
    d.last_reasons()
        .iter()
        .find(|(name, _)| *name == n)
        .map_or(-1.0, |r| r.1)
}

#[test]
fn push_equals_push_with_none() {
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
    for k in 0..1200 {
        let f = make(k);
        let x = a.push(&f, &b);
        let y = c.push_with(&f, None, &b);
        assert_eq!(x, y);
        assert!(x.cry == 0.0 && x.laugh == 0.0);
    }
}

#[test]
fn one_second_of_regular_laughter_is_a_laugh() {
    let b = warm_baseline();
    let (mut d, mut k) = primed_mod(&b);
    let out = run_mod(&mut d, &b, &mut k, 100, laughing);
    let last = out.last().copied().unwrap_or_default();
    assert!(last.laugh > 0.5, "laugh {}", last.laugh);
    assert!(max_of(&out, |s| s.cry) < 0.3);
    // The bout rule: not before 400 ms and three syllables.
    assert!(out.iter().take(40).all(|s| s.laugh <= 0.5));
    assert!(reason(&d, "laugh.rhythm") > 0.99);
    assert!(reason(&d, "laugh.regular") > 0.99);
    assert!(reason(&d, "laugh.breathy") > 0.99);
}

#[test]
fn laugh_ends_after_the_exit_time() {
    let b = warm_baseline();
    let (mut d, mut k) = primed_mod(&b);
    run_mod(&mut d, &b, &mut k, 150, laughing);
    let out = run_mod(&mut d, &b, &mut k, 200, speaking);
    // A short gap is merged into the event, then it ends. Ordinary speech keeps a
    // sub-threshold laugh score (its syllable train is only partly regular, inside the fitted
    // regularity ramp), but no event.
    assert!(out.first().is_some_and(|s| s.laugh > 0.5));
    let last = out.last().copied().unwrap_or_default();
    assert!(last.laugh <= 0.45, "laugh {}", last.laugh);
}

#[test]
fn four_seconds_of_sobbing_is_crying() {
    let b = warm_baseline();
    let (mut d, mut k) = primed_mod(&b);
    let out = run_mod(&mut d, &b, &mut k, 400, crying);
    let last = out.last().copied().unwrap_or_default();
    assert!(last.cry > 0.5, "cry {}", last.cry);
    assert!(max_of(&out, |s| s.laugh) < 0.3);
    // The window rule: not before 2 s of crying evidence.
    assert!(out.iter().take(200).all(|s| s.cry <= 0.5));
}

#[test]
fn crying_survives_speech_inside_the_event() {
    let b = warm_baseline();
    let (mut d, mut k) = primed_mod(&b);
    run_mod(&mut d, &b, &mut k, 400, crying);
    let out = run_mod(&mut d, &b, &mut k, 150, speaking);
    assert!(out.iter().all(|s| s.cry > 0.5));
    let out = run_mod(&mut d, &b, &mut k, 400, speaking);
    let last = out.last().copied().unwrap_or_default();
    assert!(last.cry < 0.2, "cry {}", last.cry);
}

#[test]
fn one_second_cry_blip_is_not_crying() {
    let b = warm_baseline();
    let (mut d, mut k) = primed_mod(&b);
    let mut out = run_mod(&mut d, &b, &mut k, 100, crying);
    out.extend(run_mod(&mut d, &b, &mut k, 300, speaking));
    assert!(max_of(&out, |s| s.cry) < 0.5);
}

#[test]
fn irregular_speech_is_neither_laugh_nor_cry() {
    let b = warm_baseline();
    let mut d = EventDetector::default();
    let mut k = 0;
    let out = run_mod(&mut d, &b, &mut k, 2000, speaking);
    // Laughing: no event; the fitted regularity ramp (CV 0.3 to 0.55) leaves this partly
    // regular syllable train (CV 0.45) a sub-threshold score.
    assert!(max_of(&out, |s| s.laugh) <= 0.45);
    assert!(max_of(&out, |s| s.cry) < 0.2);
    assert!(max_of(&out, |s| s.shout) < 0.2);
    assert!(max_of(&out, |s| s.scream) < 0.2);
}

#[test]
fn roughness_makes_a_high_voice_a_scream_sooner() {
    let first_above = |s: &[EventScores]| s.iter().position(|x| x.scream > 0.5);
    let b = warm_baseline();
    let (mut d, mut k) = primed_mod(&b);
    let rough = run_mod(&mut d, &b, &mut k, 60, high_rough);
    assert!(reason(&d, "scream.rough") > 0.99);
    let (mut e, mut j) = primed_mod(&b);
    let smooth = run_mod(&mut e, &b, &mut j, 60, high_smooth);
    let with = first_above(&rough);
    let without = first_above(&smooth);
    assert!(with.is_some(), "scream {}", max_of(&rough, |s| s.scream));
    assert!(with.is_some_and(|i| without.is_none_or(|n| n > i)));
}

#[test]
fn roughness_without_high_pitch_is_not_a_scream() {
    fn rough_normal(k: u64, _j: u64) -> (FrameFeatures, ModFeatures) {
        (
            normal(k),
            ModFeatures {
                roughness: 0.7,
                ..speech_mod(k)
            },
        )
    }
    let b = warm_baseline();
    let (mut d, mut k) = primed_mod(&b);
    let out = run_mod(&mut d, &b, &mut k, 100, rough_normal);
    assert!(max_of(&out, |s| s.scream) < 0.2);
}

#[test]
fn reset_clears_state_with_modulation() {
    let b = warm_baseline();
    let (mut d, mut k) = primed_mod(&b);
    run_mod(&mut d, &b, &mut k, 400, crying);
    run_mod(&mut d, &b, &mut k, 150, laughing);
    d.reset();
    let mut fresh = EventDetector::default();
    for j in 0..400 {
        let (f, m) = if j < 200 {
            speaking(j, j)
        } else {
            laughing(j, j)
        };
        assert_eq!(
            d.push_with(&f, Some(&m), &b),
            fresh.push_with(&f, Some(&m), &b)
        );
    }
}

#[test]
fn same_input_gives_same_output_with_modulation() {
    let b = warm_baseline();
    let make = |k: u64| match (k / 300) % 4 {
        0 => speaking(k, k),
        1 => crying(k, k),
        2 => laughing(k, k),
        _ => high_rough(k, k),
    };
    let mut a = EventDetector::default();
    let mut c = EventDetector::default();
    let xs: Vec<EventScores> = (0..2400)
        .map(|k| {
            let (f, m) = make(k);
            a.push_with(&f, Some(&m), &b)
        })
        .collect();
    let ys: Vec<EventScores> = (0..2400)
        .map(|k| {
            let (f, m) = make(k);
            c.push_with(&f, Some(&m), &b)
        })
        .collect();
    assert_eq!(xs, ys);
}

/// A maker of one frame and its modulation cues, `(k, j)` as in [`run_mod`].
type Maker = fn(u64, u64) -> (FrameFeatures, ModFeatures);

#[test]
fn push_input_replays_push_with() {
    let b = warm_baseline();
    let mut a = EventDetector::default();
    let mut c = EventDetector::default();
    let mut k = 0;
    let makers: [Maker; 4] = [speaking, laughing, crying, high_rough];
    for make in makers {
        for j in 0..300 {
            let (f, m) = make(k, j);
            let x = a.push_with(&f, Some(&m), &b);
            let y = c.push_input(&EventInput::new(&f, Some(&m), &b));
            assert_eq!(x, y);
            k += 1;
        }
    }
}

/// A baseline warmed on a voice already at `f0` semitones (a caller crying from the first
/// word): voiced, weakly periodic frames.
fn baseline_at(f0: f32) -> SpeakerBaseline {
    let mut b = SpeakerBaseline::default();
    for k in 0..1500 {
        b.update(&FrameFeatures {
            f0_st: Some(f0 + 0.9 * wobble(k)),
            voicing_p: 0.6,
            ..normal(k)
        });
    }
    b
}

/// Voiced sob bursts at `f0` (low voicing probability) with pauses between, paced at 0.8 Hz.
fn sobs_at(f0: f32, k: u64, j: u64) -> (FrameFeatures, ModFeatures) {
    let f = if j % 125 < 75 {
        FrameFeatures {
            f0_st: Some(f0 + 0.9 * wobble(k)),
            voicing_p: 0.6,
            ..normal(k)
        }
    } else {
        pause(k)
    };
    (f, sob_mod(k))
}

fn max_cry(cfg: &EventConfig, b: &SpeakerBaseline, f0: f32) -> f32 {
    let mut d = EventDetector::new(*cfg);
    let mut out = 0.0f32;
    for j in 0..600 {
        let (f, m) = sobs_at(f0, j, j);
        out = out.max(d.push_with(&f, Some(&m), b).cry);
    }
    out
}

#[test]
fn crying_from_the_first_word_reads_against_the_population_prior() {
    // The baseline IS the crying voice (21 st, about 340 Hz): no rise over it.
    let b = baseline_at(F0 + CRY_RISE);
    let cfg = EventConfig::default();
    assert!(max_cry(&cfg, &b, F0 + CRY_RISE) > 0.5);
    // Measured against the speaker's own baseline only, it is not crying.
    let own_only = EventConfig {
        cry_prior_st: f32::INFINITY,
        ..cfg
    };
    assert!(max_cry(&own_only, &b, F0 + CRY_RISE) <= 0.5);
}

#[test]
fn a_rise_inside_the_population_range_is_not_crying_pitch() {
    // A rise of 5 st from a usual 9 st voice stays at about 225 Hz: usual for the population,
    // so the absolute condition keeps it from counting as crying pitch.
    let b = warm_baseline();
    let cfg = EventConfig::default();
    assert!(max_cry(&cfg, &b, F0 + 5.0) <= 0.5);
    let no_absolute = EventConfig {
        cry_abs_hi_st: f32::INFINITY,
        ..cfg
    };
    assert!(max_cry(&no_absolute, &b, F0 + 5.0) > 0.5);
}
