//! Speaking rate and pauses on synthetic, hand-built frame features (no audio). Every value is
//! fictional: a voiced level contour modulated at a known syllable rate, with silent pauses
//! flagged the way the front end flags them (from 150 ms into the silence on).

// Frame indices (small) are cast to floats to build the contours.
#![allow(clippy::cast_precision_loss)]

use magpie::frame::FrameFeatures;
use magpie::rate::{RateConfig, RateFeatures, RateTracker};

/// Level at the troughs of the syllable modulation, dBFS.
const BASE_DB: f32 = -32.0;
/// Peak-to-trough depth of the syllable modulation, dB.
const DEPTH_DB: f32 = 10.0;
/// Level of a silent pause, dBFS.
const SILENCE_DB: f32 = -70.0;
/// Frames of silence before the front end flags a pause (150 ms).
const PAUSE_LEAD: u64 = 15;

/// One frame with the given level, voicing and pause flag; the other cues are fixed.
fn frame(k: u64, db: f32, voiced: bool, pause: bool) -> FrameFeatures {
    FrameFeatures {
        index: k,
        t_ms: k * 10,
        db,
        loudness_db: db,
        pause,
        voiced,
        voicing_p: if voiced { 0.9 } else { 0.2 },
        f0_st: voiced.then_some(9.0),
        tilt: -6.0,
        alpha: 8.0,
        hammarberg: 12.0,
        hf_ratio: 0.15,
        er: -20.0,
        flatness: 0.12,
        centroid: 1200.0,
        rolloff: 2400.0,
        cpps: voiced.then_some(12.0),
        cpps_all: if voiced { 12.0 } else { 2.0 },
    }
}

/// Level of a syllable contour at `rate_hz`, `j` frames into a speech stretch: it starts at a
/// trough, so the first peak comes half a period in.
fn syllable_db(j: u64, rate_hz: f32, base: f32, depth: f32) -> f32 {
    let t = j as f32 * 0.01;
    base + depth * (0.5 - 0.5 * (2.0 * std::f32::consts::PI * rate_hz * t).cos())
}

/// `frames` frames of continuous voiced speech at `rate_hz`.
fn speech(frames: u64, rate_hz: f32) -> Vec<FrameFeatures> {
    (0..frames)
        .map(|k| frame(k, syllable_db(k, rate_hz, BASE_DB, DEPTH_DB), true, false))
        .collect()
}

/// `cycles` of one second of speech at 5 Hz followed by one second of silent pause.
fn speech_with_pauses(cycles: u64) -> Vec<FrameFeatures> {
    let mut out = Vec::new();
    for c in 0..cycles {
        for j in 0..200 {
            let k = c * 200 + j;
            out.push(if j < 100 {
                frame(k, syllable_db(j, 5.0, BASE_DB, DEPTH_DB), true, false)
            } else {
                frame(k, SILENCE_DB, false, j - 100 >= PAUSE_LEAD)
            });
        }
    }
    out
}

/// Pushes every frame and returns the last features.
fn run(tracker: &mut RateTracker, frames: &[FrameFeatures]) -> RateFeatures {
    let mut last = RateFeatures::default();
    for f in frames {
        last = tracker.push(f);
    }
    last
}

fn near(value: Option<f32>, target: f32, tol: f32) -> bool {
    value.is_some_and(|v| (v - target).abs() <= tol)
}

#[test]
fn five_hz_modulation_reads_as_five_per_second() {
    let mut t = RateTracker::new(RateConfig::default());
    let r = run(&mut t, &speech(600, 5.0));
    assert!(near(r.artic_rate, 5.0, 0.5), "{r:?}");
    assert!(near(r.nuclei_per_s, 5.0, 0.5), "{r:?}");
    assert_eq!(r.window_ms, 4000);
    assert!(r.pause_ratio < 1e-6, "{r:?}");
    assert_eq!(r.long_pauses, 0);
    assert!(r.mean_pause_ms.is_none());
}

#[test]
fn a_short_stretch_gives_only_the_early_rate() {
    // 1.5 s of 5 Hz speech: about 7 nuclei, fewer than the 10 a rate needs
    let mut t = RateTracker::new(RateConfig::default());
    let r = run(&mut t, &speech(150, 5.0));
    assert!((4..10).contains(&r.nuclei), "{r:?}");
    assert!(r.artic_rate.is_none(), "{r:?}");
    assert!(near(r.artic_rate_early, 5.0, 1.0), "{r:?}");
    // once 10 nuclei are in, the early rate is the rate
    let r = run(&mut t, &speech(450, 5.0)[150..]);
    assert!(r.artic_rate.is_some());
    assert_eq!(r.artic_rate_early, r.artic_rate);
    // the early minimum is clamped to the full one
    let cfg = RateConfig {
        min_nuclei: 3,
        min_nuclei_early: 8,
        ..RateConfig::default()
    };
    let mut t = RateTracker::new(cfg);
    let r = run(&mut t, &speech(150, 5.0));
    assert_eq!(r.artic_rate_early, r.artic_rate);
    assert!(r.artic_rate.is_some());
}

#[test]
fn three_hz_modulation_reads_as_three_per_second() {
    let mut t = RateTracker::new(RateConfig::default());
    let r = run(&mut t, &speech(600, 3.0));
    assert!(near(r.artic_rate, 3.0, 0.5), "{r:?}");
    assert!(near(r.nuclei_per_s, 3.0, 0.5), "{r:?}");
}

#[test]
fn pauses_lower_speech_rate_but_not_articulation_rate() {
    let cfg = RateConfig {
        window_ms: 8000,
        ..RateConfig::default()
    };
    let mut fluent = RateTracker::new(cfg);
    let fluent_r = run(&mut fluent, &speech(1000, 5.0));
    let mut paused = RateTracker::new(cfg);
    let r = run(&mut paused, &speech_with_pauses(5));

    // four 1 s stretches of 5 Hz speech and four 1 s pauses in the 8 s window
    assert!(near(r.artic_rate, 5.0, 0.5), "{r:?}");
    assert!(near(r.nuclei_per_s, 2.5, 0.4), "{r:?}");
    let fluent_rate = fluent_r.nuclei_per_s.expect("fluent rate");
    assert!(r.nuclei_per_s.expect("paused rate") < fluent_rate - 1.5);
    let artic_gap = (r.artic_rate.expect("paused") - fluent_r.artic_rate.expect("fluent")).abs();
    assert!(artic_gap < 0.5, "{r:?} vs {fluent_r:?}");

    // the 150 ms before each flag are counted too, so every pause lasts the full second
    assert_eq!(r.long_pauses, 4, "{r:?}");
    assert!((r.pause_ratio - 0.5).abs() < 0.02, "{r:?}");
    assert!(near(r.mean_pause_ms, 1000.0, 20.0), "{r:?}");
    assert!((r.pauses_per_min - 30.0).abs() < 0.5, "{r:?}");
}

#[test]
fn flat_voiced_level_gives_very_few_nuclei() {
    let frames: Vec<FrameFeatures> = (0..600u64)
        .map(|k| {
            // a deterministic ripple of +-0.6 dB, well under the 2 dB dip
            let ripple = ((k % 7) as f32 - 3.0) * 0.2;
            frame(k, -30.0 + ripple, true, false)
        })
        .collect();
    let mut t = RateTracker::new(RateConfig::default());
    let r = run(&mut t, &frames);
    assert!(r.nuclei <= 1, "{r:?}");
    assert!(r.artic_rate.is_none());
    assert!(r.nuclei_per_s.is_none());
}

#[test]
fn unvoiced_bumps_are_not_nuclei() {
    let frames: Vec<FrameFeatures> = (0..600u64)
        .map(|k| frame(k, syllable_db(k, 5.0, BASE_DB, DEPTH_DB), false, false))
        .collect();
    let mut t = RateTracker::new(RateConfig::default());
    let r = run(&mut t, &frames);
    assert_eq!(r.nuclei, 0, "{r:?}");
    assert!(r.artic_rate.is_none());
}

#[test]
fn bumps_far_below_the_loudest_speech_are_not_nuclei() {
    // 2 s of 5 Hz speech peaking at -22 dBFS, then 2 s of voiced bumps peaking at -56 dBFS,
    // more than 25 dB below the window's 99th percentile
    let frames: Vec<FrameFeatures> = (0..400u64)
        .map(|k| {
            let db = if k < 200 {
                syllable_db(k, 5.0, BASE_DB, DEPTH_DB)
            } else {
                syllable_db(k - 200, 5.0, -62.0, 6.0)
            };
            frame(k, db, true, false)
        })
        .collect();
    let mut t = RateTracker::new(RateConfig::default());
    let r = run(&mut t, &frames);
    assert_eq!(r.nuclei, 10, "{r:?}");
}

#[test]
fn rates_wait_for_enough_nuclei() {
    let mut t = RateTracker::new(RateConfig::default());
    // 1 s of 5 Hz speech: five nuclei, fewer than the ten needed
    let r = run(&mut t, &speech(100, 5.0));
    assert!(r.nuclei < 10, "{r:?}");
    assert!(r.nuclei_per_s.is_none());
    assert!(r.artic_rate.is_none());
    assert_eq!(r.window_ms, 1000);
}

#[test]
fn reset_forgets_everything() {
    let mut t = RateTracker::new(RateConfig::default());
    run(&mut t, &speech_with_pauses(3));
    t.reset();
    assert_eq!(t.frames(), 0);
    assert_eq!(t.features(), RateFeatures::default());
    let after = run(&mut t, &speech(600, 3.0));
    let mut fresh = RateTracker::new(RateConfig::default());
    assert_eq!(after, run(&mut fresh, &speech(600, 3.0)));
}

#[test]
fn same_frames_give_identical_features() {
    let frames = speech_with_pauses(6);
    let mut a = RateTracker::new(RateConfig::default());
    let mut b = RateTracker::new(RateConfig::default());
    for f in &frames {
        assert_eq!(a.push(f), b.push(f));
    }
    assert_eq!(a.features(), b.features());
    assert_eq!(a.window_frames(), 400);
}

#[test]
fn silly_settings_are_clamped() {
    let cfg = RateConfig {
        window_ms: 0,
        dip_db: f32::NAN,
        threshold_db: -3.0,
        min_nuclei: 0,
        ..RateConfig::default()
    };
    let mut t = RateTracker::new(cfg);
    assert_eq!(t.window_frames(), 100);
    let r = run(&mut t, &speech(300, 5.0));
    assert!(near(r.artic_rate, 5.0, 0.6), "{r:?}");
    let nan = frame(300, f32::NAN, true, false);
    let r = t.push(&nan);
    assert!(r.pause_ratio.is_finite());
}
