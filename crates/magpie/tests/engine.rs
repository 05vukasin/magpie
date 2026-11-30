//! Streaming engine: synthetic voices only, generated here (harmonic series and silence). No
//! recorded audio. The rules are uncalibrated, so the thresholds below are deliberately loose.

// Synthetic signal generation: sample indices and counts (all small) are cast to floats and
// back, and f64 phases are narrowed to f32 samples. Single-letter names follow the signal
// notation, and paired results are named a/b.
#![allow(
    clippy::assert_is_empty,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use magpie::Band;
use magpie::engine::{Engine, EngineConfig, Frame};
use magpie::frame::SAMPLE_RATE;

const SR: f64 = SAMPLE_RATE as f64;

/// Harmonic series on `f0` up to 4 kHz with amplitudes `h^-power`, peak scaled to 0.5. A
/// smaller `power` is a flatter spectrum.
fn harmonic(f0: f64, power: f64, secs: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    let mut x: Vec<f64> = vec![0.0; n];
    let mut h = 1;
    while f64::from(h) * f0 < 4000.0 {
        let a = f64::from(h).powf(-power);
        let w = 2.0 * std::f64::consts::PI * f0 * f64::from(h) / SR;
        for (i, v) in x.iter_mut().enumerate() {
            *v += a * (w * i as f64).sin();
        }
        h += 1;
    }
    let peak = x.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-9);
    x.iter().map(|v| (0.5 * v / peak) as f32).collect()
}

/// A steady voice (`harmonic(f0, 1.5, ..)`) under a syllable-like raised-cosine envelope:
/// each `(rate_hz, secs)` segment pulses at `rate_hz` for `secs`, phase continuous across
/// segments, troughs at a tenth of the peak (-20 dB).
fn syllabic(f0: f64, segments: &[(f64, f64)]) -> Vec<f32> {
    let secs: f64 = segments.iter().map(|s| s.1).sum();
    let mut x = harmonic(f0, 1.5, secs);
    let mut phase = 0.0f64;
    let mut i = 0usize;
    for &(rate, len) in segments {
        let step = 2.0 * std::f64::consts::PI * rate / SR;
        for _ in 0..(len * SR) as usize {
            if let Some(v) = x.get_mut(i) {
                let env = 0.1 + 0.9 * (0.5 - 0.5 * phase.cos());
                *v = (f64::from(*v) * env) as f32;
            }
            phase += step;
            i += 1;
        }
    }
    x
}

/// `f0` raised by `st` semitones.
fn raise(f0: f64, st: f64) -> f64 {
    f0 * 2f64.powf(st / 12.0)
}

/// Pushes `x` for `speaker` from `start_ms` in chunks of `chunk` samples, collecting frames.
fn feed(
    engine: &mut Engine,
    speaker: u32,
    x: &[f32],
    start_ms: u64,
    chunk: usize,
    out: &mut Vec<Frame>,
) {
    let per_ms = (SAMPLE_RATE / 1000) as usize;
    for (k, part) in x.chunks(chunk).enumerate() {
        let t = start_ms + (k * chunk / per_ms) as u64;
        engine.push(speaker, part, t, |f| out.push(f.clone()));
    }
}

fn run(x: &[f32], chunk: usize) -> (Vec<Frame>, Engine) {
    let mut engine = Engine::new(EngineConfig::default());
    let mut frames = Vec::new();
    feed(&mut engine, 0, x, 0, chunk, &mut frames);
    (frames, engine)
}

fn max_stress<'a>(frames: impl Iterator<Item = &'a Frame>) -> f32 {
    frames.filter_map(|f| f.stress).fold(0.0, f32::max)
}

fn width(f: &Frame) -> Option<f32> {
    f.band.map(|(lo, hi)| hi - lo)
}

#[test]
fn steady_voice_reads_calm_after_warmup() {
    let x = harmonic(150.0, 1.5, 30.0);
    let (frames, engine) = run(&x, 1600);
    // 30 s at 100 ms steps
    assert!(frames.len() >= 295, "{} frames", frames.len());
    // nothing is read before the 1 s cold start, and readings start soon after it
    assert!(
        frames
            .iter()
            .filter(|f| f.t_ms < 900)
            .all(|f| f.stress.is_none() && f.band.is_none())
    );
    assert!(frames.iter().any(|f| f.t_ms < 2_000 && f.stress.is_some()));
    let late: Vec<&Frame> = frames.iter().filter(|f| f.t_ms > 12_000).collect();
    assert!(!late.is_empty());
    for f in &late {
        let s = f.stress.expect("warm speaker with speech has a stress");
        assert!(s < 35.0, "t {} stress {s}", f.t_ms);
        assert!(f.speech > 0.9);
        assert!(!f.restricted_speech);
        let (lo, hi) = f.band.expect("band");
        assert!(lo <= s && s <= hi);
        let p = f.cues.pitch_dev_st.expect("pitch deviation");
        assert!(p.abs() < 1.0, "pitch dev {p}");
        let a = f.arousal.expect("arousal");
        assert!((0.0..=1.0).contains(&a));
    }
    for f in &frames {
        let e = f.events;
        for v in [e.cry, e.laugh, e.shout, e.scream, e.restricted] {
            assert!(v <= 0.5, "event score {v} at {}", f.t_ms);
        }
    }
    let call = engine.call_score();
    assert!(call.episodes.is_empty());
    assert_eq!(call.band, Band::CalmMild);
}

#[test]
fn cold_start_band_narrows_as_the_baseline_grows() {
    // a voice with a little pitch movement, so the baseline has a spread
    let mut x = Vec::new();
    for k in 0..20 {
        x.extend(syllabic(140.0 + f64::from(k % 4) * 6.0, &[(4.0, 1.0)]));
    }
    let (frames, _) = run(&x, 1600);
    let early: Vec<f32> = frames
        .iter()
        .filter(|f| f.stress.is_some() && f.t_ms < 3_000)
        .filter_map(width)
        .collect();
    let late: Vec<f32> = frames
        .iter()
        .filter(|f| f.stress.is_some() && f.t_ms > 15_000)
        .filter_map(width)
        .collect();
    assert!(!early.is_empty() && !late.is_empty());
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    assert!(
        mean(&early) > mean(&late),
        "early band {} late band {}",
        mean(&early),
        mean(&late)
    );
}

#[test]
fn raised_pitch_and_flatter_spectrum_raise_stress() {
    let calm = harmonic(150.0, 1.5, 20.0);
    let raised = harmonic(raise(150.0, 10.0), 0.5, 5.0);
    let more_calm = harmonic(150.0, 1.5, 5.0);

    let mut escalated = calm.clone();
    escalated.extend_from_slice(&raised);
    let mut steady = calm;
    steady.extend_from_slice(&more_calm);

    let (fa, ea) = run(&escalated, 1600);
    let (fb, eb) = run(&steady, 1600);
    let calm_level = max_stress(fb.iter().filter(|f| f.t_ms > 12_000));
    let before = max_stress(fa.iter().filter(|f| f.t_ms > 12_000 && f.t_ms <= 20_000));
    let after = max_stress(fa.iter().filter(|f| f.t_ms > 20_500));
    assert!(calm_level < 35.0, "calm {calm_level}");
    assert!(before < 35.0, "before {before}");
    assert!(
        after > calm_level + 15.0,
        "after {after} vs calm {calm_level}"
    );
    // some rule other than the calm ones fired during the change
    assert!(
        fa.iter()
            .filter(|f| f.t_ms > 20_500)
            .any(|f| f.fired.iter().any(|r| *r != "D14" && *r != "D15"))
    );
    let (sa, sb) = (ea.call_score(), eb.call_score());
    assert!(
        !sa.episodes.is_empty() || sa.score > sb.score + 10.0,
        "escalated {} vs steady {}",
        sa.score,
        sb.score
    );
    assert!(sa.score > sb.score, "{} vs {}", sa.score, sb.score);
}

#[test]
fn silence_widens_the_band_and_scores_nothing() {
    let x = harmonic(150.0, 1.5, 15.0);
    let mut engine = Engine::new(EngineConfig::default());
    let mut frames = Vec::new();
    feed(&mut engine, 0, &x, 0, 1600, &mut frames);
    let last = frames.last().expect("frames");
    let before = width(last).expect("band before the silence");
    let speech_before = engine.call_score().speakers[0].speech_s;

    engine.silence(15_000, 10_000);
    let call = engine.call_score();
    assert!((call.speakers[0].speech_s - speech_before).abs() < 1e-9);
    assert!(call.episodes.is_empty());

    let mut after = Vec::new();
    let tail = harmonic(150.0, 1.5, 0.5);
    feed(&mut engine, 0, &tail, 25_000, 1600, &mut after);
    let first = after
        .iter()
        .find(|f| f.stress.is_some())
        .expect("a reading after the silence");
    assert!(first.t_ms > 25_000);
    let w = width(first).expect("band after the silence");
    assert!(w > before, "after {w} vs before {before}");
}

#[test]
fn digital_silence_gives_no_readings_and_a_growing_band() {
    let x = harmonic(150.0, 1.5, 15.0);
    let mut engine = Engine::new(EngineConfig::default());
    let mut frames = Vec::new();
    feed(&mut engine, 0, &x, 0, 1600, &mut frames);
    let before = width(frames.last().expect("frames")).expect("band");
    let speech_before = engine.call_score().speakers[0].speech_s;

    let zeros = vec![0.0f32; 3 * SAMPLE_RATE as usize];
    let mut quiet = Vec::new();
    feed(&mut engine, 0, &zeros, 15_000, 1600, &mut quiet);
    let quiet: Vec<&Frame> = quiet.iter().filter(|f| f.t_ms >= 15_300).collect();
    assert!(quiet.len() > 20);
    for f in &quiet {
        assert!(f.stress.is_none(), "reading in silence at {}", f.t_ms);
        assert!(f.arousal.is_none());
        assert!(f.speech < 0.01);
        assert!(!f.restricted_speech);
        assert!(f.fired.is_empty());
    }
    let widths: Vec<f32> = quiet
        .iter()
        .filter_map(|f| f.band.map(|(lo, hi)| hi - lo))
        .collect();
    assert_eq!(widths.len(), quiet.len());
    assert!(widths.windows(2).all(|w| w[1] >= w[0]));
    assert!(widths[widths.len() - 1] > before);
    let speech_after = engine.call_score().speakers[0].speech_s;
    // only the steps at the very start of the silence can still count a little speech
    assert!((speech_after - speech_before).abs() < 0.35);
}

#[test]
fn two_speakers_keep_separate_baselines() {
    // 2 s turns, alternating, 16 s of speech each; speaker 1 is about 6.7 st above speaker 0
    let turn = 2.0;
    let voices = [harmonic(150.0, 1.5, turn), harmonic(220.0, 1.2, turn)];
    let mut engine = Engine::new(EngineConfig::default());
    let mut frames = Vec::new();
    for k in 0..16u32 {
        let speaker = k % 2;
        let start = u64::from(k) * 2_000;
        feed(
            &mut engine,
            speaker,
            &voices[speaker as usize],
            start,
            1600,
            &mut frames,
        );
    }
    for speaker in 0..2u32 {
        let warm: Vec<&Frame> = frames
            .iter()
            .filter(|f| f.speaker == speaker && f.cues.pitch_dev_st.is_some())
            .collect();
        assert!(warm.len() > 20, "speaker {speaker}: {} warm", warm.len());
        for f in &warm {
            let p = f.cues.pitch_dev_st.unwrap_or(f32::NAN);
            // a shared baseline would put both speakers about 3 st off
            assert!(
                p.abs() < 1.5,
                "speaker {speaker} pitch dev {p} at {}",
                f.t_ms
            );
            if let Some(s) = f.stress {
                assert!(s < 40.0, "speaker {speaker} stress {s} at {}", f.t_ms);
            }
        }
    }
    // each speaker's frames move forward in call time
    for speaker in 0..2u32 {
        let times: Vec<u64> = frames
            .iter()
            .filter(|f| f.speaker == speaker)
            .map(|f| f.t_ms)
            .collect();
        assert!(times.windows(2).all(|w| w[1] > w[0]));
    }
    let call = engine.call_score();
    assert_eq!(call.speakers.len(), 2);
}

#[test]
fn same_input_gives_identical_frames() {
    let mut x = harmonic(150.0, 1.5, 11.0);
    x.extend_from_slice(&harmonic(raise(150.0, 6.0), 0.8, 2.0));
    let (a, ea) = run(&x, 1600);
    let (b, eb) = run(&x, 1600);
    assert!(a.iter().any(|f| f.stress.is_some()));
    assert_eq!(a, b);
    assert_eq!(ea.call_score(), eb.call_score());
}

#[test]
fn chunk_size_does_not_change_frames() {
    let mut x = harmonic(150.0, 1.5, 11.0);
    x.extend_from_slice(&harmonic(raise(150.0, 6.0), 0.8, 2.0));
    let (small, es) = run(&x, 160);
    let (large, el) = run(&x, 1600);
    assert!(small.iter().any(|f| f.stress.is_some()));
    assert_eq!(small, large);
    assert_eq!(es.call_score(), el.call_score());
}

#[test]
fn bad_input_never_panics() {
    let mut engine = Engine::default();
    assert_eq!(engine.call_score().band, Band::NoSpeech);
    engine.push(3, &[], 0, |_| panic!("no frame from no samples"));
    let mut frames = Vec::new();
    let mut junk = vec![f32::NAN; 8_000];
    junk.extend(std::iter::repeat_n(f32::INFINITY, 4_000));
    junk.extend(std::iter::repeat_n(f32::NEG_INFINITY, 4_000));
    feed(&mut engine, 3, &junk, 0, 1000, &mut frames);
    engine.silence(1_000, 0);
    engine.silence(1_000, 5_000);
    engine.silence(0, u32::MAX / 1000);
    assert!(!frames.is_empty());
    for f in &frames {
        assert!(f.stress.is_none());
        assert!(f.speech.is_finite());
    }
    let _ = engine.call_score();

    // the smallest step (one 10 ms frame) works too
    let mut tiny = Engine::new(EngineConfig { step_ms: 0 });
    let mut out = Vec::new();
    feed(&mut tiny, 0, &harmonic(150.0, 1.5, 0.5), 0, 777, &mut out);
    assert!(out.len() >= 40, "{} frames", out.len());
    assert!(out.windows(2).all(|w| w[1].t_ms > w[0].t_ms));
}

#[test]
fn faster_syllables_raise_the_rate_deviation() {
    // 24 s at 5 syllables per second (the speaker's usual), then 8 s at 8 per second
    let x = syllabic(150.0, &[(5.0, 24.0), (8.0, 8.0)]);
    let (frames, _) = run(&x, 1600);
    let usual: Vec<&Frame> = frames
        .iter()
        .filter(|f| f.t_ms > 16_000 && f.t_ms <= 24_000)
        .collect();
    let usual_z: Vec<f32> = usual.iter().filter_map(|f| f.cues.rate_dev_z).collect();
    assert!(
        usual_z.len() * 2 > usual.len(),
        "{} of {} usual steps have a rate deviation",
        usual_z.len(),
        usual.len()
    );
    let usual_mean = usual_z.iter().sum::<f32>() / usual_z.len() as f32;
    assert!(usual_mean.abs() < 1.0, "usual rate z {usual_mean}");
    // the rate reaches the rules: rate and pitch near usual fire D15
    assert!(
        usual.iter().any(|f| f.fired.contains(&"D15")),
        "D15 never fired on the usual voice"
    );
    // once the 4 s rate window holds only the faster stretch
    let fast: Vec<f32> = frames
        .iter()
        .filter(|f| f.t_ms > 29_000)
        .filter_map(|f| f.cues.rate_dev_z)
        .collect();
    assert!(!fast.is_empty(), "no rate deviation in the fast stretch");
    let fast_mean = fast.iter().sum::<f32>() / fast.len() as f32;
    assert!(
        fast_mean > usual_mean + 2.0,
        "fast rate z {fast_mean} vs usual {usual_mean}"
    );
    assert!(fast.iter().all(|&z| z > 0.5), "{fast:?}");
}

#[test]
fn modulation_features_reach_the_steps() {
    let x = syllabic(150.0, &[(5.0, 14.0), (8.0, 6.0)]);
    let (frames, _) = run(&x, 1600);
    // the syllabic rate is the modulation analyzer's, joined hop by hop with the frames that
    // also go to the event detector
    let slow: Vec<f32> = frames
        .iter()
        .filter(|f| f.t_ms > 3_000 && f.t_ms <= 14_000)
        .filter_map(|f| f.cues.syllable_hz)
        .collect();
    assert!(
        slow.len() > 80,
        "{} slow steps with a syllable rate",
        slow.len()
    );
    for hz in &slow {
        assert!((4.5..=5.5).contains(hz), "slow syllable rate {hz}");
    }
    for f in frames.iter().filter(|f| f.t_ms > 16_500) {
        if let Some(hz) = f.cues.syllable_hz {
            assert!(hz > 6.0, "fast syllable rate {hz} at {}", f.t_ms);
        }
    }
    for f in &frames {
        let e = f.events;
        for v in [e.cry, e.laugh, e.shout, e.scream, e.restricted] {
            assert!(
                v.is_finite() && (0.0..=1.0).contains(&v),
                "event {v} at {}",
                f.t_ms
            );
        }
    }
    let (again, _) = run(&x, 1600);
    assert_eq!(frames, again);
}

#[test]
fn chunk_size_does_not_change_rate_and_modulation() {
    let x = syllabic(150.0, &[(5.0, 14.0), (8.0, 4.0)]);
    // chunk sizes are whole milliseconds so the push times are exact; 20_000 samples is
    // larger than the engine's internal sub-chunk
    let (a, ea) = run(&x, 160);
    assert!(a.iter().any(|f| f.cues.syllable_hz.is_some()));
    assert!(a.iter().any(|f| f.cues.rate_dev_z.is_some()));
    for chunk in [2_400, 20_000] {
        let (b, eb) = run(&x, chunk);
        assert_eq!(a, b, "chunk {chunk}");
        assert_eq!(ea.call_score(), eb.call_score(), "chunk {chunk}");
    }
}
