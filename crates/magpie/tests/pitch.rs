//! Pitch octave checks and continuity: synthetic signals only, generated here (harmonic series,
//! a phone-band filter made of biquads, seeded noise). No recorded audio.

// Synthetic signal generation: sample indices and counts (all small) are cast to floats and
// back, f64 samples are narrowed to f32, and determinism and "unchanged" are checked with
// exact comparisons. Single-letter names follow the signal and filter notation.
#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use magpie::frame::{FrameFeatures, Prosody, ProsodyConfig, SAMPLE_RATE};
use magpie::pitch::{OctaveConfig, Pitch, PitchConfig, st_to_hz};

const SR: f64 = SAMPLE_RATE as f64;
const HOP: usize = 160;

/// Harmonic series on `f0` up to 8 kHz with amplitudes `1 / h`, the odd harmonics multiplied
/// by `odd` (1 for a plain series; 0.2, -14 dB, for a voice whose odd harmonics are weak, as
/// with a first formant on the second harmonic), peak scaled to 0.5.
fn voice(f0: f64, secs: f64, odd: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    let mut x = vec![0f64; n];
    let mut h = 1u32;
    while f64::from(h) * f0 < SR / 2.0 {
        let a = if h.is_multiple_of(2) { 1.0 } else { odd } / f64::from(h);
        let w = 2.0 * std::f64::consts::PI * f0 * f64::from(h) / SR;
        for (i, v) in x.iter_mut().enumerate() {
            *v += a * (w * i as f64).sin();
        }
        h += 1;
    }
    let peak = x.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-9);
    x.iter().map(|v| (0.5 * v / peak) as f32).collect()
}

/// Harmonic series on `f0` up to 8 kHz with amplitudes `1 / h`, the harmonics that are not a
/// multiple of three multiplied by `other` (a first formant near the third harmonic of a low
/// voice: on the phone band the frame is then nearly periodic at a third of the period), peak
/// scaled to 0.5.
fn voice3(f0: f64, secs: f64, other: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    let mut x = vec![0f64; n];
    let mut h = 1u32;
    while f64::from(h) * f0 < SR / 2.0 {
        let a = if h.is_multiple_of(3) { 1.0 } else { other } / f64::from(h);
        let w = 2.0 * std::f64::consts::PI * f0 * f64::from(h) / SR;
        for (i, v) in x.iter_mut().enumerate() {
            *v += a * (w * i as f64).sin();
        }
        h += 1;
    }
    let peak = x.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-9);
    x.iter().map(|v| (0.5 * v / peak) as f32).collect()
}

/// Harmonic series on `f0` with amplitudes `h^-power` and all harmonics (the wideband test
/// voices of the prosody tests), peak scaled to 0.5.
fn wideband(f0: f64, power: f64, secs: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    let mut x = vec![0f64; n];
    let mut h = 1u32;
    while f64::from(h) * f0 < SR / 2.0 {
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

fn sine(hz: f64, secs: f64, amp: f64) -> Vec<f32> {
    let n = (secs * SR) as usize;
    (0..n)
        .map(|i| (amp * (2.0 * std::f64::consts::PI * hz * i as f64 / SR).sin()) as f32)
        .collect()
}

/// `n` seeded uniform values in -amp..amp (a 64-bit LCG, top 24 bits).
fn noise(n: usize, amp: f32, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            amp * (2.0 * u - 1.0)
        })
        .collect()
}

/// A second-order section from the RBJ audio EQ cookbook, direct form I in f64.
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    x: [f64; 2],
    y: [f64; 2],
}

impl Biquad {
    /// High-pass (`high`) or low-pass at `hz` with quality `q`.
    fn new(high: bool, hz: f64, q: f64) -> Self {
        let w = 2.0 * std::f64::consts::PI * hz / SR;
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * q);
        let b = if high {
            [f64::midpoint(1.0, c), -(1.0 + c), f64::midpoint(1.0, c)]
        } else {
            [(1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0]
        };
        let a0 = 1.0 + alpha;
        Self {
            b: [b[0] / a0, b[1] / a0, b[2] / a0],
            a: [-2.0 * c / a0, (1.0 - alpha) / a0],
            x: [0.0; 2],
            y: [0.0; 2],
        }
    }

    fn run(&mut self, v: f64) -> f64 {
        let o = self.b[0] * v + self.b[1] * self.x[0] + self.b[2] * self.x[1]
            - self.a[0] * self.y[0]
            - self.a[1] * self.y[1];
        self.x = [v, self.x[0]];
        self.y = [o, self.y[0]];
        o
    }
}

/// Telephone band: two high-pass sections at 300 Hz and two low-pass sections at 3400 Hz
/// (fourth order each side). 120 Hz is attenuated by about 30 dB: the fundamental of a low
/// voice is missing, as on a phone line.
fn phone(x: &[f32]) -> Vec<f32> {
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let mut sections = [
        Biquad::new(true, 300.0, q),
        Biquad::new(true, 300.0, q),
        Biquad::new(false, 3400.0, q),
        Biquad::new(false, 3400.0, q),
    ];
    x.iter()
        .map(|&v| {
            let mut y = f64::from(v);
            for s in &mut sections {
                y = s.run(y);
            }
            y as f32
        })
        .collect()
}

fn run(x: &[f32]) -> Vec<FrameFeatures> {
    Prosody::new(ProsodyConfig::default()).push_vec(x)
}

fn f0_hz(f: &FrameFeatures) -> Option<f64> {
    f.f0_st.map(|st| f64::from(st_to_hz(st)))
}

/// Every voiced frame in `frames[from..to]` is within `tol` (relative) of `hz`, and at least
/// 90 % of them are voiced.
fn assert_tracks(frames: &[FrameFeatures], from: usize, to: usize, hz: f64, tol: f64, what: &str) {
    let span = &frames[from..to.min(frames.len())];
    assert!(span.len() >= 10, "{what}: {} frames", span.len());
    let mut voiced = 0usize;
    for f in span {
        if let Some(est) = f0_hz(f) {
            voiced += 1;
            assert!(
                (est - hz).abs() / hz < tol,
                "{what}: frame {} at {est:.1} Hz, expected {hz} Hz",
                f.index
            );
        }
    }
    assert!(
        voiced * 10 >= span.len() * 9,
        "{what}: {voiced} of {} frames voiced",
        span.len()
    );
}

/// The f0 of the frames `frame_of(0 .. n)` through a bare [`Pitch`].
fn pitch_track(p: &mut Pitch, n: usize, frame_of: impl Fn(usize) -> Vec<f32>) -> Vec<Option<f32>> {
    (0..n)
        .map(|k| p.analyze(&frame_of(k), -20.0).f0_hz)
        .collect()
}

#[test]
fn phone_band_voice_at_120_hz_is_not_doubled() {
    // Harmonics 3 to 28 carry the period; the fundamental is about 30 dB down.
    let frames = run(&phone(&voice(120.0, 1.0, 1.0)));
    assert_tracks(&frames, 10, frames.len(), 120.0, 0.03, "phone 120 Hz");
}

#[test]
fn phone_band_voice_at_220_hz_is_not_doubled() {
    let frames = run(&phone(&voice(220.0, 1.0, 1.0)));
    assert_tracks(&frames, 10, frames.len(), 220.0, 0.03, "phone 220 Hz");
}

#[test]
fn weak_odd_harmonics_on_the_phone_band_are_not_doubled() {
    // With the fundamental missing and the odd harmonics at -14 dB, the frame is nearly
    // periodic at half the period: plain YIN reports the octave above, the octave check the
    // true f0.
    for hz in [120.0, 160.0, 220.0] {
        let x = phone(&voice(hz, 0.8, 0.2));
        let frames = run(&x);
        assert_tracks(&frames, 10, frames.len(), hz, 0.03, "weak odd");

        let mut plain = Pitch::with_octave(PitchConfig::default(), OctaveConfig::OFF);
        let len = plain.frame_len();
        let n = (x.len() - len) / HOP;
        let track = pitch_track(&mut plain, n, |k| x[k * HOP..k * HOP + len].to_vec());
        let doubled = track
            .iter()
            .skip(10)
            .filter(|f| f.is_some_and(|est| (f64::from(est) - 2.0 * hz).abs() / hz < 0.06))
            .count();
        assert!(
            doubled * 2 > n - 10,
            "{hz} Hz: plain YIN doubled only {doubled} of {} frames (the test lost its point)",
            n - 10
        );
    }
}

/// Frames of `track[from..]` (voiced ones) within `tol` of `hz`, and the voiced count.
fn near_count(track: &[Option<f32>], from: usize, hz: f64, tol: f64) -> (usize, usize) {
    let voiced: Vec<f64> = track[from..]
        .iter()
        .flatten()
        .map(|&f| f64::from(f))
        .collect();
    let near = voiced
        .iter()
        .filter(|&&f| (f - hz).abs() / hz < tol)
        .count();
    (near, voiced.len())
}

#[test]
fn third_harmonic_errors_on_the_phone_band_are_corrected() {
    // A low voice whose third harmonic dominates: with the fundamental missing plain YIN reads
    // three times the f0 (a 120 Hz voice near 360 Hz); the 3 tau check reports the true f0.
    for hz in [120.0, 140.0, 160.0] {
        let x = phone(&voice3(hz, 0.8, 0.1));
        let mut plain = Pitch::with_octave(PitchConfig::default(), OctaveConfig::OFF);
        let len = plain.frame_len();
        let n = (x.len() - len) / HOP;
        let track = pitch_track(&mut plain, n, |k| x[k * HOP..k * HOP + len].to_vec());
        let (tripled, voiced) = near_count(&track, 10, 3.0 * hz, 0.04);
        assert!(
            tripled * 2 > voiced,
            "{hz} Hz: plain YIN tripled only {tripled} of {voiced} frames (the test lost its point)"
        );
        // the octave checks of the earlier releases do not fix it
        let mut octave = Pitch::with_octave(PitchConfig::default(), OctaveConfig::OCTAVE_ONLY);
        let track = pitch_track(&mut octave, n, |k| x[k * HOP..k * HOP + len].to_vec());
        let (right, voiced) = near_count(&track, 10, hz, 0.03);
        assert!(
            right * 2 < voiced,
            "{hz} Hz: octave-only already right on {right} of {voiced}"
        );

        let frames = run(&x);
        assert_tracks(&frames, 10, frames.len(), hz, 0.03, "third harmonic");
    }
}

#[test]
fn a_true_high_voice_is_not_folded_by_the_third_check() {
    // A 330 Hz voice (no speaker history): 3 tau is periodic too, but no better, so it stays.
    for x in [phone(&voice(330.0, 0.6, 1.0)), voice(330.0, 0.6, 1.0)] {
        let frames = run(&x);
        assert_tracks(&frames, 10, frames.len(), 330.0, 0.03, "330 Hz");
    }
}

/// Only the speaker check (no octave check, no continuity): plain YIN plus the fold of frames
/// far above the speaker's median f0.
const SPEAKER_ONLY: OctaveConfig = OctaveConfig {
    check: false,
    continuity: false,
    third: false,
    ..OctaveConfig::DEFAULT
};

#[test]
fn a_short_rise_far_over_the_speakers_median_is_folded_down() {
    // 1.6 s of a plain 120 Hz voice (the speaker's median), then 80 ms where the third harmonic
    // dominates (plain YIN reads 360 Hz, +19 st), then the plain voice again.
    let mut x = voice(120.0, 1.6, 1.0);
    x.extend(voice3(120.0, 0.08, 0.1));
    x.extend(voice(120.0, 0.4, 1.0));
    let x = phone(&x);
    let len = 780;
    let n = (x.len() - len) / HOP;
    let frame_of = |k: usize| x[k * HOP..k * HOP + len].to_vec();
    let mut plain = Pitch::with_octave(PitchConfig::default(), OctaveConfig::OFF);
    let raw = pitch_track(&mut plain, n, frame_of);
    // frame 160 is the first fully inside the 80 ms part, frame 163 the last
    let (tripled, _) = near_count(&raw[160..164], 0, 360.0, 0.04);
    assert_eq!(
        tripled,
        4,
        "plain YIN tripled {tripled} of 4 frames: {:?}",
        &raw[150..175]
    );
    let mut p = Pitch::with_octave(PitchConfig::default(), SPEAKER_ONLY);
    let track = pitch_track(&mut p, n, frame_of);
    let (right, voiced) = near_count(&track[150..175], 0, 120.0, 0.03);
    assert_eq!(right, voiced, "speaker check: {:?}", &track[150..175]);
}

#[test]
fn a_rise_over_the_speakers_median_that_lasts_is_followed() {
    // 1.6 s at 120 Hz, then 700 ms of a real 400 Hz voice (+21 st): the first frames are
    // folded, after the follow time (100 ms) the high voice is reported.
    let mut x = voice(120.0, 1.6, 1.0);
    x.extend(voice(400.0, 0.7, 1.0));
    let frames = run(&phone(&x));
    // 400 Hz starts at sample 25600 (frame 160 is the first fully inside it)
    assert_tracks(
        &frames,
        180,
        frames.len(),
        400.0,
        0.03,
        "real rise, after 200 ms",
    );
    assert_tracks(&frames, 10, 155, 120.0, 0.03, "before the rise");
}

#[test]
fn octave_jump_that_lasts_is_followed_after_a_short_delay() {
    // 120 Hz for 500 ms, 240 Hz for 300 ms, 120 Hz for 300 ms, on the phone band.
    let mut x = voice(120.0, 0.5, 1.0);
    x.extend(voice(240.0, 0.3, 1.0));
    x.extend(voice(120.0, 0.3, 1.0));
    let frames = run(&phone(&x));
    // Frame k analyses samples k * 160 .. k * 160 + 780: frames 50 to 75 lie inside the 240 Hz
    // part, frames 80 on inside the last 120 Hz part.
    assert_tracks(&frames, 10, 46, 120.0, 0.03, "before the jump");
    // Followed within 50 ms of the first frame fully inside the new octave.
    assert_tracks(&frames, 55, 76, 240.0, 0.03, "after the jump");
    // The jump back down is not delayed.
    assert_tracks(
        &frames,
        80,
        frames.len(),
        120.0,
        0.03,
        "after the jump back",
    );
}

#[test]
fn single_frame_octave_glitch_is_suppressed() {
    let low = phone(&voice(120.0, 0.6, 1.0));
    let high = phone(&voice(240.0, 0.6, 1.0));
    let glitch = 15;
    let frame_of = |k: usize| {
        let src = if k == glitch { &high } else { &low };
        src[k * HOP..k * HOP + 780].to_vec()
    };
    let mut plain = Pitch::with_octave(PitchConfig::default(), OctaveConfig::OFF);
    assert_eq!(plain.frame_len(), 780);
    let raw = pitch_track(&mut plain, 30, frame_of);
    let g = f64::from(raw[glitch].expect("voiced"));
    assert!((g - 240.0).abs() < 7.0, "plain YIN glitch frame at {g} Hz");

    let mut p = Pitch::new(PitchConfig::default());
    let track = pitch_track(&mut p, 30, frame_of);
    for (k, f) in track.iter().enumerate().skip(5) {
        let f = f64::from(f.expect("every frame is voiced"));
        assert!(
            (f - 120.0).abs() / 120.0 < 0.03,
            "frame {k} at {f} Hz (glitch at frame {glitch})"
        );
    }
}

#[test]
fn glitch_before_enough_history_is_kept() {
    // The continuity term needs three voiced frames: the first frames are reported as they are.
    let low = phone(&voice(120.0, 0.3, 1.0));
    let high = phone(&voice(240.0, 0.3, 1.0));
    let mut p = Pitch::new(PitchConfig::default());
    let track = pitch_track(&mut p, 3, |k| {
        let src = if k == 1 { &high } else { &low };
        src[(k + 10) * HOP..(k + 10) * HOP + 780].to_vec()
    });
    let f = f64::from(track[1].expect("voiced"));
    assert!((f - 240.0).abs() / 240.0 < 0.03, "{f} Hz");
}

#[test]
fn continuity_is_forgotten_after_a_long_unvoiced_gap() {
    // 120 Hz, 200 ms of silence, then 240 Hz: a new start, not a jump to suppress.
    let mut x = voice(120.0, 0.4, 1.0);
    x.extend(std::iter::repeat_n(0.0f32, 3200));
    x.extend(voice(240.0, 0.4, 1.0));
    let frames = run(&phone(&x));
    // 240 Hz starts at sample 9600: frame 60 is the first fully inside it.
    assert_tracks(&frames, 60, frames.len(), 240.0, 0.03, "after the gap");
}

#[test]
fn noise_stays_unvoiced() {
    for x in [noise(32_000, 0.3, 7), phone(&noise(32_000, 0.3, 21))] {
        let frames = run(&x);
        let voiced = frames.iter().filter(|f| f.voiced).count();
        assert!(
            voiced * 100 <= frames.len(),
            "{voiced} of {} noise frames voiced",
            frames.len()
        );
    }
}

#[test]
fn clean_wideband_voices_are_unchanged() {
    // The test voices of the prosody tests: the octave checks keep every f0 bit for bit.
    let voices = [
        sine(150.0, 0.5, 0.5),
        sine(220.0, 0.5, 0.5),
        sine(300.0, 0.3, 0.5),
        sine(240.0, 0.3, 0.3),
        wideband(180.0, 1.0, 0.4),
        wideband(200.0, 2.0, 0.4),
        wideband(200.0, 0.5, 0.4),
        wideband(170.0, 1.0, 0.4),
        wideband(150.0, 1.5, 0.4),
        wideband(220.0, 1.2, 0.4),
    ];
    for x in &voices {
        let mut with = Pitch::new(PitchConfig::default());
        let mut plain = Pitch::with_octave(PitchConfig::default(), OctaveConfig::OFF);
        let len = with.frame_len();
        for start in (0..x.len() - len).step_by(HOP) {
            let frame = &x[start..start + len];
            assert_eq!(with.analyze(frame, -20.0), plain.analyze(frame, -20.0));
        }
    }
}

#[test]
fn octave_low_pick_of_plain_yin_is_corrected() {
    // A flat spectrum (h^-0.5 up to 8 kHz) at a period of 106.5 samples: at the nearest whole
    // lags the high harmonics do not line up, so plain YIN may find its first dip at twice
    // the period (75 Hz). The octave-up check reports 150 Hz.
    let frames = run(&wideband(150.23, 0.5, 0.5));
    assert_tracks(&frames, 2, frames.len(), 150.23, 0.02, "flat spectrum");
}

#[test]
fn deterministic_and_independent_of_chunk_size() {
    let mut x = voice(120.0, 0.4, 0.2);
    x.extend(voice(240.0, 0.3, 1.0));
    x.extend(noise(4800, 0.05, 11));
    x.extend(voice(160.0, 0.3, 0.2));
    let x = phone(&x);
    let whole = format!("{:?}", run(&x));
    assert_eq!(format!("{:?}", run(&x)), whole, "second run");
    for chunk in [1usize, 160, 777] {
        let mut p = Prosody::new(ProsodyConfig::default());
        let mut out = Vec::new();
        for c in x.chunks(chunk) {
            p.push(c, |f| out.push(*f));
        }
        assert_eq!(format!("{out:?}"), whole, "chunk {chunk}");
    }
}

#[test]
fn reset_continuity_forgets_the_recent_f0() {
    let low = phone(&voice(120.0, 0.4, 1.0));
    let high = phone(&voice(240.0, 0.4, 1.0));
    let mut p = Pitch::new(PitchConfig::default());
    for k in 5..15 {
        p.analyze(&low[k * HOP..k * HOP + 780], -20.0);
    }
    p.reset_continuity();
    let f = p.analyze(&high[10 * HOP..10 * HOP + 780], -20.0);
    let f = f64::from(f.f0_hz.expect("voiced"));
    assert!((f - 240.0).abs() / 240.0 < 0.03, "{f} Hz");
}

#[test]
fn octave_settings_never_panic() {
    let odd = OctaveConfig {
        down_ratio: f32::NAN,
        down_margin: f32::INFINITY,
        up_margin: -1.0,
        up_gate: f32::NAN,
        hold_margin: 1e9,
        third_up_margin: f32::NAN,
        speaker_jump_st: f32::NEG_INFINITY,
        speaker_margin: f32::NAN,
        speaker_follow_frames: u32::MAX,
        ..OctaveConfig::DEFAULT
    };
    let x = phone(&voice(120.0, 0.3, 0.2));
    for cfg in [
        PitchConfig::default(),
        PitchConfig {
            fmin_hz: 200.0,
            fmax_hz: 250.0,
            win: 64,
            ..PitchConfig::default()
        },
    ] {
        let mut p = Pitch::with_octave(cfg, odd);
        let len = p.frame_len();
        for start in (0..x.len().saturating_sub(len)).step_by(HOP) {
            let f = p.analyze(&x[start..start + len], -20.0);
            assert!(f.candidate_hz.is_finite());
            assert!(f.f0_hz.is_none_or(f32::is_finite));
        }
    }
}
