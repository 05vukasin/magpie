//! Speed of the whole engine (`Engine::push`) on 60 s of synthetic voice-like audio, with a
//! per-stage breakdown measured by running the components separately on the same signal.
//!
//! `cargo run --release -p magpie-affect --example engine_speed`
//!
//! The signal: phrases of 1.5 to 3 s separated by 300 to 700 ms pauses, a harmonic voice
//! whose f0 declines over each phrase and jumps between phrases (100 to 260 Hz), a syllabic
//! amplitude modulation near 4 to 6 Hz, a louder and higher stretch in the last 20 s, and
//! light noise throughout. Every number is the best of five runs.

// Synthetic signal generation and timing: small sample indices and counts are cast to floats,
// and positive phrase and pause lengths in samples back to counts.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use magpie::baseline::SpeakerBaseline;
use magpie::engine::{Engine, EngineConfig};
use magpie::events::{EventConfig, EventDetector};
use magpie::frame::{FrameFeatures, Prosody, ProsodyConfig};
use magpie::modulation::{ModFeatures, ModulationAnalyzer, ModulationConfig};
use magpie::pitch::st_to_hz;
use magpie::rate::{RateConfig, RateTracker};
use std::f32::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

const SR: usize = 16_000;
const SECS: usize = 60;
/// Samples per push: 100 ms, as the command line tool pushes.
const CHUNK: usize = 1600;
const RUNS: usize = 5;

/// A small deterministic generator (LCG), uniform in -0.5..0.5.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    }
}

fn synth() -> Vec<f32> {
    let sr = SR as f32;
    let mut rng = Lcg(12345);
    let mut out = Vec::with_capacity(SECS * SR);
    let mut phase = 0.0f32;
    let mut syl_phase = 0.0f32;
    while out.len() < SECS * SR {
        let t0 = out.len() as f32 / sr;
        let stressed = t0 >= 40.0;
        // one phrase
        let len = ((1.5 + 1.5 * (rng.next() + 0.5)) * sr) as usize;
        let f_start = if stressed { 220.0 } else { 140.0 } + 40.0 * rng.next();
        let syl_hz = 5.0 + 2.0 * rng.next();
        let gain = if stressed { 0.35 } else { 0.18 };
        for i in 0..len {
            let frac = i as f32 / len as f32;
            let f0 = f_start * (1.0 - 0.25 * frac);
            phase = (phase + TAU * f0 / sr) % TAU;
            syl_phase = (syl_phase + TAU * syl_hz / sr) % TAU;
            let env = (0.5 - 0.5 * syl_phase.cos()).powi(2);
            let mut v = 0.0;
            for h in 1..=6 {
                v += (phase * h as f32).sin() / h as f32;
            }
            out.push(gain * env * v + 0.005 * rng.next());
        }
        // a pause with noise only
        let pause = ((0.3 + 0.4 * (rng.next() + 0.5)) * sr) as usize;
        for _ in 0..pause {
            out.push(0.005 * rng.next());
        }
    }
    out.truncate(SECS * SR);
    out
}

/// Best wall time of `RUNS` runs of `f`, seconds.
fn best_of<F: FnMut()>(mut f: F) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..RUNS {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

fn report(name: &str, secs: f64, frames: usize) {
    println!(
        "{name:<18} {:>7.3} ms per second of audio, {:>6.2} us per 10 ms frame",
        secs * 1000.0 / SECS as f64,
        secs * 1e6 / frames as f64
    );
}

fn main() {
    let samples = synth();

    // Precomputed inputs of the later stages, so each stage is timed alone.
    let mut frames: Vec<FrameFeatures> = Vec::new();
    let mut prosody = Prosody::new(ProsodyConfig::default());
    for chunk in samples.chunks(CHUNK) {
        prosody.push(chunk, |f| frames.push(*f));
    }
    let f0: Vec<Option<f32>> = frames
        .iter()
        .map(|f| f.f0_st.filter(|_| f.voiced).map(st_to_hz))
        .collect();
    let mod_cfg = ModulationConfig {
        span_len: prosody.span_len(),
        ..ModulationConfig::DEFAULT
    };
    let mut mods: Vec<ModFeatures> = Vec::new();
    let mut analyzer = ModulationAnalyzer::new(mod_cfg);
    for chunk in samples.chunks(CHUNK) {
        analyzer.push(
            chunk,
            |k| f0.get(usize::try_from(k).ok()?).copied().flatten(),
            |h| mods.push(*h),
        );
    }
    let n_frames = frames.len();

    let engine = best_of(|| {
        let mut e = Engine::new(EngineConfig::default());
        let mut steps = 0usize;
        for (k, chunk) in samples.chunks(CHUNK).enumerate() {
            e.push(0, chunk, k as u64 * 100, |f| {
                steps += 1;
                black_box(f);
            });
        }
        black_box(e.call_score());
        black_box(steps);
    });
    let prosody = best_of(|| {
        let mut front_end = Prosody::new(ProsodyConfig::default());
        for chunk in samples.chunks(CHUNK) {
            front_end.push(chunk, |f| {
                black_box(f);
            });
        }
    });
    let modulation = best_of(|| {
        let mut m = ModulationAnalyzer::new(mod_cfg);
        for chunk in samples.chunks(CHUNK) {
            m.push(
                chunk,
                |k| f0.get(usize::try_from(k).ok()?).copied().flatten(),
                |h| {
                    black_box(h);
                },
            );
        }
    });
    let rate = best_of(|| {
        let mut r = RateTracker::new(RateConfig::default());
        for f in &frames {
            black_box(r.push(f));
        }
    });
    let events = best_of(|| {
        let mut detector = EventDetector::new(EventConfig::default());
        let mut baseline = SpeakerBaseline::default();
        for (f, h) in frames.iter().zip(&mods) {
            black_box(detector.push_with(f, Some(h), &baseline));
            baseline.update(f);
        }
    });
    let rest = (engine - prosody - modulation - rate - events).max(0.0);

    println!(
        "engine: {SECS} s of audio, {n_frames} frames, best of {RUNS} runs, {CHUNK}-sample pushes"
    );
    report("Engine::push", engine, n_frames);
    report("  prosody", prosody, n_frames);
    report("  modulation", modulation, n_frames);
    report("  rate", rate, n_frames);
    report("  events+baseline", events, n_frames);
    report("  rest (residual)", rest, n_frames);
}
