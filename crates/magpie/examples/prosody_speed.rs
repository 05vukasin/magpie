//! Speed of the prosody front end on 60 s of synthetic voiced audio with noise.
//!
//! `cargo run --release -p magpie-affect --example prosody_speed`

// Synthetic signal generation and timing: small sample indices and counts are cast to floats.
#![allow(clippy::cast_precision_loss)]

use magpie::frame::{Prosody, ProsodyConfig};
use std::time::Instant;

fn main() {
    let sr = 16_000.0_f32;
    let secs = 60usize;
    let mut seed = 12345u32;
    let samples: Vec<f32> = (0..secs * 16_000)
        .map(|i| {
            let t = i as f32 / sr;
            // gliding f0 120..240 Hz with five harmonics, a 4 Hz syllable envelope, light noise
            let f0 = 180.0 + 60.0 * (0.3 * t).sin();
            let env = 0.5 + 0.5 * (std::f32::consts::TAU * 4.0 * t).sin().max(0.0);
            let mut v = 0.0;
            for h in 1..=5 {
                v += (std::f32::consts::TAU * f0 * h as f32 * t).sin() / h as f32;
            }
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            0.2 * env * v + 0.01 * noise
        })
        .collect();
    let mut best = f64::MAX;
    let mut frames = 0u64;
    for _ in 0..3 {
        let mut p = Prosody::new(ProsodyConfig::default());
        let start = Instant::now();
        let mut n = 0u64;
        for chunk in samples.chunks(1600) {
            p.push(chunk, |_| n += 1);
        }
        best = best.min(start.elapsed().as_secs_f64());
        frames = n;
    }
    println!(
        "prosody: {frames} frames, {:.3} ms per second of audio, {:.1} us per 10 ms frame",
        best * 1000.0 / secs as f64,
        best * 1e6 / frames as f64
    );
}
