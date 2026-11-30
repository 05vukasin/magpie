//! magpie: deterministic vocal affect from speech.
//!
//! Stress, arousal, vocal events (crying, laughing, shouting, screaming) and call severity are
//! read from how a voice changes relative to the same speaker's own baseline in this call:
//! signal processing, trackers and readable fuzzy rules, with as little neural network as
//! possible. Every output says which rules fired.
//!
//! The call score is judged by the worst moments, not the mean: a calm minute followed by a
//! twenty-second outburst is not a calm call. It is a vocal distress level, not a risk
//! assessment.
//!
//! ```
//! use magpie::{Band, Reading, Step, call_score};
//!
//! // A synthetic stress track at 10 steps per second: 60 s calm (stress 20), then 20 s at 85.
//! let hop = 0.1;
//! let steps: Vec<Step> = (1..=800)
//!     .map(|k| {
//!         let stress = if k <= 600 { 20.0 } else { 85.0 };
//!         let reading = Reading::new(0, stress).with_band(stress - 5.0, stress + 5.0);
//!         Step::voiced(f64::from(k) * hop, reading)
//!     })
//!     .collect();
//! let call = call_score(&steps, hop);
//! assert!(call.score > 70.0);
//! assert!(matches!(call.band, Band::Marked | Band::Severe));
//! assert_eq!(call.episodes.len(), 1);
//! ```
//!
//! The modules: [`frame`] (framing and the prosody front end), [`pitch`], [`energy`],
//! [`spectrum`], [`baseline`] (per-speaker running baselines), [`track`] (Kalman, Dirichlet
//! and Beta trackers), [`fuzzy`] (readable stress rules) and [`score`] (episodes and call
//! severity). See `docs/` in the repository for the concepts and the data flow.
#![forbid(unsafe_code)]

pub mod baseline;
pub mod energy;
pub mod engine;
pub mod events;
pub mod frame;
pub mod fuzzy;
pub mod modulation;
pub mod pitch;
pub mod rate;
pub mod score;
pub mod spectrum;
pub mod track;

pub use fuzzy::{Engine as FuzzyEngine, Outcome as FuzzyOutcome};
pub use score::{
    Alert, AlertKind, Band, CallScore, Config, Direction, Reading, ScoreBuilder, Step, Trajectory,
    VocalEvents, call_score,
};
pub use track::{
    Beta, BetaConfig, Dirichlet, DirichletConfig, EMOTION_LABELS, EmotionTracker, Kalman,
    KalmanConfig,
};

/// Narrows an `f64` to the nearest `f32`. The trackers and the fuzzy engine compute in `f64`
/// and report in `f32` on purpose; this is the one place that conversion is spelled out.
#[allow(clippy::cast_possible_truncation)] // rounding to nearest f32 is the intent
#[inline]
pub(crate) fn narrow(x: f64) -> f32 {
    x as f32
}

/// The library version, from Cargo.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_set() {
        assert_ne!(super::VERSION, "");
    }
}
