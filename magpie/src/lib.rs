//! magpie: deterministic vocal affect from speech.
//!
//! Stress, arousal, vocal events (crying, laughing, shouting, screaming) and call severity are
//! read from how a voice changes relative to the same speaker's own baseline in this call:
//! signal processing, trackers and readable fuzzy rules, with as little neural network as
//! possible. Every output says which rules fired.
//!
//! This is the skeleton; modules arrive one pull request at a time (see the README).
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod baseline;
pub mod energy;
pub mod frame;
pub mod fuzzy;
pub mod pitch;
pub mod score;
pub mod spectrum;
pub mod track;

pub use fuzzy::{Engine as FuzzyEngine, Outcome as FuzzyOutcome};
pub use score::{call_score, Band, CallScore, Config, Reading, ScoreBuilder, Step, VocalEvents};
pub use track::{
    Beta, BetaConfig, Dirichlet, DirichletConfig, EmotionTracker, Kalman, KalmanConfig,
    EMOTION_LABELS,
};

/// The library version, from Cargo.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_set() {
        assert!(!super::VERSION.is_empty());
    }
}
