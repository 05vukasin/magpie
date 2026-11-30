//! Vocal events: crying, laughing, shouting, screaming, and possibly restricted speech.
//!
//! INTERFACE STUB (round 4): the types and signatures below are fixed; the detectors are
//! implemented by the events work item. Every score is 0 to 1, relative to the speaker's own
//! baseline, with persistence applied (see `research/`).

use crate::baseline::SpeakerBaseline;
use crate::frame::FrameFeatures;

/// Per-frame event scores for one speaker, 0 to 1, after persistence and hysteresis.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EventScores {
    /// Crying or sobbing.
    pub cry: f32,
    /// Laughing (reported as an event, never read as positive affect).
    pub laugh: f32,
    /// Shouting (raised pitch and flatter spectrum relative to the speaker, robust to AGC).
    pub shout: f32,
    /// Screaming (roughness, very high pitch or loss of periodicity).
    pub scream: f32,
    /// Possibly restricted speech: whispering or very hushed voice. Never read as calm.
    pub restricted: f32,
}

/// Settings of the event detectors.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EventConfig {}

/// Streaming event detector for ONE speaker. Fixed memory, no allocation per frame.
#[derive(Debug, Clone, Default)]
pub struct EventDetector {
    #[allow(dead_code)] // stub
    cfg: EventConfig,
}

impl EventDetector {
    /// A detector with the given settings.
    #[must_use]
    pub fn new(cfg: EventConfig) -> Self {
        Self { cfg }
    }

    /// Feed one 10 ms frame of this speaker; `baseline` is this speaker's running baseline
    /// (deviations are only meaningful once it is warm). Returns the current scores.
    pub fn push(&mut self, frame: &FrameFeatures, baseline: &SpeakerBaseline) -> EventScores {
        let _ = (frame, baseline);
        EventScores::default()
    }

    /// Forget all state (a new call).
    pub fn reset(&mut self) {
        *self = Self::new(self.cfg);
    }
}
