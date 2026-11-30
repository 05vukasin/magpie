//! The streaming engine: audio in, one analysed frame per speaker step out.
//!
//! INTERFACE STUB (round 4): the types and signatures below are fixed; the body is
//! implemented by the engine work item.

use crate::events::EventScores;
use crate::score::CallScore;

/// Settings of the engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineConfig {
    /// Output step in milliseconds (one `Frame` per speaker step), default 100.
    pub step_ms: u32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self { step_ms: 100 }
    }
}

/// Deviations of the cues from the speaker's own baseline (None until the baseline is warm).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Cues {
    /// Median pitch over the step minus the baseline median, semitones.
    pub pitch_dev_st: Option<f32>,
    /// Pitch range (spread) over the last seconds relative to the baseline spread, semitones.
    pub pitch_range_dev_st: Option<f32>,
    /// Spectral balance deviation (alpha ratio, eGeMAPS direction, low over high band), dB.
    pub alpha_dev_db: Option<f32>,
    /// Loudness deviation, dB (weak on phones because of automatic gain control).
    pub loudness_dev_db: Option<f32>,
    /// Cepstral peak prominence deviation, dB.
    pub cpps_dev_db: Option<f32>,
    /// Share of voiced frames in the step, 0 to 1.
    pub voicing: f32,
    /// Share of pause frames over the last seconds, 0 to 1.
    pub pause_ratio: f32,
}

/// One analysed step for one speaker.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// Time at the end of the step, milliseconds from the start of the call.
    pub t_ms: u64,
    /// The speaker of this step.
    pub speaker: u32,
    /// Share of the step that was speech, 0 to 1.
    pub speech: f32,
    /// Stress 0 to 100 (tracked); None while the speaker's baseline is warming up.
    pub stress: Option<f32>,
    /// Uncertainty band of stress (low, high).
    pub band: Option<(f32, f32)>,
    /// Arousal 0 to 1 from the cues (not from a neural network).
    pub arousal: Option<f32>,
    /// The cue deviations that fed the rules.
    pub cues: Cues,
    /// Vocal event scores, 0 to 1.
    pub events: EventScores,
    /// Possibly restricted speech (whisper, very quiet): never read as calm.
    pub restricted_speech: bool,
    /// Names of the fuzzy rules that fired, strongest first.
    pub fired: Vec<&'static str>,
}

/// Streaming analysis of one call. Deterministic: same input, same output.
#[derive(Debug, Default)]
pub struct Engine {
    #[allow(dead_code)] // stub
    cfg: EngineConfig,
}

impl Engine {
    /// A new engine for one call.
    #[must_use]
    pub fn new(cfg: EngineConfig) -> Self {
        Self { cfg }
    }

    /// Push 16 kHz mono samples spoken by `speaker`, starting at `t_ms` (time order per call;
    /// speakers come from the caller, e.g. diarization or a separate channel). Calls
    /// `on_frame` for every completed step.
    pub fn push<F: FnMut(&Frame)>(
        &mut self,
        speaker: u32,
        samples: &[f32],
        t_ms: u64,
        on_frame: F,
    ) {
        let _ = (speaker, samples, t_ms, on_frame);
    }

    /// Mark `ms` milliseconds of silence for every speaker (trackers predict, nothing scored).
    pub fn silence(&mut self, t_ms: u64, ms: u32) {
        let _ = (t_ms, ms);
    }

    /// The call severity so far (callable at any time).
    #[must_use]
    pub fn call_score(&self) -> CallScore {
        crate::score::call_score(&[], 0.1)
    }
}
