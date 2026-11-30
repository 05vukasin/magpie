//! Feeding a call to the engine: speaker turns, chunked pushes, silence between turns, and
//! serialisable views of the engine's frames and call score.

use std::fmt::Write as _;

use magpie::engine::{Engine, Frame};
use magpie::score::{Alert, Band, CallScore, Trajectory};
use serde::{Deserialize, Serialize};

use crate::wav::TARGET_RATE;

/// Size of one push to the engine, in milliseconds (the default engine step).
pub const CHUNK_MS: u32 = 100;

/// Samples per millisecond at [`TARGET_RATE`] (16 kHz).
const SAMPLES_PER_MS: usize = 16;

/// Samples in one push of [`CHUNK_MS`].
const CHUNK_SAMPLES: usize = 1_600;

/// A speaker as written in a turns or label file: a number or a name.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum SpeakerKey {
    /// A numeric id.
    Id(u64),
    /// A name such as `"speaker 1"`.
    Name(String),
}

impl SpeakerKey {
    /// The key as text (numbers in decimal).
    pub fn as_text(&self) -> String {
        match self {
            SpeakerKey::Id(n) => n.to_string(),
            SpeakerKey::Name(s) => s.clone(),
        }
    }
}

impl Default for SpeakerKey {
    /// Speaker 0.
    fn default() -> Self {
        SpeakerKey::Id(0)
    }
}

/// Engine speaker ids for a sequence of keys.
///
/// When every key is a number that fits `u32`, the numbers are the ids. Otherwise every
/// distinct key (compared as text) gets the next id in order of first appearance, from 0.
pub fn assign_ids(keys: &[SpeakerKey]) -> Vec<u32> {
    let numeric: Option<Vec<u32>> = keys
        .iter()
        .map(|k| match k {
            SpeakerKey::Id(n) => u32::try_from(*n).ok(),
            SpeakerKey::Name(_) => None,
        })
        .collect();
    if let Some(ids) = numeric {
        return ids;
    }
    let mut seen: Vec<String> = Vec::new();
    keys.iter()
        .map(|k| {
            let text = k.as_text();
            let idx = if let Some(i) = seen.iter().position(|s| *s == text) {
                i
            } else {
                seen.push(text);
                seen.len() - 1
            };
            u32::try_from(idx).unwrap_or(u32::MAX)
        })
        .collect()
}

/// One stretch of audio spoken by one speaker, in seconds from the start of the call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    /// Start, seconds.
    pub start_s: f64,
    /// End, seconds.
    pub end_s: f64,
    /// Engine speaker id.
    pub speaker: u32,
}

#[derive(Debug, Deserialize)]
struct TurnSpec {
    start: f64,
    end: f64,
    #[serde(default)]
    speaker: SpeakerKey,
}

/// Parses a turns file: a JSON array of `{"start": s, "end": s, "speaker": id or name}`
/// (a missing speaker is speaker 0; see [`assign_ids`] for how speakers become ids).
pub fn parse_turns(text: &str) -> Result<Vec<Segment>, serde_json::Error> {
    let specs: Vec<TurnSpec> = serde_json::from_str(text)?;
    let keys: Vec<SpeakerKey> = specs.iter().map(|s| s.speaker.clone()).collect();
    let ids = assign_ids(&keys);
    Ok(specs
        .iter()
        .zip(ids)
        .map(|(s, speaker)| Segment {
            start_s: s.start,
            end_s: s.end,
            speaker,
        })
        .collect())
}

/// The sample index of a time, clamped to `0..=len` (NaN and negative times give 0).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is rounded, non-negative and below len, which fits usize"
)]
pub fn sample_index(t_s: f64, len: usize) -> usize {
    if t_s.is_nan() || t_s <= 0.0 {
        return 0;
    }
    let x = (t_s * f64::from(TARGET_RATE)).round();
    if x >= crate::count_f64(len) {
        len
    } else {
        x as usize
    }
}

/// The time of a sample index in whole milliseconds.
fn index_ms(idx: usize) -> u64 {
    u64::try_from(idx / SAMPLES_PER_MS).unwrap_or(u64::MAX)
}

/// The duration of `n` samples in whole milliseconds.
fn span_ms(n: usize) -> u32 {
    u32::try_from(n / SAMPLES_PER_MS).unwrap_or(u32::MAX)
}

/// Feeds `samples` (16 kHz mono) to `engine`: every segment is pushed in [`CHUNK_MS`] chunks
/// as its speaker, and the audio outside the segments (before, between and after them) is
/// reported as silence. Segments are taken in order of start; where two overlap, the later
/// one starts where the earlier one ended, so time always moves forward.
pub fn drive<F: FnMut(&Frame)>(
    engine: &mut Engine,
    samples: &[f32],
    segments: &[Segment],
    mut on_frame: F,
) {
    let len = samples.len();
    let mut sorted = segments.to_vec();
    sorted.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));
    let mut cursor = 0usize;
    for seg in &sorted {
        let a = sample_index(seg.start_s, len).max(cursor);
        let b = sample_index(seg.end_s, len);
        if b <= a {
            continue;
        }
        if a > cursor {
            engine.silence(index_ms(cursor), span_ms(a - cursor));
        }
        let mut pos = a;
        for piece in samples[a..b].chunks(CHUNK_SAMPLES) {
            engine.push(seg.speaker, piece, index_ms(pos), &mut on_frame);
            pos += piece.len();
        }
        cursor = b;
    }
    if cursor < len {
        engine.silence(index_ms(cursor), span_ms(len - cursor));
    }
}

/// One segment covering the whole call, spoken by speaker 0.
pub fn whole_call(samples: &[f32]) -> Vec<Segment> {
    vec![Segment {
        start_s: 0.0,
        end_s: crate::count_f64(samples.len()) / f64::from(TARGET_RATE),
        speaker: 0,
    }]
}

/// The cue deviations of a frame, for output.
#[derive(Debug, Clone, Serialize)]
pub struct CuesOut {
    /// Pitch deviation, semitones.
    pub pitch_dev_st: Option<f32>,
    /// Pitch range deviation, semitones.
    pub pitch_range_dev_st: Option<f32>,
    /// Spectral balance deviation, dB.
    pub alpha_dev_db: Option<f32>,
    /// Loudness deviation, dB.
    pub loudness_dev_db: Option<f32>,
    /// Cepstral peak prominence deviation, dB.
    pub cpps_dev_db: Option<f32>,
    /// Share of voiced frames, 0 to 1.
    pub voicing: f32,
    /// Share of pause frames, 0 to 1.
    pub pause_ratio: f32,
}

/// The vocal event scores of a frame, for output.
#[derive(Debug, Clone, Serialize)]
pub struct EventsOut {
    /// Crying, 0 to 1.
    pub cry: f32,
    /// Laughing, 0 to 1.
    pub laugh: f32,
    /// Shouting, 0 to 1.
    pub shout: f32,
    /// Screaming, 0 to 1.
    pub scream: f32,
    /// Restricted speech, 0 to 1.
    pub restricted: f32,
}

/// An engine frame, for output as one JSON line.
#[derive(Debug, Clone, Serialize)]
pub struct FrameOut {
    /// End of the step, milliseconds.
    pub t_ms: u64,
    /// Speaker id.
    pub speaker: u32,
    /// Share of speech in the step.
    pub speech: f32,
    /// Stress 0 to 100, absent while warming up.
    pub stress: Option<f32>,
    /// Uncertainty band of stress, `[low, high]`.
    pub band: Option<[f32; 2]>,
    /// Arousal 0 to 1.
    pub arousal: Option<f32>,
    /// Cue deviations.
    pub cues: CuesOut,
    /// Vocal event scores.
    pub events: EventsOut,
    /// Possibly restricted speech.
    pub restricted_speech: bool,
    /// Fired rules, strongest first.
    pub fired: Vec<&'static str>,
}

impl From<&Frame> for FrameOut {
    fn from(f: &Frame) -> Self {
        Self {
            t_ms: f.t_ms,
            speaker: f.speaker,
            speech: f.speech,
            stress: f.stress,
            band: f.band.map(|(lo, hi)| [lo, hi]),
            arousal: f.arousal,
            cues: CuesOut {
                pitch_dev_st: f.cues.pitch_dev_st,
                pitch_range_dev_st: f.cues.pitch_range_dev_st,
                alpha_dev_db: f.cues.alpha_dev_db,
                loudness_dev_db: f.cues.loudness_dev_db,
                cpps_dev_db: f.cues.cpps_dev_db,
                voicing: f.cues.voicing,
                pause_ratio: f.cues.pause_ratio,
            },
            events: EventsOut {
                cry: f.events.cry,
                laugh: f.events.laugh,
                shout: f.events.shout,
                scream: f.events.scream,
                restricted: f.events.restricted,
            },
            restricted_speech: f.restricted_speech,
            fired: f.fired.clone(),
        }
    }
}

/// One reason behind a call score, for output.
#[derive(Debug, Clone, Serialize)]
pub struct ReasonOut {
    /// Plain-language text.
    pub text: String,
    /// Time it refers to, seconds.
    pub t: Option<f64>,
}

/// A safety alert, for output.
#[derive(Debug, Clone, Serialize)]
pub struct AlertOut {
    /// What it is about: `"scream"`, `"third-party shouting"`, `"cut off after peak"` or
    /// `"restricted speech"`.
    pub kind: &'static str,
    /// Start, seconds.
    pub t_start: f64,
    /// End, seconds.
    pub t_end: f64,
    /// Confidence, 0 to 1.
    pub confidence: f64,
}

impl From<&Alert> for AlertOut {
    fn from(a: &Alert) -> Self {
        Self {
            kind: a.kind.label(),
            t_start: a.t_start,
            t_end: a.t_end,
            confidence: a.confidence,
        }
    }
}

/// Start and end of the leading speaker's speech, for output.
#[derive(Debug, Clone, Serialize)]
pub struct TrajectoryOut {
    /// Mean stress over the first seconds of speech.
    pub start: f64,
    /// Mean stress over the last seconds of speech.
    pub end: f64,
    /// `end - start`.
    pub change: f64,
    /// `"settled"`, `"unchanged"` or `"rose"`.
    pub direction: &'static str,
}

impl From<&Trajectory> for TrajectoryOut {
    fn from(t: &Trajectory) -> Self {
        Self {
            start: t.start,
            end: t.end,
            change: t.change,
            direction: t.direction.label(),
        }
    }
}

/// A call score, for output.
#[derive(Debug, Clone, Serialize)]
pub struct ScoreOut {
    /// Vocal distress level 0 to 100 (not a risk level); absent when nobody spoke.
    pub score: Option<f64>,
    /// Lower end of the range.
    pub lo: f64,
    /// Upper end of the range.
    pub hi: f64,
    /// Plain-language band (`"-"` when nobody spoke).
    pub band: &'static str,
    /// The label to show: the band, or "low vocal arousal, not necessarily calm".
    pub label: &'static str,
    /// The speaker who drives the score.
    pub speaker: Option<u32>,
    /// When the leading episode peaked, seconds.
    pub peak_at: Option<f64>,
    /// Number of episodes.
    pub episodes: usize,
    /// Number of confirmed episodes.
    pub confirmed_episodes: usize,
    /// Reasons, most important first.
    pub reasons: Vec<ReasonOut>,
    /// Safety alerts, by start time.
    pub alerts: Vec<AlertOut>,
    /// Seconds of crying that set a floor.
    pub crying_s: f64,
    /// Seconds of shouting or yelling that set a floor.
    pub yelling_s: f64,
    /// Seconds of screaming that set a floor.
    pub screaming_s: f64,
    /// Seconds of possibly restricted speech.
    pub restricted_s: f64,
    /// Seconds of low vocal arousal.
    pub low_arousal_s: f64,
    /// Whether low vocal arousal suspended the calm-call rule.
    pub low_arousal: bool,
    /// Seconds above the high-stress level.
    pub seconds_high: f64,
    /// Percentage of the leading speaker's speech at or above 50.
    pub speech_above_pct: Option<f64>,
    /// Level of the leading speaker at the end.
    pub end_level: Option<f64>,
    /// Start and end of the leading speaker's speech.
    pub trajectory: Option<TrajectoryOut>,
}

impl From<&CallScore> for ScoreOut {
    fn from(c: &CallScore) -> Self {
        Self {
            score: (c.band != Band::NoSpeech).then_some(c.score),
            lo: c.lo,
            hi: c.hi,
            band: c.band.label(),
            label: c.label(),
            speaker: c.speaker,
            peak_at: c.peak_at,
            episodes: c.episodes.len(),
            confirmed_episodes: c.episodes.iter().filter(|e| e.confirmed).count(),
            reasons: c
                .reasons
                .iter()
                .map(|r| ReasonOut {
                    text: r.text.clone(),
                    t: r.t,
                })
                .collect(),
            alerts: c.alerts.iter().map(AlertOut::from).collect(),
            crying_s: c.crying_s,
            yelling_s: c.yelling_s,
            screaming_s: c.screaming_s,
            restricted_s: c.restricted_s,
            low_arousal_s: c.low_arousal_s,
            low_arousal: c.low_arousal,
            seconds_high: c.seconds_high,
            speech_above_pct: c.speech_above_pct,
            end_level: c.end_level,
            trajectory: c.trajectory.as_ref().map(TrajectoryOut::from),
        }
    }
}

fn cell(v: Option<f32>, width: usize, decimals: usize) -> String {
    v.map_or_else(
        || format!("{:>width$}", "-"),
        |x| format!("{x:>width$.decimals$}"),
    )
}

/// The header of the frame table printed by `analyze`.
pub fn frame_header() -> String {
    format!(
        "{:>8} {:>3} {:>5} {:>6} {:>13} {:>5} {:>5} {:>5} {:>6}  fired",
        "t_s", "spk", "speech", "stress", "band", "arous", "cry", "shout", "scream"
    )
}

/// One row of the frame table printed by `analyze`.
pub fn frame_row(f: &Frame) -> String {
    let band = f.band.map_or_else(
        || format!("{:>13}", "-"),
        |(lo, hi)| {
            let range = format!("{lo:.1}-{hi:.1}");
            format!("{range:>13}")
        },
    );
    let fired: Vec<&str> = f.fired.iter().take(3).copied().collect();
    format!(
        "{:>8.1} {:>3} {:>5.2} {} {} {} {:>5.2} {:>5.2} {:>6.2}  {}{}",
        crate::ms_to_s(f.t_ms),
        f.speaker,
        f.speech,
        cell(f.stress, 6, 1),
        band,
        cell(f.arousal, 5, 2),
        f.events.cry,
        f.events.shout,
        f.events.scream,
        if f.restricted_speech {
            "[restricted] "
        } else {
            ""
        },
        fired.join(", "),
    )
}

/// The call score as readable lines: score, range and label, the reasons, the safety alerts,
/// then the start and end of the speech and the duration-weighted figures.
pub fn score_lines(c: &CallScore) -> String {
    let mut out = if c.band == Band::NoSpeech {
        "call score: - (no speech)".to_owned()
    } else {
        format!(
            "call score: {:.1} [{:.1}-{:.1}] {} (vocal distress, not a risk assessment)",
            c.score,
            c.lo,
            c.hi,
            c.label()
        )
    };
    for r in &c.reasons {
        out.push_str("\n  ");
        if let Some(t) = r.t {
            let _ = write!(out, "{t:7.1} s  ");
        }
        out.push_str(&r.text);
    }
    for a in &c.alerts {
        let _ = write!(
            out,
            "\n  alert {:7.1}-{:.1} s  {} (confidence {:.2})",
            a.t_start, a.t_end, a.kind, a.confidence
        );
    }
    if let Some(t) = &c.trajectory {
        let _ = write!(
            out,
            "\n  start {:.0} -> end {:.0} of the speech: {}",
            t.start, t.end, t.direction
        );
    }
    if let Some(pct) = c.speech_above_pct {
        let _ = write!(
            out,
            "\n  {pct:.0} % of the speech at or above {:.0}, {:.0} s above {:.0}",
            c.config.share_level, c.seconds_high, c.config.high
        );
    }
    out
}
