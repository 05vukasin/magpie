//! The evaluation harness: run the engine on labelled calls with the labelled (oracle) speaker
//! turns, so speaker errors cannot hide affect errors, and compare with the labels.
//!
//! Per call it measures:
//!
//! - **stress per turn**: the mean stress of the turn's speaker over the frames that end
//!   inside `(start, end + 0.2]` (the small tail lets the trackers catch up with the turn);
//! - **lag-aware stress per turn**, reported next to it: the same mean over
//!   `(start + settle, end + 0.2]` (settle 1.0 s by default, `--settle`), so the stress tracker,
//!   whose time constant is about a second, is not charged for the previous turn's value; a
//!   turn too short to have a reading in that window keeps its plain turn stress;
//! - **calm turns** (acted calm, neutral, happy or joy) and **strong turns** (fearful, angry
//!   or sad and their variants, acted strong or at peak; anger, fear and sadness also at
//!   normal intensity): mean and range of the turn stress, the separation (strong minus calm)
//!   and how many strong turns were read as calm (below 30);
//! - **turn stress error**: the mean absolute error of the turn stress (plain and lag-aware)
//!   against each turn's `expected_stress`, and the **false peaks**: calm turns whose highest
//!   stress reading (same window as the plain turn stress) is above 60;
//! - **call score** against the expected score, which is the same
//!   [`magpie::score::call_score`] run over the labels' expected stress as a 10 Hz track;
//!   absolute error and whether the band matches;
//! - **vocal events**: onsets of cry, shout and scream detections against labelled turns;
//! - **restricted speech and low arousal**: turns labelled `restricted` (whispered) or
//!   `low_arousal` (sleepy) that the engine flagged on at least one frame, restricted turns
//!   read as calm, and calm turns flagged by mistake;
//! - **cost**: seconds of audio, wall time of the engine work and milliseconds per second of
//!   audio.
//!
//! With `--phone <profile>` every call's audio first goes through the simulated telephone
//! channel of [`crate::phone`]; the report records the profile and the table names it.
//!
//! `magpie-cli eval2` runs the same measures on the second primary set (held-out acted
//! speakers assembled into calls by `train/build_eval2.py`), adds totals per label source,
//! and prints the acceptance metrics of that set and of the staged calls; [`compare`] is the
//! acceptance rule (both sets must agree, see docs/evaluation.md).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use magpie::engine::{Engine, EngineConfig};
use magpie::events::EventScores;
use magpie::score::{CallScore, Reading, Step, call_score};
use serde::{Deserialize, Serialize};

use crate::phone::{PhoneProfile, PhoneRecord};
use crate::run::{ScoreOut, Segment, SpeakerKey, assign_ids, drive};
use crate::wav::Audio;

/// Step of the expected track, seconds (10 Hz, as the engine's default step).
pub const HOP_S: f64 = 0.1;

/// Frames that end up to this many seconds after a turn still count for that turn.
pub const TURN_TAIL_S: f64 = 0.2;

/// Default settle time of the lag-aware turn stress, seconds.
pub const DEFAULT_SETTLE_S: f64 = 1.0;

/// A strong turn whose mean stress is below this was read as calm.
pub const READ_CALM_BELOW: f64 = 30.0;

/// A calm turn whose highest stress reading is above this holds a false peak.
pub const FALSE_PEAK_ABOVE: f64 = 60.0;

/// An event score above this counts as a detection, as in the engine: shouting and
/// screaming are held at exactly 0.5 while their hold time runs, which is not yet an event.
pub const EVENT_ON: f32 = 0.5;

/// Emotions acted as calm.
pub const CALM: [&str; 4] = ["calm", "neutral", "happy", "joy"];

/// Emotions acted as distress (several corpora name them differently).
pub const DISTRESS: [&str; 8] = [
    "fearful", "angry", "sad", "anger", "fear", "sadness", "pain", "crying",
];

/// Distress emotions that count as strong already at normal intensity.
const STRONG_AT_NORMAL: [&str; 3] = ["anger", "fear", "sadness"];

/// File extensions of encoded audio that the CLI does not decode itself.
const ENCODED_EXT: [&str; 8] = ["mp3", "flac", "ogg", "opus", "m4a", "aac", "webm", "mp4"];

/// A label file: the true turns of one call.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Label {
    /// Where the recording comes from.
    #[serde(default)]
    pub source: Option<String>,
    /// Duration of the call, seconds.
    #[serde(default)]
    pub duration: Option<f64>,
    /// The true turns, in time order.
    #[serde(default)]
    pub turns: Vec<LabelTurn>,
}

/// One true turn. Fields other than these are allowed and ignored.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LabelTurn {
    /// Start, seconds.
    pub start: f64,
    /// End, seconds.
    pub end: f64,
    /// Role in the call (`"op"` or `"caller"`), when known.
    #[serde(default)]
    pub role: Option<String>,
    /// The speaker, usually a name such as `"speaker 1"`.
    #[serde(default)]
    pub speaker: SpeakerKey,
    /// The acted emotion.
    #[serde(default)]
    pub emotion: Option<String>,
    /// The acted intensity (`"normal"`, `"strong"`, `"peak"`, ...); missing means normal.
    #[serde(default)]
    pub intensity: Option<String>,
    /// The stress the turn should read, 0 to 100.
    #[serde(default)]
    pub expected_stress: Option<f32>,
    /// The turn is crying.
    #[serde(default)]
    pub crying: Option<bool>,
    /// The turn is shouted.
    #[serde(default)]
    pub shout: Option<bool>,
    /// The turn is screamed.
    #[serde(default)]
    pub scream: Option<bool>,
    /// The turn is restricted speech (for example whispered): it should be flagged as
    /// possibly restricted and never read as calm.
    #[serde(default)]
    pub restricted: Option<bool>,
    /// The turn is low-arousal speech (for example sleepy or flat): it should be flagged as
    /// low arousal.
    #[serde(default)]
    pub low_arousal: Option<bool>,
}

/// Parses a label file.
pub fn parse_label(text: &str) -> Result<Label, serde_json::Error> {
    serde_json::from_str(text)
}

/// The engine speaker id of every turn of a label, in order of first appearance.
pub fn label_speaker_ids(label: &Label) -> Vec<u32> {
    let keys: Vec<SpeakerKey> = label.turns.iter().map(|t| t.speaker.clone()).collect();
    assign_ids(&keys)
}

/// How a turn counts in the stress metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TurnClass {
    /// Acted calm.
    Calm,
    /// Acted strong distress.
    Strong,
    /// Neither (for example surprise, or mild distress).
    Other,
}

/// Whether an emotion is acted calm.
pub fn is_calm(emotion: &str) -> bool {
    let e = emotion.trim().to_ascii_lowercase();
    CALM.contains(&e.as_str())
}

/// Whether a turn is acted strong distress: a distress emotion at strong or peak intensity,
/// or anger, fear or sadness at normal intensity (a missing intensity is normal).
pub fn is_strong(emotion: &str, intensity: Option<&str>) -> bool {
    let e = emotion.trim().to_ascii_lowercase();
    if !DISTRESS.contains(&e.as_str()) {
        return false;
    }
    let i = intensity.unwrap_or("normal").trim().to_ascii_lowercase();
    match i.as_str() {
        "strong" | "peak" => true,
        "normal" => STRONG_AT_NORMAL.contains(&e.as_str()),
        _ => false,
    }
}

/// The class of a turn.
pub fn classify(emotion: Option<&str>, intensity: Option<&str>) -> TurnClass {
    match emotion {
        Some(e) if is_calm(e) => TurnClass::Calm,
        Some(e) if is_strong(e, intensity) => TurnClass::Strong,
        _ => TurnClass::Other,
    }
}

/// The stress of one engine frame, reduced to what the metrics need.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StressPoint {
    /// End of the frame, seconds.
    pub t: f64,
    /// Speaker of the frame.
    pub speaker: u32,
    /// Stress, absent while warming up.
    pub stress: Option<f32>,
}

/// Mean stress of `speaker` over the frames that end inside `(start, end + TURN_TAIL_S]`;
/// `None` when there is no such frame with a stress.
pub fn turn_mean_stress(points: &[StressPoint], start: f64, end: f64, speaker: u32) -> Option<f64> {
    let vals: Vec<f64> = points
        .iter()
        .filter(|p| p.speaker == speaker && p.t > start && p.t <= end + TURN_TAIL_S)
        .filter_map(|p| p.stress.map(f64::from))
        .collect();
    mean(&vals)
}

/// Highest stress of `speaker` over the frames that end inside `(start, end + TURN_TAIL_S]`
/// (the window of [`turn_mean_stress`]); `None` when there is no such frame with a stress.
pub fn turn_max_stress(points: &[StressPoint], start: f64, end: f64, speaker: u32) -> Option<f64> {
    points
        .iter()
        .filter(|p| p.speaker == speaker && p.t > start && p.t <= end + TURN_TAIL_S)
        .filter_map(|p| p.stress.map(f64::from))
        .reduce(f64::max)
}

/// Lag-aware turn stress: mean stress of `speaker` over the frames that end inside
/// `(start + settle, end + TURN_TAIL_S]`. When that window holds no reading (a turn shorter
/// than about `settle`), the plain [`turn_mean_stress`] is used, so both metrics count the
/// same turns. A `settle` of 0 (or less, or not finite) gives [`turn_mean_stress`].
pub fn turn_settled_stress(
    points: &[StressPoint],
    start: f64,
    end: f64,
    speaker: u32,
    settle: f64,
) -> Option<f64> {
    let settle = if settle.is_finite() {
        settle.max(0.0)
    } else {
        0.0
    };
    turn_mean_stress(points, start + settle, end, speaker)
        .or_else(|| turn_mean_stress(points, start, end, speaker))
}

/// Plain mean; `None` for no values.
pub fn mean(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        None
    } else {
        Some(vals.iter().sum::<f64>() / crate::count_f64(vals.len()))
    }
}

/// Count, mean and range of a set of values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Stats {
    /// Number of values.
    pub n: usize,
    /// Mean.
    pub mean: Option<f64>,
    /// Smallest value.
    pub min: Option<f64>,
    /// Largest value.
    pub max: Option<f64>,
}

impl Stats {
    /// The statistics of `vals`.
    pub fn of(vals: &[f64]) -> Self {
        Self {
            n: vals.len(),
            mean: mean(vals),
            min: vals.iter().copied().reduce(f64::min),
            max: vals.iter().copied().reduce(f64::max),
        }
    }
}

/// One true turn with its measured stress.
#[derive(Debug, Clone, Serialize)]
pub struct TurnResult {
    /// Start, seconds.
    pub start: f64,
    /// End, seconds.
    pub end: f64,
    /// Speaker as labelled.
    pub speaker: String,
    /// Engine speaker id given to it.
    pub speaker_id: u32,
    /// Role, when labelled.
    pub role: Option<String>,
    /// Acted emotion, when labelled.
    pub emotion: Option<String>,
    /// Acted intensity, when labelled.
    pub intensity: Option<String>,
    /// How the turn counts.
    pub class: TurnClass,
    /// Expected stress, when labelled.
    pub expected_stress: Option<f32>,
    /// Measured mean stress, when the engine gave any.
    pub stress: Option<f64>,
    /// Lag-aware mean stress (from the settle time after the start), when the engine gave any.
    pub stress_settled: Option<f64>,
    /// Highest stress reading in the window of the plain turn stress, when the engine gave any.
    pub stress_max: Option<f64>,
}

/// Turn-level errors of a set of turns: how far each turn's stress is from its expected stress,
/// and how many calm turns hold a false peak.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TurnErrors {
    /// Turns with both an expected and a measured stress.
    pub n: usize,
    /// Mean absolute error of the plain turn stress against the expected stress.
    pub mae: Option<f64>,
    /// The same on the lag-aware turn stress.
    pub mae_lag: Option<f64>,
    /// Calm turns with a stress reading.
    pub calm_turns: usize,
    /// Calm turns whose highest stress reading is above [`FALSE_PEAK_ABOVE`].
    pub false_peaks: usize,
}

/// The turn-level errors of a set of turns.
pub fn turn_errors(turns: &[TurnResult]) -> TurnErrors {
    let mut plain = Vec::new();
    let mut lag = Vec::new();
    for t in turns {
        if let (Some(e), Some(m)) = (t.expected_stress, t.stress) {
            let e = f64::from(e);
            plain.push((m - e).abs());
            lag.push((t.stress_settled.unwrap_or(m) - e).abs());
        }
    }
    let calm: Vec<f64> = turns
        .iter()
        .filter(|t| t.class == TurnClass::Calm)
        .filter_map(|t| t.stress_max)
        .collect();
    TurnErrors {
        n: plain.len(),
        mae: mean(&plain),
        mae_lag: mean(&lag),
        calm_turns: calm.len(),
        false_peaks: calm.iter().filter(|&&v| v > FALSE_PEAK_ABOVE).count(),
    }
}

/// Stress separation between calm and strong turns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Affect {
    /// Measured stress of the calm turns.
    pub calm: Stats,
    /// Measured stress of the strong turns.
    pub strong: Stats,
    /// Strong mean minus calm mean.
    pub separation: Option<f64>,
    /// Strong turns read as calm (mean stress below [`READ_CALM_BELOW`]).
    pub strong_read_calm: usize,
    /// Strong turns without any stress reading.
    pub strong_unread: usize,
}

/// The calm/strong statistics of a set of turns (their plain turn stress).
pub fn affect(turns: &[TurnResult]) -> Affect {
    affect_by(turns, |t| t.stress)
}

/// The calm/strong statistics of a set of turns on their lag-aware turn stress.
pub fn affect_settled(turns: &[TurnResult]) -> Affect {
    affect_by(turns, |t| t.stress_settled)
}

fn affect_by(turns: &[TurnResult], value: impl Fn(&TurnResult) -> Option<f64>) -> Affect {
    let pick = |class: TurnClass| -> Vec<f64> {
        turns
            .iter()
            .filter(|t| t.class == class)
            .filter_map(&value)
            .collect()
    };
    let calm = Stats::of(&pick(TurnClass::Calm));
    let strong_vals = pick(TurnClass::Strong);
    let strong = Stats::of(&strong_vals);
    let separation = match (strong.mean, calm.mean) {
        (Some(s), Some(c)) => Some(s - c),
        _ => None,
    };
    Affect {
        calm,
        strong,
        separation,
        strong_read_calm: strong_vals.iter().filter(|&&v| v < READ_CALM_BELOW).count(),
        strong_unread: turns
            .iter()
            .filter(|t| t.class == TurnClass::Strong && value(t).is_none())
            .count(),
    }
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// The labels as a stress track: every turn with an expected stress becomes fully voiced
/// steps of `hop` seconds of its speaker at that stress (the first step ends one hop after
/// the start, times rounded to 0.01 s, the last step at or just past the end). Turns without
/// an expected stress or with non-finite times are left out.
pub fn truth_steps(turns: &[LabelTurn], ids: &[u32], hop: f64) -> Vec<Step> {
    let mut steps = Vec::new();
    if hop.is_nan() || hop <= 0.0 {
        return steps;
    }
    for (turn, &id) in turns.iter().zip(ids) {
        let Some(stress) = turn.expected_stress else {
            continue;
        };
        if !turn.start.is_finite() || !turn.end.is_finite() {
            continue;
        }
        let mut t = turn.start;
        while t < turn.end {
            t = round2(t + hop);
            steps.push(Step::voiced(t, Reading::new(id, stress)));
        }
    }
    steps
}

/// The expected call score: [`call_score`] over [`truth_steps`] at [`HOP_S`]. `None` when no
/// turn has an expected stress.
pub fn expected_call_score(label: &Label) -> Option<CallScore> {
    let ids = label_speaker_ids(label);
    let steps = truth_steps(&label.turns, &ids, HOP_S);
    if steps.is_empty() {
        None
    } else {
        Some(call_score(&steps, HOP_S))
    }
}

/// Counts of cry, shout and scream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct EventCounts {
    /// Crying.
    pub cry: usize,
    /// Shouting.
    pub shout: usize,
    /// Screaming.
    pub scream: usize,
}

impl EventCounts {
    fn add(&mut self, other: EventCounts) {
        self.cry += other.cry;
        self.shout += other.shout;
        self.scream += other.scream;
    }
}

/// Detections: per speaker, every time an event score rises above [`EVENT_ON`] after a frame
/// at or below it (or as the speaker's first frame) counts as one detection.
pub fn count_event_onsets<'a, I>(frames: I) -> EventCounts
where
    I: IntoIterator<Item = (u32, &'a EventScores)>,
{
    let mut on: BTreeMap<u32, [bool; 3]> = BTreeMap::new();
    let mut counts = EventCounts::default();
    for (speaker, ev) in frames {
        let now = [ev.cry > EVENT_ON, ev.shout > EVENT_ON, ev.scream > EVENT_ON];
        let before = on.insert(speaker, now).unwrap_or([false; 3]);
        counts.cry += usize::from(now[0] && !before[0]);
        counts.shout += usize::from(now[1] && !before[1]);
        counts.scream += usize::from(now[2] && !before[2]);
    }
    counts
}

/// Labelled events: the number of turns marked crying (or acted as crying), shouted and
/// screamed.
pub fn labelled_events(turns: &[LabelTurn]) -> EventCounts {
    let mut counts = EventCounts::default();
    for t in turns {
        let crying_emotion = t
            .emotion
            .as_deref()
            .is_some_and(|e| e.trim().eq_ignore_ascii_case("crying"));
        counts.cry += usize::from(t.crying == Some(true) || crying_emotion);
        counts.shout += usize::from(t.shout == Some(true));
        counts.scream += usize::from(t.scream == Some(true));
    }
    counts
}

/// Detected against labelled events.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Events {
    /// Detection onsets in the engine frames.
    pub detected: EventCounts,
    /// Turns labelled with the event.
    pub labelled: EventCounts,
}

/// Cost of the engine work.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Cost {
    /// Seconds of audio analysed.
    pub audio_s: f64,
    /// Wall time of the engine work, seconds.
    pub wall_s: f64,
    /// Milliseconds of wall time per second of audio.
    pub ms_per_audio_second: Option<f64>,
}

impl Cost {
    /// The cost of `wall_s` seconds of work on `audio_s` seconds of audio.
    pub fn new(audio_s: f64, wall_s: f64) -> Self {
        Self {
            audio_s,
            wall_s,
            ms_per_audio_second: (audio_s > 0.0).then(|| wall_s * 1000.0 / audio_s),
        }
    }
}

/// The flags of one engine frame that the restricted and low-arousal metrics need.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlagPoint {
    /// End of the frame, seconds.
    pub t: f64,
    /// Speaker of the frame.
    pub speaker: u32,
    /// The frame was flagged as possibly restricted speech.
    pub restricted: bool,
    /// The frame was flagged as low arousal (evidence above [`LOW_AROUSAL_ON`]).
    pub low_arousal: bool,
}

/// Low-arousal evidence above this counts as flagged (the engine's own threshold).
pub const LOW_AROUSAL_ON: f32 = 0.5;

/// Whether any frame of `speaker` that ends inside `(start, end + TURN_TAIL_S]` has the flag
/// picked by `pick`.
pub fn turn_flagged(
    points: &[FlagPoint],
    start: f64,
    end: f64,
    speaker: u32,
    pick: impl Fn(&FlagPoint) -> bool,
) -> bool {
    points
        .iter()
        .filter(|p| p.speaker == speaker && p.t > start && p.t <= end + TURN_TAIL_S)
        .any(pick)
}

/// Restricted-speech and low-arousal turns: how many are labelled, how many the engine
/// flagged, and how often calm turns were flagged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flags {
    /// Turns labelled restricted.
    pub restricted_turns: usize,
    /// Of those, turns with at least one frame flagged as possibly restricted speech.
    pub restricted_hits: usize,
    /// Of those, turns whose plain turn stress is below [`READ_CALM_BELOW`] (read as calm).
    pub restricted_read_calm: usize,
    /// Turns labelled low arousal.
    pub low_arousal_turns: usize,
    /// Of those, turns with at least one frame flagged as low arousal.
    pub low_arousal_hits: usize,
    /// Calm turns.
    pub calm_turns: usize,
    /// Calm turns with at least one frame flagged as possibly restricted speech.
    pub calm_restricted: usize,
    /// Calm turns with at least one frame flagged as low arousal.
    pub calm_low_arousal: usize,
}

impl Flags {
    fn add(&mut self, o: Flags) {
        self.restricted_turns += o.restricted_turns;
        self.restricted_hits += o.restricted_hits;
        self.restricted_read_calm += o.restricted_read_calm;
        self.low_arousal_turns += o.low_arousal_turns;
        self.low_arousal_hits += o.low_arousal_hits;
        self.calm_turns += o.calm_turns;
        self.calm_restricted += o.calm_restricted;
        self.calm_low_arousal += o.calm_low_arousal;
    }
}

/// The restricted and low-arousal counts of one call: `labels` are the label turns and
/// `results` the measured turns, in the same order.
pub fn turn_flags(labels: &[LabelTurn], results: &[TurnResult], points: &[FlagPoint]) -> Flags {
    let mut f = Flags::default();
    for (l, r) in labels.iter().zip(results) {
        let restricted = turn_flagged(points, r.start, r.end, r.speaker_id, |p| p.restricted);
        let low = turn_flagged(points, r.start, r.end, r.speaker_id, |p| p.low_arousal);
        if l.restricted == Some(true) {
            f.restricted_turns += 1;
            f.restricted_hits += usize::from(restricted);
            f.restricted_read_calm += usize::from(r.stress.is_some_and(|v| v < READ_CALM_BELOW));
        }
        if l.low_arousal == Some(true) {
            f.low_arousal_turns += 1;
            f.low_arousal_hits += usize::from(low);
        }
        if r.class == TurnClass::Calm {
            f.calm_turns += 1;
            f.calm_restricted += usize::from(restricted);
            f.calm_low_arousal += usize::from(low);
        }
    }
    f
}

/// The evaluation of one call.
#[derive(Debug, Clone, Serialize)]
pub struct CallReport {
    /// Name of the label file without `.json`.
    pub name: String,
    /// Where the recording comes from, as labelled.
    pub source: Option<String>,
    /// The audio file analysed.
    pub audio: PathBuf,
    /// Every true turn with its measured stress.
    pub turns: Vec<TurnResult>,
    /// Calm/strong statistics.
    pub affect: Affect,
    /// Calm/strong statistics on the lag-aware turn stress.
    pub affect_settled: Affect,
    /// Turn stress error and false peaks.
    pub turn_errors: TurnErrors,
    /// Settle time of the lag-aware turn stress, seconds.
    pub settle_s: f64,
    /// The engine's call score.
    pub measured: ScoreOut,
    /// The call score expected from the labels.
    pub expected: Option<ScoreOut>,
    /// Absolute difference of measured and expected score.
    pub abs_error: Option<f64>,
    /// Whether the measured band is the expected band.
    pub band_hit: Option<bool>,
    /// Vocal events.
    pub events: Events,
    /// Restricted-speech and low-arousal turns.
    pub flags: Flags,
    /// Number of frames the engine produced.
    pub frames: usize,
    /// Cost of the engine work.
    pub cost: Cost,
}

/// Runs the engine on one call with the labelled turns as speakers and compares it with the
/// labels; the lag-aware turn stress starts `settle_s` seconds after each turn's start.
pub fn evaluate_call(
    name: &str,
    label: &Label,
    audio: &Audio,
    audio_path: &Path,
    settle_s: f64,
) -> CallReport {
    let ids = label_speaker_ids(label);
    let segments: Vec<Segment> = label
        .turns
        .iter()
        .zip(&ids)
        .map(|(t, &speaker)| Segment {
            start_s: t.start,
            end_s: t.end,
            speaker,
        })
        .collect();

    let mut points: Vec<StressPoint> = Vec::new();
    let mut events: Vec<(u32, EventScores)> = Vec::new();
    let mut flag_points: Vec<FlagPoint> = Vec::new();
    let started = Instant::now();
    let mut engine = Engine::new(EngineConfig::default());
    drive(&mut engine, &audio.samples, &segments, |f| {
        points.push(StressPoint {
            t: crate::ms_to_s(f.t_ms),
            speaker: f.speaker,
            stress: f.stress,
        });
        events.push((f.speaker, f.events));
        flag_points.push(FlagPoint {
            t: crate::ms_to_s(f.t_ms),
            speaker: f.speaker,
            restricted: f.restricted_speech,
            low_arousal: f.low_arousal.is_some_and(|v| v > LOW_AROUSAL_ON),
        });
    });
    let measured = engine.call_score_at(audio_end_ms(audio.samples.len()));
    let wall_s = started.elapsed().as_secs_f64();

    let turns: Vec<TurnResult> = label
        .turns
        .iter()
        .zip(&ids)
        .map(|(t, &id)| TurnResult {
            start: t.start,
            end: t.end,
            speaker: t.speaker.as_text(),
            speaker_id: id,
            role: t.role.clone(),
            emotion: t.emotion.clone(),
            intensity: t.intensity.clone(),
            class: classify(t.emotion.as_deref(), t.intensity.as_deref()),
            expected_stress: t.expected_stress,
            stress: turn_mean_stress(&points, t.start, t.end, id),
            stress_settled: turn_settled_stress(&points, t.start, t.end, id, settle_s),
            stress_max: turn_max_stress(&points, t.start, t.end, id),
        })
        .collect();
    let expected = expected_call_score(label);
    let measured_out = ScoreOut::from(&measured);
    let abs_error = match (&expected, measured_out.score) {
        (Some(e), Some(m)) => Some((m - e.score).abs()),
        _ => None,
    };
    let flags = turn_flags(&label.turns, &turns, &flag_points);
    CallReport {
        name: name.to_owned(),
        source: label.source.clone(),
        audio: audio_path.to_path_buf(),
        affect: affect(&turns),
        affect_settled: affect_settled(&turns),
        turn_errors: turn_errors(&turns),
        settle_s,
        turns,
        band_hit: expected.as_ref().map(|e| e.band == measured.band),
        expected: expected.as_ref().map(ScoreOut::from),
        measured: measured_out,
        abs_error,
        events: Events {
            detected: count_event_onsets(events.iter().map(|(s, e)| (*s, e))),
            labelled: labelled_events(&label.turns),
        },
        flags,
        frames: points.len(),
        cost: Cost::new(audio.duration_s(), wall_s),
    }
}

/// Totals over all evaluated calls.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Totals {
    /// Calls evaluated.
    pub calls: usize,
    /// Calls skipped.
    pub skipped: usize,
    /// Turns evaluated.
    pub turns: usize,
    /// Calm/strong statistics over all turns of all calls.
    pub affect: Affect,
    /// The same on the lag-aware turn stress.
    pub affect_settled: Affect,
    /// Turn stress error and false peaks over all turns of all calls.
    pub turn_errors: TurnErrors,
    /// Settle time of the lag-aware turn stress, seconds (that of the first call).
    pub settle_s: f64,
    /// Mean absolute error of the call score, over calls with both scores.
    pub mean_abs_error: Option<f64>,
    /// Calls whose band matched the expected band.
    pub band_hits: usize,
    /// Calls with an expected band.
    pub band_total: usize,
    /// Vocal events summed over calls.
    pub events: Events,
    /// Restricted-speech and low-arousal turns summed over calls.
    pub flags: Flags,
    /// Cost summed over calls.
    pub cost: Cost,
}

/// The totals of a set of call reports.
pub fn totals(reports: &[CallReport], skipped: usize) -> Totals {
    let all_turns: Vec<TurnResult> = reports.iter().flat_map(|r| r.turns.clone()).collect();
    let errors: Vec<f64> = reports.iter().filter_map(|r| r.abs_error).collect();
    let mut events = Events::default();
    let mut flags = Flags::default();
    let (mut audio_s, mut wall_s) = (0.0, 0.0);
    for r in reports {
        events.detected.add(r.events.detected);
        events.labelled.add(r.events.labelled);
        flags.add(r.flags);
        audio_s += r.cost.audio_s;
        wall_s += r.cost.wall_s;
    }
    Totals {
        calls: reports.len(),
        skipped,
        turns: all_turns.len(),
        affect: affect(&all_turns),
        affect_settled: affect_settled(&all_turns),
        turn_errors: turn_errors(&all_turns),
        settle_s: reports.first().map_or(DEFAULT_SETTLE_S, |r| r.settle_s),
        mean_abs_error: mean(&errors),
        band_hits: reports.iter().filter(|r| r.band_hit == Some(true)).count(),
        band_total: reports.iter().filter(|r| r.band_hit.is_some()).count(),
        events,
        flags,
        cost: Cost::new(audio_s, wall_s),
    }
}

/// Whether the file `file_name` is audio for the label `name`: its stem is `name`, or it
/// starts with `name-`.
pub fn matches_name(file_name: &str, name: &str) -> bool {
    let stem = Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    stem == name
        || file_name
            .strip_prefix(name)
            .is_some_and(|rest| rest.starts_with('-'))
}

fn has_ext(path: &Path, exts: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| exts.iter().any(|x| e.eq_ignore_ascii_case(x)))
}

/// What the audio directory holds for one label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioMatch {
    /// A WAV file.
    Wav(PathBuf),
    /// Only encoded audio (for example mp3), which the CLI does not decode itself.
    Encoded(PathBuf),
    /// Nothing.
    Missing,
}

/// Finds the audio for the label `name` in `dir` (see [`matches_name`]). A WAV file wins over
/// encoded audio; among several candidates the first by name wins.
pub fn find_audio(dir: &Path, name: &str) -> std::io::Result<AudioMatch> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if path.is_file() && matches_name(file_name, name) {
            candidates.push(path);
        }
    }
    candidates.sort();
    if let Some(p) = candidates.iter().find(|p| has_ext(p, &["wav"])) {
        return Ok(AudioMatch::Wav(p.clone()));
    }
    if let Some(p) = candidates.iter().find(|p| has_ext(p, &ENCODED_EXT)) {
        return Ok(AudioMatch::Encoded(p.clone()));
    }
    Ok(AudioMatch::Missing)
}

/// Where the audio of one label comes from, or why it cannot be analysed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resolution {
    /// A WAV file to analyse.
    Ready(PathBuf),
    /// Only encoded audio exists and no decoded copy: the call is skipped.
    NeedsWav {
        /// The encoded file.
        source: PathBuf,
        /// Where the decoded WAV is looked for.
        target: PathBuf,
    },
    /// No audio at all: the call is skipped.
    Missing,
}

impl Resolution {
    /// Why the call is skipped, or `None` when it is ready.
    pub fn skip_reason(&self) -> Option<String> {
        match self {
            Resolution::Ready(_) => None,
            Resolution::NeedsWav { source, target } => Some(format!(
                "needs WAV: run ffmpeg -i {} -ar 16000 -ac 1 {} (or pass --decode)",
                source.display(),
                target.display()
            )),
            Resolution::Missing => Some("no audio file found".to_owned()),
        }
    }
}

/// Resolves the audio of the label `name`: a WAV in `audio_dir`, else `<wav_cache>/<name>.wav`;
/// encoded audio without a decoded copy needs a WAV, decoded into the cache (or next to the
/// encoded file when there is no cache). Never decodes anything itself.
pub fn resolve_audio(
    audio_dir: &Path,
    wav_cache: Option<&Path>,
    name: &str,
) -> std::io::Result<Resolution> {
    let found = find_audio(audio_dir, name)?;
    if let AudioMatch::Wav(p) = found {
        return Ok(Resolution::Ready(p));
    }
    let cached = wav_cache.map(|c| c.join(format!("{name}.wav")));
    if let Some(c) = cached.as_ref().filter(|c| c.is_file()) {
        return Ok(Resolution::Ready(c.clone()));
    }
    Ok(match found {
        AudioMatch::Encoded(source) => Resolution::NeedsWav {
            target: cached.unwrap_or_else(|| audio_dir.join(format!("{name}.wav"))),
            source,
        },
        AudioMatch::Wav(_) | AudioMatch::Missing => Resolution::Missing,
    })
}

/// Decodes `source` to 16 kHz mono 16-bit WAV at `target` with the `ffmpeg` program, through a
/// temporary file that is renamed when ffmpeg succeeds.
pub fn decode_with_ffmpeg(source: &Path, target: &Path) -> Result<(), String> {
    if let Some(dir) = target.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    let mut part = target.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    let status = Command::new("ffmpeg")
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(source)
        .args(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav"])
        .arg(&part)
        .status()
        .map_err(|e| format!("cannot run ffmpeg: {e}"))?;
    if !status.success() {
        let _ = std::fs::remove_file(&part);
        return Err(format!("ffmpeg failed ({status})"));
    }
    std::fs::rename(&part, target).map_err(|e| format!("cannot move the decoded file: {e}"))
}

fn opt(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_owned(), |x| format!("{x:.1}"))
}

fn stats_cell(s: &Stats) -> String {
    match (s.mean, s.min, s.max) {
        (Some(m), Some(lo), Some(hi)) => format!("{m:5.1} [{lo:3.0}-{hi:3.0}]"),
        _ => "-".to_owned(),
    }
}

fn score_cell(s: Option<&ScoreOut>) -> String {
    match s {
        Some(ScoreOut {
            score: Some(v),
            band,
            ..
        }) => format!("{v:5.1} {band}"),
        Some(_) | None => "-".to_owned(),
    }
}

fn events_cell(e: &Events) -> String {
    format!(
        "{}/{} {}/{} {}/{}",
        e.detected.cry,
        e.labelled.cry,
        e.detected.shout,
        e.labelled.shout,
        e.detected.scream,
        e.labelled.scream
    )
}

/// The header of the results table.
pub fn table_header() -> String {
    format!(
        "{:<24} {:>7} {:>6} {:>5} {:>17} {:>17} {:>6} {:>5} {:>24} {:>24} {:>5} {:>4} {:>15}",
        "call",
        "audio_s",
        "ms/s",
        "turns",
        "calm mean [rng]",
        "strong mean [rng]",
        "sep",
        "s<30",
        "score",
        "expected",
        "err",
        "hit",
        "cry/shout/scrm"
    )
}

/// The header of the results table of a run through `phone`: a line naming the simulated
/// channel, then [`table_header`].
pub fn table_header_for(phone: &PhoneProfile) -> String {
    format!("channel: {}\n{}", phone.describe(), table_header())
}

fn hit_cell(hit: Option<bool>) -> &'static str {
    match hit {
        Some(true) => "yes",
        Some(false) => "no",
        None => "-",
    }
}

/// One row of the results table.
pub fn table_row(r: &CallReport) -> String {
    let short: String = {
        let n = r.name.chars().count();
        r.name.chars().skip(n.saturating_sub(24)).collect()
    };
    let read_calm = format!("{}/{}", r.affect.strong_read_calm, r.affect.strong.n);
    format!(
        "{:<24} {:>7.1} {:>6} {:>5} {:>17} {:>17} {:>6} {:>5} {:>24} {:>24} {:>5} {:>4} {:>15}",
        short,
        r.cost.audio_s,
        opt(r.cost.ms_per_audio_second),
        r.turns.len(),
        stats_cell(&r.affect.calm),
        stats_cell(&r.affect.strong),
        opt(r.affect.separation),
        read_calm,
        score_cell(Some(&r.measured)),
        score_cell(r.expected.as_ref()),
        opt(r.abs_error),
        hit_cell(r.band_hit),
        events_cell(&r.events),
    )
}

/// The TOTAL row of the results table, followed by a line with the counts.
pub fn total_rows(t: &Totals) -> String {
    let read_calm = format!("{}/{}", t.affect.strong_read_calm, t.affect.strong.n);
    let hits = format!("{}/{}", t.band_hits, t.band_total);
    let mut out = format!(
        "{:<24} {:>7.1} {:>6} {:>5} {:>17} {:>17} {:>6} {:>5} {:>24} {:>24} {:>5} {:>4} {:>15}",
        "TOTAL",
        t.cost.audio_s,
        opt(t.cost.ms_per_audio_second),
        t.turns,
        stats_cell(&t.affect.calm),
        stats_cell(&t.affect.strong),
        opt(t.affect.separation),
        read_calm,
        "",
        "",
        opt(t.mean_abs_error),
        hits,
        events_cell(&t.events),
    );
    let s = &t.affect_settled;
    let _ = write!(
        out,
        "\n{:<24} calm {} strong {} sep {} s<30 {}/{} (turns read from {:.1} s after their start)",
        "TOTAL lag-aware",
        stats_cell(&s.calm),
        stats_cell(&s.strong),
        opt(s.separation),
        s.strong_read_calm,
        s.strong.n,
        t.settle_s
    );
    let _ = write!(out, "\n{}", turn_line(&t.turn_errors));
    let _ = write!(
        out,
        "\n{} calls evaluated, {} skipped; engine wall time {:.2} s",
        t.calls, t.skipped, t.cost.wall_s
    );
    out
}

/// The `TOTAL turns` line: turn stress error (plain and lag-aware) and false peaks.
pub fn turn_line(e: &TurnErrors) -> String {
    format!(
        "{:<24} turn MAE {} (lag {}) over {} turns; false peaks {}/{} calm turns (max > {:.0})",
        "TOTAL turns",
        opt(e.mae),
        opt(e.mae_lag),
        e.n,
        e.false_peaks,
        e.calm_turns,
        FALSE_PEAK_ABOVE
    )
}

/// A label that could not be evaluated.
#[derive(Debug, Clone, Serialize)]
pub struct Skipped {
    /// Name of the label file without `.json`.
    pub name: String,
    /// Why it was skipped.
    pub reason: String,
}

/// Everything the harness measured, as written by `--json`.
#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    /// The simulated telephone channel the audio went through before the engine.
    pub phone: PhoneRecord,
    /// Per-call results, in label name order.
    pub calls: Vec<CallReport>,
    /// Labels that were skipped.
    pub skipped: Vec<Skipped>,
    /// Totals over the evaluated calls.
    pub total: Totals,
}

/// The label files in `dir`: `(name, path)` of every `*.json` file except `TEMPLATE.json`,
/// sorted by name.
pub fn label_files(dir: &Path) -> std::io::Result<Vec<(String, PathBuf)>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if !path.is_file() || !has_ext(&path, &["json"]) {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if stem != "TEMPLATE" {
            out.push((stem.to_owned(), path.clone()));
        }
    }
    out.sort();
    Ok(out)
}

/// End of a 16 kHz recording of `samples` samples, in milliseconds.
#[must_use]
pub fn audio_end_ms(samples: usize) -> u64 {
    u64::try_from(samples).unwrap_or(u64::MAX) / 16
}

// ------------------------------------------------------------------------------------------
// The second primary evaluation (`magpie-cli eval2`) and the acceptance rule.

/// A change may make separation or call-score error worse by at most this share (2 %).
pub const ACCEPT_TOLERANCE: f64 = 0.02;

/// One labelled set to evaluate.
#[derive(Debug, Clone, Copy)]
pub struct SetRun<'a> {
    /// Directory of label files (`<name>.json`).
    pub labels: &'a Path,
    /// Directory of audio (`<name>.wav` or `<name>-*.wav`).
    pub audio: &'a Path,
    /// Directory of decoded copies of encoded audio, when there is one.
    pub wav_cache: Option<&'a Path>,
    /// The simulated telephone channel.
    pub phone: &'a PhoneProfile,
    /// Settle time of the lag-aware turn stress, seconds.
    pub settle: f64,
}

/// The calls of a set built by `train/build_eval2.py`: its `calls/` directory when there is
/// one, else the directory itself.
pub fn eval2_calls_dir(dir: &Path) -> PathBuf {
    let calls = dir.join("calls");
    if calls.is_dir() {
        calls
    } else {
        dir.to_path_buf()
    }
}

/// Evaluates every label of a set, as `magpie-cli eval` does (encoded audio without a decoded
/// copy is skipped, never decoded). `line` gets the table row of every call, or its skip
/// reason.
pub fn evaluate_set(
    run: &SetRun<'_>,
    mut line: impl FnMut(&str),
) -> Result<(Vec<CallReport>, Vec<Skipped>), String> {
    let files = label_files(run.labels)
        .map_err(|e| format!("cannot list {}: {e}", run.labels.display()))?;
    let mut calls = Vec::new();
    let mut skipped = Vec::new();
    for (name, path) in files {
        let attempt = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read the label: {e}"))
            .and_then(|text| parse_label(&text).map_err(|e| format!("bad label: {e}")))
            .and_then(|label| {
                let resolution = resolve_audio(run.audio, run.wav_cache, &name)
                    .map_err(|e| format!("cannot list {}: {e}", run.audio.display()))?;
                let wav_path = match resolution {
                    Resolution::Ready(p) => p,
                    other => return Err(other.skip_reason().unwrap_or_default()),
                };
                let audio = crate::wav::read_wav(&wav_path)
                    .map_err(|e| format!("{}: {e}", wav_path.display()))?;
                let audio = run.phone.apply_audio(audio);
                Ok(evaluate_call(&name, &label, &audio, &wav_path, run.settle))
            });
        match attempt {
            Ok(report) => {
                line(&table_row(&report));
                calls.push(report);
            }
            Err(reason) => {
                line(&format!("{name:<24} skipped: {reason}"));
                skipped.push(Skipped { name, reason });
            }
        }
    }
    Ok((calls, skipped))
}

/// The line with the restricted-speech and low-arousal counts of a set.
pub fn flag_line(f: &Flags) -> String {
    format!(
        "{:<24} restricted {}/{} flagged ({} read calm), low arousal {}/{} flagged; calm turns \
         flagged restricted {}/{}, low arousal {}/{}",
        "TOTAL flags",
        f.restricted_hits,
        f.restricted_turns,
        f.restricted_read_calm,
        f.low_arousal_hits,
        f.low_arousal_turns,
        f.calm_restricted,
        f.calm_turns,
        f.calm_low_arousal,
        f.calm_turns
    )
}

/// Label source of calls without one.
pub const NO_SOURCE: &str = "(no source)";

/// The totals of the calls of each label source, by source.
pub fn by_source(reports: &[CallReport]) -> BTreeMap<String, Totals> {
    let mut groups: BTreeMap<String, Vec<CallReport>> = BTreeMap::new();
    for r in reports {
        let key = r.source.clone().unwrap_or_else(|| NO_SOURCE.to_owned());
        groups.entry(key).or_default().push(r.clone());
    }
    groups
        .into_iter()
        .map(|(k, v)| (k, totals(&v, 0)))
        .collect()
}

/// One line per label source: calls, turns, separation (plain and lag-aware), strong turns
/// read as calm, call-score error, band hits and, where labelled, the flags.
pub fn source_rows(groups: &BTreeMap<String, Totals>) -> String {
    let mut out = String::new();
    for (source, t) in groups {
        if !out.is_empty() {
            out.push('\n');
        }
        let short: String = source.chars().take(48).collect();
        let _ = write!(
            out,
            "{short:<48} calls {:>3} turns {:>5} sep {:>5} lag {:>5} s<30 {}/{} lag {}/{} \
             err {:>5} hits {}/{} tMAE {:>5} lag {:>5} fp {}/{}",
            t.calls,
            t.turns,
            opt(t.affect.separation),
            opt(t.affect_settled.separation),
            t.affect.strong_read_calm,
            t.affect.strong.n,
            t.affect_settled.strong_read_calm,
            t.affect_settled.strong.n,
            opt(t.mean_abs_error),
            t.band_hits,
            t.band_total,
            opt(t.turn_errors.mae),
            opt(t.turn_errors.mae_lag),
            t.turn_errors.false_peaks,
            t.turn_errors.calm_turns
        );
        let f = &t.flags;
        if f.restricted_turns > 0 {
            let _ = write!(
                out,
                " restricted {}/{}",
                f.restricted_hits, f.restricted_turns
            );
        }
        if f.low_arousal_turns > 0 {
            let _ = write!(
                out,
                " low-arousal {}/{}",
                f.low_arousal_hits, f.low_arousal_turns
            );
        }
    }
    out
}

/// The metrics the acceptance rule looks at, for one set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcceptMetrics {
    /// The set (`staged` or `eval2`).
    pub set: String,
    /// The simulated channel, as described in the table header.
    pub channel: String,
    /// Calls evaluated.
    pub calls: usize,
    /// Turns evaluated.
    pub turns: usize,
    /// Separation of strong and calm turns (plain turn stress).
    pub sep: Option<f64>,
    /// The same on the lag-aware turn stress.
    pub sep_lag: Option<f64>,
    /// Mean absolute error of the call score.
    pub mae: Option<f64>,
    /// Calls whose band matched.
    pub band_hits: usize,
    /// Calls with an expected band.
    pub band_total: usize,
    /// Strong (distressed) turns read as calm (plain turn stress).
    pub strong_read_calm: usize,
    /// The same on the lag-aware turn stress.
    pub strong_read_calm_lag: usize,
    /// Strong turns with a reading.
    pub strong_turns: usize,
    /// Restricted and low-arousal counts.
    pub flags: Flags,
    /// Mean absolute error of the plain turn stress (`None` in reports made before it existed).
    #[serde(default)]
    pub turn_mae: Option<f64>,
    /// The same on the lag-aware turn stress.
    #[serde(default)]
    pub turn_mae_lag: Option<f64>,
    /// Calm turns holding a false peak.
    #[serde(default)]
    pub false_peaks: Option<usize>,
    /// Calm turns with a reading.
    #[serde(default)]
    pub calm_turns: usize,
    /// Per call: score, error and false peaks (for the call-score exception of [`compare`]).
    #[serde(default)]
    pub per_call: Vec<CallBrief>,
}

/// What the acceptance rule keeps of one call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallBrief {
    /// Name of the call.
    pub name: String,
    /// The engine's call score.
    pub score: Option<f64>,
    /// Absolute error of the call score.
    pub abs_error: Option<f64>,
    /// Calm turns of the call holding a false peak.
    pub false_peaks: usize,
    /// Highest stress reading inside the call's calm turns.
    #[serde(default)]
    pub calm_peak: Option<f64>,
}

impl AcceptMetrics {
    /// The same metrics with the per-call summary of `calls` (the reports the totals came from).
    #[must_use]
    pub fn with_calls(mut self, calls: &[CallReport]) -> Self {
        self.per_call = calls
            .iter()
            .map(|r| CallBrief {
                name: r.name.clone(),
                score: r.measured.score,
                abs_error: r.abs_error,
                false_peaks: r.turn_errors.false_peaks,
                calm_peak: r
                    .turns
                    .iter()
                    .filter(|t| t.class == TurnClass::Calm)
                    .filter_map(|t| t.stress_max)
                    .reduce(f64::max),
            })
            .collect();
        self
    }
}

/// The acceptance metrics of a set's totals.
pub fn accept_metrics(set: &str, channel: &str, t: &Totals) -> AcceptMetrics {
    AcceptMetrics {
        set: set.to_owned(),
        channel: channel.to_owned(),
        calls: t.calls,
        turns: t.turns,
        sep: t.affect.separation,
        sep_lag: t.affect_settled.separation,
        mae: t.mean_abs_error,
        band_hits: t.band_hits,
        band_total: t.band_total,
        strong_read_calm: t.affect.strong_read_calm,
        strong_read_calm_lag: t.affect_settled.strong_read_calm,
        strong_turns: t.affect.strong.n,
        flags: t.flags,
        turn_mae: t.turn_errors.mae,
        turn_mae_lag: t.turn_errors.mae_lag,
        false_peaks: Some(t.turn_errors.false_peaks),
        calm_turns: t.turn_errors.calm_turns,
        per_call: Vec::new(),
    }
}

/// The `ACCEPT` line of one set: the metrics the acceptance rule and the loop use.
pub fn accept_line(m: &AcceptMetrics) -> String {
    let f = &m.flags;
    format!(
        "ACCEPT {:<6} sep {} (lag {})  MAE {}  bands {}/{}  strong<30 {}/{} (lag {})  \
         restricted {}/{} (read calm {})  low-arousal {}/{}  calm flagged {}+{}/{}  \
         turnMAE {} (lag {})  false peaks {}/{}",
        m.set,
        opt(m.sep),
        opt(m.sep_lag),
        opt(m.mae),
        m.band_hits,
        m.band_total,
        m.strong_read_calm,
        m.strong_turns,
        m.strong_read_calm_lag,
        f.restricted_hits,
        f.restricted_turns,
        f.restricted_read_calm,
        f.low_arousal_hits,
        f.low_arousal_turns,
        f.calm_restricted,
        f.calm_low_arousal,
        f.calm_turns,
        opt(m.turn_mae),
        opt(m.turn_mae_lag),
        m.false_peaks
            .map_or_else(|| "-".to_owned(), |k| k.to_string()),
        m.calm_turns
    )
}

/// The decision of the acceptance rule for a change.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Verdict {
    /// The change may be accepted.
    pub accepted: bool,
    /// Why not (empty when accepted).
    pub reasons: Vec<String>,
    /// Every compared metric, before and after.
    pub changes: Vec<String>,
    /// Sets accepted under the call-score exception (call-score error worse by more than 2 %
    /// while the turn stress error improved and false peaks fell), with the reason.
    pub exceptions: Vec<String>,
    /// Calls whose score fell while their error rose and their false peaks fell (`set: name
    /// score before -> after, error before -> after, false peaks before -> after`).
    pub exception_calls: Vec<String>,
}

fn change_pct(before: f64, after: f64) -> Option<f64> {
    (before.abs() > f64::EPSILON).then(|| (after - before) / before.abs() * 100.0)
}

fn change_text(set: &str, what: &str, before: Option<f64>, after: Option<f64>) -> String {
    let pct = match (before, after) {
        (Some(b), Some(a)) => change_pct(b, a).map_or_else(String::new, |p| format!(" ({p:+.1}%)")),
        _ => String::new(),
    };
    format!("{set} {what} {} -> {}{pct}", opt(before), opt(after))
}

/// The acceptance rule: a change is accepted when, on every set (the staged calls and eval2),
/// the separation does not fall and the call-score error and the turn stress error do not rise
/// by more than [`ACCEPT_TOLERANCE`] of the earlier value, strong turns read as calm do not go
/// up and calm turns with a false peak do not go up. One exception: on a set where the call-score
/// error rises by more than the tolerance while the turn stress error falls and false peaks
/// fall, the set passes "with call-MAE exception", and the calls whose score fell while their
/// error rose and their false peaks fell are listed (a false peak inside a calm turn that
/// disappeared). Sets must be the same (same channel, calls and turns) to be compared; a set in
/// one run and not the other, or a baseline without the turn metrics, is a reason to refuse.
pub fn compare(before: &[AcceptMetrics], after: &[AcceptMetrics]) -> Verdict {
    let mut v = Verdict::default();
    for a in after {
        let Some(b) = before.iter().find(|b| b.set == a.set) else {
            v.reasons.push(format!("{}: not in the baseline", a.set));
            continue;
        };
        compare_set(b, a, &mut v);
    }
    for b in before {
        if !after.iter().any(|a| a.set == b.set) {
            v.reasons
                .push(format!("{}: in the baseline but not run", b.set));
        }
    }
    v.accepted = v.reasons.is_empty();
    v
}

#[allow(
    clippy::many_single_char_names,
    reason = "b / a (before / after), v, x / y as in compare"
)]
fn compare_set(b: &AcceptMetrics, a: &AcceptMetrics, v: &mut Verdict) {
    let set = a.set.as_str();
    if b.channel != a.channel {
        v.reasons.push(format!(
            "{set}: channel differs ({} against {})",
            b.channel, a.channel
        ));
    }
    if b.calls != a.calls || b.turns != a.turns {
        v.reasons.push(format!(
            "{set}: not the same set ({} calls / {} turns against {} / {})",
            b.calls, b.turns, a.calls, a.turns
        ));
    }
    v.changes.push(change_text(set, "sep", b.sep, a.sep));
    v.changes
        .push(change_text(set, "sep lag-aware", b.sep_lag, a.sep_lag));
    v.changes.push(change_text(set, "MAE", b.mae, a.mae));
    v.changes
        .push(change_text(set, "turn MAE", b.turn_mae, a.turn_mae));
    v.changes.push(change_text(
        set,
        "turn MAE lag-aware",
        b.turn_mae_lag,
        a.turn_mae_lag,
    ));
    let count = |k: Option<usize>| k.map_or_else(|| "-".to_owned(), |k| k.to_string());
    v.changes.push(format!(
        "{set} false peaks {} -> {}",
        count(b.false_peaks),
        count(a.false_peaks)
    ));
    v.changes.push(format!(
        "{set} strong read calm {} -> {}",
        b.strong_read_calm, a.strong_read_calm
    ));
    match (b.sep, a.sep) {
        (Some(x), Some(y)) if y < x - ACCEPT_TOLERANCE * x.abs() => v.reasons.push(format!(
            "{set}: separation fell by more than 2 % ({x:.2} -> {y:.2})"
        )),
        (Some(_), None) => v
            .reasons
            .push(format!("{set}: separation no longer measured")),
        _ => {}
    }
    match (b.turn_mae, a.turn_mae) {
        (Some(x), Some(y)) if y > x + ACCEPT_TOLERANCE * x.abs() => v.reasons.push(format!(
            "{set}: turn stress error rose by more than 2 % ({x:.2} -> {y:.2})"
        )),
        (None, _) => v.reasons.push(format!(
            "{set}: the baseline has no turn stress error (re-record it)"
        )),
        (Some(_), None) => v
            .reasons
            .push(format!("{set}: turn stress error no longer measured")),
        _ => {}
    }
    match (b.false_peaks, a.false_peaks) {
        (Some(x), Some(y)) if y > x => v.reasons.push(format!(
            "{set}: more calm turns with a false peak ({x} -> {y})"
        )),
        (None, _) => v.reasons.push(format!(
            "{set}: the baseline has no false-peak count (re-record it)"
        )),
        _ => {}
    }
    let turns_better = matches!((b.turn_mae, a.turn_mae), (Some(x), Some(y)) if y < x);
    let peaks_fewer = matches!((b.false_peaks, a.false_peaks), (Some(x), Some(y)) if y < x);
    match (b.mae, a.mae) {
        (Some(x), Some(y)) if y > x + ACCEPT_TOLERANCE * x.abs() => {
            if turns_better && peaks_fewer {
                v.exceptions.push(format!(
                    "{set}: call-score error {x:.2} -> {y:.2}, turn stress error and false peaks \
                     fell"
                ));
                v.exception_calls.extend(exception_calls(b, a));
            } else {
                v.reasons.push(format!(
                    "{set}: call-score error rose by more than 2 % ({x:.2} -> {y:.2})"
                ));
            }
        }
        (Some(_), None) => v
            .reasons
            .push(format!("{set}: call-score error no longer measured")),
        _ => {}
    }
    if a.strong_read_calm > b.strong_read_calm {
        v.reasons.push(format!(
            "{set}: more strong turns read as calm ({} -> {})",
            b.strong_read_calm, a.strong_read_calm
        ));
    }
}

/// The calls of a set whose score fell while their error rose and a false peak inside one of
/// their calm turns disappeared or shrank: fewer false peaks, or a highest calm-turn stress that
/// was above [`FALSE_PEAK_ABOVE`] and fell by at least a point.
fn exception_calls(b: &AcceptMetrics, a: &AcceptMetrics) -> Vec<String> {
    let mut out = Vec::new();
    for ca in &a.per_call {
        let Some(cb) = b.per_call.iter().find(|c| c.name == ca.name) else {
            continue;
        };
        let (Some(sb), Some(sa), Some(eb), Some(ea)) =
            (cb.score, ca.score, cb.abs_error, ca.abs_error)
        else {
            continue;
        };
        let shrank = match (cb.calm_peak, ca.calm_peak) {
            (Some(pb), Some(pa)) => pb > FALSE_PEAK_ABOVE && pa <= pb - 1.0,
            (Some(pb), None) => pb > FALSE_PEAK_ABOVE,
            _ => false,
        };
        if sa < sb && ea > eb && (ca.false_peaks < cb.false_peaks || shrank) {
            out.push(format!(
                "{}: {} score {sb:.1} -> {sa:.1}, error {eb:.1} -> {ea:.1}, false peaks {} -> {}, \
                 calm-turn peak {} -> {}",
                a.set,
                ca.name,
                cb.false_peaks,
                ca.false_peaks,
                opt(cb.calm_peak),
                opt(ca.calm_peak)
            ));
        }
    }
    out
}

/// The `VERDICT` lines of a comparison.
pub fn verdict_lines(v: &Verdict) -> String {
    let mut out = String::new();
    for c in &v.changes {
        let _ = writeln!(out, "  {c}");
    }
    if !v.accepted {
        let _ = write!(out, "VERDICT rejected: {}", v.reasons.join("; "));
    } else if v.exceptions.is_empty() {
        out.push_str("VERDICT accepted (both evals agree)");
    } else {
        let _ = write!(
            out,
            "VERDICT accepted with call-MAE exception (false peaks removed): {}",
            v.exceptions.join("; ")
        );
        let sets: Vec<&str> = v
            .exceptions
            .iter()
            .filter_map(|e| e.split(':').next())
            .collect();
        for set in sets {
            let prefix = format!("{set}: ");
            if !v.exception_calls.iter().any(|c| c.starts_with(&prefix)) {
                let _ = write!(
                    out,
                    "\n  call-MAE exception: {set}: no call whose score fell with a false peak removed"
                );
            }
        }
        for c in &v.exception_calls {
            let _ = write!(out, "\n  call-MAE exception: {c}");
        }
    }
    out
}

/// Everything `magpie-cli eval2` measured, as written by `--json`.
#[derive(Debug, Clone, Serialize)]
pub struct Eval2Report {
    /// The eval2 set.
    pub eval2: EvalReport,
    /// Totals of the eval2 calls of each label source.
    pub by_source: BTreeMap<String, Totals>,
    /// The staged calls, when they were run too.
    pub staged: Option<EvalReport>,
    /// The acceptance metrics of every set that was run.
    pub acceptance: Vec<AcceptMetrics>,
    /// The comparison with a baseline report, when one was given.
    pub verdict: Option<Verdict>,
}

#[derive(Deserialize)]
struct Baseline {
    acceptance: Vec<AcceptMetrics>,
}

/// The acceptance metrics of an earlier `eval2 --json` report (other fields are ignored).
pub fn parse_baseline(text: &str) -> Result<Vec<AcceptMetrics>, serde_json::Error> {
    serde_json::from_str::<Baseline>(text).map(|b| b.acceptance)
}
