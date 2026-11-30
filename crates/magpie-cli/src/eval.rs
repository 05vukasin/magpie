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
//! - **call score** against the expected score, which is the same
//!   [`magpie::score::call_score`] run over the labels' expected stress as a 10 Hz track;
//!   absolute error and whether the band matches;
//! - **vocal events**: onsets of cry, shout and scream detections against labelled turns;
//! - **cost**: seconds of audio, wall time of the engine work and milliseconds per second of
//!   audio.
//!
//! With `--phone <profile>` every call's audio first goes through the simulated telephone
//! channel of [`crate::phone`]; the report records the profile and the table names it.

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

/// An event score at or above this counts as a detection.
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

/// Detections: per speaker, every time an event score rises to [`EVENT_ON`] or above after a
/// frame below it (or as the speaker's first frame) counts as one detection.
pub fn count_event_onsets<'a, I>(frames: I) -> EventCounts
where
    I: IntoIterator<Item = (u32, &'a EventScores)>,
{
    let mut on: BTreeMap<u32, [bool; 3]> = BTreeMap::new();
    let mut counts = EventCounts::default();
    for (speaker, ev) in frames {
        let now = [
            ev.cry >= EVENT_ON,
            ev.shout >= EVENT_ON,
            ev.scream >= EVENT_ON,
        ];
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

/// The evaluation of one call.
#[derive(Debug, Clone, Serialize)]
pub struct CallReport {
    /// Name of the label file without `.json`.
    pub name: String,
    /// The audio file analysed.
    pub audio: PathBuf,
    /// Every true turn with its measured stress.
    pub turns: Vec<TurnResult>,
    /// Calm/strong statistics.
    pub affect: Affect,
    /// Calm/strong statistics on the lag-aware turn stress.
    pub affect_settled: Affect,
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
    let started = Instant::now();
    let mut engine = Engine::new(EngineConfig::default());
    drive(&mut engine, &audio.samples, &segments, |f| {
        points.push(StressPoint {
            t: crate::ms_to_s(f.t_ms),
            speaker: f.speaker,
            stress: f.stress,
        });
        events.push((f.speaker, f.events));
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
        })
        .collect();
    let expected = expected_call_score(label);
    let measured_out = ScoreOut::from(&measured);
    let abs_error = match (&expected, measured_out.score) {
        (Some(e), Some(m)) => Some((m - e.score).abs()),
        _ => None,
    };
    CallReport {
        name: name.to_owned(),
        audio: audio_path.to_path_buf(),
        affect: affect(&turns),
        affect_settled: affect_settled(&turns),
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
    /// Cost summed over calls.
    pub cost: Cost,
}

/// The totals of a set of call reports.
pub fn totals(reports: &[CallReport], skipped: usize) -> Totals {
    let all_turns: Vec<TurnResult> = reports.iter().flat_map(|r| r.turns.clone()).collect();
    let errors: Vec<f64> = reports.iter().filter_map(|r| r.abs_error).collect();
    let mut events = Events::default();
    let (mut audio_s, mut wall_s) = (0.0, 0.0);
    for r in reports {
        events.detected.add(r.events.detected);
        events.labelled.add(r.events.labelled);
        audio_s += r.cost.audio_s;
        wall_s += r.cost.wall_s;
    }
    Totals {
        calls: reports.len(),
        skipped,
        turns: all_turns.len(),
        affect: affect(&all_turns),
        affect_settled: affect_settled(&all_turns),
        settle_s: reports.first().map_or(DEFAULT_SETTLE_S, |r| r.settle_s),
        mean_abs_error: mean(&errors),
        band_hits: reports.iter().filter(|r| r.band_hit == Some(true)).count(),
        band_total: reports.iter().filter(|r| r.band_hit.is_some()).count(),
        events,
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
    let _ = write!(
        out,
        "\n{} calls evaluated, {} skipped; engine wall time {:.2} s",
        t.calls, t.skipped, t.cost.wall_s
    );
    out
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
