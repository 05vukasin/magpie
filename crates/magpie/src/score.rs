//! Call score: a vocal distress level for a call, judged the way a person judges distress.
//!
//! The score says how distressed the voices in a call sounded. It is a vocal distress level,
//! **not a risk assessment**: risk (intent, plan, means, a threat from another person) is judged
//! from what is said and by a person, never from the sound of a voice. The score supports the
//! judgement of the person who listens; it does not replace it.
//!
//! # Whose voice is scored
//!
//! magpie scores every speaker it is given and does not know who is who. To score only the
//! caller, give it only the caller's channel (or only the caller's speaker turns). A product
//! must never feed it the voice of its own staff: emotion recognition of workers is not what
//! this library is for, and in some jurisdictions it is prohibited.
//!
//! # Why never an average
//!
//! People remember an experience by its worst moments and by how it ended (the peak-end rule
//! described by Kahneman), and a single outburst changes what a whole call means. Nobody stays
//! at peak stress for twenty minutes, so any mean over the call dilutes exactly the moments that
//! matter: three seconds of screaming inside three calm minutes averages out to "calm". The
//! headline score is therefore built from *episodes*, never from a mean. For calls with several
//! episodes, duration-weighted figures predict a whole-call judgement about as well as the
//! peaks do, so two of them are reported beside the score (seconds above [`HIGH`] and the share
//! of the leading speaker's speech at or above [`SHARE_LEVEL`]).
//!
//! # How the score is built
//!
//! 1. **Episodes.** For each speaker, over the steps where that speaker is talking (silence and
//!    the other speakers do not count), an episode opens when stress reaches [`ON`] and closes
//!    when it falls below [`OFF`]. The two thresholds form a hysteresis so an episode does not
//!    flicker on and off around one value. Episodes closer than [`GAP`] seconds merge into one.
//!    An episode needs [`MIN_EPISODE_S`] of speech, so one noisy step cannot create it, and only
//!    a speaker with [`MIN_SPEAKER_S`] of speech in total can have episodes at all (a voice that
//!    diarization split off for a moment cannot drive the score).
//! 2. **Intensity.** An episode is as intense as its worst [`PEAK_W`] seconds of speech (mean
//!    stress over that window). It is *confirmed* only when the same worst window of the lower
//!    edge of the uncertainty band reaches [`CONFIRM`]: the stress is high and we are confident
//!    of it. Peaks amplify single false readings, so an unconfirmed episode contributes only its
//!    confident level (the lower edge) and is reported as "possible".
//! 3. **Combination.** Episodes are independent pieces of evidence that the call is serious, so
//!    they combine as a noisy-OR: the strongest counts fully and every further one with weight
//!    [`BETA`] (see [`combine`]). One outburst at 85 gives 85, two give 91, three give 95, and
//!    the result never exceeds 100. The rule and its weight are a design choice, not a finding.
//! 4. **Floors (provisional).** Unmistakable signs set a minimum: crying for [`EVENT_MIN_S`]
//!    sets at least [`CRY_FLOOR`], screaming for [`SCREAM_MIN_S`] at least [`SCREAM_FLOOR`],
//!    shouting or yelling for [`EVENT_MIN_S`] at least [`YELL_FLOOR`]. They come from call-level
//!    vocal event detections (any sound, [`VocalEvents`]) and from per-speaker cues
//!    ([`Reading::crying`], and yelling as a loudness shift of at least [`YELL_DB`] with arousal
//!    of at least [`YELL_AROUSAL`]). The floor values are provisional until they are measured
//!    against ratings by counsellors.
//! 5. **Calm calls.** Without any episode the score is the worst [`CALM_W`] seconds of the lower
//!    edge, the level we are confident of, so calm calls stay low. This rule is suspended for a
//!    speaker whose voice was low in arousal ([`Reading::flat`]) for at least
//!    [`LOW_AROUSAL_SHARE`] of their speech: quiet, flat or frozen speech is not necessarily
//!    calm, so that speaker's calm level is the worst window of the stress itself and the call
//!    is labelled "low vocal arousal, not necessarily calm" ([`CallScore::label`]).
//!
//! The score is the largest of the combined episodes, the floors and the calm level. Its range
//! ([`CallScore::lo`], [`CallScore::hi`]) is the same computation on the band edges, and it
//! comes with a plain-language [`Band`] and [`Reason`]s with times.
//!
//! # Beside the score
//!
//! Reported next to the score and never folded into it:
//!
//! - **Safety alerts** ([`CallScore::alerts`]): timestamped [`Alert`]s for screaming, shouting
//!   by a third voice, a call cut off soon after a peak and possibly restricted speech
//!   (whispering, very quiet). They are events to look at, not a level.
//! - **Start and end** ([`CallScore::trajectory`]): the leading speaker's mean stress over the
//!   first and the last [`TRAJECTORY_S`] seconds of their speech, and whether it settled, stayed
//!   unchanged or rose (by at least [`TRAJECTORY_DELTA`]). Helpline studies measure callers
//!   near the start and at the end of a call; a call that ends higher than it began is worth a
//!   check-in whatever its peak.
//! - **Duration-weighted figures**: seconds above [`HIGH`] and the share of the leading
//!   speaker's speech at or above [`SHARE_LEVEL`].
//! - The level at the end of the call ([`CallScore::end_level`]) and the seconds of low vocal
//!   arousal.
//!
//! # Engineering defaults
//!
//! Every threshold and timing constant here (1 s, 2 s, 60 / 50, the noisy-OR weight, the floors,
//! the alert and trajectory settings) is an engineering default chosen on signal-processing
//! grounds, not a clinical constant: emotional episodes last from seconds to minutes and one
//! episode of crying often holds several bursts with quiet between them. Every one of them is a
//! field of [`Config`], so they can be tuned (for example a longer [`Config::gap_s`] so that
//! sobbing with pauses of a few seconds forms one episode) and validated on rated recordings.
//! The bands are provisional until that validation exists.
//!
//! # Input and streaming
//!
//! The input is one [`Step`] per analysis hop: its time, how much of it was speech, the reading
//! of the speaker who was active (if any) and the call-level vocal events. A [`ScoreBuilder`]
//! takes steps one at a time and [`ScoreBuilder::finish`] can be called at any moment for a live
//! score; [`ScoreBuilder::finish_at`] scores a call that has ended (needed for the cut-off
//! alert). [`call_score`] is the one-shot form over a slice that holds the whole call.
//!
//! # Numbers
//!
//! Readings arrive as `f32` (what the models produce); times, durations and every computation
//! are `f64`. Sums follow the reference implementation exactly (pairwise summation for totals,
//! running sums for windows), and reported values are rounded to one decimal at the same places,
//! so the port gives the same numbers, including on boundaries such as an episode of exactly one
//! second. Inputs are expected to be finite; non-finite values never panic but give meaningless
//! numbers.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

/// Stress at which an episode opens (engineering default).
pub const ON: f64 = 60.0;
/// Stress below which an open episode closes (engineering default).
pub const OFF: f64 = 50.0;
/// Episodes at most this many seconds apart merge; also the longest pause inside one episode
/// (engineering default; a longer gap joins bursts of sobbing into one episode).
pub const GAP: f64 = 2.0;
/// Seconds of speech an episode needs to count (engineering default).
pub const MIN_EPISODE_S: f64 = 1.0;
/// Seconds of speech a speaker needs before their episodes, cues and calm level count.
pub const MIN_SPEAKER_S: f64 = 4.0;
/// Window, in seconds of speech, for the intensity of an episode (engineering default).
pub const PEAK_W: f64 = 2.0;
/// Window, in seconds of speech, for the calm level of a call without episodes.
pub const CALM_W: f64 = 3.0;
/// Weight of every episode after the strongest in the noisy-OR (a design choice).
pub const BETA: f64 = 0.5;
/// Lower-edge intensity an episode needs to be confirmed.
pub const CONFIRM: f64 = 55.0;
/// Seconds of crying or shouting needed before they set a floor (engineering default).
pub const EVENT_MIN_S: f64 = 1.0;
/// Floor set by crying. Provisional until measured against counsellor ratings.
pub const CRY_FLOOR: f64 = 90.0;
/// Floor set by shouting or yelling. Provisional until measured against counsellor ratings.
pub const YELL_FLOOR: f64 = 85.0;
/// Floor set by screaming. Provisional until measured against counsellor ratings.
pub const SCREAM_FLOOR: f64 = 92.0;
/// Seconds of screaming needed before it sets a floor or an alert (screams are short).
pub const SCREAM_MIN_S: f64 = 0.5;
/// Loudness shift, in dB above the speaker's usual voice, that counts as yelling.
pub const YELL_DB: f64 = 6.0;
/// Arousal (0 to 1) that yelling also needs.
pub const YELL_AROUSAL: f64 = 0.6;
/// Probability above which the crying, restricted-speech, low-arousal and third-voice cues
/// are on.
pub const CUE_ON: f64 = 0.5;
/// Smallest speech weight of an active step (a step with a speaker always counts a little).
pub const MIN_SPEECH_WEIGHT: f64 = 0.05;
/// Stress counted in [`CallScore::seconds_high`].
pub const HIGH: f64 = 60.0;
/// Seconds at the end of a speaker's speech that give the end level.
pub const END_S: f64 = 15.0;
/// Share (0 to 1) of a speaker's speech with low vocal arousal from which the calm-call rule is
/// suspended for that speaker (engineering default).
pub const LOW_AROUSAL_SHARE: f64 = 0.2;
/// Seconds of speech at the start and at the end of a speaker's speech that give the
/// [`Trajectory`] (engineering default).
pub const TRAJECTORY_S: f64 = 15.0;
/// Points of stress between the start and the end level that count as settled or rose
/// (engineering default).
pub const TRAJECTORY_DELTA: f64 = 10.0;
/// Stress counted in [`CallScore::speech_above_pct`] (the Distress Thermometer's screening
/// threshold of 4 out of 10 is 40; 50 is one point stricter).
pub const SHARE_LEVEL: f64 = 50.0;
/// Longest pause, in seconds, inside one alert: detections closer than this join.
pub const ALERT_GAP: f64 = 1.0;
/// A call that ends at most this many seconds after the end of a peak raises a
/// [`AlertKind::CutOffAfterPeak`] alert (engineering default).
pub const CUTOFF_S: f64 = 10.0;

/// Label of a calm-looking call whose voice was low in arousal: see [`CallScore::label`].
pub const NOT_NECESSARILY_CALM: &str = "low vocal arousal, not necessarily calm";

/// Plain-language bands from their lower score, highest first. Provisional until the bands are
/// validated against counsellor ratings.
pub const BANDS: [(f64, Band); 5] = [
    (85.0, Band::Severe),
    (70.0, Band::Marked),
    (50.0, Band::Moderate),
    (30.0, Band::Noticeable),
    (0.0, Band::CalmMild),
];

/// Every constant of the score. [`Config::default`] holds the module constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// See [`ON`].
    pub on: f64,
    /// See [`OFF`].
    pub off: f64,
    /// See [`GAP`].
    pub gap_s: f64,
    /// See [`MIN_EPISODE_S`].
    pub min_episode_s: f64,
    /// See [`MIN_SPEAKER_S`].
    pub min_speaker_s: f64,
    /// See [`PEAK_W`].
    pub peak_w_s: f64,
    /// See [`CALM_W`].
    pub calm_w_s: f64,
    /// See [`BETA`].
    pub beta: f64,
    /// See [`CONFIRM`].
    pub confirm: f64,
    /// See [`EVENT_MIN_S`].
    pub event_min_s: f64,
    /// See [`CRY_FLOOR`].
    pub cry_floor: f64,
    /// See [`YELL_FLOOR`].
    pub yell_floor: f64,
    /// See [`SCREAM_FLOOR`].
    pub scream_floor: f64,
    /// See [`SCREAM_MIN_S`].
    pub scream_min_s: f64,
    /// See [`YELL_DB`].
    pub yell_db: f64,
    /// See [`YELL_AROUSAL`].
    pub yell_arousal: f64,
    /// See [`CUE_ON`].
    pub cue_on: f64,
    /// See [`MIN_SPEECH_WEIGHT`].
    pub min_speech_weight: f64,
    /// See [`HIGH`].
    pub high: f64,
    /// See [`END_S`].
    pub end_s: f64,
    /// See [`LOW_AROUSAL_SHARE`].
    pub low_arousal_share: f64,
    /// See [`TRAJECTORY_S`].
    pub trajectory_s: f64,
    /// See [`TRAJECTORY_DELTA`].
    pub trajectory_delta: f64,
    /// See [`SHARE_LEVEL`].
    pub share_level: f64,
    /// See [`ALERT_GAP`].
    pub alert_gap_s: f64,
    /// See [`CUTOFF_S`].
    pub cutoff_s: f64,
}

impl Config {
    /// The module constants, usable in `const` context.
    pub const DEFAULT: Config = Config {
        on: ON,
        off: OFF,
        gap_s: GAP,
        min_episode_s: MIN_EPISODE_S,
        min_speaker_s: MIN_SPEAKER_S,
        peak_w_s: PEAK_W,
        calm_w_s: CALM_W,
        beta: BETA,
        confirm: CONFIRM,
        event_min_s: EVENT_MIN_S,
        cry_floor: CRY_FLOOR,
        yell_floor: YELL_FLOOR,
        scream_floor: SCREAM_FLOOR,
        scream_min_s: SCREAM_MIN_S,
        yell_db: YELL_DB,
        yell_arousal: YELL_AROUSAL,
        cue_on: CUE_ON,
        min_speech_weight: MIN_SPEECH_WEIGHT,
        high: HIGH,
        end_s: END_S,
        low_arousal_share: LOW_AROUSAL_SHARE,
        trajectory_s: TRAJECTORY_S,
        trajectory_delta: TRAJECTORY_DELTA,
        share_level: SHARE_LEVEL,
        alert_gap_s: ALERT_GAP,
        cutoff_s: CUTOFF_S,
    };
}

impl Default for Config {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Identifier of a speaker within one call. Speakers are processed in increasing id order.
pub type SpeakerId = u32;

/// What the active speaker's voice showed during one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reading {
    /// The speaker who was talking.
    pub speaker: SpeakerId,
    /// Stress, 0 to 100.
    pub stress: f32,
    /// Lower edge of the uncertainty band; `None` means the same as `stress`.
    pub stress_lo: Option<f32>,
    /// Upper edge of the uncertainty band; `None` means the same as `stress`.
    pub stress_hi: Option<f32>,
    /// Probability (0 to 1) that the speaker is crying.
    pub crying: Option<f32>,
    /// Loudness relative to the speaker's usual voice, in dB.
    pub loudness_shift_db: Option<f32>,
    /// Arousal, 0 to 1.
    pub arousal: Option<f32>,
    /// Probability (0 to 1) of restricted speech (whispering or very quiet).
    pub constrained: Option<f32>,
    /// Probability or score (0 to 1) that the voice is low in arousal compared with the same
    /// speaker's earlier speech: markedly quieter, flatter, slower or more paused, or a sharp
    /// drop of arousal right after a high episode. Such a voice is not necessarily calm (it may
    /// be frozen, exhausted or dissociated). On above [`CUE_ON`]; `None` means not measured.
    pub flat: Option<f32>,
}

impl Reading {
    /// A reading with only a stress value and no band or cues.
    pub fn new(speaker: SpeakerId, stress: f32) -> Self {
        Self {
            speaker,
            stress,
            stress_lo: None,
            stress_hi: None,
            crying: None,
            loudness_shift_db: None,
            arousal: None,
            constrained: None,
            flat: None,
        }
    }

    /// The same reading with an uncertainty band.
    #[must_use]
    pub fn with_band(mut self, lo: f32, hi: f32) -> Self {
        self.stress_lo = Some(lo);
        self.stress_hi = Some(hi);
        self
    }
}

/// Call-level vocal events detected (with persistence) during one step, whoever was talking.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VocalEvents {
    /// Crying.
    pub cry: bool,
    /// Shouting.
    pub shout: bool,
    /// Screaming.
    pub scream: bool,
}

/// One analysis hop of a call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    /// Time at the end of the step, in seconds from the start of the call.
    pub t: f64,
    /// How much of the step was speech, 0 to 1; weights the active reading (at least
    /// [`MIN_SPEECH_WEIGHT`]).
    pub speech: f32,
    /// The active speaker's reading; `None` for silence or when no stress was read.
    pub active: Option<Reading>,
    /// Call-level vocal events.
    pub events: VocalEvents,
    /// Probability (0 to 1) that a voice other than the speakers being scored is shouting
    /// during this step (a raised voice in the background of the caller's line). On above
    /// [`CUE_ON`]; it raises a [`AlertKind::ThirdPartyShouting`] alert and never changes the
    /// score. `None` means not measured.
    pub third_party_shout: Option<f32>,
}

impl Step {
    /// A fully voiced step of `reading`, without events.
    pub fn voiced(t: f64, reading: Reading) -> Self {
        Self {
            t,
            speech: 1.0,
            active: Some(reading),
            events: VocalEvents::default(),
            third_party_shout: None,
        }
    }

    /// A step without an active speaker, without events.
    pub fn silence(t: f64) -> Self {
        Self {
            t,
            speech: 0.0,
            active: None,
            events: VocalEvents::default(),
            third_party_shout: None,
        }
    }
}

impl Default for Step {
    /// Time zero, full speech weight, no speaker, no events.
    fn default() -> Self {
        Self {
            t: 0.0,
            speech: 1.0,
            active: None,
            events: VocalEvents::default(),
            third_party_shout: None,
        }
    }
}

/// Plain-language band of the vocal distress level (not a risk level). Provisional until
/// validated against counsellor ratings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Band {
    /// No speaker was heard: there is no score.
    NoSpeech,
    /// Below 30: calm or mild.
    CalmMild,
    /// 30 to 50: noticeable distress (40 is the Distress Thermometer's screening threshold).
    Noticeable,
    /// 50 to 70: moderate distress.
    Moderate,
    /// 70 to 85: marked distress.
    Marked,
    /// 85 and above: severe vocal distress (about the Distress Thermometer's "severe").
    Severe,
}

impl Band {
    /// The band of a score (anything below 30, NaN included, is calm / mild).
    pub fn from_score(score: f64) -> Band {
        for (lo, band) in BANDS {
            if score >= lo {
                return band;
            }
        }
        Band::CalmMild
    }

    /// The plain-language label ("-" when there is no speech).
    pub fn label(self) -> &'static str {
        match self {
            Band::NoSpeech => "-",
            Band::CalmMild => "calm / mild",
            Band::Noticeable => "noticeable",
            Band::Moderate => "moderate",
            Band::Marked => "marked",
            Band::Severe => "severe (vocal)",
        }
    }
}

impl fmt::Display for Band {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// A stretch of high stress of one speaker. Values are rounded to one decimal.
#[derive(Debug, Clone, PartialEq)]
pub struct Episode {
    /// Who.
    pub speaker: SpeakerId,
    /// Start in seconds (the start of its first step).
    pub start: f64,
    /// End in seconds (the end of its last step).
    pub end: f64,
    /// Intensity: the worst [`PEAK_W`] seconds of stress.
    pub peak: f64,
    /// When that worst window ends.
    pub peak_at: f64,
    /// Worst window of the lower band edge.
    pub peak_lo: f64,
    /// Worst window of the upper band edge.
    pub peak_hi: f64,
    /// Seconds of crying cue inside the episode.
    pub crying_s: f64,
    /// Seconds of yelling cue inside the episode.
    pub yelling_s: f64,
    /// Whether `peak_lo` reached [`CONFIRM`].
    pub confirmed: bool,
    /// What the episode adds to the score: `peak` when confirmed, otherwise `peak_lo`.
    pub contribution: f64,
    /// Contribution for the lower end of the range (`peak_lo`).
    pub contribution_lo: f64,
    /// Contribution for the upper end of the range: `peak_hi` when confirmed, else `peak`.
    pub contribution_hi: f64,
}

/// What a safety [`Alert`] is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AlertKind {
    /// Screaming (call-level vocal event, whoever screamed).
    Scream,
    /// Shouting by a voice other than the speakers being scored ([`Step::third_party_shout`]).
    ThirdPartyShouting,
    /// The call ended within [`CUTOFF_S`] of the end of a peak (an episode or a scream). Only
    /// raised when the end of the call is known ([`ScoreBuilder::finish_at`]).
    CutOffAfterPeak,
    /// Possibly restricted speech: whispering or very quiet ([`Reading::constrained`]).
    RestrictedSpeech,
}

impl AlertKind {
    /// A short plain-language label.
    pub fn label(self) -> &'static str {
        match self {
            AlertKind::Scream => "scream",
            AlertKind::ThirdPartyShouting => "third-party shouting",
            AlertKind::CutOffAfterPeak => "cut off after peak",
            AlertKind::RestrictedSpeech => "restricted speech",
        }
    }
}

impl fmt::Display for AlertKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// A safety alert: a moment to look at, reported beside the score and never folded into it.
/// Times are rounded to one decimal, the confidence to two.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Alert {
    /// What it is about.
    pub kind: AlertKind,
    /// Start in seconds (the start of the first step).
    pub t_start: f64,
    /// End in seconds (the end of the last step, or the end of the call for a cut-off).
    pub t_end: f64,
    /// 0 to 1. For screams, third-party shouting and restricted speech: the mean strength of
    /// the detection over the alert's span, where a yes/no event counts as 1, a probability as
    /// itself and a step without a detection (a short pause inside the alert) as 0. For a
    /// cut-off: the confidence of the peak (the episode's lower edge over [`CONFIRM`], capped
    /// at 1, or the scream alert's confidence).
    pub confidence: f64,
}

/// Direction of the change from the start to the end of a speaker's speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// The end is at least [`TRAJECTORY_DELTA`] below the start.
    Settled,
    /// Less than [`TRAJECTORY_DELTA`] of change either way.
    Unchanged,
    /// The end is at least [`TRAJECTORY_DELTA`] above the start.
    Rose,
}

impl Direction {
    /// A short plain-language label.
    pub fn label(self) -> &'static str {
        match self {
            Direction::Settled => "settled",
            Direction::Unchanged => "unchanged",
            Direction::Rose => "rose",
        }
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Mean stress at the start and at the end of one speaker's speech. Values are rounded to one
/// decimal. When the speaker spoke less than twice [`TRAJECTORY_S`], the two windows overlap
/// and the direction leans towards [`Direction::Unchanged`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trajectory {
    /// Speech-weighted mean stress over the first [`TRAJECTORY_S`] seconds of speech.
    pub start: f64,
    /// Speech-weighted mean stress over the last [`TRAJECTORY_S`] seconds of speech.
    pub end: f64,
    /// `end - start`.
    pub change: f64,
    /// Settled, unchanged or rose.
    pub direction: Direction,
}

/// What a [`Reason`] is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReasonKind {
    /// Confirmed high-stress episodes.
    Episodes,
    /// Crying (floor).
    Crying,
    /// Shouting or yelling (floor).
    Shouting,
    /// Screaming (floor).
    Screaming,
    /// Episodes that were not confirmed.
    PossibleEpisodes,
    /// No confirmed episode and no floor: the calm level.
    NoEpisode,
    /// Possibly restricted speech, reported beside the score.
    RestrictedSpeech,
    /// Low vocal arousal for a meaningful share of the speech: not necessarily calm.
    LowArousal,
    /// The leading speaker's distress was higher at the end of their speech than at the start.
    EndedHigher,
}

/// One plain-language reason behind the score.
#[derive(Debug, Clone, PartialEq)]
pub struct Reason {
    /// What it is about.
    pub kind: ReasonKind,
    /// The sentence shown to a person.
    pub text: String,
    /// The moment to jump to, in seconds, when there is one.
    pub t: Option<f64>,
}

/// Per-speaker figures. Values are rounded to one decimal.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerSummary {
    /// Who.
    pub speaker: SpeakerId,
    /// Seconds of speech (weighted).
    pub speech_s: f64,
    /// Number of episodes kept for this speaker.
    pub episodes: usize,
    /// This speaker's own severity (episodes and their cue floors).
    pub severity: f64,
    /// Worst [`PEAK_W`] seconds of stress, whether or not the speaker counts.
    pub worst_2s: f64,
    /// Mean stress. Reported for reference only; never used in the score.
    pub mean: f64,
    /// Seconds with stress at or above [`HIGH`].
    pub seconds_high: f64,
    /// Percentage (0 to 100) of this speaker's speech with stress at or above [`SHARE_LEVEL`].
    pub speech_above_pct: f64,
    /// Mean stress over the last [`END_S`] seconds.
    pub end_level: f64,
    /// Start and end of this speaker's speech.
    pub trajectory: Trajectory,
    /// Seconds of crying cue.
    pub crying_s: f64,
    /// Seconds of yelling cue.
    pub yelling_s: f64,
    /// Seconds of restricted speech.
    pub restricted_s: f64,
    /// Seconds of low vocal arousal ([`Reading::flat`]).
    pub low_arousal_s: f64,
}

/// The vocal distress level of a call. Values are rounded to one decimal.
#[derive(Debug, Clone, PartialEq)]
pub struct CallScore {
    /// Vocal distress level, 0 to 100 (0 when nobody spoke; see `band`). Not a risk level.
    pub score: f64,
    /// Lower end of the range.
    pub lo: f64,
    /// Upper end of the range.
    pub hi: f64,
    /// Plain-language band of the unrounded score; [`Band::NoSpeech`] when nobody spoke.
    pub band: Band,
    /// The speaker who drives the score.
    pub speaker: Option<SpeakerId>,
    /// When the leading episode peaked.
    pub peak_at: Option<f64>,
    /// Episodes of all speakers, by start time.
    pub episodes: Vec<Episode>,
    /// Plain-language reasons, most important first.
    pub reasons: Vec<Reason>,
    /// Safety alerts, by start time (beside the score, never in it). Reported even when
    /// nobody spoke.
    pub alerts: Vec<Alert>,
    /// Seconds of crying that set a floor.
    pub crying_s: f64,
    /// Seconds of shouting or yelling that set a floor.
    pub yelling_s: f64,
    /// Seconds of screaming that set a floor.
    pub screaming_s: f64,
    /// Seconds of possibly restricted speech (beside the score, never in it).
    pub restricted_s: f64,
    /// Seconds of low vocal arousal of the speakers who count.
    pub low_arousal_s: f64,
    /// Whether some speaker who counts had low vocal arousal for at least
    /// [`LOW_AROUSAL_SHARE`] of their speech; their calm level then does not use the lower
    /// edge, and a calm-looking call is labelled [`NOT_NECESSARILY_CALM`].
    pub low_arousal: bool,
    /// Seconds above [`HIGH`], all speakers (beside the score).
    pub seconds_high: f64,
    /// Percentage (0 to 100) of the leading speaker's speech at or above [`SHARE_LEVEL`]
    /// (beside the score).
    pub speech_above_pct: Option<f64>,
    /// The leading speaker's level at the end of the call (beside the score).
    pub end_level: Option<f64>,
    /// The leading speaker's start and end of speech (beside the score).
    pub trajectory: Option<Trajectory>,
    /// The end of the call in seconds, when it is known ([`ScoreBuilder::finish_at`]).
    pub call_end: Option<f64>,
    /// The constants used.
    pub config: Config,
    /// Per-speaker figures, by speaker id.
    pub speakers: Vec<SpeakerSummary>,
}

impl CallScore {
    /// The plain-language label to show: the band's label, or [`NOT_NECESSARILY_CALM`] when
    /// the band is [`Band::CalmMild`] and the voice was low in arousal.
    pub fn label(&self) -> &'static str {
        if self.low_arousal && self.band == Band::CalmMild {
            NOT_NECESSARILY_CALM
        } else {
            self.band.label()
        }
    }

    /// The score of a call where nobody spoke: no score, but the alerts are kept.
    fn no_speech(config: Config, alerts: Vec<Alert>, call_end: Option<f64>) -> Self {
        CallScore {
            score: 0.0,
            lo: 0.0,
            hi: 0.0,
            band: Band::NoSpeech,
            speaker: None,
            peak_at: None,
            episodes: Vec::new(),
            reasons: Vec::new(),
            alerts,
            crying_s: 0.0,
            yelling_s: 0.0,
            screaming_s: 0.0,
            restricted_s: 0.0,
            low_arousal_s: 0.0,
            low_arousal: false,
            seconds_high: 0.0,
            speech_above_pct: None,
            end_level: None,
            trajectory: None,
            call_end,
            config,
            speakers: Vec::new(),
        }
    }
}

/// The noisy-OR of episode intensities (0 to 100): the strongest counts fully, every further
/// one with weight `beta`. Empty input gives 0.
///
/// `100 * (1 - (1 - p1) * prod_k>1 (1 - beta * pk))` with `pk = intensity / 100` clamped to
/// 0..=1 and sorted from the strongest.
pub fn combine(intensities: &[f64], beta: f64) -> f64 {
    let mut ps: Vec<f64> = intensities.iter().map(|&i| clamp01(i / 100.0)).collect();
    ps.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let Some((&first, others)) = ps.split_first() else {
        return 0.0;
    };
    let mut rest = 1.0 - first;
    for &p in others {
        rest *= 1.0 - beta * p;
    }
    100.0 * (1.0 - rest)
}

/// Scores a whole call at once with the default constants.
///
/// `hop_s` is the duration of one step in seconds. The slice is taken as the whole call: it
/// ends at the time of its last step (see [`ScoreBuilder::finish_at`]).
pub fn call_score(steps: &[Step], hop_s: f64) -> CallScore {
    call_score_with(steps, hop_s, Config::default())
}

/// Scores a whole call at once with the given constants. The call ends at the time of its
/// last step.
pub fn call_score_with(steps: &[Step], hop_s: f64, config: Config) -> CallScore {
    let mut builder = ScoreBuilder::with_config(hop_s, config);
    for step in steps {
        builder.push(step);
    }
    match steps.last() {
        Some(last) => builder.finish_at(last.t),
        None => builder.finish(),
    }
}

const CRYING: u8 = 1;
const YELLING: u8 = 2;
const RESTRICTED: u8 = 4;
const LOW_AROUSAL: u8 = 8;

/// The active steps of one speaker, column by column.
#[derive(Debug, Clone, Default)]
struct Rows {
    t: Vec<f64>,
    w: Vec<f64>,
    s: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    cues: Vec<u8>,
}

/// Running totals of the call-level vocal events.
#[derive(Debug, Clone, Copy, Default)]
struct EventTally {
    cry_s: f64,
    shout_s: f64,
    scream_s: f64,
    first_cry: Option<f64>,
    first_shout: Option<f64>,
    first_scream: Option<f64>,
}

/// One stretch of steps where an alert signal was on.
#[derive(Debug, Clone, Copy)]
struct Run {
    start: f64,
    end: f64,
    n: u32,
    sum: f64,
}

impl Run {
    fn long_enough(&self, hop: f64, min_s: f64) -> bool {
        f64::from(self.n) * hop >= min_s
    }

    /// The alert of this run: the mean strength over its span, steps without a detection
    /// counting as 0.
    fn alert(&self, kind: AlertKind, hop: f64) -> Alert {
        let n = f64::from(self.n.max(1));
        let span = ((self.end - self.start) / hop).round();
        let steps = if span.is_finite() { span.max(n) } else { n };
        Alert {
            kind,
            t_start: round1(self.start),
            t_end: round1(self.end),
            confidence: round2(self.sum / steps),
        }
    }
}

/// The runs of one alert signal: the open one and the closed ones long enough to report.
#[derive(Debug, Clone, Default)]
struct RunTracker {
    open: Option<Run>,
    done: Vec<Run>,
}

impl RunTracker {
    /// The signal was on, with strength `p`, during the step ending at `t`.
    fn on(&mut self, t: f64, p: f64, hop: f64, gap: f64, min_s: f64) {
        if let Some(run) = self.open.as_mut()
            && (t - run.end) - hop <= gap
        {
            run.end = t;
            run.n = run.n.saturating_add(1);
            run.sum += p;
            return;
        }
        if let Some(run) = self.open.take()
            && run.long_enough(hop, min_s)
        {
            self.done.push(run);
        }
        self.open = Some(Run {
            start: t - hop,
            end: t,
            n: 1,
            sum: p,
        });
    }

    /// The alerts of this signal so far.
    fn emit(&self, kind: AlertKind, hop: f64, min_s: f64, out: &mut Vec<Alert>) {
        out.extend(self.done.iter().map(|r| r.alert(kind, hop)));
        if let Some(run) = self.open.filter(|r| r.long_enough(hop, min_s)) {
            out.push(run.alert(kind, hop));
        }
    }
}

/// The runs of every step-level alert signal.
#[derive(Debug, Clone, Default)]
struct AlertRuns {
    scream: RunTracker,
    third_party: RunTracker,
    restricted: RunTracker,
}

/// What the per-speaker pass accumulates for the whole call.
#[derive(Debug, Default)]
struct Acc {
    scratch: Vec<f64>,
    episodes: Vec<Episode>,
    calm: Vec<CalmPeak>,
    cry: f64,
    yell: f64,
    restricted: f64,
    low_arousal: f64,
    first_cry: Option<f64>,
    first_yell: Option<f64>,
    first_low: Option<f64>,
    low_arousal_flag: bool,
}

/// Collects a call step by step; [`ScoreBuilder::finish`] scores what has arrived so far.
///
/// It keeps every active step (six numbers per step and speaker, about 41 bytes), because the
/// worst windows and the end level are only known once the speaker has finished. Alerts are
/// tracked as they arrive.
#[derive(Debug, Clone)]
pub struct ScoreBuilder {
    config: Config,
    hop: f64,
    speakers: BTreeMap<SpeakerId, Rows>,
    events: EventTally,
    runs: AlertRuns,
}

impl ScoreBuilder {
    /// A builder for steps of `hop_s` seconds with the default constants.
    pub fn new(hop_s: f64) -> Self {
        Self::with_config(hop_s, Config::default())
    }

    /// A builder for steps of `hop_s` seconds with the given constants.
    pub fn with_config(hop_s: f64, config: Config) -> Self {
        Self {
            config,
            hop: hop_s,
            speakers: BTreeMap::new(),
            events: EventTally::default(),
            runs: AlertRuns::default(),
        }
    }

    /// Adds the next step of the call.
    pub fn push(&mut self, step: &Step) {
        let cfg = &self.config;
        let hop = self.hop;
        let ev = &mut self.events;
        if step.events.cry {
            ev.cry_s += hop;
            ev.first_cry = ev.first_cry.or(Some(step.t));
        }
        if step.events.shout {
            ev.shout_s += hop;
            ev.first_shout = ev.first_shout.or(Some(step.t));
        }
        if step.events.scream {
            ev.scream_s += hop;
            ev.first_scream = ev.first_scream.or(Some(step.t));
            let min_s = cfg.scream_min_s;
            self.runs
                .scream
                .on(step.t, 1.0, hop, cfg.alert_gap_s, min_s);
        }
        let third = step.third_party_shout.map_or(0.0, f64::from);
        if third > cfg.cue_on {
            let min_s = cfg.event_min_s;
            self.runs
                .third_party
                .on(step.t, third, hop, cfg.alert_gap_s, min_s);
        }
        let Some(r) = step.active else {
            return;
        };
        let stress = f64::from(r.stress);
        let opt = |x: Option<f32>| x.map_or(0.0, f64::from);
        let mut cues = 0u8;
        if opt(r.crying) > cfg.cue_on {
            cues |= CRYING;
        }
        if opt(r.loudness_shift_db) >= cfg.yell_db && opt(r.arousal) >= cfg.yell_arousal {
            cues |= YELLING;
        }
        let constrained = opt(r.constrained);
        if constrained > cfg.cue_on {
            cues |= RESTRICTED;
            let min_s = cfg.event_min_s;
            self.runs
                .restricted
                .on(step.t, constrained, hop, cfg.alert_gap_s, min_s);
        }
        if opt(r.flat) > cfg.cue_on {
            cues |= LOW_AROUSAL;
        }
        let rows = self.speakers.entry(r.speaker).or_default();
        rows.t.push(step.t);
        rows.w
            .push(f64::from(step.speech).max(cfg.min_speech_weight));
        rows.s.push(stress);
        rows.lo.push(r.stress_lo.map_or(stress, f64::from));
        rows.hi.push(r.stress_hi.map_or(stress, f64::from));
        rows.cues.push(cues);
    }

    /// Scores the steps pushed so far, for a call that is still going on (no cut-off alert).
    /// Can be called repeatedly.
    pub fn finish(&self) -> CallScore {
        self.score(None)
    }

    /// Scores the steps pushed so far for a call that ended at `call_end` seconds: the same as
    /// [`ScoreBuilder::finish`], plus the [`AlertKind::CutOffAfterPeak`] alert when the call
    /// ended within [`CUTOFF_S`] of the end of a peak.
    pub fn finish_at(&self, call_end: f64) -> CallScore {
        self.score(Some(call_end))
    }

    fn score(&self, call_end: Option<f64>) -> CallScore {
        let cfg = &self.config;
        let mut acc = Acc::default();
        let mut summaries: Vec<SpeakerSummary> = Vec::new();
        for (&id, rows) in &self.speakers {
            if let Some(summary) = self.speaker_pass(id, rows, &mut acc) {
                summaries.push(summary);
            }
        }
        if summaries.is_empty() {
            return CallScore::no_speech(*cfg, self.alerts(&[], call_end), call_end);
        }

        // Call-level vocal events (any sound, persistent detections).
        let ev = &self.events;
        if ev.cry_s >= cfg.event_min_s {
            acc.cry += ev.cry_s;
            acc.first_cry = min_opt(acc.first_cry, ev.first_cry);
        }
        if ev.shout_s >= cfg.event_min_s {
            acc.yell += ev.shout_s;
            acc.first_yell = min_opt(acc.first_yell, ev.first_shout);
        }
        let scream_total = if ev.scream_s >= cfg.scream_min_s {
            ev.scream_s
        } else {
            0.0
        };

        let (score, score_lo, score_hi) = self.totals(&acc, scream_total);
        acc.episodes.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let top = top_episode(&acc.episodes);
        let worst_calm = first_max(acc.calm.iter(), |c| c.mid);
        let lead = match (top, worst_calm) {
            (Some(e), _) => e.speaker,
            (None, Some(c)) => c.speaker,
            (None, None) => summaries[0].speaker,
        };
        let lead_summary = summaries.iter().find(|p| p.speaker == lead);
        let trajectory = lead_summary.map(|p| p.trajectory);
        let mut reasons = self.reasons(&acc, scream_total);
        self.beside_reasons(&acc, trajectory, &mut reasons);
        let mut seconds_high = 0.0;
        for p in &summaries {
            seconds_high += p.seconds_high;
        }
        CallScore {
            score: round1(score),
            lo: round1(score_lo),
            hi: round1(score_hi),
            band: Band::from_score(score),
            speaker: Some(lead),
            peak_at: top.map(|e| e.peak_at),
            alerts: self.alerts(&acc.episodes, call_end),
            reasons,
            crying_s: round1(acc.cry),
            yelling_s: round1(acc.yell),
            screaming_s: round1(scream_total),
            restricted_s: round1(acc.restricted),
            low_arousal_s: round1(acc.low_arousal),
            low_arousal: acc.low_arousal_flag,
            seconds_high: round1(seconds_high),
            speech_above_pct: lead_summary.map(|p| p.speech_above_pct),
            end_level: lead_summary.map(|p| p.end_level),
            trajectory,
            call_end,
            config: *cfg,
            episodes: acc.episodes,
            speakers: summaries,
        }
    }

    /// One speaker's episodes, calm level and cue totals (into `acc`) and summary.
    fn speaker_pass(&self, id: SpeakerId, rows: &Rows, acc: &mut Acc) -> Option<SpeakerSummary> {
        let cfg = &self.config;
        let hop = self.hop;
        let n = rows.t.len();
        if n == 0 {
            return None;
        }
        let t = &rows.t[..];
        let w = &rows.w[..];
        let s = &rows.s[..];
        let hw = |i: usize| w[i] * hop;
        let cues = &rows.cues[..];
        let has = |flag: u8| flagged(cues, flag);

        let speech_s = np_sum(&hw, 0, n);
        let cry_s = masked_sum(&mut acc.scratch, 0..n, has(CRYING), hw);
        let yell_s = masked_sum(&mut acc.scratch, 0..n, has(YELLING), hw);
        let restricted_s = masked_sum(&mut acc.scratch, 0..n, has(RESTRICTED), hw);
        let low_s = masked_sum(&mut acc.scratch, 0..n, has(LOW_AROUSAL), hw);
        acc.restricted += restricted_s;
        let counts = speech_s >= cfg.min_speaker_s;
        let cries = counts && cry_s >= cfg.event_min_s;
        let yelling = counts && yell_s >= cfg.event_min_s;
        let low_arousal =
            counts && low_s >= cfg.event_min_s && low_s >= cfg.low_arousal_share * speech_s;
        if cries {
            acc.cry += cry_s;
            acc.first_cry = min_opt(acc.first_cry, first_where(t, has(CRYING)));
        }
        if yelling {
            acc.yell += yell_s;
            acc.first_yell = min_opt(acc.first_yell, first_where(t, has(YELLING)));
        }
        if counts {
            acc.low_arousal += low_s;
        }
        if low_arousal {
            acc.low_arousal_flag = true;
            acc.first_low = min_opt(acc.first_low, first_where(t, has(LOW_AROUSAL)));
        }

        let first_ep = acc.episodes.len();
        if counts {
            self.push_episodes(id, rows, acc);
            acc.calm.push(self.calm_peak(id, rows, low_arousal));
        }
        let own = &acc.episodes[first_ep..];
        let mut severity = combine(
            &own.iter().map(|e| e.contribution).collect::<Vec<_>>(),
            cfg.beta,
        );
        if cries {
            severity = severity.max(cfg.cry_floor);
        }
        if yelling {
            severity = severity.max(cfg.yell_floor);
        }
        let episodes = own.len();
        let t_last = t[n - 1];
        let at_end = |i: usize| t[i] >= t_last - cfg.end_s;
        let end_num = masked_sum(&mut acc.scratch, 0..n, at_end, |i| w[i] * s[i]);
        let end_den = masked_sum(&mut acc.scratch, 0..n, at_end, |i| w[i]);
        let above_s = masked_sum(&mut acc.scratch, 0..n, |i| s[i] >= cfg.share_level, hw);
        let above_pct = if speech_s > 0.0 {
            100.0 * above_s / speech_s
        } else {
            0.0
        };
        Some(SpeakerSummary {
            speaker: id,
            speech_s: round1(speech_s),
            episodes,
            severity: round1(severity.max(0.0)),
            worst_2s: round1(worst_window(t, s, w, hop, cfg.peak_w_s).0),
            mean: round1(np_sum(&|i| w[i] * s[i], 0, n) / np_sum(&|i| w[i], 0, n)),
            seconds_high: round1(masked_sum(&mut acc.scratch, 0..n, |i| s[i] >= cfg.high, hw)),
            speech_above_pct: round1(above_pct),
            end_level: round1(end_num / end_den),
            trajectory: trajectory(w, s, hop, cfg),
            crying_s: round1(cry_s),
            yelling_s: round1(yell_s),
            restricted_s: round1(restricted_s),
            low_arousal_s: round1(low_s),
        })
    }

    /// The episodes of one speaker who counts, pushed onto `acc.episodes`.
    fn push_episodes(&self, id: SpeakerId, rows: &Rows, acc: &mut Acc) {
        let cfg = &self.config;
        let hop = self.hop;
        let (t, w, s) = (&rows.t[..], &rows.w[..], &rows.s[..]);
        let hw = |i: usize| w[i] * hop;
        let has = |flag: u8| flagged(&rows.cues, flag);
        for (a, b) in find_episodes(t, s, cfg) {
            let sl = a..b + 1;
            if np_sum(&hw, a, b + 1 - a) < cfg.min_episode_s {
                continue;
            }
            let (ts, ws) = (&t[sl.clone()], &w[sl.clone()]);
            let (peak, peak_t) = worst_window(ts, &s[sl.clone()], ws, hop, cfg.peak_w_s);
            let peak_lo = round1(worst_window(ts, &rows.lo[sl.clone()], ws, hop, cfg.peak_w_s).0);
            let peak_hi = round1(worst_window(ts, &rows.hi[sl.clone()], ws, hop, cfg.peak_w_s).0);
            let peak = round1(peak);
            let confirmed = peak_lo >= cfg.confirm;
            let crying_s = round1(masked_sum(&mut acc.scratch, sl.clone(), has(CRYING), hw));
            let yelling_s = round1(masked_sum(&mut acc.scratch, sl, has(YELLING), hw));
            acc.episodes.push(Episode {
                speaker: id,
                start: round1(t[a] - hop),
                end: round1(t[b]),
                peak,
                peak_at: round1(peak_t),
                peak_lo,
                peak_hi,
                crying_s,
                yelling_s,
                confirmed,
                contribution: if confirmed { peak } else { peak_lo },
                contribution_lo: peak_lo,
                contribution_hi: if confirmed { peak_hi } else { peak },
            });
        }
    }

    /// The calm level of one speaker who counts. With low vocal arousal (`suspended`) the
    /// lower-edge rule does not apply: the level is the worst window of the stress itself.
    fn calm_peak(&self, id: SpeakerId, rows: &Rows, suspended: bool) -> CalmPeak {
        let cfg = &self.config;
        let (t, w, s) = (&rows.t[..], &rows.w[..], &rows.s[..]);
        let (c_lo, lo_at) = worst_window(t, &rows.lo, w, self.hop, cfg.calm_w_s);
        let (c_stress, stress_at) = worst_window(t, s, w, self.hop, cfg.calm_w_s);
        CalmPeak {
            mid: if suspended { c_stress } else { c_lo },
            lo: (c_lo - 10.0).max(0.0),
            hi: c_stress,
            speaker: id,
            at: if suspended { stress_at } else { lo_at },
            suspended,
        }
    }

    /// The score and its range: combined episodes, floors and calm level.
    fn totals(&self, acc: &Acc, scream_total: f64) -> (f64, f64, f64) {
        let cfg = &self.config;
        let mut floor = f64::NEG_INFINITY;
        if acc.cry != 0.0 {
            floor = floor.max(cfg.cry_floor);
        }
        if acc.yell != 0.0 {
            floor = floor.max(cfg.yell_floor);
        }
        if scream_total != 0.0 {
            floor = floor.max(cfg.scream_floor);
        }
        let total = |ep: fn(&Episode) -> f64, cp: fn(&CalmPeak) -> f64| -> f64 {
            let values: Vec<f64> = acc.episodes.iter().map(ep).collect();
            let calm_level = acc.calm.iter().map(cp).reduce(f64::max).unwrap_or(0.0);
            combine(&values, cfg.beta)
                .max(calm_level)
                .max(floor)
                .min(100.0)
        };
        let score = total(|e| e.contribution, |c| c.mid);
        let score_lo = total(|e| e.contribution_lo, |c| c.lo).min(score);
        let score_hi = total(|e| e.contribution_hi, |c| c.hi).max(score);
        (score, score_lo, score_hi)
    }

    /// The reasons behind the score: episodes, floors, possible episodes, the calm level.
    /// `acc.episodes` must be sorted by start.
    fn reasons(&self, acc: &Acc, scream_total: f64) -> Vec<Reason> {
        let episodes = &acc.episodes;
        let sure: Vec<&Episode> = episodes.iter().filter(|e| e.confirmed).collect();
        let maybe: Vec<&Episode> = episodes.iter().filter(|e| !e.confirmed).collect();
        let mut reasons = Vec::new();
        if let Some(top) = top_episode(episodes).filter(|_| !sure.is_empty()) {
            let mut shown = sure.clone();
            shown.sort_by(|a, b| {
                b.peak
                    .partial_cmp(&a.peak)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut parts = String::new();
            for (k, e) in shown.iter().take(3).enumerate() {
                if k > 0 {
                    parts.push_str(", ");
                }
                let _ = write!(parts, "peak {:.0} at {}", e.peak, mmss(e.peak_at));
            }
            reasons.push(Reason {
                kind: ReasonKind::Episodes,
                text: format!(
                    "{} high-stress episode{} ({parts})",
                    sure.len(),
                    plural(sure.len())
                ),
                t: Some(top.peak_at),
            });
        }
        let floors = [
            (ReasonKind::Crying, "crying", acc.cry, acc.first_cry),
            (ReasonKind::Shouting, "shouting", acc.yell, acc.first_yell),
        ];
        for (kind, what, secs, first) in floors {
            if secs != 0.0 {
                let at = first.unwrap_or(0.0);
                reasons.push(Reason {
                    kind,
                    text: format!("{what} for {secs:.0} s (from {})", mmss(at)),
                    t: first,
                });
            }
        }
        if scream_total != 0.0 {
            let first = self.events.first_scream;
            let at = first.unwrap_or(0.0);
            reasons.push(Reason {
                kind: ReasonKind::Screaming,
                text: format!("screaming for {scream_total:.1} s (from {})", mmss(at)),
                t: first,
            });
        }
        if let Some(e) = first_max(maybe.iter().copied(), |e| e.peak) {
            reasons.push(Reason {
                kind: ReasonKind::PossibleEpisodes,
                text: format!(
                    "{} possible episode{}, not certain (peak {:.0} at {}, confidently only {:.0})",
                    maybe.len(),
                    plural(maybe.len()),
                    e.peak,
                    mmss(e.peak_at),
                    e.peak_lo
                ),
                t: Some(e.peak_at),
            });
        }
        if sure.is_empty() && acc.cry == 0.0 && acc.yell == 0.0 && scream_total == 0.0 {
            reasons.push(no_episode_reason(&acc.calm));
        }
        reasons
    }

    /// Reasons about what is reported beside the score: restricted speech, low vocal arousal
    /// and a distress level that rose from the start to the end of the speech.
    fn beside_reasons(&self, acc: &Acc, trajectory: Option<Trajectory>, out: &mut Vec<Reason>) {
        let cfg = &self.config;
        if acc.restricted >= cfg.event_min_s {
            out.push(Reason {
                kind: ReasonKind::RestrictedSpeech,
                text: format!(
                    "possibly restricted speech for {:.0} s (whispering or very quiet)",
                    acc.restricted
                ),
                t: None,
            });
        }
        if acc.low_arousal_flag {
            out.push(Reason {
                kind: ReasonKind::LowArousal,
                text: format!(
                    "low vocal arousal for {:.0} s (quiet, flat or slowed speech): not necessarily calm",
                    acc.low_arousal
                ),
                t: acc.first_low,
            });
        }
        if let Some(tr) = trajectory.filter(|tr| tr.direction == Direction::Rose) {
            out.push(Reason {
                kind: ReasonKind::EndedHigher,
                text: format!(
                    "distress rose from {:.0} at the start to {:.0} at the end of the speech",
                    tr.start, tr.end
                ),
                t: None,
            });
        }
    }

    /// The safety alerts: screams, third-party shouting and restricted speech from the steps,
    /// and a cut-off after a peak when the end of the call is known.
    fn alerts(&self, episodes: &[Episode], call_end: Option<f64>) -> Vec<Alert> {
        let cfg = &self.config;
        let hop = self.hop;
        let mut out = Vec::new();
        let runs = &self.runs;
        runs.scream
            .emit(AlertKind::Scream, hop, cfg.scream_min_s, &mut out);
        let min_s = cfg.event_min_s;
        runs.third_party
            .emit(AlertKind::ThirdPartyShouting, hop, min_s, &mut out);
        runs.restricted
            .emit(AlertKind::RestrictedSpeech, hop, min_s, &mut out);
        if let Some(end) = call_end
            && let Some(alert) = cut_off(episodes, &out, end, cfg)
        {
            out.push(alert);
        }
        out.sort_by(|a, b| {
            a.t_start
                .partial_cmp(&b.t_start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out
    }
}

/// The calm level of one counting speaker: worst [`CALM_W`] seconds of the lower edge (`mid`,
/// or of the stress itself when the rule is `suspended` by low vocal arousal), that minus 10
/// (`lo`) and the worst window of stress itself (`hi`).
#[derive(Debug, Clone, Copy)]
struct CalmPeak {
    mid: f64,
    lo: f64,
    hi: f64,
    speaker: SpeakerId,
    at: f64,
    suspended: bool,
}

/// The leading episode: the strongest confirmed one, or the strongest of all when none is
/// confirmed (first wins on ties).
fn top_episode(episodes: &[Episode]) -> Option<&Episode> {
    if episodes.iter().any(|e| e.confirmed) {
        first_max(episodes.iter().filter(|e| e.confirmed), |e| e.contribution)
    } else {
        first_max(episodes.iter(), |e| e.contribution)
    }
}

/// The reason of a call without a confirmed episode or floor.
fn no_episode_reason(calm: &[CalmPeak]) -> Reason {
    let worst_calm = first_max(calm.iter(), |c| c.mid);
    let mut text = String::from("no confirmed high-stress episode");
    if let Some(c) = worst_calm {
        let sure = if c.suspended { "" } else { "confident " };
        let _ = write!(text, "; {sure}worst moment {:.0} at {}", c.mid, mmss(c.at));
    }
    Reason {
        kind: ReasonKind::NoEpisode,
        text,
        t: worst_calm.map(|c| c.at),
    }
}

/// The cut-off alert: the latest peak (episode end or scream alert end) when the call ended
/// within `cfg.cutoff_s` of it.
fn cut_off(episodes: &[Episode], alerts: &[Alert], call_end: f64, cfg: &Config) -> Option<Alert> {
    // (end of the peak, its start for the alert, confidence)
    let mut latest: Option<(f64, f64, f64)> = None;
    let candidates = episodes
        .iter()
        .map(|e| (e.end, e.peak_at, clamp01(e.peak_lo / cfg.confirm)))
        .chain(
            alerts
                .iter()
                .filter(|a| a.kind == AlertKind::Scream)
                .map(|a| (a.t_end, a.t_start, a.confidence)),
        );
    for c in candidates {
        let later = match latest {
            None => true,
            Some(l) => match c.0.total_cmp(&l.0) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => c.2 > l.2,
                std::cmp::Ordering::Less => false,
            },
        };
        if later {
            latest = Some(c);
        }
    }
    let (end, from, confidence) = latest?;
    let after = call_end - end;
    (after <= cfg.cutoff_s).then(|| Alert {
        kind: AlertKind::CutOffAfterPeak,
        t_start: round1(from),
        t_end: round1(call_end),
        confidence: round2(confidence),
    })
}

/// Speech-weighted mean of `s` over the first (or, `from_end`, the last) `win` seconds of
/// speech. 0 without speech.
fn edge_mean(w: &[f64], s: &[f64], hop: f64, win: f64, from_end: bool) -> f64 {
    let n = w.len().min(s.len());
    let (mut secs, mut num, mut den) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..n {
        if secs >= win {
            break;
        }
        let i = if from_end { n - 1 - k } else { k };
        secs += w[i] * hop;
        num += w[i] * s[i];
        den += w[i];
    }
    if den > 0.0 { num / den } else { 0.0 }
}

/// The start and end levels of one speaker and the direction of the change.
fn trajectory(w: &[f64], s: &[f64], hop: f64, cfg: &Config) -> Trajectory {
    // A tiny tolerance so that 150 steps of 0.1 s make 15 s despite the running sum.
    let win = cfg.trajectory_s - 1e-9;
    let start = round1(edge_mean(w, s, hop, win, false));
    let end = round1(edge_mean(w, s, hop, win, true));
    let change = round1(end - start);
    let direction = if change >= cfg.trajectory_delta {
        Direction::Rose
    } else if change <= -cfg.trajectory_delta {
        Direction::Settled
    } else {
        Direction::Unchanged
    };
    Trajectory {
        start,
        end,
        change,
        direction,
    }
}

/// Index ranges `(a, b)`, inclusive, of the episodes in one speaker's active steps: hysteresis
/// between `on` and `off`, a pause longer than the gap closes an episode, and episodes whose
/// start is within the gap of the previous end merge.
fn find_episodes(t: &[f64], s: &[f64], cfg: &Config) -> Vec<(usize, usize)> {
    fn push_merged(out: &mut Vec<(usize, usize)>, t: &[f64], gap: f64, (a, b): (usize, usize)) {
        if let Some(last) = out.last_mut()
            && t[a] - t[last.1] <= gap
        {
            last.1 = b;
            return;
        }
        out.push((a, b));
    }
    let mut out = Vec::new();
    let mut cur: Option<(usize, usize)> = None;
    for (j, (&tj, &sj)) in t.iter().zip(s).enumerate() {
        cur = match cur {
            None => (sj >= cfg.on).then_some((j, j)),
            Some((a, b)) if sj >= cfg.off && tj - t[b] <= cfg.gap_s => Some((a, j)),
            Some(ep) => {
                push_merged(&mut out, t, cfg.gap_s, ep);
                (sj >= cfg.on).then_some((j, j))
            }
        };
    }
    if let Some(ep) = cur {
        push_merged(&mut out, t, cfg.gap_s, ep);
    }
    out
}

/// Highest speech-weighted mean of `s` over `win` seconds of speech, and the time its window
/// ends. When there is no more than `win` seconds in total: the overall weighted mean and the
/// time of the highest single value.
///
/// Mirrors the reference exactly: prefix sums are running (sequential) sums, the window grows
/// until dropping its oldest step would leave at most `win` seconds, and a window is only
/// considered once the prefix reaches `win`.
#[allow(clippy::needless_range_loop)]
fn worst_window(t: &[f64], s: &[f64], w: &[f64], hop: f64, win: f64) -> (f64, f64) {
    let n = s.len().min(t.len()).min(w.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut total = 0.0;
    for &wi in &w[..n] {
        total += wi * hop;
    }
    if total <= win {
        let mean = np_sum(&|i| w[i] * s[i], 0, n) / np_sum(&|i| w[i], 0, n);
        let mut arg = 0;
        for (i, &v) in s[..n].iter().enumerate() {
            if v > s[arg] {
                arg = i;
            }
        }
        return (mean, t[arg]);
    }
    let (mut best, mut best_t) = (-1.0f64, t[n - 1]);
    // Running prefix sums: `secs_j`/`ws_j` up to j, `secs_j0` up to j0, `*_before` up to j0 - 1.
    let (mut secs_j, mut ws_j) = (0.0f64, 0.0f64);
    let mut j0 = 0usize;
    let mut secs_j0 = w[0] * hop;
    let (mut secs_before, mut ws_before) = (0.0f64, 0.0f64);
    for j in 0..n {
        secs_j += w[j] * hop;
        ws_j += w[j] * s[j] * hop;
        while j0 < j && secs_j - secs_j0 > win {
            secs_before = secs_j0;
            ws_before += w[j0] * s[j0] * hop;
            j0 += 1;
            secs_j0 += w[j0] * hop;
        }
        if secs_j < win {
            continue;
        }
        let val = (ws_j - ws_before) / (secs_j - secs_before);
        if val > best {
            best = val;
            best_t = t[j];
        }
    }
    (best, best_t)
}

/// Elements numpy hands to one inner reduction loop (its default buffer size).
const NP_BLOCK: usize = 8192;

/// Sum of `f(start)..f(start + n)` the way `numpy.sum` adds a 1-D float64 array: pairwise
/// inside blocks of [`NP_BLOCK`] elements, the blocks added one after the other.
fn np_sum<F: Fn(usize) -> f64>(f: &F, start: usize, n: usize) -> f64 {
    let mut res = 0.0;
    let mut done = 0;
    while done < n {
        let len = (n - done).min(NP_BLOCK);
        res += pairwise(f, start + done, len);
        done += len;
    }
    res
}

/// Sum of `f(start)..f(start + n)` in the same order as numpy's pairwise summation, so that
/// totals land on the same side of a threshold (ten steps of 0.1 s sum to exactly 1.0).
fn pairwise<F: Fn(usize) -> f64>(f: &F, start: usize, n: usize) -> f64 {
    if n < 8 {
        let mut res = 0.0;
        for i in start..start + n {
            res += f(i);
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        for (k, rk) in r.iter_mut().enumerate() {
            *rk = f(start + k);
        }
        let mut i = 8;
        while i < n - n % 8 {
            for (k, rk) in r.iter_mut().enumerate() {
                *rk += f(start + i + k);
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += f(start + i);
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(f, start, n2) + pairwise(f, start + n2, n - n2)
    }
}

/// Pairwise sum of `value(i)` over the indices of `range` where `keep(i)`, like summing a
/// boolean-masked numpy array. `scratch` is reused between calls.
fn masked_sum(
    scratch: &mut Vec<f64>,
    range: std::ops::Range<usize>,
    keep: impl Fn(usize) -> bool,
    value: impl Fn(usize) -> f64,
) -> f64 {
    scratch.clear();
    scratch.extend(range.filter(|&i| keep(i)).map(value));
    let xs = &scratch[..];
    np_sum(&|i| xs[i], 0, xs.len())
}

/// Whether step `i` carries the cue `flag`.
fn flagged(cues: &[u8], flag: u8) -> impl Fn(usize) -> bool + Copy + '_ {
    move |i| cues[i] & flag != 0
}

/// Time of the first step where `keep` holds.
fn first_where(t: &[f64], keep: impl Fn(usize) -> bool) -> Option<f64> {
    (0..t.len()).find(|&i| keep(i)).map(|i| t[i])
}

fn min_opt(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if y < x { y } else { x }),
        (x, None) => x,
        (None, y) => y,
    }
}

/// The first item with the largest key (later items must be strictly larger to win).
fn first_max<'a, T: 'a>(
    items: impl Iterator<Item = &'a T>,
    key: impl Fn(&T) -> f64,
) -> Option<&'a T> {
    let mut best: Option<(&'a T, f64)> = None;
    for item in items {
        let k = key(item);
        let better = match best {
            None => true,
            Some((_, bk)) => k > bk,
        };
        if better {
            best = Some((item, k));
        }
    }
    best.map(|(item, _)| item)
}

fn clamp01(x: f64) -> f64 {
    let x = if x > 0.0 { x } else { 0.0 };
    if x < 1.0 { x } else { 1.0 }
}

fn plural(n: usize) -> &'static str {
    if n > 1 { "s" } else { "" }
}

/// Seconds as minutes:seconds, e.g. 75.4 -> "1:15".
#[allow(clippy::cast_possible_truncation)] // call lengths in seconds fit an i64 many times over
fn mmss(sec: f64) -> String {
    let m = (sec / 60.0).floor() as i64;
    let s = sec.rem_euclid(60.0) as i64;
    format!("{m}:{s:02}")
}

/// Rounds to two decimals (alert confidences; not part of the reference port).
fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// Rounds to one decimal like Python's `round(x, 1)`: the decimal nearest to the exact binary
/// value (ties to even), read back as the nearest `f64`. Formatting is exact in Rust, so this
/// goes through a short stack buffer, without allocating.
fn round1(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 1e15 {
        return x;
    }
    let mut buf = StackStr { b: [0; 32], n: 0 };
    if write!(buf, "{x:.1}").is_err() {
        return x;
    }
    std::str::from_utf8(&buf.b[..buf.n])
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(x)
}

struct StackStr {
    b: [u8; 32],
    n: usize,
}

impl fmt::Write for StackStr {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let end = self.n + s.len();
        if end > self.b.len() {
            return Err(fmt::Error);
        }
        self.b[self.n..end].copy_from_slice(s.as_bytes());
        self.n = end;
        Ok(())
    }
}

#[cfg(test)]
// exact comparisons on purpose: these check bit-exact rounding and summation order
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_matches_numpy_on_ten_tenths() {
        let xs = [0.1f64; 10];
        assert_eq!(np_sum(&|i| xs[i], 0, 10), 1.0);
        let mut seq = 0.0;
        for x in xs {
            seq += x;
        }
        assert!(seq < 1.0);
        let long = vec![0.1f64; 20_000];
        let total = np_sum(&|i| long[i], 0, long.len());
        assert!((total - 2000.0).abs() < 1e-9);
    }

    #[test]
    fn round1_is_half_even_on_exact_value() {
        assert_eq!(round1(0.25), 0.2);
        assert_eq!(round1(0.35), 0.3); // 0.35 is slightly below 0.35 in binary
        assert_eq!(round1(72.04), 72.0);
        assert_eq!(round1(-0.04), 0.0);
    }

    #[test]
    fn mmss_formats() {
        assert_eq!(mmss(0.0), "0:00");
        assert_eq!(mmss(75.4), "1:15");
        assert_eq!(mmss(600.0), "10:00");
    }
}
