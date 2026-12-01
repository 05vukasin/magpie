//! Calibration of the deviation rule base on clean acted data (`magpie-cli calib`, built with
//! the `calib` feature).
//!
//! The streaming engine is run once per labelled call with the fuzzy input trace on
//! (`magpie::fuzzy::trace`), which records the rule inputs of every scored step. The
//! calibration then replays the rules offline on those inputs: the fuzzy stress of each step,
//! the same stress tracker as the engine (a random-walk Kalman filter, process noise 15 per
//! second, measurement noise 120, weighted by the speech share, settling toward the speaker's
//! slow level while not heard) and the mean stress per turn.
//! With the shipped constants the replay gives the engine's own stress (checked by `dump`), so
//! a change of memberships or rule weights can be scored in a fraction of a second instead of
//! a full engine run. The one thing a replay cannot see is feedback: the engine freezes its
//! baselines while stress is high, so new constants slightly change later inputs. Every
//! result that is kept is therefore confirmed with a full engine run.
//!
//! Subcommands:
//!
//! * `dump`: run the engine on labelled calls, write the trace (JSON) and print the metrics of
//!   the engine's own stress;
//! * `fit`: coordinate descent on the FIT dumps over membership scales and rule weights, under
//!   monotonic constraints, plus a logistic-regression baseline on the same inputs; reports
//!   both, before and after, on every dump given with `--report`;
//! * `priors`: population pitch priors per sex from the neutral turns.
//!
//! # Metrics
//!
//! * **ordinal**: per speaker, the Spearman correlation of the turn stress with the turn's
//!   ordinal intensity (CREMA-D: neutral 0, low 1, medium 2, high 3 for anger, fear and
//!   sadness; Emo-DB: neutral and boredom 0, sadness and disgust 1, anger and fear 2), then the
//!   mean over speakers;
//! * **calm** (neutral, boredom, happy at low intensity) against **strong** (anger, fear,
//!   sadness at high intensity; every Emo-DB anger, fear and sadness): means, separation, the
//!   area under the ROC curve and strong turns read as calm (below 30);
//! * **neutral at 50+**: neutral turns whose mean stress is 50 or more;
//! * **event onsets** (cry, shout, scream rising to 0.5) inside neutral turns, per minute of
//!   neutral speech, and inside strong turns.
//!
//! The opening turns of a call (the neutral clips the baselines warm up on) are left out of
//! every metric except the event false alarms.
//!
//! Every table also has a **lag-aware** row (`settle`): the same metrics with each turn read
//! from `--settle` seconds (1.0 by default) after its start, as in the evaluation harness. The
//! calibration sets switch emotion every two to three seconds, while the stress tracker has a
//! time constant of about a second, so the plain turn mean partly scores the previous clip.
//! The descent still maximises the plain objective.

// Statistics over counts and indices: the casts are the arithmetic.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use clap::Subcommand;
use magpie::engine::{Engine, EngineConfig};
use magpie::frame::{Prosody, ProsodyConfig};
use magpie::fuzzy::{self, Engine as Fuzzy, INF, Mf, Rule, RuleBase, Then, VarDef, deviation};
use magpie::track::{Kalman, KalmanConfig};
use serde::{Deserialize, Serialize};

use crate::eval::{self, Stats, StressPoint, TurnClass};
use crate::run::{Segment, SpeakerKey, assign_ids, drive};
use crate::wav::{self, Audio};

/// The engine's stress tracker settings (process noise 15 per second, measurement noise 120).
pub const STRESS_KALMAN: KalmanConfig = KalmanConfig { q: 15.0, r: 120.0 };

/// Number of rule inputs.
pub const N_VARS: usize = deviation::N_VARS;

/// A stress at or above this on a neutral turn counts as a false alarm of the rules.
pub const NEUTRAL_HIGH: f64 = 50.0;

/// The `calib` subcommands.
#[derive(Debug, Subcommand)]
pub enum CalibCmd {
    /// Run the engine on labelled calls and write the fuzzy input trace.
    Dump {
        /// Directory of label files.
        #[arg(long, value_name = "DIR")]
        labels: PathBuf,
        /// Directory of `<name>.wav`.
        #[arg(long, value_name = "DIR")]
        audio: PathBuf,
        /// Output JSON.
        #[arg(long, value_name = "OUT_JSON")]
        out: PathBuf,
        /// Settle time of the lag-aware metrics, seconds.
        #[arg(long, value_name = "SECONDS", default_value_t = eval::DEFAULT_SETTLE_S)]
        settle: f64,
        /// Simulated telephone channel (see `--phone` of `eval`).
        #[arg(long, value_name = "PROFILE", default_value = "none")]
        phone: crate::phone::PhoneProfile,
    },
    /// Fit memberships and rule weights on FIT dumps; report on the others.
    Fit {
        /// FIT dumps (the only ones anything is fitted on).
        #[arg(long = "fit", value_name = "DUMP", required = true)]
        fit: Vec<PathBuf>,
        /// Dumps to report on, as NAME=DUMP.
        #[arg(long = "report", value_name = "NAME=DUMP")]
        report: Vec<String>,
        /// Largest number of coordinate descent sweeps.
        #[arg(long, default_value_t = 3)]
        sweeps: usize,
        /// Write the fitted parameters and the logistic model here.
        #[arg(long, value_name = "OUT_JSON")]
        out: Option<PathBuf>,
        /// Start from these parameters instead of the shipped ones (a previous `--out`).
        #[arg(long, value_name = "PARAMS_JSON")]
        start: Option<PathBuf>,
        /// Skip the descent: report the `--start` parameters as they are.
        #[arg(long, requires = "start")]
        no_descent: bool,
        /// Also report each fitted change alone (applied to the shipped parameters).
        #[arg(long)]
        ablate: bool,
        /// Gate the fitted changes: keep each (in search order) only if the objective on this
        /// `--report` set improves...
        #[arg(long, value_name = "NAME", requires = "keep")]
        improve: Option<String>,
        /// ... and the separation on this `--report` set stays within 2 % of the shipped one.
        #[arg(long, value_name = "NAME", requires = "improve")]
        keep: Option<String>,
        /// Settle time of the lag-aware report rows, seconds.
        #[arg(long, value_name = "SECONDS", default_value_t = eval::DEFAULT_SETTLE_S)]
        settle: f64,
    },
    /// Run every clip of an event manifest through the engine and write the event dump.
    EventsDump {
        /// The manifest CSV (`train/build_events.py`).
        #[arg(long, value_name = "CSV")]
        manifest: PathBuf,
        /// Simulated telephone channel (see `--phone` of `eval`).
        #[arg(long, value_name = "PROFILE", default_value = "none")]
        phone: crate::phone::PhoneProfile,
        /// Output dump.
        #[arg(long, value_name = "OUT")]
        out: PathBuf,
        /// Worker threads.
        #[arg(long, default_value_t = 3)]
        threads: usize,
        /// Only the rows of this corpus, split or class.
        #[arg(long, value_name = "NAME")]
        only: Option<String>,
    },
    /// Event metrics of a dump: the engine's own scores, or a replay with the shipped settings.
    EventsEval {
        /// The event dump.
        #[arg(long, value_name = "DUMP")]
        dump: PathBuf,
        /// Manifest whose classes and splits replace those stored in the dump.
        #[arg(long, value_name = "CSV")]
        manifest: Option<PathBuf>,
        /// Replay the detectors with the compiled settings (and any `--set`) instead of reading
        /// the engine's scores.
        #[arg(long)]
        replay: bool,
        /// Override a setting of the event detectors (repeatable): `name=value`, or `previous`
        /// to start from the settings shipped before this calibration.
        #[arg(long = "set", value_name = "NAME=VALUE")]
        set: Vec<String>,
        /// Worker threads of the replay.
        #[arg(long, default_value_t = 3)]
        threads: usize,
    },
    /// Per-reason statistics of the event detectors on the clips of one class (replay).
    EventsWhy {
        /// The event dump.
        #[arg(long, value_name = "DUMP")]
        dump: PathBuf,
        /// The class.
        #[arg(long)]
        class: String,
        /// The split.
        #[arg(long, default_value = "fit")]
        split: String,
        /// Instead, write per-clip reason statistics of every clip of the split to this CSV.
        #[arg(long, value_name = "OUT_CSV")]
        csv: Option<PathBuf>,
        /// Override a setting of the event detectors (repeatable): `name=value`, or `previous`
        /// to start from the settings shipped before this calibration.
        #[arg(long = "set", value_name = "NAME=VALUE")]
        set: Vec<String>,
    },
    /// Fit the event detector settings on the FIT clips of a dump (replay); report the others.
    EventsFit {
        /// The dump fitted on (only its FIT clips are used).
        #[arg(long, value_name = "DUMP")]
        fit: PathBuf,
        /// Dumps reported before and after (their HELD-OUT and extra clips).
        #[arg(long, value_name = "DUMP")]
        report: Vec<PathBuf>,
        /// Manifest whose classes and splits replace those stored in the dumps.
        #[arg(long, value_name = "CSV")]
        manifest: Option<PathBuf>,
        /// Largest number of sweeps.
        #[arg(long, default_value_t = 3)]
        sweeps: usize,
        /// False alarms per minute of speech allowed on the speech negatives, one value for
        /// every detector or five (cry, laugh, shout, scream, restricted); default
        /// `0.2,0.5,1,0.3,0.3`.
        #[arg(long, value_delimiter = ',')]
        ceiling: Vec<f64>,
        /// Only the settings of this detector (cry, laugh, shout, scream, restricted).
        #[arg(long)]
        detector: Option<String>,
        /// Start from the shipped settings with these overrides (repeatable): `name=value`.
        #[arg(long = "set", value_name = "NAME=VALUE")]
        set: Vec<String>,
        /// Worker threads.
        #[arg(long, default_value_t = 3)]
        threads: usize,
    },
    /// Population pitch priors per sex from the neutral turns of single-speaker calls.
    Priors {
        /// Directory of label files (each with a `sex` field).
        #[arg(long, value_name = "DIR")]
        labels: Vec<PathBuf>,
        /// Directory of `<name>.wav`, one per `--labels`, in the same order.
        #[arg(long, value_name = "DIR")]
        audio: Vec<PathBuf>,
    },
    /// Every step of every labelled turn of the eval2 calls (and the staged calls) with the
    /// rule inputs, the fuzzy outcome and the tracker, as JSON lines, to find where the
    /// highest stress of calm turns comes from (see `crate::peaks`).
    Peaks {
        /// The eval2 set (the output directory of `train/build_eval2.py` or its `calls/`).
        #[arg(long, value_name = "DIR")]
        set: PathBuf,
        /// The staged calls: their label directory.
        #[arg(long, value_name = "DIR", requires = "staged_audio")]
        staged_labels: Option<PathBuf>,
        /// The audio directory of the staged calls.
        #[arg(long, value_name = "DIR", requires = "staged_labels")]
        staged_audio: Option<PathBuf>,
        /// Simulated telephone channel (see `--phone` of `eval`).
        #[arg(long, value_name = "PROFILE", default_value = "none")]
        phone: crate::phone::PhoneProfile,
        /// Output, one JSON object per turn.
        #[arg(long, value_name = "OUT_JSONL")]
        out: PathBuf,
    },
}

/// Runs `calib peaks`.
fn run_peaks(cmd: CalibCmd) -> Result<(), String> {
    let CalibCmd::Peaks {
        set,
        staged_labels,
        staged_audio,
        phone,
        out,
    } = cmd
    else {
        return Err("not the peaks subcommand".to_owned());
    };
    crate::peaks::run(
        &set,
        staged_labels.as_deref().zip(staged_audio.as_deref()),
        &phone,
        &out,
    )
}

/// Runs a `calib` subcommand.
pub fn run(cmd: CalibCmd) -> Result<(), String> {
    match cmd {
        CalibCmd::Dump {
            labels,
            audio,
            out,
            settle,
            phone,
        } => run_dump(&labels, &audio, &out, settle, &phone),
        CalibCmd::Fit {
            fit,
            report,
            sweeps,
            out,
            start,
            no_descent,
            ablate,
            improve,
            keep,
            settle,
        } => run_fit(
            &fit,
            &report,
            &FitOptions {
                sweeps: if no_descent { 0 } else { sweeps },
                ablate,
                gate: improve.zip(keep),
                settle,
            },
            out.as_deref(),
            start.as_deref(),
        ),
        CalibCmd::Priors { labels, audio } => run_priors(&labels, &audio),
        peaks @ CalibCmd::Peaks { .. } => run_peaks(peaks),
        CalibCmd::EventsDump {
            manifest,
            phone,
            out,
            threads,
            only,
        } => crate::events_calib::run_dump(&manifest, &phone, &out, threads, only.as_deref()),
        CalibCmd::EventsEval {
            dump,
            manifest,
            replay,
            set,
            threads,
        } => crate::events_calib::run_eval(
            &dump,
            manifest.as_deref(),
            if replay {
                Some(crate::events_calib::with_sets(&set)?)
            } else {
                None
            },
            threads,
        ),
        CalibCmd::EventsFit {
            fit,
            report,
            manifest,
            sweeps,
            ceiling,
            detector,
            set,
            threads,
        } => {
            let only = crate::events_calib::detector_index(detector.as_deref())?;
            crate::events_calib::run_fit(
                &fit,
                &report,
                manifest.as_deref(),
                (
                    sweeps,
                    crate::events_calib::ceilings(&ceiling)?,
                    threads,
                    only,
                ),
                crate::events_calib::with_sets(&set)?,
            )
            .map(|_| ())
        }
        CalibCmd::EventsWhy {
            dump,
            class,
            split,
            csv,
            set,
        } => {
            let cfg = crate::events_calib::with_sets(&set)?;
            match csv {
                Some(out) => crate::events_calib::run_why_csv(&dump, &split, cfg, &out),
                None => crate::events_calib::run_why(&dump, &class, &split, cfg),
            }
        }
    }
}

// ------------------------------------------------------------------------------------------
// Labels and dumps
// ------------------------------------------------------------------------------------------

/// A label file of a calibration set (the harness schema plus corpus fields).
#[derive(Debug, Clone, Deserialize)]
pub struct CalibLabel {
    /// Where the call comes from.
    #[serde(default)]
    pub source: Option<String>,
    /// Sex of the (single) speaker, when known.
    #[serde(default)]
    pub sex: Option<String>,
    /// The turns.
    #[serde(default)]
    pub turns: Vec<CalibTurn>,
}

/// One labelled turn.
#[derive(Debug, Clone, Deserialize)]
pub struct CalibTurn {
    /// Start, seconds.
    pub start: f64,
    /// End, seconds.
    pub end: f64,
    /// The speaker.
    #[serde(default)]
    pub speaker: SpeakerKey,
    /// Acted emotion.
    #[serde(default)]
    pub emotion: Option<String>,
    /// Acted intensity.
    #[serde(default)]
    pub intensity: Option<String>,
    /// Corpus intensity level (CREMA-D `LO`, `MD`, `HI`, `XX`).
    #[serde(default)]
    pub level: Option<String>,
    /// Ordinal intensity for the ordinal metric.
    #[serde(default)]
    pub ordinal: Option<u8>,
    /// One of the neutral clips the call opens with.
    #[serde(default)]
    pub opening: bool,
}

/// How a turn counts in the calibration metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Class {
    /// Calm.
    Calm,
    /// Strong distress.
    Strong,
    /// Neither.
    Other,
}

/// The class of a turn: the calibration definition when the label has corpus levels, the
/// harness definition otherwise.
pub fn calib_class(t: &CalibTurn, emodb: bool) -> Class {
    if t.opening {
        return Class::Other;
    }
    let e = t
        .emotion
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let Some(level) = t.level.as_deref() else {
        return match eval::classify(t.emotion.as_deref(), t.intensity.as_deref()) {
            TurnClass::Calm => Class::Calm,
            TurnClass::Strong => Class::Strong,
            TurnClass::Other => Class::Other,
        };
    };
    let distress = matches!(e.as_str(), "anger" | "fear" | "sadness");
    if matches!(e.as_str(), "neutral" | "boredom" | "calm") || (e == "happy" && level == "LO") {
        Class::Calm
    } else if distress && (level == "HI" || emodb) {
        Class::Strong
    } else {
        Class::Other
    }
}

/// A turn as stored in a dump.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnInfo {
    /// Start, seconds.
    pub start: f64,
    /// End, seconds.
    pub end: f64,
    /// Engine speaker id.
    pub speaker: u32,
    /// Acted emotion.
    pub emotion: Option<String>,
    /// Ordinal intensity.
    pub ordinal: Option<u8>,
    /// An opening (baseline) clip.
    pub opening: bool,
    /// Class for the metrics.
    pub class: Class,
}

impl TurnInfo {
    fn is_neutral(&self) -> bool {
        self.emotion
            .as_deref()
            .is_some_and(|e| e.eq_ignore_ascii_case("neutral"))
    }
}

/// One engine step as stored in a dump.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepRec {
    /// End of the step, seconds.
    pub t: f64,
    /// Speaker id.
    pub speaker: u32,
    /// Speech share of the step (the tracker weight).
    pub speech: f32,
    /// The rule inputs, when the step was scored.
    pub inputs: Option<Vec<Option<f32>>>,
    /// The engine's stress.
    pub stress: Option<f32>,
    /// Event scores: cry, shout, scream.
    pub ev: [f32; 3],
}

/// One call as stored in a dump.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallDump {
    /// Label name.
    pub name: String,
    /// The speaker group for per-speaker metrics (the name without a trailing `-a` / `-b`).
    pub group: String,
    /// Sex of the speaker, when labelled.
    pub sex: Option<String>,
    /// Seconds of audio.
    pub audio_s: f64,
    /// The turns.
    pub turns: Vec<TurnInfo>,
    /// Every engine step.
    pub steps: Vec<StepRec>,
}

/// The speaker group of a call name: the name without a trailing `-a` or `-b`.
pub fn group_of(name: &str) -> String {
    name.strip_suffix("-a")
        .or_else(|| name.strip_suffix("-b"))
        .unwrap_or(name)
        .to_owned()
}

/// Runs the engine on one call with the trace on and returns its dump.
pub fn dump_call(name: &str, label: &CalibLabel, audio: &Audio) -> CallDump {
    let emodb = label
        .source
        .as_deref()
        .is_some_and(|s| s.starts_with("Emo-DB"));
    let keys: Vec<SpeakerKey> = label.turns.iter().map(|t| t.speaker.clone()).collect();
    let ids = assign_ids(&keys);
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
    let mut steps = Vec::new();
    let mut engine = Engine::new(EngineConfig::default());
    fuzzy::trace::start();
    drive(&mut engine, &audio.samples, &segments, |f| {
        let rec = fuzzy::trace::take();
        steps.push(StepRec {
            t: f.t_ms as f64 / 1000.0,
            speaker: f.speaker,
            speech: f.speech,
            inputs: rec.last().map(|row| row[..N_VARS].to_vec()),
            stress: f.stress,
            ev: [f.events.cry, f.events.shout, f.events.scream],
        });
    });
    fuzzy::trace::stop();
    let turns = label
        .turns
        .iter()
        .zip(&ids)
        .map(|(t, &speaker)| TurnInfo {
            start: t.start,
            end: t.end,
            speaker,
            emotion: t.emotion.clone(),
            ordinal: t.ordinal,
            opening: t.opening,
            class: calib_class(t, emodb),
        })
        .collect();
    CallDump {
        name: name.to_owned(),
        group: group_of(name),
        sex: label.sex.clone(),
        audio_s: audio.duration_s(),
        turns,
        steps,
    }
}

fn read_label(path: &Path) -> Result<CalibLabel, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn load_dump(path: &Path) -> Result<Vec<CallDump>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn run_dump(
    labels: &Path,
    audio_dir: &Path,
    out: &Path,
    settle: f64,
    phone: &crate::phone::PhoneProfile,
) -> Result<(), String> {
    let files =
        eval::label_files(labels).map_err(|e| format!("cannot list {}: {e}", labels.display()))?;
    let mut calls = Vec::new();
    for (name, path) in files {
        let label = read_label(&path)?;
        let wav_path = audio_dir.join(format!("{name}.wav"));
        if !wav_path.is_file() {
            println!("{name}: skipped (no {name}.wav)");
            continue;
        }
        let audio = wav::read_wav(&wav_path).map_err(|e| format!("{}: {e}", wav_path.display()))?;
        let audio = phone.apply_audio(audio);
        calls.push(dump_call(&name, &label, &audio));
    }
    let engine_tracks: Vec<Vec<StressPoint>> = calls.iter().map(engine_track).collect();
    let replayed = replay_all(&calls, &Model::Fuzzy(Box::new(Fuzzy::new(deviation::BASE))));
    let max_diff = engine_tracks
        .iter()
        .flatten()
        .zip(replayed.iter().flatten())
        .filter_map(|(a, b)| match (a.stress, b.stress) {
            (Some(x), Some(y)) => Some(f64::from((x - y).abs())),
            _ => None,
        })
        .fold(0.0f64, f64::max);
    println!(
        "{} calls; replay of the compiled rules vs engine: max |diff| {max_diff:.4}",
        calls.len()
    );
    println!("{}", Metrics::header());
    println!("{}", metrics(&calls, &engine_tracks).row("engine"));
    println!(
        "{}",
        metrics_settled(&calls, &engine_tracks, settle).row(&settled_name("engine", settle))
    );
    let text = serde_json::to_string(&calls).map_err(|e| format!("cannot encode: {e}"))?;
    std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("dump written to {}", out.display());
    Ok(())
}

// ------------------------------------------------------------------------------------------
// Replay
// ------------------------------------------------------------------------------------------

/// What turns rule inputs into a stress.
#[derive(Debug, Clone)]
pub enum Model<'a> {
    /// A fuzzy rule base.
    Fuzzy(Box<Fuzzy<'a>>),
    /// The logistic baseline (stress = 100 p).
    Logistic(Logistic),
}

impl Model<'_> {
    /// The stress of one step.
    pub fn stress(&self, inputs: &[Option<f32>]) -> Option<f32> {
        match self {
            Model::Fuzzy(f) => f.infer(inputs).stress,
            Model::Logistic(l) => Some((100.0 * l.prob(inputs)) as f32),
        }
    }
}

/// The engine's own stress track of a dump.
pub fn engine_track(call: &CallDump) -> Vec<StressPoint> {
    call.steps
        .iter()
        .map(|s| StressPoint {
            t: s.t,
            speaker: s.speaker,
            stress: s.stress,
        })
        .collect()
}

/// While a speaker is not heard, a tracked stress above their slow level keeps
/// `exp(-gap / tau)` of its distance to it (the engine's settling, see `magpie::engine`).
pub const STRESS_REVERT_TAU_S: f64 = 20.0;
/// Time constant of the slow stress level, seconds of scored steps.
pub const STRESS_LEVEL_TAU_S: f64 = 30.0;
/// The shortest gap between two steps of a speaker that counts as not heard, seconds.
pub const REVERT_MIN_GAP_S: f64 = 0.3;
/// Step of the engine, seconds.
const STEP_S: f64 = 0.1;

/// The stress track of a call replayed with `model` and the engine's tracker (with its
/// settling while a speaker is not heard).
pub fn replay(call: &CallDump, model: &Model<'_>) -> Vec<StressPoint> {
    let mut trackers: BTreeMap<u32, (Kalman, Option<f64>, Option<f32>)> = BTreeMap::new();
    let level_rate = (1.0 - (-STEP_S / STRESS_LEVEL_TAU_S).exp()) as f32;
    call.steps
        .iter()
        .map(|s| {
            let (kalman, last, level) = trackers
                .entry(s.speaker)
                .or_insert_with(|| (Kalman::new(STRESS_KALMAN), None, None));
            let dt = last.map_or(0.0, |l| (s.t - l).max(0.0));
            *last = Some(last.map_or(s.t, |l| l.max(s.t)));
            if dt >= REVERT_MIN_GAP_S
                && let (Some(l), Some(x)) = (*level, kalman.value())
                && x > l
            {
                kalman.revert(l, (-dt / STRESS_REVERT_TAU_S).exp() as f32);
            }
            let stress = if let Some(inputs) = &s.inputs {
                kalman.step(dt, model.stress(inputs), s.speech);
                if let Some(x) = kalman.value() {
                    *level = Some(level.map_or(x, |l| l + (x - l) * level_rate));
                }
                kalman.value()
            } else {
                kalman.predict(dt);
                None
            };
            StressPoint {
                t: s.t,
                speaker: s.speaker,
                stress,
            }
        })
        .collect()
}

/// [`replay`] on every call.
pub fn replay_all(calls: &[CallDump], model: &Model<'_>) -> Vec<Vec<StressPoint>> {
    calls.iter().map(|c| replay(c, model)).collect()
}

// ------------------------------------------------------------------------------------------
// Metrics
// ------------------------------------------------------------------------------------------

/// Spearman rank correlation (average ranks for ties); `None` for fewer than 3 pairs or no
/// variance.
pub fn spearman(pairs: &[(f64, f64)]) -> Option<f64> {
    if pairs.len() < 3 {
        return None;
    }
    let xs: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let ys: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    pearson(&ranks(&xs), &ranks(&ys))
}

fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]].total_cmp(&v[idx[i]]).is_eq() {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            r[k] = avg;
        }
        i = j + 1;
    }
    r
}

fn pearson(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
        syy += (b - my) * (b - my);
    }
    (sxx > 0.0 && syy > 0.0).then(|| sxy / (sxx * syy).sqrt())
}

/// Area under the ROC curve of `pos` against `neg` (ties count half); `None` when either is
/// empty.
pub fn auc(neg: &[f64], pos: &[f64]) -> Option<f64> {
    if neg.is_empty() || pos.is_empty() {
        return None;
    }
    let mut wins = 0.0;
    for p in pos {
        for n in neg {
            wins += match p.total_cmp(n) {
                std::cmp::Ordering::Greater => 1.0,
                std::cmp::Ordering::Equal => 0.5,
                std::cmp::Ordering::Less => 0.0,
            };
        }
    }
    Some(wins / (neg.len() * pos.len()) as f64)
}

/// The calibration metrics of a set of calls.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Metrics {
    /// Speakers with an ordinal correlation.
    pub speakers: usize,
    /// Mean per-speaker Spearman correlation of stress with the ordinal intensity.
    pub ordinal: Option<f64>,
    /// Calm turns.
    pub calm: Stats,
    /// Strong turns.
    pub strong: Stats,
    /// Strong minus calm mean.
    pub separation: Option<f64>,
    /// Area under the ROC curve, strong against calm.
    pub auc: Option<f64>,
    /// Strong turns read as calm (below 30).
    pub strong_read_calm: usize,
    /// Neutral (non-opening) turns with a stress.
    pub neutral: usize,
    /// Of those, the ones at [`NEUTRAL_HIGH`] or more.
    pub neutral_high: usize,
    /// Event onsets (cry, shout, scream) inside neutral turns.
    pub neutral_onsets: [usize; 3],
    /// Minutes of neutral turns.
    pub neutral_min: f64,
    /// Event onsets inside strong turns.
    pub strong_onsets: [usize; 3],
}

impl Metrics {
    /// The objective the descent maximises: ordinal correlation + AUC + separation / 100 -
    /// share of neutral turns at 50 or more.
    pub fn objective(&self) -> f64 {
        let fa = if self.neutral > 0 {
            self.neutral_high as f64 / self.neutral as f64
        } else {
            0.0
        };
        self.ordinal.unwrap_or(0.0)
            + self.auc.unwrap_or(0.5)
            + self.separation.unwrap_or(0.0) / 100.0
            - fa
    }

    /// Event false alarms (all three kinds) per minute of neutral speech.
    pub fn neutral_fa_per_min(&self) -> Option<f64> {
        (self.neutral_min > 0.0)
            .then(|| self.neutral_onsets.iter().sum::<usize>() as f64 / self.neutral_min)
    }

    /// The table header.
    pub fn header() -> String {
        format!(
            "{:<28} {:>4} {:>7} {:>6} {:>6} {:>6} {:>6} {:>7} {:>8} {:>9} {:>14} {:>14} {:>7}",
            "model",
            "spk",
            "ordinal",
            "calm",
            "strong",
            "sep",
            "auc",
            "s<30",
            "neu>=50",
            "evFA/min",
            "neu c/sh/sc",
            "strong c/sh/sc",
            "J"
        )
    }

    /// One table row.
    pub fn row(&self, name: &str) -> String {
        let f = |v: Option<f64>, d: usize| v.map_or_else(|| "-".to_owned(), |x| format!("{x:.d$}"));
        format!(
            "{:<28} {:>4} {:>7} {:>6} {:>6} {:>6} {:>6} {:>7} {:>8} {:>9} {:>14} {:>14} {:>7.3}",
            name,
            self.speakers,
            f(self.ordinal, 3),
            f(self.calm.mean, 1),
            f(self.strong.mean, 1),
            f(self.separation, 1),
            f(self.auc, 3),
            format!("{}/{}", self.strong_read_calm, self.strong.n),
            format!("{}/{}", self.neutral_high, self.neutral),
            f(self.neutral_fa_per_min(), 2),
            format!(
                "{}/{}/{}",
                self.neutral_onsets[0], self.neutral_onsets[1], self.neutral_onsets[2]
            ),
            format!(
                "{}/{}/{}",
                self.strong_onsets[0], self.strong_onsets[1], self.strong_onsets[2]
            ),
            self.objective()
        )
    }
}

/// Onset flags per step: an event score rising to 0.5 or more after a step of the same
/// speaker below it (or as the speaker's first step).
fn onsets(call: &CallDump) -> Vec<[bool; 3]> {
    let mut on: BTreeMap<u32, [bool; 3]> = BTreeMap::new();
    call.steps
        .iter()
        .map(|s| {
            let now = s.ev.map(|v| v >= eval::EVENT_ON);
            let before = on.insert(s.speaker, now).unwrap_or([false; 3]);
            [0, 1, 2].map(|k| now[k] && !before[k])
        })
        .collect()
}

fn in_turn(s: &StepRec, t: &TurnInfo) -> bool {
    s.speaker == t.speaker && s.t > t.start && s.t <= t.end + eval::TURN_TAIL_S
}

/// The metrics of `calls` with the stress tracks `tracks` (one per call).
pub fn metrics(calls: &[CallDump], tracks: &[Vec<StressPoint>]) -> Metrics {
    metrics_settled(calls, tracks, 0.0)
}

/// The name of a lag-aware row.
pub fn settled_name(name: &str, settle: f64) -> String {
    format!("{name} settle {settle:.1}s")
}

/// [`metrics`] with each turn's stress read from `settle` seconds after its start
/// ([`eval::turn_settled_stress`]); a `settle` of 0 gives [`metrics`]. Event onsets are
/// counted over the whole turn either way.
pub fn metrics_settled(calls: &[CallDump], tracks: &[Vec<StressPoint>], settle: f64) -> Metrics {
    let mut m = Metrics::default();
    let mut calm = Vec::new();
    let mut strong = Vec::new();
    let mut groups: BTreeMap<&str, Vec<(f64, f64)>> = BTreeMap::new();
    for (call, track) in calls.iter().zip(tracks) {
        let flags = onsets(call);
        for t in &call.turns {
            if t.is_neutral() {
                m.neutral_min += (t.end - t.start) / 60.0;
            }
            let counts = |acc: &mut [usize; 3]| {
                for (s, f) in call.steps.iter().zip(&flags) {
                    if in_turn(s, t) {
                        for k in 0..3 {
                            acc[k] += usize::from(f[k]);
                        }
                    }
                }
            };
            if t.is_neutral() {
                counts(&mut m.neutral_onsets);
            }
            if t.class == Class::Strong {
                counts(&mut m.strong_onsets);
            }
            if t.opening {
                continue;
            }
            let Some(stress) = eval::turn_settled_stress(track, t.start, t.end, t.speaker, settle)
            else {
                continue;
            };
            if t.is_neutral() {
                m.neutral += 1;
                m.neutral_high += usize::from(stress >= NEUTRAL_HIGH);
            }
            match t.class {
                Class::Calm => calm.push(stress),
                Class::Strong => strong.push(stress),
                Class::Other => {}
            }
            if let Some(o) = t.ordinal {
                groups
                    .entry(call.group.as_str())
                    .or_default()
                    .push((f64::from(o), stress));
            }
        }
    }
    let rhos: Vec<f64> = groups.values().filter_map(|p| spearman(p)).collect();
    m.speakers = rhos.len();
    m.ordinal = eval::mean(&rhos);
    m.calm = Stats::of(&calm);
    m.strong = Stats::of(&strong);
    m.separation = match (m.strong.mean, m.calm.mean) {
        (Some(s), Some(c)) => Some(s - c),
        _ => None,
    };
    m.auc = auc(&calm, &strong);
    m.strong_read_calm = strong
        .iter()
        .filter(|&&v| v < eval::READ_CALM_BELOW)
        .count();
    m
}

// ------------------------------------------------------------------------------------------
// Parameters of the rule base
// ------------------------------------------------------------------------------------------

/// Inputs whose positive breakpoints are scaled (pitch, shouting-range pitch, pitch range,
/// tilt, loudness, rate, pause share, HNR). Voicing and speech modulation feed only the
/// restricted-speech rules, which keep a whisper out of calm; the clean sets hold no whisper
/// and no noise, so those are not fitted here.
pub const SCALED_POS: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 8];
/// Inputs whose negative breakpoints are scaled (the shouting-range pitch and the pause share
/// have none that matter).
pub const SCALED_NEG: [usize; 6] = [0, 2, 3, 4, 5, 8];

/// A point of the search: one scale for the positive and one for the negative breakpoints of
/// each input (so every term keeps its shape and order), and a weight per rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Params {
    /// Scale of the positive breakpoints, per input.
    pub pos: Vec<f32>,
    /// Scale of the negative breakpoints, per input.
    pub neg: Vec<f32>,
    /// Rule weights, in rule order.
    pub weights: Vec<f32>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            pos: vec![1.0; N_VARS],
            neg: vec![1.0; N_VARS],
            weights: deviation::RULES.iter().map(|r| r.weight).collect(),
        }
    }
}

fn scale_corner(x: f32, pos: f32, neg: f32) -> f32 {
    if x.abs() >= INF / 2.0 {
        x
    } else if x > 0.0 {
        x * pos
    } else {
        x * neg
    }
}

/// `mf` with its positive corners times `pos` and negative corners times `neg`.
pub fn scale_mf(mf: Mf, pos: f32, neg: f32) -> Mf {
    match mf {
        Mf::Trap { a, b, c, d } => Mf::Trap {
            a: scale_corner(a, pos, neg),
            b: scale_corner(b, pos, neg),
            c: scale_corner(c, pos, neg),
            d: scale_corner(d, pos, neg),
        },
        Mf::Zero => Mf::Zero,
    }
}

impl Params {
    /// The input variables with these scales.
    pub fn vars(&self) -> Vec<VarDef> {
        deviation::VARS
            .iter()
            .enumerate()
            .map(|(i, v)| VarDef {
                terms: v.terms.map(|t| scale_mf(t, self.pos[i], self.neg[i])),
                ..*v
            })
            .collect()
    }

    /// The rules with these weights.
    pub fn rules(&self) -> Vec<Rule<'static>> {
        deviation::RULES
            .iter()
            .zip(&self.weights)
            .map(|(r, &w)| Rule { weight: w, ..*r })
            .collect()
    }
}

/// The rule base of `vars` and `rules` (otherwise the shipped deviation base).
pub fn base<'a>(vars: &'a [VarDef], rules: &'a [Rule<'static>]) -> RuleBase<'a> {
    RuleBase {
        vars,
        rules,
        ..deviation::BASE
    }
}

/// The Rust source of the input terms of `vars`, to paste into the rule base.
pub fn terms_source(vars: &[VarDef]) -> String {
    let mut out = String::new();
    for v in vars {
        let _ = writeln!(out, "{}:", v.name);
        for t in &v.terms {
            let _ = match *t {
                Mf::Zero => writeln!(out, "    Mf::Zero,"),
                Mf::Trap { a, b, c, d } => {
                    let f = |x: f32| {
                        if x >= INF / 2.0 {
                            "INF".to_owned()
                        } else if x <= -INF / 2.0 {
                            "-INF".to_owned()
                        } else {
                            format!("{x:.2}")
                        }
                    };
                    writeln!(out, "    trap({}, {}, {}, {}),", f(a), f(b), f(c), f(d))
                }
            };
        }
    }
    out
}

// ------------------------------------------------------------------------------------------
// Monotonic constraints
// ------------------------------------------------------------------------------------------

/// One monotonic constraint: moving `vars` together from `from` to `to` must never lower
/// stress (or never raise it, when `down`).
#[derive(Debug, Clone, Copy)]
pub struct Monotone {
    /// The input slots moved together.
    pub vars: &'static [usize],
    /// Start of the sweep.
    pub from: f32,
    /// End of the sweep.
    pub to: f32,
    /// Stress must not rise along the sweep (instead of not fall).
    pub down: bool,
}

/// More pitch, a wider range, a flatter spectrum, more loudness or a faster rate above the
/// speaker's usual never lower stress; a rougher voice (HNR below usual) never lowers it.
pub const MONOTONE: [Monotone; 6] = [
    Monotone {
        vars: &[deviation::PITCH_DEV.0, deviation::PITCH_LARGE.0],
        from: 0.0,
        to: 20.0,
        down: false,
    },
    Monotone {
        vars: &[deviation::PITCH_RANGE_DEV.0],
        from: 0.0,
        to: 6.0,
        down: false,
    },
    Monotone {
        vars: &[deviation::TILT_DEV.0],
        from: 0.0,
        to: 10.0,
        down: false,
    },
    Monotone {
        vars: &[deviation::LOUDNESS_DEV.0],
        from: 0.0,
        to: 15.0,
        down: false,
    },
    Monotone {
        vars: &[deviation::RATE_DEV.0],
        from: 0.0,
        to: 4.0,
        down: false,
    },
    Monotone {
        vars: &[deviation::HNR_DEV.0],
        from: -10.0,
        to: 0.0,
        down: true,
    },
];

/// Points per monotonic sweep.
const SWEEP_POINTS: usize = 81;
/// A stress change smaller than this along a sweep is not a violation.
const MONOTONE_TOL: f32 = 0.05;

/// The number of monotonic violations of `fuzzy` over the contexts (rule inputs of real
/// steps, each swept along every [`MONOTONE`] constraint).
pub fn violations(fuzzy: &Fuzzy<'_>, contexts: &[Vec<Option<f32>>]) -> usize {
    violations_by(fuzzy, contexts).iter().sum()
}

/// [`violations`] per [`MONOTONE`] constraint.
pub fn violations_by(fuzzy: &Fuzzy<'_>, contexts: &[Vec<Option<f32>>]) -> [usize; MONOTONE.len()] {
    let mut bad = [0; MONOTONE.len()];
    for ctx in contexts {
        for (ci, c) in MONOTONE.iter().enumerate() {
            let mut x = ctx.clone();
            let mut prev: Option<f32> = None;
            for k in 0..SWEEP_POINTS {
                let v = c.from + (c.to - c.from) * k as f32 / (SWEEP_POINTS - 1) as f32;
                for &i in c.vars {
                    x[i] = Some(v);
                }
                let s = fuzzy.infer(&x).stress;
                if let (Some(p), Some(s)) = (prev, s) {
                    let wrong = if c.down {
                        s > p + MONOTONE_TOL
                    } else {
                        s < p - MONOTONE_TOL
                    };
                    bad[ci] += usize::from(wrong);
                }
                if s.is_some() {
                    prev = s;
                }
            }
        }
    }
    bad
}

/// Up to `n` contexts taken evenly from the scored steps of `calls`.
pub fn contexts(calls: &[CallDump], n: usize) -> Vec<Vec<Option<f32>>> {
    let all: Vec<&Vec<Option<f32>>> = calls
        .iter()
        .flat_map(|c| c.steps.iter().filter_map(|s| s.inputs.as_ref()))
        .collect();
    if all.is_empty() || n == 0 {
        return Vec::new();
    }
    let stride = (all.len() / n).max(1);
    all.iter()
        .step_by(stride)
        .take(n)
        .map(|v| (*v).clone())
        .collect()
}

// ------------------------------------------------------------------------------------------
// Coordinate descent
// ------------------------------------------------------------------------------------------

/// A coordinate of the search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coord {
    /// Positive scale of an input.
    Pos(usize),
    /// Negative scale of an input.
    Neg(usize),
    /// Weight of a rule.
    Weight(usize),
}

/// Candidate scales.
pub const SCALES: [f32; 12] = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0];
/// Candidate weights (no rule is switched off: each states a reading a counsellor can check).
pub const WEIGHTS: [f32; 6] = [0.2, 0.4, 0.5, 0.6, 0.8, 1.0];
/// Rules whose weight is never searched: the vocal event rules (crying, screaming, shouting
/// detected) are a design decision; their false alarms are fixed in the detectors.
pub const FIXED_RULES: [&str; 3] = ["D4", "D5", "D6"];
/// Smallest objective gain that moves a coordinate.
pub const MIN_GAIN: f64 = 1e-3;

/// Every coordinate, in search order: positive scales, negative scales, then the weights of
/// the stress rules.
pub fn coords() -> Vec<Coord> {
    let mut c: Vec<Coord> = SCALED_POS.iter().map(|&i| Coord::Pos(i)).collect();
    c.extend(SCALED_NEG.iter().map(|&i| Coord::Neg(i)));
    c.extend(
        deviation::RULES
            .iter()
            .enumerate()
            .filter(|(_, r)| matches!(r.then, Then::Stress(_)) && !FIXED_RULES.contains(&r.name))
            .map(|(i, _)| Coord::Weight(i)),
    );
    c
}

#[allow(clippy::many_single_char_names)] // p, c, v, q, i: point, coordinate, value
fn set(p: &Params, c: Coord, v: f32) -> Params {
    let mut q = p.clone();
    match c {
        Coord::Pos(i) => q.pos[i] = v,
        Coord::Neg(i) => q.neg[i] = v,
        Coord::Weight(i) => q.weights[i] = v,
    }
    q
}

fn coord_name(c: Coord) -> String {
    match c {
        Coord::Pos(i) => format!("{} +scale", deviation::VARS[i].name),
        Coord::Neg(i) => format!("{} -scale", deviation::VARS[i].name),
        Coord::Weight(i) => format!("{} weight", deviation::RULES[i].name),
    }
}

/// The metrics of the fuzzy model with parameters `p` on `calls`.
pub fn evaluate(p: &Params, calls: &[CallDump]) -> Metrics {
    let vars = p.vars();
    let rules = p.rules();
    let model = Model::Fuzzy(Box::new(Fuzzy::new(base(&vars, &rules))));
    metrics(calls, &replay_all(calls, &model))
}

/// Coordinate descent from `start` on `calls`: each coordinate takes the candidate with the
/// best objective, if it gains at least [`MIN_GAIN`] and keeps every monotonic constraint
/// (no more violations than the start has). Deterministic: fixed order, ties keep the
/// current value.
pub fn descend(start: &Params, calls: &[CallDump], sweeps: usize) -> (Params, Vec<String>) {
    let ctx = contexts(calls, 150);
    let violations_of = |p: &Params| {
        let vars = p.vars();
        let rules = p.rules();
        violations(&Fuzzy::new(base(&vars, &rules)), &ctx)
    };
    let allowed = violations_of(start);
    let by = {
        let vars = start.vars();
        let rules = start.rules();
        violations_by(&Fuzzy::new(base(&vars, &rules)), &ctx)
    };
    let mut log = vec![format!(
        "start: {allowed} monotonic violations allowed (per constraint {by:?})"
    )];
    let mut cur = start.clone();
    let mut best = evaluate(&cur, calls).objective();
    log.push(format!("start objective {best:.4}"));
    for sweep in 0..sweeps {
        let mut moved = false;
        for c in coords() {
            let grid: &[f32] = match c {
                Coord::Pos(_) | Coord::Neg(_) => &SCALES,
                Coord::Weight(_) => &WEIGHTS,
            };
            let mut pick: Option<(f32, f64)> = None;
            for &v in grid {
                let q = set(&cur, c, v);
                if q == cur {
                    continue;
                }
                let j = evaluate(&q, calls).objective();
                if j > best + MIN_GAIN && pick.is_none_or(|(_, pj)| j > pj) {
                    pick = Some((v, j));
                }
            }
            if let Some((v, j)) = pick {
                let q = set(&cur, c, v);
                if violations_of(&q) <= allowed {
                    log.push(format!(
                        "sweep {sweep}: {} -> {v} (J {best:.4} -> {j:.4})",
                        coord_name(c)
                    ));
                    cur = q;
                    best = j;
                    moved = true;
                } else {
                    log.push(format!(
                        "sweep {sweep}: {} -> {v} rejected (monotonic)",
                        coord_name(c)
                    ));
                }
            }
        }
        if !moved {
            break;
        }
    }
    (cur, log)
}

// ------------------------------------------------------------------------------------------
// Logistic regression baseline
// ------------------------------------------------------------------------------------------

/// Inputs used by the logistic baseline (every rule input except the shouting-range copy of
/// pitch).
pub const LR_INPUTS: [usize; 12] = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
/// Inputs that also get a "missing" indicator.
pub const LR_MISSING: [usize; 3] = [0, 2, 5];
/// Number of features (without the intercept).
pub const LR_FEATURES: usize = LR_INPUTS.len() + LR_MISSING.len();
/// Inputs are clamped to plus or minus this before standardising.
pub const LR_CLAMP: f32 = 20.0;
/// Ridge penalty on the standardised weights (not the intercept).
pub const LR_RIDGE: f64 = 1.0;

/// A logistic model on standardised step inputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Logistic {
    /// Feature means.
    pub mean: Vec<f64>,
    /// Feature standard deviations.
    pub sd: Vec<f64>,
    /// Intercept followed by one weight per standardised feature.
    pub w: Vec<f64>,
}

/// The feature names, in order.
pub fn lr_feature_names() -> Vec<String> {
    let mut n: Vec<String> = LR_INPUTS
        .iter()
        .map(|&i| deviation::VARS[i].name.to_owned())
        .collect();
    n.extend(
        LR_MISSING
            .iter()
            .map(|&i| format!("{} missing", deviation::VARS[i].name)),
    );
    n
}

/// The raw features of one step.
pub fn lr_features(inputs: &[Option<f32>]) -> [f64; LR_FEATURES] {
    let mut x = [0.0; LR_FEATURES];
    for (k, &i) in LR_INPUTS.iter().enumerate() {
        x[k] = inputs
            .get(i)
            .copied()
            .flatten()
            .filter(|v| v.is_finite())
            .map_or(0.0, |v| f64::from(v.clamp(-LR_CLAMP, LR_CLAMP)));
    }
    for (k, &i) in LR_MISSING.iter().enumerate() {
        let missing = inputs
            .get(i)
            .copied()
            .flatten()
            .is_none_or(|v| !v.is_finite());
        x[LR_INPUTS.len() + k] = if missing { 1.0 } else { 0.0 };
    }
    x
}

impl Logistic {
    /// The probability of strong distress for one step.
    pub fn prob(&self, inputs: &[Option<f32>]) -> f64 {
        let x = lr_features(inputs);
        let mut z = self.w[0];
        for k in 0..LR_FEATURES {
            z += self.w[k + 1] * (x[k] - self.mean[k]) / self.sd[k];
        }
        1.0 / (1.0 + (-z).exp())
    }
}

/// Training samples: every scored step inside a calm (0) or strong (1) turn.
pub fn lr_samples(calls: &[CallDump]) -> Vec<([f64; LR_FEATURES], f64)> {
    let mut out = Vec::new();
    for call in calls {
        for t in &call.turns {
            let y = match t.class {
                Class::Calm => 0.0,
                Class::Strong => 1.0,
                Class::Other => continue,
            };
            for s in call.steps.iter().filter(|s| in_turn(s, t)) {
                if let Some(inputs) = &s.inputs {
                    out.push((lr_features(inputs), y));
                }
            }
        }
    }
    out
}

/// Solves `a x = b` by Gaussian elimination with partial pivoting (`None` when singular).
#[allow(clippy::many_single_char_names)] // the textbook notation of a x = b
pub fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut s = b[row];
        for k in row + 1..n {
            s -= a[row][k] * x[k];
        }
        x[row] = s / a[row][row];
    }
    Some(x)
}

/// Fits the logistic baseline by Newton's method (iteratively reweighted least squares) with
/// balanced class weights and a ridge penalty. Deterministic.
#[allow(clippy::many_single_char_names)] // n, w, h, g, p, r, z: the textbook notation
pub fn fit_logistic(samples: &[([f64; LR_FEATURES], f64)]) -> Option<Logistic> {
    if samples.is_empty() {
        return None;
    }
    let n = samples.len() as f64;
    let mut mean = vec![0.0; LR_FEATURES];
    for (x, _) in samples {
        for k in 0..LR_FEATURES {
            mean[k] += x[k] / n;
        }
    }
    let mut sd = [0.0; LR_FEATURES];
    for (x, _) in samples {
        for k in 0..LR_FEATURES {
            sd[k] += (x[k] - mean[k]).powi(2) / n;
        }
    }
    let sd: Vec<f64> = sd.iter().map(|v| v.sqrt().max(1e-6)).collect();
    let pos = samples.iter().filter(|s| s.1 > 0.5).count() as f64;
    let (w_pos, w_neg) = (n / (2.0 * pos.max(1.0)), n / (2.0 * (n - pos).max(1.0)));
    let dim = LR_FEATURES + 1;
    let row = |x: &[f64; LR_FEATURES]| {
        let mut z = vec![1.0; dim];
        for k in 0..LR_FEATURES {
            z[k + 1] = (x[k] - mean[k]) / sd[k];
        }
        z
    };
    let mut w = vec![0.0; dim];
    for _ in 0..30 {
        let mut h = vec![vec![0.0; dim]; dim];
        let mut g = vec![0.0; dim];
        for (x, y) in samples {
            let z = row(x);
            let p = 1.0 / (1.0 + (-z.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>()).exp());
            let cw = if *y > 0.5 { w_pos } else { w_neg };
            let r = cw * p * (1.0 - p);
            for i in 0..dim {
                g[i] += cw * (p - y) * z[i];
                for j in 0..dim {
                    h[i][j] += r * z[i] * z[j];
                }
            }
        }
        for i in 1..dim {
            g[i] += LR_RIDGE * w[i];
            h[i][i] += LR_RIDGE;
        }
        let step = solve(h, g)?;
        let mut change = 0.0f64;
        for i in 0..dim {
            w[i] -= step[i];
            change = change.max(step[i].abs());
        }
        if change < 1e-8 {
            break;
        }
    }
    Some(Logistic { mean, sd, w })
}

// ------------------------------------------------------------------------------------------
// fit
// ------------------------------------------------------------------------------------------

/// What `fit --out` writes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitOut {
    /// The fitted rule-base parameters.
    pub params: Params,
    /// The logistic baseline.
    pub logistic: Option<Logistic>,
}

fn load_all(paths: &[PathBuf]) -> Result<Vec<CallDump>, String> {
    let mut all = Vec::new();
    for p in paths {
        all.extend(load_dump(p)?);
    }
    Ok(all)
}

fn report_rows(
    name: &str,
    calls: &[CallDump],
    models: &[(&str, &Model<'_>)],
    settle: f64,
) -> String {
    let mut out = format!("== {name} ({} calls)\n{}\n", calls.len(), Metrics::header());
    for (label, model) in models {
        let tracks = replay_all(calls, model);
        let _ = writeln!(out, "{}", metrics(calls, &tracks).row(label));
        let m = metrics_settled(calls, &tracks, settle);
        let _ = writeln!(out, "{}", m.row(&settled_name(label, settle)));
    }
    out
}

/// Options of `calib fit`.
#[derive(Debug, Clone)]
pub struct FitOptions {
    /// Largest number of sweeps (0: no descent).
    pub sweeps: usize,
    /// Report each change alone.
    pub ablate: bool,
    /// Gate on (improve set, keep set).
    pub gate: Option<(String, String)>,
    /// Settle time of the lag-aware report rows, seconds.
    pub settle: f64,
}

/// Largest relative loss of separation on the keep set that a gated change may cause.
pub const KEEP_TOLERANCE: f64 = 0.02;

/// Gates the changes of `fitted` against the shipped parameters, in search order: each is
/// applied to what was kept so far and kept if the objective on `improve` gains at least
/// [`MIN_GAIN`] and the separation on `keep` stays at or above `(1 - KEEP_TOLERANCE)` times
/// the shipped separation; when the fitted value fails, the value halfway (geometric mean for
/// scales) is tried.
pub fn gate(fitted: &Params, improve: &[CallDump], keep: &[CallDump]) -> (Params, Vec<String>) {
    let shipped = Params::default();
    let floor = evaluate(&shipped, keep).separation.unwrap_or(0.0) * (1.0 - KEEP_TOLERANCE);
    let ctx = contexts(improve, 150);
    let violations_of = |p: &Params| {
        let vars = p.vars();
        let rules = p.rules();
        violations(&Fuzzy::new(base(&vars, &rules)), &ctx)
    };
    let allowed = violations_of(&shipped);
    let mut cur = shipped.clone();
    let mut best = evaluate(&cur, improve).objective();
    let mut log = vec![format!(
        "gate: start objective {best:.4}, separation floor {floor:.2}"
    )];
    let searched = coords();
    let rest: Vec<Coord> = coords_all()
        .into_iter()
        .filter(|c| !searched.contains(c))
        .collect();
    let order: Vec<Coord> = searched.into_iter().chain(rest).collect();
    log.push(format!("gate: {allowed} monotonic violations allowed"));
    for c in order {
        let (old, new) = match c {
            Coord::Pos(i) => (shipped.pos[i], fitted.pos[i]),
            Coord::Neg(i) => (shipped.neg[i], fitted.neg[i]),
            Coord::Weight(i) => (shipped.weights[i], fitted.weights[i]),
        };
        if (old - new).abs() < f32::EPSILON {
            continue;
        }
        let half = match c {
            Coord::Weight(_) => f32::midpoint(old, new),
            _ => (old * new).sqrt(),
        };
        let mut verdict = format!("{} = {new}: rejected", coord_name(c));
        for v in [new, half] {
            let q = set(&cur, c, v);
            let j = evaluate(&q, improve).objective();
            let sep = evaluate(&q, keep).separation.unwrap_or(0.0);
            if j > best + MIN_GAIN && sep >= floor && violations_of(&q) <= allowed {
                verdict = format!(
                    "{} = {v}: kept (J {best:.4} -> {j:.4}, keep sep {sep:.2})",
                    coord_name(c)
                );
                cur = q;
                best = j;
                break;
            }
            let _ = write!(verdict, " [{v}: J {j:.4}, sep {sep:.2}]");
        }
        log.push(verdict);
    }
    (cur, log)
}

/// The coordinates where `p` differs from the shipped parameters, each as the shipped
/// parameters with only that change.
pub fn single_changes(p: &Params) -> Vec<(String, Params)> {
    let shipped = Params::default();
    let mut out = Vec::new();
    for c in coords_all() {
        let v = match c {
            Coord::Pos(i) => p.pos[i],
            Coord::Neg(i) => p.neg[i],
            Coord::Weight(i) => p.weights[i],
        };
        let q = set(&shipped, c, v);
        if q != shipped {
            out.push((format!("{} = {v}", coord_name(c)), q));
        }
    }
    out
}

fn coords_all() -> Vec<Coord> {
    let mut c: Vec<Coord> = (0..N_VARS).map(Coord::Pos).collect();
    c.extend((0..N_VARS).map(Coord::Neg));
    c.extend((0..deviation::RULES.len()).map(Coord::Weight));
    c
}

fn ablation_rows(name: &str, calls: &[CallDump], params: &Params) -> String {
    let mut out = format!("-- ablation on {name}: shipped plus one change\n");
    for (label, q) in single_changes(params) {
        let _ = writeln!(out, "{}", evaluate(&q, calls).row(&label));
    }
    out
}

fn run_fit(
    fit: &[PathBuf],
    report: &[String],
    opts: &FitOptions,
    out: Option<&Path>,
    start: Option<&Path>,
) -> Result<(), String> {
    let sweeps = opts.sweeps;
    let fit_calls = load_all(fit)?;
    let start = match start {
        Some(p) => {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
            serde_json::from_str::<FitOut>(&text)
                .map_err(|e| format!("{}: {e}", p.display()))?
                .params
        }
        None => Params::default(),
    };
    let (mut params, log) = descend(&start, &fit_calls, sweeps);
    for line in &log {
        println!("{line}");
    }
    if let Some((improve, keep)) = &opts.gate {
        let find = |name: &str| -> Result<Vec<CallDump>, String> {
            let path = report
                .iter()
                .filter_map(|r| r.split_once('='))
                .find(|(n, _)| *n == name)
                .map(|(_, p)| p)
                .ok_or_else(|| format!("no --report named {name}"))?;
            load_dump(Path::new(path))
        };
        let (gated, glog) = gate(&params, &find(improve)?, &find(keep)?);
        for line in &glog {
            println!("{line}");
        }
        params = gated;
    }
    let logistic = fit_logistic(&lr_samples(&fit_calls));
    if let Some(l) = &logistic {
        println!("logistic weights (standardised features, by size):");
        let mut named: Vec<(String, f64)> = lr_feature_names()
            .into_iter()
            .zip(l.w[1..].iter().copied())
            .collect();
        named.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        for (n, w) in named {
            println!("  {n:<32} {w:+.3}");
        }
        println!("  {:<32} {:+.3}", "intercept", l.w[0]);
    }
    println!(
        "fitted parameters: {}",
        serde_json::to_string(&params).unwrap_or_default()
    );
    println!("fitted terms:\n{}", terms_source(&params.vars()));
    let before = Model::Fuzzy(Box::new(Fuzzy::new(deviation::BASE)));
    let vars = params.vars();
    let rules = params.rules();
    let after = Model::Fuzzy(Box::new(Fuzzy::new(base(&vars, &rules))));
    let mut models: Vec<(&str, &Model<'_>)> = vec![
        ("fuzzy compiled (replay)", &before),
        ("fuzzy fitted (replay)", &after),
    ];
    let lr_model = logistic.clone().map(Model::Logistic);
    if let Some(m) = &lr_model {
        models.push(("logistic (replay)", m));
    }
    print!("{}", report_rows("FIT", &fit_calls, &models, opts.settle));
    for r in report {
        let (name, path) = r
            .split_once('=')
            .ok_or_else(|| format!("--report {r}: expected NAME=DUMP"))?;
        let calls = load_dump(Path::new(path))?;
        print!("{}", report_rows(name, &calls, &models, opts.settle));
        if opts.ablate {
            print!("{}", ablation_rows(name, &calls, &params));
        }
    }
    if let Some(out) = out {
        let text = serde_json::to_string_pretty(&FitOut { params, logistic })
            .map_err(|e| format!("cannot encode: {e}"))?;
        std::fs::write(out, text + "\n").map_err(|e| format!("{}: {e}", out.display()))?;
        println!("written to {}", out.display());
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------
// priors
// ------------------------------------------------------------------------------------------

/// The quantile `q` (0 to 1, linear interpolation) of sorted values.
pub fn quantile(sorted: &[f64], q: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let i = pos.floor() as usize;
    let j = (i + 1).min(sorted.len() - 1);
    Some(sorted[i] + (sorted[j] - sorted[i]) * (pos - i as f64))
}

/// Pitch statistics of one speaker's neutral speech (semitones re 100 Hz).
#[derive(Debug, Clone, Default)]
pub struct SpeakerPitch {
    /// Sex, when labelled.
    pub sex: String,
    /// Median f0.
    pub median: f64,
    /// Median absolute deviation of f0.
    pub mad: f64,
    /// 90th minus 10th percentile of f0.
    pub range: f64,
    /// Voiced frames.
    pub frames: usize,
}

fn pitch_stats(mut f0: Vec<f64>, sex: String) -> Option<SpeakerPitch> {
    f0.sort_by(f64::total_cmp);
    let median = quantile(&f0, 0.5)?;
    let mut dev: Vec<f64> = f0.iter().map(|v| (v - median).abs()).collect();
    dev.sort_by(f64::total_cmp);
    Some(SpeakerPitch {
        sex,
        median,
        mad: quantile(&dev, 0.5)?,
        range: quantile(&f0, 0.9)? - quantile(&f0, 0.1)?,
        frames: f0.len(),
    })
}

fn run_priors(labels: &[PathBuf], audio: &[PathBuf]) -> Result<(), String> {
    if labels.len() != audio.len() {
        return Err("give one --audio per --labels".to_owned());
    }
    let mut per_group: BTreeMap<String, (String, Vec<f64>)> = BTreeMap::new();
    for (ldir, adir) in labels.iter().zip(audio) {
        let files =
            eval::label_files(ldir).map_err(|e| format!("cannot list {}: {e}", ldir.display()))?;
        for (name, path) in files {
            let label = read_label(&path)?;
            let wav_path = adir.join(format!("{name}.wav"));
            let a = wav::read_wav(&wav_path).map_err(|e| format!("{}: {e}", wav_path.display()))?;
            let entry = per_group
                .entry(group_of(&name))
                .or_insert_with(|| (label.sex.clone().unwrap_or_default(), Vec::new()));
            let mut prosody = Prosody::new(ProsodyConfig::default());
            for t in label.turns.iter().filter(|t| {
                t.emotion
                    .as_deref()
                    .is_some_and(|e| e.eq_ignore_ascii_case("neutral"))
            }) {
                let len = a.samples.len();
                let i = ((t.start * 16_000.0) as usize).min(len);
                let j = ((t.end * 16_000.0) as usize).min(len);
                prosody.push(&a.samples[i..j], |f| {
                    if let (true, Some(st)) = (f.voiced, f.f0_st) {
                        entry.1.push(f64::from(st));
                    }
                });
            }
        }
    }
    let speakers: Vec<SpeakerPitch> = per_group
        .into_values()
        .filter_map(|(sex, f0)| pitch_stats(f0, sex))
        .collect();
    println!(
        "{:<8} {:>4} {:>10} {:>12} {:>10} {:>10} {:>10} {:>10}",
        "sex", "n", "median st", "between MAD", "p10 med", "p90 med", "within MAD", "range p90-10"
    );
    for sex in ["female", "male"] {
        let of: Vec<&SpeakerPitch> = speakers.iter().filter(|s| s.sex == sex).collect();
        let sorted = |f: &dyn Fn(&SpeakerPitch) -> f64| {
            let mut v: Vec<f64> = of.iter().map(|s| f(s)).collect();
            v.sort_by(f64::total_cmp);
            v
        };
        let med = sorted(&|s| s.median);
        let center = quantile(&med, 0.5).unwrap_or(f64::NAN);
        let mut dev: Vec<f64> = med.iter().map(|m| (m - center).abs()).collect();
        dev.sort_by(f64::total_cmp);
        let within = sorted(&|s| s.mad);
        let range = sorted(&|s| s.range);
        println!(
            "{:<8} {:>4} {:>10.2} {:>12.2} {:>10.2} {:>10.2} {:>10.2} {:>10.2}",
            sex,
            of.len(),
            center,
            quantile(&dev, 0.5).unwrap_or(f64::NAN),
            quantile(&med, 0.1).unwrap_or(f64::NAN),
            quantile(&med, 0.9).unwrap_or(f64::NAN),
            quantile(&within, 0.5).unwrap_or(f64::NAN),
            quantile(&range, 0.5).unwrap_or(f64::NAN),
        );
    }
    Ok(())
}
