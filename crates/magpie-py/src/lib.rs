//! Python bindings for magpie, built with pyo3 and maturin into the `magpie._magpie` extension
//! module (distribution `magpie-affect`, import name `magpie`).
//!
//! Kept thin: all analysis lives in the `magpie` library. This crate converts Python input
//! (a `numpy` array, a list, a tuple or an `array.array` of floats) into `f32` samples, runs the
//! engine without the GIL and converts frames and call scores into plain dicts whose keys are
//! the ones `magpie-cli analyze --json` prints.
//!
//! No `numpy` crate: an object with `ndim`, `astype` and `tobytes` (a `numpy` array or anything
//! that quacks like one) is converted to little-endian `float32` bytes on the Python side and
//! decoded here; anything else is read as a sequence of floats.

use magpie::engine::{Engine, EngineConfig, Frame};
use magpie::score::{Band, CallScore};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyString};
use std::sync::{Mutex, MutexGuard};

/// The sample rate the engine expects, Hz.
const SAMPLE_RATE: u32 = 16_000;

/// The other accepted input rate of [`analyze`], Hz (upsampled 2x).
const PHONE_RATE: u32 = 8_000;

/// Samples per millisecond at [`SAMPLE_RATE`].
const SAMPLES_PER_MS: usize = 16;

/// Size of one push in [`drive`], in samples (100 ms, as in `magpie-cli`).
const CHUNK_SAMPLES: usize = 1_600;

// ---------------------------------------------------------------------------------------------
// Input conversion
// ---------------------------------------------------------------------------------------------

/// Reads mono samples from a Python object.
///
/// * an array-like with `ndim`, `astype` and `tobytes` (a `numpy` array of any real dtype):
///   must be one-dimensional; it is cast to little-endian `float32` and copied;
/// * `bytes`, `bytearray` and `str` are refused (raw bytes are ambiguous: pass
///   `numpy.frombuffer(data, dtype=numpy.float32)` or an `array.array("f", data)` instead);
/// * anything else is read as a sequence of floats (list, tuple, `array.array`, `memoryview`).
fn samples_from(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
        || obj.is_instance_of::<PyString>()
    {
        return Err(PyTypeError::new_err(
            "samples must be floats (a numpy array, a list or an array.array), not bytes or str",
        ));
    }
    if obj.hasattr("ndim")? && obj.hasattr("astype")? && obj.hasattr("tobytes")? {
        let ndim: usize = obj.getattr("ndim")?.extract()?;
        if ndim != 1 {
            return Err(PyValueError::new_err(format!(
                "samples must be a one-dimensional array (mono), got {ndim} dimensions"
            )));
        }
        let raw = obj
            .call_method1("astype", ("<f4",))?
            .call_method0("tobytes")?;
        let bytes: &[u8] = raw.extract()?;
        return Ok(decode_f32_le(bytes));
    }
    obj.extract::<Vec<f32>>().map_err(|_| {
        PyTypeError::new_err(
            "samples must be a one-dimensional numpy array or a sequence of floats",
        )
    })
}

/// Little-endian `f32` values from raw bytes (a trailing partial value is ignored).
fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

/// Doubles the sample rate by linear interpolation: every input sample is kept and a midpoint
/// is inserted after it (the last sample is repeated). The output has exactly twice as many
/// samples as the input. The same function as `magpie-cli`'s WAV reader uses for 8 kHz audio.
fn upsample_2x(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len() * 2);
    for (i, &v) in x.iter().enumerate() {
        out.push(v);
        let next = x.get(i + 1).copied().unwrap_or(v);
        out.push(f32::midpoint(v, next));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Speaker turns (the logic of `magpie-cli`'s turns file, for Python objects)
// ---------------------------------------------------------------------------------------------

/// A speaker as given in a turn: a number or a name.
enum SpeakerKey {
    /// A non-negative integer.
    Id(u64),
    /// Any other label, such as `"agent"`.
    Name(String),
}

impl SpeakerKey {
    /// Reads a speaker from an `int` or a `str`.
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if obj.is_instance_of::<PyString>() {
            return Ok(SpeakerKey::Name(obj.extract::<String>()?));
        }
        obj.extract::<u64>().map(SpeakerKey::Id).map_err(|_| {
            PyTypeError::new_err("a turn's speaker must be a non-negative int or a str")
        })
    }

    /// The key as text (numbers in decimal).
    fn as_text(&self) -> String {
        match self {
            SpeakerKey::Id(n) => n.to_string(),
            SpeakerKey::Name(s) => s.clone(),
        }
    }
}

/// Engine speaker ids for a sequence of keys: the numbers themselves when every key is a
/// number that fits `u32`, otherwise one id per distinct key (compared as text) in order of
/// first appearance, from 0.
fn assign_ids(keys: &[SpeakerKey]) -> Vec<u32> {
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
#[derive(Debug, Clone, Copy)]
struct Segment {
    /// Start, seconds.
    start_s: f64,
    /// End, seconds.
    end_s: f64,
    /// Engine speaker id.
    speaker: u32,
}

/// A required number of a turn dict.
fn turn_field(d: &Bound<'_, PyDict>, key: &str, index: usize) -> PyResult<f64> {
    match d.get_item(key)? {
        Some(v) => v.extract::<f64>().map_err(|_| {
            PyTypeError::new_err(format!("turn {index}: {key:?} must be a number of seconds"))
        }),
        None => Err(PyValueError::new_err(format!(
            "turn {index}: missing {key:?}"
        ))),
    }
}

/// Parses speaker turns: an iterable of `(start_s, end_s, speaker)` tuples or of dicts with
/// `start`, `end` and an optional `speaker` (speaker 0 when missing), like the turns file of
/// `magpie-cli`. Speakers are ints or strs; see [`assign_ids`].
fn parse_turns(turns: &Bound<'_, PyAny>) -> PyResult<Vec<Segment>> {
    let mut spans: Vec<(f64, f64)> = Vec::new();
    let mut keys: Vec<SpeakerKey> = Vec::new();
    for (index, item) in turns.try_iter()?.enumerate() {
        let item = item?;
        let (start, end, key) = if let Ok(d) = item.cast::<PyDict>() {
            let key = match d.get_item("speaker")? {
                Some(v) => SpeakerKey::from_py(&v)?,
                None => SpeakerKey::Id(0),
            };
            (
                turn_field(d, "start", index)?,
                turn_field(d, "end", index)?,
                key,
            )
        } else {
            let (start, end, speaker): (f64, f64, Bound<'_, PyAny>) =
                item.extract().map_err(|_| {
                    PyTypeError::new_err(format!(
                        "turn {index}: expected a (start_s, end_s, speaker) tuple or a dict \
                         with start, end and speaker"
                    ))
                })?;
            (start, end, SpeakerKey::from_py(&speaker)?)
        };
        spans.push((start, end));
        keys.push(key);
    }
    let ids = assign_ids(&keys);
    Ok(spans
        .into_iter()
        .zip(ids)
        .map(|((start_s, end_s), speaker)| Segment {
            start_s,
            end_s,
            speaker,
        })
        .collect())
}

// ---------------------------------------------------------------------------------------------
// Driving the engine over a whole call (the logic of `magpie-cli`'s `run::drive`)
// ---------------------------------------------------------------------------------------------

/// A count as `f64` (exact below 2^53, far beyond any sample count here).
#[allow(
    clippy::cast_precision_loss,
    reason = "sample counts stay far below 2^53"
)]
fn count_f64(n: usize) -> f64 {
    n as f64
}

/// The sample index of a time, clamped to `0..=len` (NaN and negative times give 0).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is rounded, non-negative and below len, which fits usize"
)]
fn sample_index(t_s: f64, len: usize) -> usize {
    if t_s.is_nan() || t_s <= 0.0 {
        return 0;
    }
    let x = (t_s * f64::from(SAMPLE_RATE)).round();
    if x >= count_f64(len) { len } else { x as usize }
}

/// The time of a sample index in whole milliseconds.
fn index_ms(idx: usize) -> u64 {
    u64::try_from(idx / SAMPLES_PER_MS).unwrap_or(u64::MAX)
}

/// The duration of `n` samples in whole milliseconds.
fn span_ms(n: usize) -> u32 {
    u32::try_from(n / SAMPLES_PER_MS).unwrap_or(u32::MAX)
}

/// One segment covering the whole call, spoken by speaker 0.
fn whole_call(samples: &[f32]) -> Vec<Segment> {
    vec![Segment {
        start_s: 0.0,
        end_s: count_f64(samples.len()) / f64::from(SAMPLE_RATE),
        speaker: 0,
    }]
}

/// Feeds `samples` (16 kHz mono) to `engine`: every segment is pushed in 100 ms chunks as its
/// speaker, and the audio outside the segments (before, between and after them) is reported
/// as silence. Segments are taken in order of start; where two overlap, the later one starts
/// where the earlier one ended, so time always moves forward.
fn drive<F: FnMut(&Frame)>(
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

// ---------------------------------------------------------------------------------------------
// Output conversion (same keys as `magpie-cli analyze --json`)
// ---------------------------------------------------------------------------------------------

/// A frame as a dict: `t_ms`, `speaker`, `speech`, `stress`, `band`, `arousal`, `cues`,
/// `events`, `restricted_speech`, `fired`.
fn frame_dict<'py>(py: Python<'py>, f: &Frame) -> PyResult<Bound<'py, PyDict>> {
    let cues = PyDict::new(py);
    cues.set_item("pitch_dev_st", f.cues.pitch_dev_st)?;
    cues.set_item("pitch_range_dev_st", f.cues.pitch_range_dev_st)?;
    cues.set_item("alpha_dev_db", f.cues.alpha_dev_db)?;
    cues.set_item("loudness_dev_db", f.cues.loudness_dev_db)?;
    cues.set_item("cpps_dev_db", f.cues.cpps_dev_db)?;
    cues.set_item("voicing", f.cues.voicing)?;
    cues.set_item("pause_ratio", f.cues.pause_ratio)?;
    cues.set_item("rate_dev_z", f.cues.rate_dev_z)?;
    cues.set_item("syllable_hz", f.cues.syllable_hz)?;

    let events = PyDict::new(py);
    events.set_item("cry", f.events.cry)?;
    events.set_item("laugh", f.events.laugh)?;
    events.set_item("shout", f.events.shout)?;
    events.set_item("scream", f.events.scream)?;
    events.set_item("restricted", f.events.restricted)?;

    let d = PyDict::new(py);
    d.set_item("t_ms", f.t_ms)?;
    d.set_item("speaker", f.speaker)?;
    d.set_item("speech", f.speech)?;
    d.set_item("stress", f.stress)?;
    d.set_item("band", f.band.map(|(lo, hi)| [lo, hi]))?;
    d.set_item("arousal", f.arousal)?;
    d.set_item("cues", cues)?;
    d.set_item("events", events)?;
    d.set_item("restricted_speech", f.restricted_speech)?;
    d.set_item("fired", f.fired.clone())?;
    Ok(d)
}

/// Frames as a list of dicts.
fn frames_list<'py>(py: Python<'py>, frames: &[Frame]) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for f in frames {
        out.append(frame_dict(py, f)?)?;
    }
    Ok(out)
}

/// A call score as a dict, with the keys of the `call` object of `magpie-cli analyze --json`.
fn score_dict<'py>(py: Python<'py>, c: &CallScore) -> PyResult<Bound<'py, PyDict>> {
    let reasons = PyList::empty(py);
    for r in &c.reasons {
        let rd = PyDict::new(py);
        rd.set_item("text", &r.text)?;
        rd.set_item("t", r.t)?;
        reasons.append(rd)?;
    }
    let d = PyDict::new(py);
    d.set_item("score", (c.band != Band::NoSpeech).then_some(c.score))?;
    d.set_item("lo", c.lo)?;
    d.set_item("hi", c.hi)?;
    d.set_item("band", c.band.label())?;
    d.set_item("label", c.label())?;
    d.set_item("speaker", c.speaker)?;
    d.set_item("peak_at", c.peak_at)?;
    d.set_item("episodes", c.episodes.len())?;
    d.set_item(
        "confirmed_episodes",
        c.episodes.iter().filter(|e| e.confirmed).count(),
    )?;
    d.set_item("reasons", reasons)?;
    let alerts = PyList::empty(py);
    for a in &c.alerts {
        let ad = PyDict::new(py);
        ad.set_item("kind", a.kind.label())?;
        ad.set_item("t_start", a.t_start)?;
        ad.set_item("t_end", a.t_end)?;
        ad.set_item("confidence", a.confidence)?;
        alerts.append(ad)?;
    }
    d.set_item("alerts", alerts)?;
    d.set_item("crying_s", c.crying_s)?;
    d.set_item("yelling_s", c.yelling_s)?;
    d.set_item("screaming_s", c.screaming_s)?;
    d.set_item("restricted_s", c.restricted_s)?;
    d.set_item("low_arousal_s", c.low_arousal_s)?;
    d.set_item("low_arousal", c.low_arousal)?;
    d.set_item("seconds_high", c.seconds_high)?;
    d.set_item("speech_above_pct", c.speech_above_pct)?;
    d.set_item("end_level", c.end_level)?;
    let trajectory = match &c.trajectory {
        Some(t) => {
            let td = PyDict::new(py);
            td.set_item("start", t.start)?;
            td.set_item("end", t.end)?;
            td.set_item("change", t.change)?;
            td.set_item("direction", t.direction.label())?;
            Some(td)
        }
        None => None,
    };
    d.set_item("trajectory", trajectory)?;
    Ok(d)
}

// ---------------------------------------------------------------------------------------------
// Panic guard
// ---------------------------------------------------------------------------------------------

/// Runs `f`; a panic (a bug hit by unusual input) becomes a `RuntimeError` instead of pyo3's
/// `PanicException`, which `except Exception` does not catch. The release profile unwinds, so
/// the interpreter survives either way.
fn guarded<T>(what: &str, f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        Err(PyRuntimeError::new_err(format!(
            "internal error in magpie {what} ({msg})"
        )))
    })
}

// ---------------------------------------------------------------------------------------------
// Python API
// ---------------------------------------------------------------------------------------------

/// Streaming analysis of one call.
///
/// Push 16 kHz mono audio per speaker with its call time; every completed step (``step_ms``,
/// default 100 ms) of a speaker comes back as a dict. Deterministic: the same samples, times
/// and speaker ids always give the same output, however the samples are chunked.
///
/// The engine is thread-safe (calls are serialised by a lock) and releases the GIL while it
/// processes audio.
#[pyclass(name = "Engine", module = "magpie", frozen)]
struct PyEngine(Mutex<Engine>);

impl PyEngine {
    /// The engine; a panic in an earlier call poisons the lock, and the state is still usable.
    fn lock(&self) -> MutexGuard<'_, Engine> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[pymethods]
impl PyEngine {
    /// A new engine for one call; ``step_ms`` is the output step in milliseconds (default 100,
    /// clamped by the engine to 10 ms .. 10 s).
    #[new]
    #[pyo3(signature = (step_ms = 100))]
    fn new(step_ms: u32) -> Self {
        PyEngine(Mutex::new(Engine::new(EngineConfig { step_ms })))
    }

    /// Pushes 16 kHz mono samples spoken by ``speaker``, starting at ``t_ms`` milliseconds
    /// from the start of the call (time order per call). ``samples`` is a one-dimensional
    /// numpy array (any float dtype, cast to float32) or a sequence of floats, nominally
    /// -1 to 1. Returns one dict per step completed by this push (possibly none).
    #[pyo3(signature = (speaker, samples, t_ms))]
    fn push<'py>(
        &self,
        py: Python<'py>,
        speaker: u32,
        samples: &Bound<'py, PyAny>,
        t_ms: u64,
    ) -> PyResult<Bound<'py, PyList>> {
        let audio = samples_from(samples)?;
        let frames = py.detach(|| {
            guarded("push", || {
                let mut out: Vec<Frame> = Vec::new();
                self.lock()
                    .push(speaker, &audio, t_ms, |f| out.push(f.clone()));
                Ok(out)
            })
        })?;
        frames_list(py, &frames)
    }

    /// Marks ``ms`` milliseconds of silence for every speaker, starting at ``t_ms``: the
    /// trackers predict (their uncertainty grows) and nothing is scored.
    #[pyo3(signature = (t_ms, ms))]
    fn silence(&self, py: Python<'_>, t_ms: u64, ms: u32) -> PyResult<()> {
        py.detach(|| {
            guarded("silence", || {
                self.lock().silence(t_ms, ms);
                Ok(())
            })
        })
    }

    /// The call score so far (callable at any time): a vocal distress level, not a risk
    /// assessment. A dict with the keys of the ``call`` object of ``magpie-cli analyze
    /// --json``: ``score`` (None when nobody spoke), ``lo``, ``hi``, ``band``, ``label``,
    /// ``speaker``, ``peak_at``, ``episodes``, ``confirmed_episodes``, ``reasons``,
    /// ``alerts``, ``crying_s``, ``yelling_s``, ``screaming_s``, ``restricted_s``,
    /// ``low_arousal_s``, ``low_arousal``, ``seconds_high``, ``speech_above_pct``,
    /// ``end_level``, ``trajectory``.
    fn call_score<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let score = py.detach(|| guarded("call_score", || Ok(self.lock().call_score())))?;
        score_dict(py, &score)
    }
}

/// Analyses a whole call at once and returns ``{"frames": [...], "call": {...}}``.
///
/// ``samples`` is mono audio (a one-dimensional numpy array or a sequence of floats) at
/// ``sample_rate`` 16000 or 8000 Hz; 8 kHz audio is upsampled to 16 kHz by linear
/// interpolation, like ``magpie-cli``. ``turns`` gives who speaks when: an iterable of
/// ``(start_s, end_s, speaker)`` tuples or of dicts with ``start``, ``end`` and ``speaker``
/// (ints, or strs that are numbered in order of first appearance). Without turns the whole
/// call is speaker 0. Audio outside the turns is treated as silence. The audio is fed to an
/// ``Engine`` in 100 ms chunks, so the result equals the JSON output of
/// ``magpie-cli analyze --json`` for the same audio and turns.
#[pyfunction]
#[pyo3(signature = (samples, sample_rate = 16_000, turns = None))]
fn analyze<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    sample_rate: u32,
    turns: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if sample_rate != SAMPLE_RATE && sample_rate != PHONE_RATE {
        return Err(PyValueError::new_err(format!(
            "unsupported sample rate {sample_rate} Hz: use 16000 or 8000 Hz (resample first)"
        )));
    }
    let raw = samples_from(samples)?;
    let segments = turns.map(parse_turns).transpose()?;
    let (frames, score) = py.detach(move || {
        guarded("analyze", || {
            let audio = if sample_rate == PHONE_RATE {
                upsample_2x(&raw)
            } else {
                raw
            };
            let segments = segments.unwrap_or_else(|| whole_call(&audio));
            let mut engine = Engine::new(EngineConfig::default());
            let mut frames: Vec<Frame> = Vec::new();
            drive(&mut engine, &audio, &segments, |f| frames.push(f.clone()));
            let end_ms = u64::try_from(audio.len()).unwrap_or(u64::MAX) / 16;
            let score = engine.call_score_at(end_ms);
            Ok((frames, score))
        })
    })?;
    let out = PyDict::new(py);
    out.set_item("frames", frames_list(py, &frames)?)?;
    out.set_item("call", score_dict(py, &score)?)?;
    Ok(out)
}

/// magpie: deterministic vocal affect from speech (native module; import ``magpie``).
#[pymodule]
#[pyo3(name = "_magpie")]
fn magpie_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_function(wrap_pyfunction!(analyze, m)?)?;
    m.add("SAMPLE_RATE", SAMPLE_RATE)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
