//! `magpie-cli calib peaks`: every step of every labelled turn with what produced its stress.
//!
//! The engine runs on each call of the eval2 set (and of the staged calls) with the labelled
//! turns as speakers and the step trace on ([`magpie::engine::trace`]). For every turn one
//! JSON line is written: the turn (call, source, speaker, role, emotion, class, expected
//! stress, the gap since this speaker was last heard), the step holding its highest tracked
//! stress, and every step of the turn's window (the window of the false-peak metric, frames
//! ending in `(start, end + 0.2]`): speech share of the step and of the last second, voiced
//! share of the last second, the rule inputs, the fuzzy stress before the tracker, the
//! degrees, the constrained degree, the rules that fired with their strengths, the tracked
//! stress before and after, the tracker variance and the measurement weight. The causes of
//! calm-turn peaks are then tabulated offline from these lines.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

use magpie::engine::{Engine, EngineConfig, trace};
use serde_json::{Value, json};

use crate::eval::{self, Resolution, TurnClass};
use crate::phone::PhoneProfile;
use crate::run::{Segment, drive};

fn round(x: f32, k: f32) -> Value {
    if x.is_finite() {
        json!((x * k).round() / k)
    } else {
        Value::Null
    }
}

fn opt(x: Option<f32>) -> Value {
    x.map_or(Value::Null, |v| round(v, 1000.0))
}

fn step_json(s: &trace::StepTrace) -> Value {
    json!({
        "t": crate::ms_to_s(s.t_ms),
        "sc": s.scored,
        "sp": round(s.speech, 100.0),
        "bs": round(s.block_speech, 100.0),
        "bv": round(s.block_voiced, 100.0),
        "in": s.inputs.iter().map(|v| opt(*v)).collect::<Vec<_>>(),
        "raw": opt(s.raw),
        "deg": s.degrees.iter().map(|v| round(*v, 1000.0)).collect::<Vec<_>>(),
        "c": round(s.constrained, 1000.0),
        "fired": s.fired.iter().map(|(n, v)| json!([n, v])).collect::<Vec<_>>(),
        "b": opt(s.before),
        "vb": round(s.var_before, 10.0),
        "dt": (s.dt * 1000.0).round() / 1000.0,
        "w": round(s.weight, 100.0),
        "a": opt(s.after),
    })
}

/// Runs one call and writes one line per turn.
fn call_lines(
    set: &str,
    name: &str,
    label: &eval::Label,
    audio: &crate::wav::Audio,
    out: &mut String,
) {
    let ids = eval::label_speaker_ids(label);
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
    let mut engine = Engine::new(EngineConfig::default());
    trace::start();
    drive(&mut engine, &audio.samples, &segments, |_| {});
    let steps = trace::take();
    trace::stop();
    let mut last_end: Vec<(u32, f64)> = Vec::new();
    for (i, (t, &id)) in label.turns.iter().zip(&ids).enumerate() {
        let window: Vec<&trace::StepTrace> = steps
            .iter()
            .filter(|s| {
                let ts = crate::ms_to_s(s.t_ms);
                s.speaker == id && ts > t.start && ts <= t.end + eval::TURN_TAIL_S
            })
            .collect();
        let peak = window
            .iter()
            .filter(|s| s.scored)
            .filter_map(|s| s.after.map(|a| (crate::ms_to_s(s.t_ms), a)))
            .reduce(|a, b| if b.1 > a.1 { b } else { a });
        let prev = last_end.iter().find(|(s, _)| *s == id).map(|(_, e)| *e);
        let class = eval::classify(t.emotion.as_deref(), t.intensity.as_deref());
        let line = json!({
            "set": set,
            "call": name,
            "source": label.source,
            "turn": i,
            "speaker": id,
            "role": t.role,
            "emotion": t.emotion,
            "intensity": t.intensity,
            "class": match class {
                TurnClass::Calm => "calm",
                TurnClass::Strong => "strong",
                TurnClass::Other => "other",
            },
            "expected": t.expected_stress,
            "start": t.start,
            "end": t.end,
            "gap": prev.map(|e| t.start - e),
            "peak_t": peak.map(|p| p.0),
            "peak": peak.map(|p| round(p.1, 100.0)),
            "steps": window.iter().map(|s| step_json(s)).collect::<Vec<_>>(),
        });
        let _ = writeln!(out, "{line}");
        match last_end.iter_mut().find(|(s, _)| *s == id) {
            Some(slot) => slot.1 = t.end,
            None => last_end.push((id, t.end)),
        }
    }
}

fn run_set(
    set: &str,
    labels: &Path,
    audio_dir: &Path,
    phone: &PhoneProfile,
    file: &mut std::fs::File,
) -> Result<usize, String> {
    let files =
        eval::label_files(labels).map_err(|e| format!("cannot list {}: {e}", labels.display()))?;
    let mut n = 0;
    for (name, path) in files {
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let label = eval::parse_label(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let resolution = eval::resolve_audio(audio_dir, None, &name)
            .map_err(|e| format!("cannot list {}: {e}", audio_dir.display()))?;
        let Resolution::Ready(wav_path) = resolution else {
            println!("{name}: skipped (no WAV)");
            continue;
        };
        let audio =
            crate::wav::read_wav(&wav_path).map_err(|e| format!("{}: {e}", wav_path.display()))?;
        let audio = phone.apply_audio(audio);
        let mut out = String::new();
        call_lines(set, &name, &label, &audio, &mut out);
        file.write_all(out.as_bytes())
            .map_err(|e| format!("cannot write: {e}"))?;
        n += 1;
    }
    Ok(n)
}

/// Runs `calib peaks`.
pub fn run(
    set: &Path,
    staged: Option<(&Path, &Path)>,
    phone: &PhoneProfile,
    out: &Path,
) -> Result<(), String> {
    let mut file = std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let calls_dir = eval::eval2_calls_dir(set);
    let n = run_set("eval2", &calls_dir, &calls_dir, phone, &mut file)?;
    println!("eval2: {n} calls");
    if let Some((labels, audio)) = staged {
        let n = run_set("staged", labels, audio, phone, &mut file)?;
        println!("staged: {n} calls");
    }
    println!("written to {}", out.display());
    Ok(())
}
