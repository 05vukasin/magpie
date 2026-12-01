//! Evaluation and calibration of the vocal event detectors on clip corpora
//! (`magpie-cli calib events-dump | events-eval | events-why | events-fit`, built with the
//! `calib` feature).
//!
//! The clip list is a CSV manifest written by `train/build_events.py`: one row per clip with
//! its classes, its split (`fit`, `heldout` or `extra`), a group (uploader or speaker) and an
//! optional lead-in of the same speaker's ordinary speech. Each clip becomes a one-speaker
//! call: the lead-in clips (when there are any) with [`GAP_S`] of silence after each, then the
//! clip. Everything is resampled to 16 kHz, optionally passed through the simulated telephone
//! channel ([`crate::phone`]) and run through the streaming engine. Only the clip itself (the
//! **target**) is scored; the lead-in only lets the baselines warm up on the speaker's usual
//! voice. Without a lead-in the clip is a **cold start**: the baseline warms up on the clip
//! itself after 1 s of voiced frames.
//!
//! `events-dump` stores, per clip, the engine's event scores per step over the target and the
//! [`EventInput`] of every 10 ms frame of the whole call (recorded by `magpie::events::trace`).
//! `events-eval` reports the metrics of the engine's own scores, or of a **replay** of the
//! detectors on the recorded inputs with other settings; `events-fit` searches the settings on
//! the FIT clips by replay. A replay is exact as long as the events do not change the
//! baseline: the engine freezes the baseline while an event is active, so a replay with new
//! settings drifts a little from a full engine run, and every kept change is confirmed with
//! one.
//!
//! # Metrics
//!
//! A detector **fires** on a clip when its score goes above 0.5 at any step of the target.
//! For each detector and its positive classes ([`positives`]):
//!
//! - **recall**: the share of positive clips on which it fires;
//! - **specificity**: the share of negative clips on which it stays quiet, where the negatives
//!   ([`negatives`]) are the speech clips and the clips of unrelated classes (a shout is not a
//!   negative for the scream detector, nor the reverse);
//! - **balanced accuracy**: the mean of the two;
//! - **false alarms per minute** of speech on the speech negatives (onsets, rising through
//!   0.5, over the minutes of non-pause frames of the targets).
//!
//! The confusion table gives, for every class, the share of its clips on which each detector
//! fires.

// Statistics over counts and indices: the casts are the arithmetic.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use magpie::engine::{Engine, EngineConfig};
use magpie::events::{EventConfig, EventDetector, EventInput, EventScores, trace};
use magpie::modulation::ModFeatures;

use crate::phone::PhoneProfile;
use crate::run::{Segment, drive};
use crate::wav::{self, TARGET_RATE};

/// Silence after each lead-in clip, seconds.
pub const GAP_S: f64 = 0.3;
/// A score above this is an active event.
pub const ON: f32 = 0.5;
/// Frames per engine step (100 ms).
pub const STEP_FRAMES: usize = 10;
/// Detectors, in the order of [`EventScores`] as read by [`scores_array`].
pub const DETECTORS: [&str; 5] = ["cry", "laugh", "shout", "scream", "restricted"];
/// Classes of the speech negatives (false alarms per minute).
pub const SPEECH: [&str; 3] = ["speech", "berst-speak", "th-neutral"];
/// Acted emotional speech: a speech negative of every detector but shouting (acted anger is
/// often shouted).
pub const ACTED: &str = "acted";

/// Whether a clip counts as speech (false alarms per minute) for a detector.
pub fn is_speech_for(row: &ClipRow, det: usize) -> bool {
    has_any(row, &SPEECH) || (det != 2 && row.classes.iter().any(|c| c == ACTED))
}
/// Number of `f32` values per recorded frame.
pub const REC_LEN: usize = 27;
/// File magic of a dump.
const MAGIC: &[u8; 8] = b"MGEVDMP2";
/// The `f32` that stands for `None` in a dump (a NaN with a payload no arithmetic produces).
const NONE_BITS: u32 = 0x7fc0_dead;

/// The positive classes of a detector.
pub fn positives(det: usize) -> &'static [&'static str] {
    match det {
        0 => &["cry"],
        1 => &["laugh"],
        2 => &["shout", "berst-shout"],
        3 => &["scream"],
        _ => &["whisper", "th-whisper"],
    }
}

/// The negative classes of a detector (besides the speech negatives).
pub fn negatives(det: usize) -> &'static [&'static str] {
    match det {
        0 => &[
            "laugh",
            "shout",
            "scream",
            "whisper",
            "other",
            "berst-shout",
        ],
        1 => &["cry", "shout", "scream", "whisper", "other", "berst-shout"],
        2 | 3 => &["cry", "laugh", "whisper", "other"],
        _ => &["cry", "laugh", "shout", "scream", "berst-shout"],
    }
}

/// The five scores in the order of [`DETECTORS`].
pub fn scores_array(e: &EventScores) -> [f32; 5] {
    [e.cry, e.laugh, e.shout, e.scream, e.restricted]
}

// ------------------------------------------------------------------------------------------
// Manifest
// ------------------------------------------------------------------------------------------

/// One row of the manifest.
#[derive(Debug, Clone, Default)]
pub struct ClipRow {
    /// Clip id.
    pub id: String,
    /// Corpus name.
    pub corpus: String,
    /// `fit`, `heldout` or `extra`.
    pub split: String,
    /// Uploader or speaker.
    pub group: String,
    /// Classes of the clip.
    pub classes: Vec<String>,
    /// Path of the clip.
    pub path: PathBuf,
    /// Paths of the lead-in clips.
    pub lead: Vec<PathBuf>,
    /// Sentence or script id (pairs styles of the same sentence).
    pub sentence: String,
}

/// Splits one CSV line (RFC 4180 quoting, no embedded newlines).
pub fn csv_fields(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            ('"', _) => quoted = !quoted,
            (',', false) => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// Reads the manifest written by `train/build_events.py`.
pub fn read_manifest(path: &Path) -> Result<Vec<ClipRow>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = text.lines();
    let header = csv_fields(lines.next().unwrap_or_default());
    let col = |name: &str| {
        header
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| format!("{}: no column {name}", path.display()))
    };
    let (id, corpus, split, group) = (col("id")?, col("corpus")?, col("split")?, col("group")?);
    let (classes, file, lead, sentence) = (
        col("classes")?,
        col("path")?,
        col("lead")?,
        col("sentence")?,
    );
    let split_list = |s: &str| -> Vec<String> {
        s.split('|')
            .filter(|x| !x.is_empty())
            .map(str::to_string)
            .collect()
    };
    let mut rows = Vec::new();
    for line in lines.filter(|l| !l.is_empty()) {
        let f = csv_fields(line);
        let get = |i: usize| f.get(i).cloned().unwrap_or_default();
        rows.push(ClipRow {
            id: get(id),
            corpus: get(corpus),
            split: get(split),
            group: get(group),
            classes: split_list(&get(classes)),
            path: PathBuf::from(get(file)),
            lead: split_list(&get(lead))
                .into_iter()
                .map(PathBuf::from)
                .collect(),
            sentence: get(sentence),
        });
    }
    Ok(rows)
}

// ------------------------------------------------------------------------------------------
// Dump
// ------------------------------------------------------------------------------------------

/// The engine's output for one step of the target.
#[derive(Debug, Clone, Copy, Default)]
pub struct StepOut {
    /// Event scores (step maxima) in the order of [`DETECTORS`].
    pub events: [f32; 5],
    /// Stress, NaN when not read.
    pub stress: f32,
    /// Arousal 0 to 1, NaN when not read.
    pub arousal: f32,
    /// Low vocal arousal 0 to 1, NaN when not reported.
    pub low_arousal: f32,
}

/// One clip of a dump.
#[derive(Debug, Clone, Default)]
pub struct ClipDump {
    /// The manifest row (paths are not stored in the dump).
    pub row: ClipRow,
    /// Index of the first frame of the target.
    pub target_frame: u32,
    /// Engine steps of the target.
    pub steps: Vec<StepOut>,
    /// Recorded inputs of every frame of the call ([`encode`]).
    pub frames: Vec<[f32; REC_LEN]>,
}

fn opt(x: Option<f32>) -> f32 {
    x.unwrap_or(f32::from_bits(NONE_BITS))
}

fn unopt(x: f32) -> Option<f32> {
    (x.to_bits() != NONE_BITS).then_some(x)
}

fn flag(b: bool) -> f32 {
    if b { 1.0 } else { 0.0 }
}

/// An [`EventInput`] as a flat record of `f32` values.
pub fn encode(x: &EventInput) -> [f32; REC_LEN] {
    let m = x.modf.unwrap_or_default();
    [
        flag(x.voiced),
        flag(x.pause),
        x.db,
        x.voicing_p,
        opt(x.f0_st),
        x.hf_ratio,
        x.flatness,
        flag(x.has_cpps),
        flag(x.warm),
        opt(x.level),
        opt(x.cpps_z),
        opt(x.f0_dev),
        opt(x.alpha_dev),
        opt(x.hammarberg_dev),
        opt(x.f0_base),
        flag(x.modf.is_some()),
        m.roughness,
        m.roughness_db,
        opt(m.syll_hz),
        m.syll_strength,
        opt(m.syll_regularity),
        opt(m.breath_hz),
        m.breath_strength,
        f32::from(m.bursts_4s),
        m.burst_mean_ms,
        x.er,
        x.cpps_all,
    ]
}

/// The [`EventInput`] of a flat record (the inverse of [`encode`]).
pub fn decode(r: &[f32; REC_LEN]) -> EventInput {
    let modf = (r[15] > 0.5).then(|| ModFeatures {
        roughness: r[16],
        roughness_db: r[17],
        syll_hz: unopt(r[18]),
        syll_strength: r[19],
        syll_regularity: unopt(r[20]),
        breath_hz: unopt(r[21]),
        breath_strength: r[22],
        bursts_4s: r[23] as u8,
        burst_mean_ms: r[24],
        ..ModFeatures::default()
    });
    EventInput {
        voiced: r[0] > 0.5,
        pause: r[1] > 0.5,
        db: r[2],
        voicing_p: r[3],
        f0_st: unopt(r[4]),
        hf_ratio: r[5],
        er: r[25],
        flatness: r[6],
        has_cpps: r[7] > 0.5,
        cpps_all: r[26],
        warm: r[8] > 0.5,
        level: unopt(r[9]),
        cpps_z: unopt(r[10]),
        f0_dev: unopt(r[11]),
        alpha_dev: unopt(r[12]),
        hammarberg_dev: unopt(r[13]),
        f0_base: unopt(r[14]),
        modf,
    }
}

/// The call of one clip: lead-in clips with [`GAP_S`] after each, then the clip, at 16 kHz.
/// Returns the samples and the start of the target in samples.
pub fn build_call(row: &ClipRow) -> Result<(Vec<f32>, usize), String> {
    let gap = (GAP_S * f64::from(TARGET_RATE)).round() as usize;
    let mut samples = Vec::new();
    for p in &row.lead {
        let a = wav::read_wav(p).map_err(|e| format!("{}: {e}", p.display()))?;
        samples.extend_from_slice(&a.samples);
        samples.resize(samples.len() + gap, 0.0);
    }
    let start = samples.len();
    let a = wav::read_wav(&row.path).map_err(|e| format!("{}: {e}", row.path.display()))?;
    samples.extend_from_slice(&a.samples);
    Ok((samples, start))
}

fn nan_or(x: Option<f32>) -> f32 {
    x.unwrap_or(f32::NAN)
}

/// Runs one clip through the channel and the engine with the event trace on.
pub fn dump_clip(row: &ClipRow, phone: &PhoneProfile) -> Result<ClipDump, String> {
    let (samples, start) = build_call(row)?;
    let samples = if phone.is_none() {
        samples
    } else {
        phone.apply(&samples)
    };
    let start_ms = (start as u64 * 1000) / u64::from(TARGET_RATE);
    let segments = [Segment {
        start_s: 0.0,
        end_s: samples.len() as f64 / f64::from(TARGET_RATE),
        speaker: 0,
    }];
    let mut engine = Engine::new(EngineConfig::default());
    let mut steps = Vec::new();
    trace::start();
    drive(&mut engine, &samples, &segments, |f| {
        if f.t_ms > start_ms {
            steps.push(StepOut {
                events: scores_array(&f.events),
                stress: nan_or(f.stress),
                arousal: nan_or(f.arousal),
                low_arousal: nan_or(f.low_arousal),
            });
        }
    });
    let frames: Vec<[f32; REC_LEN]> = trace::take().iter().map(encode).collect();
    trace::stop();
    Ok(ClipDump {
        row: ClipRow {
            path: PathBuf::new(),
            lead: Vec::new(),
            ..row.clone()
        },
        target_frame: start_ms.div_ceil(10) as u32,
        steps,
        frames,
    })
}

fn put_str(w: &mut impl Write, s: &str) -> std::io::Result<()> {
    w.write_all(&(s.len() as u32).to_le_bytes())?;
    w.write_all(s.as_bytes())
}

fn put_f32s(w: &mut impl Write, v: &[f32]) -> std::io::Result<()> {
    for x in v {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

/// Writes clips to a dump file.
pub fn write_dump(path: &Path, phone: &str, clips: &[ClipDump]) -> std::io::Result<()> {
    let mut w = BufWriter::new(std::fs::File::create(path)?);
    w.write_all(MAGIC)?;
    put_str(&mut w, phone)?;
    w.write_all(&(clips.len() as u32).to_le_bytes())?;
    for c in clips {
        let r = &c.row;
        for s in [
            &r.id,
            &r.corpus,
            &r.split,
            &r.group,
            &r.classes.join("|"),
            &r.sentence,
        ] {
            put_str(&mut w, s)?;
        }
        w.write_all(&c.target_frame.to_le_bytes())?;
        w.write_all(&(c.steps.len() as u32).to_le_bytes())?;
        for s in &c.steps {
            put_f32s(&mut w, &s.events)?;
            put_f32s(&mut w, &[s.stress, s.arousal, s.low_arousal])?;
        }
        w.write_all(&(c.frames.len() as u32).to_le_bytes())?;
        for f in &c.frames {
            put_f32s(&mut w, f)?;
        }
    }
    w.flush()
}

fn get_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn get_f32(r: &mut impl Read) -> std::io::Result<f32> {
    Ok(f32::from_bits(get_u32(r)?))
}

fn get_str(r: &mut impl Read) -> std::io::Result<String> {
    let n = get_u32(r)? as usize;
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(std::io::Error::other)
}

/// Reads a dump; `keep` selects the clips to load (by split), the others are skipped.
pub fn read_dump(
    path: &Path,
    keep: &dyn Fn(&str) -> bool,
) -> Result<(String, Vec<ClipDump>), String> {
    // `a.dump+b.dump`: several dumps of the same channel, merged.
    let text = path.to_string_lossy();
    if text.contains('+') {
        let mut phone = String::new();
        let mut all = Vec::new();
        for part in text.split('+') {
            let (p, clips) = read_dump(Path::new(part), keep)?;
            if phone.is_empty() {
                phone = p;
            }
            all.extend(clips);
        }
        return Ok((phone, all));
    }
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut r = BufReader::new(std::fs::File::open(path).map_err(err)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(err)?;
    if &magic != MAGIC {
        return Err(format!("{}: not an event dump", path.display()));
    }
    let phone = get_str(&mut r).map_err(err)?;
    let n = get_u32(&mut r).map_err(err)?;
    let mut clips = Vec::new();
    for _ in 0..n {
        let mut s = Vec::new();
        for _ in 0..6 {
            s.push(get_str(&mut r).map_err(err)?);
        }
        let row = ClipRow {
            id: s[0].clone(),
            corpus: s[1].clone(),
            split: s[2].clone(),
            group: s[3].clone(),
            classes: s[4].split('|').map(str::to_string).collect(),
            sentence: s[5].clone(),
            ..ClipRow::default()
        };
        let target_frame = get_u32(&mut r).map_err(err)?;
        let n_steps = get_u32(&mut r).map_err(err)? as usize;
        let mut steps = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            let mut v = [0f32; 8];
            for x in &mut v {
                *x = get_f32(&mut r).map_err(err)?;
            }
            steps.push(StepOut {
                events: [v[0], v[1], v[2], v[3], v[4]],
                stress: v[5],
                arousal: v[6],
                low_arousal: v[7],
            });
        }
        let n_frames = get_u32(&mut r).map_err(err)? as usize;
        let wanted = keep(&row.split);
        let mut frames = Vec::with_capacity(if wanted { n_frames } else { 0 });
        let mut buf = vec![0u8; REC_LEN * 4];
        for _ in 0..n_frames {
            r.read_exact(&mut buf).map_err(err)?;
            if wanted {
                let mut f = [0f32; REC_LEN];
                for (k, x) in f.iter_mut().enumerate() {
                    *x = f32::from_le_bytes([
                        buf[4 * k],
                        buf[4 * k + 1],
                        buf[4 * k + 2],
                        buf[4 * k + 3],
                    ]);
                }
                frames.push(f);
            }
        }
        if wanted {
            clips.push(ClipDump {
                row,
                target_frame,
                steps,
                frames,
            });
        }
    }
    Ok((phone, clips))
}

/// Runs `f` on every item with `threads` worker threads; results keep the input order.
pub fn par_map<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<R>>> = Mutex::new((0..items.len()).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    let r = f(item);
                    if let Ok(mut o) = out.lock() {
                        o[i] = Some(r);
                    }
                }
            });
        }
    });
    out.into_inner()
        .unwrap_or_default()
        .into_iter()
        .flatten()
        .collect()
}

/// `events-dump`: runs every selected manifest row and writes the dump.
pub fn run_dump(
    manifest: &Path,
    phone: &PhoneProfile,
    out: &Path,
    threads: usize,
    only: Option<&str>,
) -> Result<(), String> {
    let rows: Vec<ClipRow> = read_manifest(manifest)?
        .into_iter()
        .filter(|r| {
            only.is_none_or(|o| r.corpus == o || r.split == o || r.classes.iter().any(|c| c == o))
        })
        .collect();
    let t0 = std::time::Instant::now();
    let done = AtomicUsize::new(0);
    let results = par_map(&rows, threads, |r| {
        let d = dump_clip(r, phone);
        let k = done.fetch_add(1, Ordering::Relaxed) + 1;
        if k.is_multiple_of(500) {
            eprintln!(
                "{k} / {} clips, {:.0} s",
                rows.len(),
                t0.elapsed().as_secs_f64()
            );
        }
        d
    });
    let mut clips = Vec::new();
    for (r, d) in rows.iter().zip(results) {
        match d {
            Ok(c) => clips.push(c),
            Err(e) => eprintln!("skipped {}: {e}", r.id),
        }
    }
    write_dump(out, &phone.describe(), &clips).map_err(|e| format!("{}: {e}", out.display()))?;
    let frames: usize = clips.iter().map(|c| c.frames.len()).sum();
    println!(
        "{} clips, {} frames ({:.1} h of calls), {:.0} s, written to {}",
        clips.len(),
        frames,
        frames as f64 / 360_000.0,
        t0.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

// ------------------------------------------------------------------------------------------
// Replay and summaries
// ------------------------------------------------------------------------------------------

/// What the metrics need from one clip.
#[derive(Debug, Clone, Copy, Default)]
pub struct ClipSummary {
    /// Largest score of each detector over the target.
    pub max: [f32; 5],
    /// Onsets (rising through 0.5) of each detector over the target.
    pub onsets: [u32; 5],
    /// Minutes of non-pause frames in the target.
    pub speech_min: f64,
    /// Mean stress over the read steps of the target (NaN when none).
    pub stress: f64,
    /// Mean arousal over the read steps of the target (NaN when none).
    pub arousal: f64,
    /// Share of the reported steps with low arousal above 0.5 (NaN when none).
    pub low_arousal: f64,
}

fn speech_minutes(c: &ClipDump) -> f64 {
    let n = c
        .frames
        .iter()
        .skip(c.target_frame as usize)
        .filter(|f| f[1] < 0.5)
        .count();
    n as f64 / 6000.0
}

fn mean_finite(v: impl Iterator<Item = f32>) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for x in v.filter(|x| x.is_finite()) {
        s += f64::from(x);
        n += 1;
    }
    if n == 0 { f64::NAN } else { s / n as f64 }
}

/// Max and onsets of a sequence of per-step scores.
fn reduce(steps: impl Iterator<Item = [f32; 5]>) -> ([f32; 5], [u32; 5]) {
    let mut max = [0f32; 5];
    let mut onsets = [0u32; 5];
    let mut prev = [false; 5];
    for s in steps {
        for d in 0..5 {
            max[d] = max[d].max(s[d]);
            let on = s[d] > ON;
            if on && !prev[d] {
                onsets[d] += 1;
            }
            prev[d] = on;
        }
    }
    (max, onsets)
}

/// The summary of the engine's own scores.
pub fn engine_summary(c: &ClipDump) -> ClipSummary {
    let (max, onsets) = reduce(c.steps.iter().map(|s| s.events));
    let la: Vec<f32> = c
        .steps
        .iter()
        .map(|s| s.low_arousal)
        .filter(|x| x.is_finite())
        .collect();
    ClipSummary {
        max,
        onsets,
        speech_min: speech_minutes(c),
        stress: mean_finite(c.steps.iter().map(|s| s.stress)),
        arousal: mean_finite(c.steps.iter().map(|s| s.arousal)),
        low_arousal: if la.is_empty() {
            f64::NAN
        } else {
            la.iter().filter(|&&x| x > ON).count() as f64 / la.len() as f64
        },
    }
}

/// The summary of a replay of the detectors with `cfg` on the recorded inputs (scores
/// reduced to the step maxima of [`STEP_FRAMES`] frames, as the engine reports them).
pub fn replay_summary(c: &ClipDump, cfg: EventConfig) -> ClipSummary {
    let mut det = EventDetector::new(cfg);
    let mut blocks = Vec::with_capacity(c.frames.len() / STEP_FRAMES + 1);
    let mut cur = [0f32; 5];
    let start = c.target_frame as usize;
    for (k, f) in c.frames.iter().enumerate() {
        let s = scores_array(&det.push_input(&decode(f)));
        if k >= start {
            for d in 0..5 {
                cur[d] = cur[d].max(s[d]);
            }
        }
        if (k + 1) % STEP_FRAMES == 0 {
            if k >= start {
                blocks.push(cur);
            }
            cur = [0.0; 5];
        }
    }
    if !c.frames.len().is_multiple_of(STEP_FRAMES) {
        blocks.push(cur);
    }
    let (max, onsets) = reduce(blocks.into_iter());
    ClipSummary {
        max,
        onsets,
        speech_min: speech_minutes(c),
        ..engine_summary(c)
    }
}

// ------------------------------------------------------------------------------------------
// Metrics
// ------------------------------------------------------------------------------------------

/// Metrics of one detector on a set of clips.
#[derive(Debug, Clone, Copy, Default)]
pub struct DetMetrics {
    /// Positive clips.
    pub pos: usize,
    /// Positive clips on which the detector fired.
    pub hits: usize,
    /// Negative clips.
    pub neg: usize,
    /// Negative clips on which it fired.
    pub false_clips: usize,
    /// Onsets on the speech negatives.
    pub speech_onsets: u32,
    /// Minutes of speech of the speech negatives.
    pub speech_min: f64,
    /// Area under the ROC curve of the clip maxima, positives against negatives.
    pub auc: f64,
}

impl DetMetrics {
    /// Share of positive clips caught.
    pub fn recall(&self) -> f64 {
        self.hits as f64 / self.pos.max(1) as f64
    }

    /// Share of negative clips left quiet.
    pub fn specificity(&self) -> f64 {
        1.0 - self.false_clips as f64 / self.neg.max(1) as f64
    }

    /// Mean of recall and specificity.
    pub fn balanced(&self) -> f64 {
        f64::midpoint(self.recall(), self.specificity())
    }

    /// Onsets per minute of speech on the speech negatives.
    pub fn fa_per_min(&self) -> f64 {
        f64::from(self.speech_onsets) / self.speech_min.max(1e-9)
    }
}

fn has_any(row: &ClipRow, set: &[&str]) -> bool {
    row.classes.iter().any(|c| set.contains(&c.as_str()))
}

/// Metrics of every detector over the given clips and their summaries.
pub fn det_metrics(clips: &[&ClipDump], sums: &[ClipSummary]) -> [DetMetrics; 5] {
    let mut out = [DetMetrics::default(); 5];
    let mut pos_max: [Vec<f32>; 5] = Default::default();
    let mut neg_max: [Vec<f32>; 5] = Default::default();
    for (c, s) in clips.iter().zip(sums) {
        for (d, m) in out.iter_mut().enumerate() {
            let speech = is_speech_for(&c.row, d);
            let fired = s.max[d] > ON;
            if has_any(&c.row, positives(d)) {
                m.pos += 1;
                m.hits += usize::from(fired);
                pos_max[d].push(s.max[d]);
            } else if speech
                || c.row
                    .classes
                    .iter()
                    .all(|k| negatives(d).contains(&k.as_str()))
            {
                m.neg += 1;
                m.false_clips += usize::from(fired);
                neg_max[d].push(s.max[d]);
            }
            if speech {
                m.speech_onsets += s.onsets[d];
                m.speech_min += s.speech_min;
            }
        }
    }
    for d in 0..5 {
        out[d].auc = auc(&mut neg_max[d], &pos_max[d]);
    }
    out
}

/// Area under the ROC curve: the chance that a positive scores above a negative (ties half).
pub fn auc(neg: &mut [f32], pos: &[f32]) -> f64 {
    if neg.is_empty() || pos.is_empty() {
        return 0.5;
    }
    neg.sort_by(f32::total_cmp);
    let mut sum = 0.0;
    for &p in pos {
        let below = neg.partition_point(|&x| x < p);
        let equal = neg[below..].partition_point(|&x| x <= p);
        sum += below as f64 + 0.5 * equal as f64;
    }
    sum / (neg.len() as f64 * pos.len() as f64)
}

/// The objective of the search for one detector: balanced accuracy, plus a quarter of the
/// area under the ROC curve of the clip maxima (a smooth term that lets the search move while
/// no clip passes 0.5 yet), minus a penalty when the false alarms on speech pass `ceiling`
/// per minute.
pub fn objective(m: &DetMetrics, ceiling: f64) -> f64 {
    m.balanced() + 0.25 * m.auc - 2.0 * (m.fa_per_min() - ceiling).max(0.0)
}

/// The confusion table: per class, clips and the share on which each detector fires.
pub fn confusion(clips: &[&ClipDump], sums: &[ClipSummary]) -> String {
    let mut by: BTreeMap<String, (usize, [usize; 5])> = BTreeMap::new();
    for (c, s) in clips.iter().zip(sums) {
        for k in &c.row.classes {
            let e = by.entry(format!("{}/{k}", c.row.corpus)).or_default();
            e.0 += 1;
            for d in 0..5 {
                e.1[d] += usize::from(s.max[d] > ON);
            }
        }
    }
    let mut t = format!("{:<22} {:>5}", "class (fires > 0.5)", "clips");
    for d in DETECTORS {
        let _ = write!(t, " {d:>10}");
    }
    t.push('\n');
    for (k, (n, f)) in &by {
        let _ = write!(t, "{k:<22} {n:>5}");
        for x in f {
            let _ = write!(t, " {:>9.1}%", 100.0 * *x as f64 / (*n).max(1) as f64);
        }
        t.push('\n');
    }
    t
}

/// The per-detector table.
pub fn det_table(m: &[DetMetrics; 5]) -> String {
    let mut t = format!(
        "{:<11} {:>12} {:>14} {:>9} {:>14} {:>6}\n",
        "detector", "recall", "specificity", "bal.acc", "FA/min speech", "AUC"
    );
    for (d, x) in m.iter().enumerate() {
        let _ = writeln!(
            t,
            "{:<11} {:>5}/{:<4} {:>3.0}% {:>9.1}% {:>9.3} {:>14.2} {:>6.3}",
            DETECTORS[d],
            x.hits,
            x.pos,
            100.0 * x.recall(),
            100.0 * x.specificity(),
            x.balanced(),
            x.fa_per_min(),
            x.auc
        );
    }
    t
}

/// The Thorsten checks (one speaker, styles of the same sentences): restricted on whisper,
/// stress of angry against neutral, arousal and the low-arousal flag of sleepy.
pub fn thorsten_table(clips: &[&ClipDump], sums: &[ClipSummary]) -> String {
    let mut by_style: BTreeMap<&str, Vec<(&str, &ClipSummary)>> = BTreeMap::new();
    for (c, s) in clips.iter().zip(sums) {
        if let Some(k) = c.row.classes.first().and_then(|k| k.strip_prefix("th-")) {
            by_style
                .entry(k)
                .or_default()
                .push((c.row.sentence.as_str(), s));
        }
    }
    if by_style.is_empty() {
        return String::new();
    }
    let mut t = format!(
        "{:<8} {:>5} {:>8} {:>8} {:>9} {:>10} {:>9}\n",
        "style", "clips", "stress", "arousal", "low-ar.", "restricted", "events"
    );
    let neutral: BTreeMap<&str, &ClipSummary> = by_style
        .get("neutral")
        .map_or_else(BTreeMap::new, |v| v.iter().copied().collect());
    for (style, v) in &by_style {
        let n = v.len().max(1) as f64;
        let mean =
            |f: &dyn Fn(&ClipSummary) -> f64| mean_finite(v.iter().map(|(_, s)| f(s) as f32));
        let restricted = v.iter().filter(|(_, s)| s.max[4] > ON).count() as f64 / n;
        let other = v
            .iter()
            .filter(|(_, s)| s.max[..4].iter().any(|&x| x > ON))
            .count() as f64
            / n;
        let _ = write!(
            t,
            "{:<8} {:>5} {:>8.1} {:>8.3} {:>8.0}% {:>9.0}% {:>8.0}%",
            style,
            v.len(),
            mean(&|s| s.stress),
            mean(&|s| s.arousal),
            100.0 * mean(&|s| s.low_arousal),
            100.0 * restricted,
            100.0 * other
        );
        if *style != "neutral" {
            let (mut up, mut lower, mut pairs) = (0, 0, 0);
            for (sent, s) in v {
                if let Some(n0) = neutral.get(sent)
                    && s.stress.is_finite()
                    && n0.stress.is_finite()
                {
                    pairs += 1;
                    up += usize::from(s.stress > n0.stress);
                    lower += usize::from(s.arousal < n0.arousal);
                }
            }
            let _ = write!(
                t,
                "   vs neutral, same sentence: stress higher {up}/{pairs}, arousal lower {lower}/{pairs}"
            );
        }
        t.push('\n');
    }
    t
}

/// Clips of a split.
pub fn of_split<'a>(clips: &'a [ClipDump], split: &str) -> Vec<&'a ClipDump> {
    clips.iter().filter(|c| c.row.split == split).collect()
}

/// The full report of one set: detector table, confusion table and the Thorsten checks.
pub fn report(name: &str, clips: &[&ClipDump], sums: &[ClipSummary]) -> String {
    let mut t = format!("== {name}: {} clips\n", clips.len());
    if clips.is_empty() {
        return t;
    }
    let th: Vec<usize> = (0..clips.len())
        .filter(|&i| clips[i].row.corpus == "thorsten")
        .collect();
    if th.len() == clips.len() {
        let c: Vec<&ClipDump> = th.iter().map(|&i| clips[i]).collect();
        let s: Vec<ClipSummary> = th.iter().map(|&i| sums[i]).collect();
        t.push_str(&thorsten_table(&c, &s));
        t.push_str(&confusion(&c, &s));
        return t;
    }
    t.push_str(&det_table(&det_metrics(clips, sums)));
    for corpus in ["fsd50k", "berst"] {
        let idx: Vec<usize> = (0..clips.len())
            .filter(|&i| clips[i].row.corpus == corpus)
            .collect();
        if idx.is_empty() || idx.len() == clips.len() {
            continue;
        }
        let c: Vec<&ClipDump> = idx.iter().map(|&i| clips[i]).collect();
        let s: Vec<ClipSummary> = idx.iter().map(|&i| sums[i]).collect();
        let _ = writeln!(t, "-- {corpus} only");
        t.push_str(&det_table(&det_metrics(&c, &s)));
    }
    t.push_str(&confusion(clips, sums));
    t
}

/// `events-eval`: reports the engine's scores, or a replay with `cfg` when given.
pub fn run_eval(
    dump: &Path,
    manifest: Option<&Path>,
    cfg: Option<EventConfig>,
    threads: usize,
) -> Result<(), String> {
    let (phone, mut clips) = read_dump(dump, &|_| true)?;
    if let Some(m) = manifest {
        relabel(&mut clips, m)?;
    }
    println!(
        "phone channel: {phone}; scores: {}",
        if cfg.is_some() { "replay" } else { "engine" }
    );
    let sums: Vec<ClipSummary> = match cfg {
        Some(c) => par_map(&clips, threads, |x| replay_summary(x, c)),
        None => clips.iter().map(engine_summary).collect(),
    };
    for split in ["fit", "heldout", "extra"] {
        let idx: Vec<usize> = (0..clips.len())
            .filter(|&i| clips[i].row.split == split)
            .collect();
        let c: Vec<&ClipDump> = idx.iter().map(|&i| &clips[i]).collect();
        let s: Vec<ClipSummary> = idx.iter().map(|&i| sums[i]).collect();
        print!("{}", report(split, &c, &s));
    }
    Ok(())
}

/// `events-why`: per-reason statistics of a replay over the target frames of one class.
pub fn run_why(dump: &Path, class: &str, split: &str, cfg: EventConfig) -> Result<(), String> {
    let (_, clips) = read_dump(dump, &|s| s == split)?;
    let sel: Vec<&ClipDump> = clips
        .iter()
        .filter(|c| c.row.classes.iter().any(|k| k == class))
        .collect();
    let names = magpie::events::REASON_NAMES;
    let mut clip_max: Vec<Vec<f32>> = vec![Vec::new(); names.len()];
    let mut above = vec![0usize; names.len()];
    let mut frames = 0usize;
    for c in &sel {
        let mut det = EventDetector::new(cfg);
        let mut mx = vec![0f32; names.len()];
        for (k, f) in c.frames.iter().enumerate() {
            det.push_input(&decode(f));
            if k >= c.target_frame as usize {
                frames += 1;
                for (i, (_, v)) in det.last_reasons().iter().enumerate() {
                    mx[i] = mx[i].max(*v);
                    above[i] += usize::from(*v > 0.5);
                }
            }
        }
        for (i, v) in mx.into_iter().enumerate() {
            clip_max[i].push(v);
        }
    }
    println!(
        "{class} ({split}): {} clips, {frames} target frames",
        sel.len()
    );
    println!(
        "{:<18} {:>10} {:>10} {:>10} {:>12}",
        "reason", "p25 max", "median max", "p75 max", "frames > 0.5"
    );
    for (i, name) in names.iter().enumerate() {
        let v = &mut clip_max[i];
        v.sort_by(f32::total_cmp);
        let q = |p: f64| {
            v.get(((v.len().max(1) - 1) as f64 * p).round() as usize)
                .copied()
                .unwrap_or(0.0)
        };
        println!(
            "{:<18} {:>10.2} {:>10.2} {:>10.2} {:>11.1}%",
            name,
            q(0.25),
            q(0.5),
            q(0.75),
            100.0 * above[i] as f64 / frames.max(1) as f64
        );
    }
    Ok(())
}

/// `events-why --csv`: per clip of a split, the mean and the share above 0.5 of every reason
/// over the target frames, plus a few raw cues, as CSV (for exploring a structural change).
pub fn run_why_csv(dump: &Path, split: &str, cfg: EventConfig, out: &Path) -> Result<(), String> {
    let (_, clips) = read_dump(dump, &|s| s == split)?;
    let names = magpie::events::REASON_NAMES;
    let mut t = String::from("id,corpus,classes,frames");
    for n in names {
        let _ = write!(t, ",{n}.mean,{n}.share");
    }
    t.push_str(",voiced,f0_med,f0_base,breath_hz_share,breath_strength,bursts,syll_strength\n");
    let rows = par_map(&clips, 3, |c| {
        let mut det = EventDetector::new(cfg);
        let mut sum = vec![0f64; names.len()];
        let mut above = vec![0usize; names.len()];
        let (mut n, mut voiced, mut breath, mut bs, mut bursts, mut ss) =
            (0usize, 0usize, 0usize, 0f64, 0f64, 0f64);
        let mut f0s = Vec::new();
        let mut base = f32::NAN;
        for (k, f) in c.frames.iter().enumerate() {
            let x = decode(f);
            det.push_input(&x);
            if k < c.target_frame as usize {
                continue;
            }
            n += 1;
            for (i, (_, v)) in det.last_reasons().iter().enumerate() {
                sum[i] += f64::from(*v);
                above[i] += usize::from(*v > 0.5);
            }
            if x.voiced {
                voiced += 1;
                if let Some(st) = x.f0_st {
                    f0s.push(st);
                }
            }
            if let Some(b) = x.f0_base {
                base = b;
            }
            if let Some(m) = x.modf {
                breath += usize::from(m.breath_hz.is_some());
                bs += f64::from(m.breath_strength);
                bursts += f64::from(m.bursts_4s);
                ss += f64::from(m.syll_strength);
            }
        }
        f0s.sort_by(f32::total_cmp);
        let med = f0s.get(f0s.len() / 2).copied().unwrap_or(f32::NAN);
        let nf = n.max(1) as f64;
        let mut line = format!(
            "{},{},{},{n}",
            c.row.id,
            c.row.corpus,
            c.row.classes.join("|")
        );
        for i in 0..names.len() {
            let _ = write!(line, ",{:.4},{:.4}", sum[i] / nf, above[i] as f64 / nf);
        }
        let _ = writeln!(
            line,
            ",{:.4},{med:.3},{base:.3},{:.4},{:.4},{:.4},{:.4}",
            voiced as f64 / nf,
            breath as f64 / nf,
            bs / nf,
            bursts / nf,
            ss / nf
        );
        line
    });
    for r in rows {
        t.push_str(&r);
    }
    std::fs::write(out, t).map_err(|e| format!("{}: {e}", out.display()))
}

// ------------------------------------------------------------------------------------------
// Fit
// ------------------------------------------------------------------------------------------

/// One searched setting: its detector, field name, accessors and candidate values.
#[derive(Clone, Copy)]
pub struct Coord {
    /// Index of the detector in [`DETECTORS`] whose objective decides this setting.
    pub det: usize,
    /// Field of [`EventConfig`].
    pub name: &'static str,
    /// Reads the field.
    pub get: fn(&EventConfig) -> f32,
    /// Writes the field.
    pub set: fn(&mut EventConfig, f32),
    /// Candidate values.
    pub values: &'static [f32],
}

macro_rules! coord {
    ($det:expr, $f:ident, [$($v:expr),* $(,)?]) => {
        Coord {
            det: $det,
            name: stringify!($f),
            get: |c| c.$f,
            set: |c, v| c.$f = v,
            values: &[$($v),*],
        }
    };
}

/// The searched settings, in search order (each detector's own, the crying detector last
/// because it reads the shout spectral cue).
pub fn coords() -> Vec<Coord> {
    const INF: f32 = f32::INFINITY;
    vec![
        coord!(2, shout_f0_lo_st, [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        coord!(2, shout_f0_hi_st, [6.0, 7.0, 8.0, 9.0, 10.0, 12.0]),
        coord!(2, shout_alpha_lo_db, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]),
        coord!(2, shout_alpha_hi_db, [2.0, 3.0, 4.0, 5.0, 6.0]),
        coord!(2, shout_hold_ms, [150.0, 200.0, 300.0, 400.0, 500.0, 700.0]),
        coord!(3, scream_rel_lo_st, [8.0, 9.0, 10.0, 11.0, 12.0]),
        coord!(3, scream_rel_hi_st, [11.0, 12.0, 13.0, 14.0, 15.0, 16.0]),
        coord!(3, scream_abs_lo_st, [20.0, 22.0, 24.0, 26.0]),
        coord!(3, scream_abs_hi_st, [24.0, 26.0, 28.0, 30.0]),
        coord!(3, scream_enter, [0.5, 0.55, 0.6, 0.65, 0.7, 0.8]),
        coord!(3, scream_enter_ms, [150.0, 200.0, 250.0, 300.0, 400.0]),
        coord!(3, scream_rough_lo, [0.05, 0.1, 0.15, 0.2]),
        coord!(3, scream_rough_hi, [0.15, 0.2, 0.25, 0.3, 0.4]),
        coord!(1, laugh_strength_lo, [0.2, 0.3, 0.4, 0.5]),
        coord!(1, laugh_strength_hi, [0.4, 0.5, 0.6, 0.7]),
        coord!(1, laugh_cv_lo, [0.1, 0.15, 0.2, 0.25, 0.3]),
        coord!(1, laugh_cv_hi, [0.25, 0.35, 0.45, 0.55]),
        coord!(1, laugh_breathy_lo, [0.0, 0.1, 0.2, 0.3]),
        coord!(1, laugh_breathy_hi, [0.2, 0.3, 0.4, 0.5]),
        coord!(1, laugh_hz_lo, [2.5, 3.0, 3.5, 4.0]),
        coord!(1, laugh_hz_hi, [6.0, 7.0, 8.0]),
        coord!(1, laugh_min_bout_ms, [200.0, 300.0, 400.0, 600.0]),
        coord!(1, laugh_min_syllables, [2.0, 3.0, 4.0]),
        coord!(4, restricted_flat_lo, [0.05, 0.1, 0.15, 0.2, 0.25]),
        coord!(4, restricted_flat_hi, [0.15, 0.2, 0.25, 0.35, 0.45]),
        coord!(4, restricted_quiet_db, [3.0, 6.0, 10.0, 15.0]),
        coord!(4, restricted_hold_ms, [1000.0, 1500.0, 2000.0, 2500.0]),
        coord!(4, restricted_cold_cap, [0.6, 0.75, 0.9, 1.0]),
        coord!(4, whisper_cpps_drop_lo_db, [1.0, 2.0, 3.0, 4.0]),
        coord!(4, whisper_cpps_drop_hi_db, [3.0, 4.0, 5.0, 6.0]),
        coord!(4, whisper_er_rise_lo_db, [-5.0, 0.0, 5.0, 10.0, INF]),
        coord!(4, whisper_er_rise_hi_db, [5.0, 10.0, 15.0, 20.0]),
        coord!(0, cry_prior_st, [INF, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0]),
        coord!(0, cry_sob_release_ms, [0.0, 500.0, 1000.0, 2000.0, 3000.0]),
        coord!(0, cry_abs_lo_st, [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0]),
        coord!(0, cry_abs_hi_st, [INF, 4.0, 6.0, 8.0, 10.0, 12.0]),
        coord!(0, cry_pitch_weight, [0.0, 0.5, 0.7, 0.85, 1.0]),
        coord!(0, cry_f0_lo_st, [0.0, 1.0, 1.5, 3.0, 5.0]),
        coord!(0, cry_f0_hi_st, [3.0, 4.5, 6.0, 9.0]),
        coord!(0, cry_breath_strength_lo, [0.1, 0.15, 0.2, 0.3]),
        coord!(0, cry_breath_strength_hi, [0.25, 0.3, 0.4, 0.5]),
        coord!(0, cry_min_bursts, [1.0, 2.0, 3.0]),
        coord!(0, cry_burst_lo_ms, [100.0, 200.0, 300.0]),
        coord!(0, cry_burst_hi_ms, [250.0, 300.0, 400.0, 600.0]),
        coord!(0, cry_enter, [0.3, 0.4, 0.5, 0.6]),
        coord!(0, cry_enter_ms, [500.0, 1000.0, 1500.0, 2000.0]),
    ]
}

/// Whether every membership keeps its shape: each `lo` below its `hi`, the crying exit level
/// at or below its entry level. Each detector is a `min` / `max` of ramps of its cues, so any
/// such setting keeps the direction of every cue (a higher pitch never lowers a shout score):
/// the monotonic constraints of the search.
pub fn valid(c: &EventConfig) -> bool {
    let pairs = [
        (c.shout_f0_lo_st, c.shout_f0_hi_st),
        (c.shout_alpha_lo_db, c.shout_alpha_hi_db),
        (c.shout_hammarberg_lo_db, c.shout_hammarberg_hi_db),
        (c.shout_hf_lo, c.shout_hf_hi),
        (c.restricted_flat_lo, c.restricted_flat_hi),
        (c.whisper_cpps_drop_lo_db, c.whisper_cpps_drop_hi_db),
        (c.scream_rel_lo_st, c.scream_rel_hi_st),
        (c.scream_abs_lo_st, c.scream_abs_hi_st),
        (c.scream_rough_lo, c.scream_rough_hi),
        (c.laugh_hz_lo, c.laugh_hz_hi),
        (c.laugh_strength_lo, c.laugh_strength_hi),
        (c.laugh_cv_lo, c.laugh_cv_hi),
        (c.laugh_breathy_lo, c.laugh_breathy_hi),
        (c.laugh_f0_lo_st, c.laugh_f0_hi_st),
        (c.cry_breath_strength_lo, c.cry_breath_strength_hi),
        (c.cry_burst_lo_ms, c.cry_burst_hi_ms),
        (c.cry_f0_lo_st, c.cry_f0_hi_st),
        (c.cry_abs_lo_st, c.cry_abs_hi_st),
    ];
    pairs.iter().all(|(lo, hi)| lo < hi)
        && c.cry_exit <= c.cry_enter
        && (!c.whisper_er_rise_lo_db.is_finite()
            || c.whisper_er_rise_lo_db < c.whisper_er_rise_hi_db)
}

/// Replays every clip with `cfg` and returns the detector metrics.
pub fn replay_metrics(clips: &[&ClipDump], cfg: EventConfig, threads: usize) -> [DetMetrics; 5] {
    let sums = par_map(clips, threads, |c| replay_summary(c, cfg));
    det_metrics(clips, &sums)
}

/// The index in [`DETECTORS`] of a `--detector` name (`None` for all).
pub fn detector_index(name: Option<&str>) -> Result<Option<usize>, String> {
    name.map(|d| {
        DETECTORS
            .iter()
            .position(|x| *x == d)
            .ok_or_else(|| format!("unknown detector {d}"))
    })
    .transpose()
}

/// The `--ceiling` values: none (the defaults), one for every detector, or five.
pub fn ceilings(v: &[f64]) -> Result<[f64; 5], String> {
    match *v {
        [] => Ok(CEILINGS),
        [all] => Ok([all; 5]),
        [cry, laugh, shout, scream, restricted] => Ok([cry, laugh, shout, scream, restricted]),
        _ => Err("--ceiling takes one or five values".to_string()),
    }
}

/// Default false-alarm ceilings per minute of speech, in the order of [`DETECTORS`]: crying,
/// screaming and restricted speech drive call-level outputs (a crying flag, the scream rule,
/// the never-calm guard), so they get a tighter ceiling than laughing and shouting.
pub const CEILINGS: [f64; 5] = [0.2, 0.5, 1.0, 0.3, 0.3];

/// Coordinate descent on `clips` for each detector's objective (fixed order, ties keep the
/// current value). Returns the settings and a log of the accepted moves.
pub fn descend(
    start: EventConfig,
    clips: &[&ClipDump],
    sweeps: usize,
    ceiling: &[f64; 5],
    threads: usize,
    only: Option<usize>,
) -> (EventConfig, Vec<String>) {
    let mut cfg = start;
    let mut log = Vec::new();
    let mut best = replay_metrics(clips, cfg, threads);
    for sweep in 0..sweeps {
        let mut moved = false;
        for c in coords().iter().filter(|c| only.is_none_or(|d| d == c.det)) {
            let cur = (c.get)(&cfg);
            let mut best_v = cur;
            let mut best_obj = objective(&best[c.det], ceiling[c.det]);
            let mut best_m = best;
            for &v in c.values {
                if v.to_bits() == cur.to_bits() {
                    continue;
                }
                let mut trial = cfg;
                (c.set)(&mut trial, v);
                if !valid(&trial) {
                    continue;
                }
                let m = replay_metrics(clips, trial, threads);
                let o = objective(&m[c.det], ceiling[c.det]);
                if o > best_obj + 1e-9 {
                    best_obj = o;
                    best_v = v;
                    best_m = m;
                }
            }
            if best_v.to_bits() != cur.to_bits() {
                (c.set)(&mut cfg, best_v);
                best = best_m;
                moved = true;
                let line = format!(
                    "sweep {sweep}: {} {cur} -> {best_v}: {} objective {best_obj:.4} (recall {:.3}, specificity {:.3}, FA/min {:.2})",
                    c.name,
                    DETECTORS[c.det],
                    best[c.det].recall(),
                    best[c.det].specificity(),
                    best[c.det].fa_per_min()
                );
                eprintln!("{line}");
                log.push(line);
            }
        }
        if !moved {
            break;
        }
    }
    (cfg, log)
}

/// Replaces the classes and splits of dumped clips by those of the manifest (by id), so a
/// relabelled manifest needs no new dump.
pub fn relabel(clips: &mut [ClipDump], manifest: &Path) -> Result<(), String> {
    let rows: BTreeMap<String, ClipRow> = read_manifest(manifest)?
        .into_iter()
        .map(|r| (r.id.clone(), r))
        .collect();
    for c in clips.iter_mut() {
        if let Some(r) = rows.get(&c.row.id) {
            c.row.classes.clone_from(&r.classes);
            c.row.split.clone_from(&r.split);
        }
    }
    Ok(())
}

/// The settings that differ between two configurations, as `name: before -> after` lines.
pub fn config_diff(before: &EventConfig, after: &EventConfig) -> String {
    let mut text = String::new();
    for coord in coords() {
        let (old, new) = ((coord.get)(before), (coord.get)(after));
        if old.to_bits() != new.to_bits() {
            let _ = writeln!(text, "    {}: {old} -> {new}", coord.name);
        }
    }
    text
}

/// `events-fit`: descent on the FIT clips of `fit_dump`, then before/after reports of the
/// HELD-OUT and extra clips of every `report` dump.
pub fn run_fit(
    fit_dump: &Path,
    report_dumps: &[PathBuf],
    manifest: Option<&Path>,
    opts: (usize, [f64; 5], usize, Option<usize>),
    start: EventConfig,
) -> Result<EventConfig, String> {
    let (sweeps, ceiling, threads, only) = opts;
    let (_, mut clips) = read_dump(fit_dump, &|_| true)?;
    if let Some(m) = manifest {
        relabel(&mut clips, m)?;
    }
    let fit = of_split(&clips, "fit");
    let base = previous();
    let before = replay_metrics(&fit, base, threads);
    let (cfg, _) = descend(start, &fit, sweeps, &ceiling, threads, only);
    let after = replay_metrics(&fit, cfg, threads);
    println!(
        "fitted settings (previous -> fitted):\n{}",
        config_diff(&base, &cfg)
    );
    println!(
        "== FIT {} before\n{}",
        fit_dump.display(),
        det_table(&before)
    );
    println!("== FIT {} after\n{}", fit_dump.display(), det_table(&after));
    drop(clips);
    for d in report_dumps {
        let (phone, mut clips) = read_dump(d, &|s| s != "fit")?;
        if let Some(m) = manifest {
            relabel(&mut clips, m)?;
        }
        for split in ["heldout", "extra"] {
            let sel = of_split(&clips, split);
            for (tag, c) in [("before (previous)", base), ("after", cfg)] {
                let sums = par_map(&sel, threads, |x| replay_summary(x, c));
                println!("#### {phone}: {tag}");
                print!("{}", report(split, &sel, &sums));
            }
        }
    }
    Ok(cfg)
}

/// The settings shipped before this calibration (release 0.0.1 up to round 11), for the
/// before / after reports: the compiled defaults with the fitted fields put back.
pub fn previous() -> EventConfig {
    EventConfig {
        laugh_strength_lo: 0.4,
        laugh_cv_lo: 0.15,
        laugh_cv_hi: 0.35,
        laugh_breathy_lo: 0.2,
        laugh_breathy_hi: 0.4,
        laugh_hz_lo: 3.5,
        laugh_hz_hi: 7.0,
        cry_breath_strength_lo: 0.2,
        cry_breath_strength_hi: 0.4,
        cry_min_bursts: 2.0,
        cry_burst_hi_ms: 300.0,
        cry_f0_lo_st: 1.5,
        cry_f0_hi_st: 4.5,
        cry_prior_st: f32::INFINITY,
        cry_sob_release_ms: 0.0,
        cry_abs_lo_st: 0.0,
        cry_abs_hi_st: f32::INFINITY,
        cry_pitch_weight: 0.0,
        ..EventConfig::default()
    }
}

/// The compiled settings (or, with `previous`, those of [`previous`]) with `name=value`
/// overrides (names of [`coords`]; `inf` allowed).
pub fn with_sets(sets: &[String]) -> Result<EventConfig, String> {
    let mut cfg = EventConfig::default();
    if sets.iter().any(|s| s == "previous") {
        cfg = previous();
    }
    let all = coords();
    for kv in sets.iter().filter(|s| *s != "previous") {
        let (k, v) = kv
            .split_once('=')
            .ok_or_else(|| format!("expected name=value: {kv}"))?;
        let c = all
            .iter()
            .find(|c| c.name == k)
            .ok_or_else(|| format!("unknown setting {k}"))?;
        let v: f32 = v.parse().map_err(|e| format!("{kv}: {e}"))?;
        (c.set)(&mut cfg, v);
    }
    if valid(&cfg) {
        Ok(cfg)
    } else {
        Err("the overrides break a membership (a lo at or above its hi)".to_string())
    }
}
