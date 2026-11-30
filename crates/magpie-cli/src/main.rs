//! `magpie-cli`: analyse one WAV file, or run the evaluation harness on labelled calls.
#![forbid(unsafe_code)]

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use magpie::engine::{Engine, EngineConfig};
use magpie_cli::eval::{self, EvalReport, Resolution, Skipped};
use magpie_cli::phone::PhoneProfile;
use magpie_cli::run::{self, FrameOut, ScoreOut};
use magpie_cli::wav;

/// Deterministic vocal affect from speech, on the command line.
#[derive(Parser)]
#[command(name = "magpie-cli", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Analyse one WAV file (16-bit PCM or 32-bit float, 16 or 8 kHz): frames, then the call score.
    Analyze {
        /// The WAV file.
        file: PathBuf,
        /// Speaker turns as JSON: [{"start": s, "end": s, "speaker": id or name}]. Without it the
        /// whole file is speaker 0.
        #[arg(long, value_name = "TURNS_JSON")]
        speaker_turns: Option<PathBuf>,
        /// Print one JSON object per frame and a last line with the call score.
        #[arg(long)]
        json: bool,
        /// Simulate a telephone channel first: none, narrowband, g711, agc or phone, optionally
        /// with noise, for example `phone,noise=20,pink` (see docs/evaluation.md).
        #[arg(long, value_name = "PROFILE", default_value = "none")]
        phone: PhoneProfile,
    },
    /// Run the evaluation harness on labelled calls with the labelled speaker turns.
    Eval {
        /// Directory of label files (`<name>.json`).
        #[arg(long, value_name = "DIR")]
        labels: PathBuf,
        /// Directory of audio: `<name>.wav` or `<name>-*.wav` (encoded audio needs a WAV copy).
        #[arg(long, value_name = "DIR")]
        audio: PathBuf,
        /// Directory of decoded copies (`<name>.wav`) of encoded audio.
        #[arg(long, value_name = "DIR")]
        wav_cache: Option<PathBuf>,
        /// Decode encoded audio into --wav-cache with the ffmpeg program when no copy exists.
        #[arg(long, requires = "wav_cache")]
        decode: bool,
        /// Also write every result as JSON to this file.
        #[arg(long, value_name = "OUT_JSON")]
        json: Option<PathBuf>,
        /// Simulate a telephone channel first: none, narrowband, g711, agc or phone, optionally
        /// with noise, for example `phone,noise=20,pink` (see docs/evaluation.md).
        #[arg(long, value_name = "PROFILE", default_value = "none")]
        phone: PhoneProfile,
        /// Settle time of the lag-aware turn stress, seconds: it reads each turn from this long
        /// after its start (reported next to the plain turn stress).
        #[arg(long, value_name = "SECONDS", default_value_t = eval::DEFAULT_SETTLE_S)]
        settle: f64,
    },
    /// Calibration on clean acted data (built with the `calib` feature).
    #[cfg(feature = "calib")]
    Calib {
        #[command(subcommand)]
        cmd: magpie_cli::calib::CalibCmd,
    },
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Cmd::Analyze {
            file,
            speaker_turns,
            json,
            phone,
        } => analyze(&file, speaker_turns.as_deref(), json, &phone),
        Cmd::Eval {
            labels,
            audio,
            wav_cache,
            decode,
            json,
            phone,
            settle,
        } => run_eval(
            &labels,
            &audio,
            wav_cache.as_deref(),
            decode,
            json.as_deref(),
            &phone,
            settle,
        ),
        #[cfg(feature = "calib")]
        Cmd::Calib { cmd } => magpie_cli::calib::run(cmd),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("magpie-cli: {e}");
            ExitCode::FAILURE
        }
    }
}

fn analyze(
    file: &Path,
    turns: Option<&Path>,
    json: bool,
    phone: &PhoneProfile,
) -> Result<(), String> {
    let audio = wav::read_wav(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let audio = phone.apply_audio(audio);
    let segments = match turns {
        Some(p) => {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
            run::parse_turns(&text).map_err(|e| format!("{}: {e}", p.display()))?
        }
        None => run::whole_call(&audio.samples),
    };
    let mut out = BufWriter::new(std::io::stdout().lock());
    let mut io_result: std::io::Result<()> = Ok(());
    if !json {
        io_result = writeln!(out, "{}", run::frame_header());
    }
    let mut engine = Engine::new(EngineConfig::default());
    run::drive(&mut engine, &audio.samples, &segments, |f| {
        if io_result.is_err() {
            return;
        }
        io_result = if json {
            serde_json::to_string(&FrameOut::from(f))
                .map_err(std::io::Error::other)
                .and_then(|line| writeln!(out, "{line}"))
        } else {
            writeln!(out, "{}", run::frame_row(f))
        };
    });
    io_result.map_err(|e| format!("cannot write the output: {e}"))?;
    let score = engine.call_score_at(magpie_cli::eval::audio_end_ms(audio.samples.len()));
    let tail = if json {
        let wrapped = serde_json::json!({ "call": ScoreOut::from(&score) });
        wrapped.to_string()
    } else {
        run::score_lines(&score)
    };
    writeln!(out, "{tail}")
        .and_then(|()| out.flush())
        .map_err(|e| format!("cannot write the output: {e}"))
}

/// The WAV for one label, decoding it first when asked; `Err` holds the skip reason.
fn audio_for(
    audio_dir: &Path,
    wav_cache: Option<&Path>,
    decode: bool,
    name: &str,
) -> Result<PathBuf, String> {
    let resolution = eval::resolve_audio(audio_dir, wav_cache, name)
        .map_err(|e| format!("cannot list {}: {e}", audio_dir.display()))?;
    match resolution {
        Resolution::Ready(p) => Ok(p),
        Resolution::NeedsWav { source, target } if decode => {
            eprintln!("decoding {} -> {}", source.display(), target.display());
            eval::decode_with_ffmpeg(&source, &target)?;
            Ok(target)
        }
        other => Err(other.skip_reason().unwrap_or_default()),
    }
}

fn run_eval(
    labels: &Path,
    audio_dir: &Path,
    wav_cache: Option<&Path>,
    decode: bool,
    json: Option<&Path>,
    phone: &PhoneProfile,
    settle: f64,
) -> Result<(), String> {
    let files =
        eval::label_files(labels).map_err(|e| format!("cannot list {}: {e}", labels.display()))?;
    let mut calls = Vec::new();
    let mut skipped = Vec::new();
    println!("{}", eval::table_header_for(phone));
    for (name, path) in files {
        let attempt = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read the label: {e}"))
            .and_then(|text| eval::parse_label(&text).map_err(|e| format!("bad label: {e}")))
            .and_then(|label| {
                let wav_path = audio_for(audio_dir, wav_cache, decode, &name)?;
                let audio =
                    wav::read_wav(&wav_path).map_err(|e| format!("{}: {e}", wav_path.display()))?;
                let audio = phone.apply_audio(audio);
                Ok(eval::evaluate_call(
                    &name, &label, &audio, &wav_path, settle,
                ))
            });
        match attempt {
            Ok(report) => {
                println!("{}", eval::table_row(&report));
                calls.push(report);
            }
            Err(reason) => {
                println!("{name:<24} skipped: {reason}");
                skipped.push(Skipped { name, reason });
            }
        }
    }
    let total = eval::totals(&calls, skipped.len());
    println!("{}", eval::total_rows(&total));
    if let Some(out) = json {
        let report = EvalReport {
            phone: phone.record(),
            calls,
            skipped,
            total,
        };
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("cannot encode the results: {e}"))?;
        std::fs::write(out, text + "\n").map_err(|e| format!("{}: {e}", out.display()))?;
        println!("results written to {}", out.display());
    }
    Ok(())
}
