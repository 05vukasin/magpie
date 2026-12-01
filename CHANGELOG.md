# Changelog

All notable changes to magpie are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0, minor versions may break the API.

## [Unreleased]

### Changed

- **Stress settles while a speaker is not heard**: a tracked stress above the speaker's slow
  level (exponential mean over 30 s of scored steps) moves toward it during any gap of 0.3 s or
  more, keeping `exp(-gap / 20 s)` of the distance, so a calm turn no longer starts from the
  level of the speaker's previous raised turn. `Kalman::revert` added.
- **The never-calm guard raises medium only by the part not already high** (`f c (1 - high)`),
  so restricted-speech evidence never pulls a high reading down. Together on eval2 (phone):
  calm turns with a peak above 60 342 to 305 of 896, separation 13.4 to 14.5, turn stress error
  21.3 to 21.0 (see docs/calibration.md).

### Added

- `magpie-cli calib peaks` (with `calib`): every step of every labelled turn with the rule
  inputs, the fuzzy outcome and the tracker, from the new `engine::trace` (with `calib-trace`).

### Documentation

- **eval2b** (docs/evaluation.md): `train/build_eval2.py` now labels a BERSt chunk not judged a
  shout as normal effort only when it is the first chunk of its recording (the actors spoke,
  raised the voice, then shouted); later ones are a raised voice (45 for a neutral or joyful
  prompt, 60 for anger, fear or sadness, never calm). `--berst-binary-effort` rebuilds the old
  set. Same engine, phone channel: false peaks 305 of 896 (eval2) and 206 of 872 (eval2b).
- **Round 20, measured** (docs/calibration.md): the scream plateau as a stress cue (gated or
  capped) and the pitch speaker check for low voices under the phone band; nothing shipped.
- **Rounds 21 and 22, measured** (docs/calibration.md): a missing-fundamental harmonic sieve,
  a speaker-check reference from spectrum-confirmed frames and a per-speaker pitch reliability
  weight for a low voice locked on one harmonic under the phone band; nothing shipped.

- **Pitch-free and sadness cues, measured** (docs/calibration.md, research note
  research/pitch-free-and-sadness-cues.md): spectral flux, a pitch-free effort term for steps
  without a pitch reading, the low-band energy share, CPPS over all speech frames, the voiced
  share within speech and the 10 s articulation rate were implemented and evaluated on both
  primary evaluations; no rule built on them passed the acceptance rule (every one added false
  peaks on calm turns or calm-side stress), so the engine and its output are unchanged.

## [0.1.0-alpha.1] - 2026-12-01

First pre-release. Everything below this line up to the start of the file history ships in it.
All thresholds are provisional; bands are a vocal distress level, not a risk assessment.

### Added

- **WAV reader at any sample rate**: `magpie-cli` reads WAV files at 4 to 384 kHz; rates
  other than 16 and 8 kHz (whose paths are unchanged) go through a deterministic polyphase
  windowed-sinc resampler (`wav::resample`: Blackman window, 16 zero crossings, cut-off at
  0.94 of the lower Nyquist frequency, unit DC gain, zero phase).
- **Vocal event evaluation and calibration** (`magpie-cli calib events-dump`, `events-eval`,
  `events-why`, `events-fit`; `train/build_events.py`): about 8,100 clean-licence clips
  (FSD50K CC0 / CC BY, BERSt, Thorsten-Voice, CREMA-D and Emo-DB calls), with and without the
  phone channel, recall / specificity / false alarms per minute / confusion per class, and a
  replay of the detectors on recorded inputs for fitting. `EventInput`,
  `EventDetector::push_input` and `events::trace` (with `calib-trace`) make the replay
  exact. FSD50K clip credits ship in `docs/ATTRIBUTION-FSD50K.md`.

- **Turn-level metrics in `eval` and `eval2`**: the turn stress error (mean absolute error of
  the plain and lag-aware turn stress against `expected_stress`) and false peaks (calm turns
  whose highest stress reading is above 60), per set and per source, in the tables, the JSON
  report and the `ACCEPT` line. The acceptance rule (`eval::compare`) now also requires the turn
  stress error not to rise by more than 2 % and false peaks not to go up on either set, with a
  documented call-score exception when false peaks are removed (the affected calls are listed).
  Baseline reports from before this change are refused.

- **`calib dump --phone <profile>`**: the calibration trace of the clean acted calls can be
  recorded through the simulated telephone channel (default `none`, as before).

### Changed

- **Pitch: third-harmonic check and speaker check** (numeric change in f0 on phone-band
  speech, so in every pitch-driven cue and in stress): `3 tau` / `tau / 3` candidates in the
  octave checks and in the continuity term, and a speaker check that folds short readings 16
  semitones or more above the speaker's median f0 down to half or a third when that lag is
  supported nearly as well (a rise lasting over about 100 ms is followed). `OctaveConfig` gains
  `third`, `third_down_margin`, `third_up_margin`, `speaker`, `speaker_jump_st`,
  `speaker_margin` and `speaker_follow_frames`; `OctaveConfig::OCTAVE_ONLY` gives the earlier
  behaviour; `Pitch::reset_speaker` forgets the speaker median. On the phone-channel evaluation
  sets the calm turns read lower (eval2 calm mean 47.1 to 46.0, false peaks 382 to 342 of 896
  calm turns) with separation up and no more strong turns read as calm.

- **Possibly restricted speech must be sustained** (numeric change in `Frame::restricted_speech`
  and `Reading::constrained`, so in the call score's restricted-speech seconds and alert; no
  stress change): the constrained rules read the last second of a speaker's frames, which at
  the end of every sentence also covers room tone or line noise the pause detector misses, so
  they passed 0.5 for a few steps on most ordinary sentences. The reported value is now the
  step's degree capped by how much of the last 3 s of read steps it held above 0.5
  (`ramp_up(share, 0.6, 0.8)`, about 2 s). Synthetic held-out calls through the phone channel:
  calm turns flagged restricted 662 to 10 of 949, whispered turns still 9 of 9; stress and
  call scores unchanged. The never-calm guard still reads the step's own degree.
- **`magpie-cli eval` counts an event detection only above 0.5** (was: at 0.5 or above), as the
  engine, the score floors and `calib events-eval` do: shouting and screaming are held at
  exactly 0.5 while their hold time runs, which is not an event yet. Scream onsets on the
  synthetic held-out calls (no screams in them) 1,218 to 6, shout onsets 749 to 510.
- **Crying rule reads only evidence close to the crying event** (numeric change): the
  stress rule "crying detected" now reads the crying score only above 0.45 (1.8 s of the 2 s
  needed to start the event), 0 below; the growing score of shorter, sub-threshold crying
  evidence had raised the stress of a calm caller. The call-score floors are unchanged.
  Staged calls (phone channel): call-score error 15.7 to 14.1, band hits 10 to 11 of 18,
  separation 23.6 to 23.2, strong turns read calm unchanged.
- **Whisper cue for possibly restricted speech** (new `FrameFeatures` fields `er` and
  `cpps_all`, `SpectralFeatures::er`, `EventInput` fields `er` and `cpps_all`, `EventConfig`
  fields `whisper_*`; breaking for struct literals): a frame also counts as whisper-like when
  its CPPS drops 2 to 4 dB under the speaker's running CPPS and its energy ratio (2.5 to
  3.4 kHz over 0.3 to 1 kHz, after Carlin et al. 2006) rises 5 to 15 dB over the speaker's
  running ratio, voiced or not; it needs 1 s of the speaker's voiced frames first. Level
  (loudness-normalised) whisper after the speaker's neutral reading: 0 to 33 % of sentences
  through the phone channel (0 to 41 % clean), with no neutral, angry or sleepy sentence
  flagged. See `docs/calibration.md`.
- **Event dump format** (`calib events-dump`): 27 values per frame (adds `er`, `cpps_all`),
  file magic `MGEVDMP2`; dumps written before are not readable and must be made again.
- **Crying detector reads a caller who cries from the first word** (numeric change; new
  `EventConfig` fields `cry_prior_st`, `cry_abs_lo_st`, `cry_abs_hi_st`,
  `cry_sob_release_ms`, `cry_pitch_weight`, breaking for `EventConfig` literals): the pitch
  rise is measured from the lower of the speaker's baseline and the population pitch prior,
  it counts only while f0 is also high for the population, and the sob pattern is held for
  about a second; thresholds fitted on FSD50K / BERSt / acted negatives under a false-alarm
  ceiling of 0.05 per minute of speech. Held-out adult crying clips 0/9 to 1/9; staged calls
  (phone channel): both crying calls detected (0 before), separation 20.6 to 23.6, call-score
  error 22.8 to 15.7, strong turns read calm unchanged. See `docs/calibration.md`.
- **Laughing thresholds fitted** (numeric change): syllable rate 3 to 8 Hz, strength 0.5 to
  0.6, regularity (CV) 0.3 to 0.55, breathy share 0.1 to 0.2. Held-out laughter recall 11 to
  20 % through the phone channel (13 to 26 % clean) at 0.18 (0.38) false alarms per minute of
  speech.

- **Crying detector without f0 instability** (breaking for `EventConfig` literals): the
  "unstable pitch" branch of the crying pitch cue (mean frame-to-frame f0 jump, a jitter-like
  measure) and `EventConfig::cry_jitter_lo_st` / `cry_jitter_hi_st` are removed. Jitter and
  shimmer do not survive phone codecs, jitter falls rather than rises under stress, and the
  branch changed no score on the clean or the phone evaluation sets. No numeric change on
  those sets.

- **Rule thresholds calibrated on clean acted speech** (numeric change): in the `deviation`
  rule base the pitch-range terms are twice as wide on the widening side (high from z 1 to 3),
  the pause-share terms half as wide (high from +0.075 to +0.175) and rule D10 weighs 0.2.
  Fitted on the FIT speakers of CREMA-D (ODbL / DbCL) and Emo-DB 2.0 (CC BY 4.0) under
  monotonic constraints; on held-out CREMA-D actors the ordinal correlation of stress with
  acted intensity goes from 0.33 to 0.37 and the calm / strong AUC from 0.71 to 0.73, with
  staged-call totals level. Method, attribution and numbers in `docs/calibration.md`; the
  bands stay provisional until counsellor ratings exist.

- **Call score bands in distress language** (breaking): `Band` is now `CalmMild` ("calm /
  mild", below 30), `Noticeable` (30 to 50), `Moderate` (50 to 70), `Marked` (70 to 85) and
  `Severe` ("severe (vocal)", 85 and above), plus `NoSpeech`. The word "crisis" is gone: the
  score is a vocal distress level, not a risk assessment, and the docs say so. The bands, the
  crying / screaming / shouting floors (90 / 92 / 85, unchanged) and every timing constant
  are documented as provisional engineering defaults until validated against counsellor
  ratings (plan in `docs/evaluation.md`). `call_score` and `call_score_with` now treat the
  slice as a whole call that ends at its last step (`CallScore::call_end`).
- **Score inputs** (breaking for struct literals): `score::Reading` has a new optional `flat`
  (low vocal arousal, 0 to 1) and `score::Step` a new optional `third_party_shout` (0 to 1);
  both default to `None` in the constructors.

- **Repository conventions**: crates live under `crates/` (`crates/magpie`, package
  `magpie-affect`, imported as `magpie`; `crates/magpie-cli`). Edition 2024, resolver 3, the
  compiler pinned in `rust-toolchain.toml` (1.100.0). Workspace lints: `unsafe_code` denied,
  `missing_docs` and clippy `all` + `pedantic` warned, CI fails on any warning. Release,
  profiling and fuzz profiles. `Makefile` (`check`, `fmt`, `lint`, `test`, `deny`, `bench`),
  `deny.toml` (permissive licences only) and a cargo-deny CI job. Documentation in `docs/`,
  a README per crate and a crate-level example that runs as a doctest. No numeric change.

### Added

- **Lag-aware turn stress** in `magpie-cli eval` and `magpie-cli calib`: each turn is also
  read from `--settle` seconds (1.0 by default) after its start, reported next to the plain
  turn stress (`TOTAL lag-aware` line, `stress_settled` and `affect_settled` in the JSON,
  `settle` rows in the calibration tables). Measurement only; see `docs/evaluation.md`.
- **Provisional articulation rate** `RateFeatures::artic_rate_early` (from
  `RateConfig::min_nuclei_early`, 4 nuclei, on) for short turns. The engine does not use it
  yet.

- **Calibration tooling**: `magpie-cli calib` (feature `calib`): `dump` runs the engine with a
  trace of the fuzzy rule inputs (`magpie::fuzzy::trace`, feature `calib-trace` of the library,
  off by default and absent from normal builds), `fit` replays the rules offline for a
  deterministic coordinate descent with monotonic constraints and an acceptance gate, and
  reports a logistic-regression baseline on the same inputs; `priors` measures pitch priors.
  `train/build_sets.py` builds the synthetic calls from the corpora.
- **Population pitch priors** `baseline::PITCH_PRIOR_FEMALE` and `PITCH_PRIOR_MALE`
  (`PitchPrior::z`, `PitchPrior::nearest`), measured on the FIT speakers, for a cold start that
  does not let a caller who is raised from the first word set their own baseline. Not used by
  the engine yet.

- **Safety alerts** beside the call score: `CallScore::alerts`, timestamped `Alert`s
  (`AlertKind::Scream`, `ThirdPartyShouting`, `CutOffAfterPeak`, `RestrictedSpeech`) with a
  confidence, kept even when nobody spoke. `ScoreBuilder::finish_at(call_end)` scores a call
  that has ended, which the cut-off alert needs; `finish` stays the live score.
- **Low vocal arousal**: while a speaker's voice is flat for at least 20 % of their speech
  (`Config::low_arousal_share`), the calm-call lower-edge rule is suspended for them and
  `CallScore::label()` says "low vocal arousal, not necessarily calm"; `low_arousal_s` and
  `low_arousal` on `CallScore`, `low_arousal_s` per speaker.
- **Start versus end**: `CallScore::trajectory` (and per speaker), the mean stress over the
  first and last 15 s of speech and a `Direction` (settled / unchanged / rose, 10 points),
  with a reason when it rose. Tunable: `Config::trajectory_s`, `trajectory_delta`.
- **Duration-weighted companion**: `CallScore::speech_above_pct`, the share of the leading
  speaker's speech at or above 50 (`Config::share_level`), beside `seconds_high`.
- New `Config` fields `low_arousal_share`, `trajectory_s`, `trajectory_delta`, `share_level`,
  `alert_gap_s` and `cutoff_s`; the CLI JSON and text output and the Python dict carry
  `label`, `alerts`, `low_arousal_s`, `low_arousal`, `speech_above_pct` and `trajectory`.

- **Streaming engine** (`engine`): `Engine::push(speaker, samples, t_ms, on_frame)` runs, per
  speaker, the prosody front end and the envelope modulation analysis on the same samples,
  joins their hops by index, runs the vocal event detectors with both, tracks the speaking
  rate, learns the speaker's baselines (frozen while stress is high or an event is active),
  applies the deviation rules every step (100 ms by default), tracks stress and arousal with
  Kalman filters and builds the call score. `Frame` carries stress, band, arousal, the cue
  deviations (`Cues`, now with `rate_dev_z` and `syllable_hz`), event scores and fired rules.
  The articulation rate is compared in log with a per-speaker rate baseline and feeds
  `rate_dev_z`, so the rate rules (D7, D10, D12, D13, D15) can fire. Output independent of
  chunk size, deterministic, no allocation per 10 ms frame, about 115 KB per speaker.
- **Command line** (`magpie-cli`): `analyze` runs the engine on one WAV file (16-bit PCM or
  32-bit float, 16 or 8 kHz, optional speaker turns, text or JSON lines); `eval` runs the
  evaluation harness on labelled calls with oracle speaker turns.
- **Vocal events** (`events`): per-frame detectors for shouting, screaming and possibly
  restricted speech (whisper, hushed voice) relative to the speaker's baseline, with
  persistence; `EventDetector::push_with` also takes the envelope modulation features of the
  same hop for the crying, laughing and screaming cues.
- **Envelope modulation** (`modulation`): `ModulationAnalyzer` emits one `ModFeatures` per
  10 ms hop, aligned with the prosody front end: roughness (30 to 150 Hz envelope modulation,
  f0 beating excluded when f0 is given), syllabic rate, strength and regularity (2 to 8 Hz),
  breathing rate and strength (0.3 to 1.5 Hz) and loud bursts over 4 s. No allocation after
  construction.
- **Speaking rate** (`rate`): `RateTracker` counts syllable nuclei (voiced peaks of the
  smoothed frame level with 2 dB dips, after de Jong and Wempe 2009) and reports speech rate,
  articulation rate and pause statistics over a 4 s window. No allocation after construction.
- **Prosody front end** (#3): a streaming framer (output independent of how the samples are
  chunked), YIN pitch with voicing and frame-level jitter, frame level, short-term loudness,
  shimmer and causal pause detection, phone-band spectral shape (tilt, alpha ratio,
  Hammarberg index, HF ratio, flatness, centroid, roll-off) and CPPS with a hand-written FFT,
  and a robust per-speaker running baseline (histogram median and MAD, warm-up, freeze). One
  `FrameFeatures` every 10 ms, 24 ms latency. 16 tests on synthetic signals.
- **Fuzzy stress rules** (#3): a Mamdani engine with the `rule!` macro, the list of fired
  rules with their strength and an uncertainty band. Two rule bases: `legacy` (the reference
  rules, same numbers) and `deviation` (the default: cues relative to the speaker's own
  baseline; thresholds are first guesses until the eval harness exists). Possibly restricted
  speech (whispering, very quiet) is reported as `constrained` and never read as calm. 26
  tests.
- **Trackers** (#3): a random-walk Kalman filter, a Dirichlet tracker for category mixes
  (const generic, `f64` evidence) and a Beta tracker for yes/no events. Invalid input is
  ignored, nothing allocates after construction. 17 tests.
- **Call severity** (#2): episodes per speaker with hysteresis, merging and minimum durations,
  intensity from the worst seconds, confirmation on the lower edge of the uncertainty band,
  noisy-OR combination, floors for crying, screaming and yelling, a plain-language band and
  reasons with times. `call_score` for a whole call, `ScoreBuilder` for a live score. Every
  reference test with the same numbers, plus edge cases.
- **Research notes** (#2): `research/`, one note per cue (arousal and stress, crying,
  laughing, screaming, shouting, speaking rate and pauses, voice activity, voice changes,
  voice quality, whispering) with sources and licences.
- **Skeleton** (#1): the Cargo workspace, the README with the philosophy, a CLI stub,
  placeholders for `plugins/`, `train/` and `eval/`, and CI (fmt, clippy, test).
