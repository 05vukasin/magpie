# Evaluation

## Status

**Accuracy on real calls has not been measured yet.** What exists is a calibration on clean
acted speech ([calibration](calibration.md)): synthetic one-speaker calls built from CREMA-D
and Emo-DB 2.0 (both licensed for commercial use), with speakers split into FIT and held-out
sets. On the held-out CREMA-D actors the turn stress correlates with the acted intensity at a
mean per-speaker Spearman of 0.37 and separates calm from strong turns at an AUC of 0.73
(0.33 and 0.71 with the first-guess thresholds). Acted intensity is not distress, so these
numbers say the rules move the right way on acted speech, nothing more. A logistic-regression
baseline on the same inputs is reported next to the rules in every calibration run. Most
thresholds of the default (`deviation`) rule base are still first guesses taken from the notes
in `research/`.

What the tests do establish today:

- the ports of the reference implementation (call severity, the `legacy` rule base, the
  trackers) give the same numbers as the reference, pinned by tests;
- the prosody front end behaves as expected on known synthetic signals (the f0 of a sine
  within 2 %, noise unvoiced, silence a pause, a steeper harmonic roll-off giving a more
  negative tilt, a clean voice a higher CPPS than a noisy one), and streaming in any chunk
  size gives identical features.

That is correctness of the code, not accuracy on real speech.

## Plan

The harness (`magpie-cli eval`, see `eval/README.md`) runs magpie on labelled recordings
(separation of calm and strong turns, call score against the expected score, event onsets,
speed); `magpie-cli calib` adds the ordinal, AUC and false-alarm metrics of
[calibration](calibration.md). Still to come, per cue and per corpus:

- agreement with the labels (for example concordance correlation for arousal, F1 for vocal
  events and for episodes);
- calibration of the uncertainty band (how often the label falls inside it);
- results on phone-band audio separately from wideband audio (the simulated channel is
  ready, see [phone-channel evaluation](#phone-channel-evaluation); real phone recordings are
  still to come).

Only corpora whose licence allows commercial use are used for anything that ships, and every
corpus is recorded with its source, revision, checksum and licence. Accuracy numbers will be
added here, with the corpus and the commit they were measured on, once the harness runs.

## Lag-aware turn stress

The harness scores a turn by the mean stress of its speaker over the frames that end inside
`(start, end + 0.2 s]`. The stress tracker has a time constant of about one second, so the
first second of a turn still carries part of the previous turn's value. The calibration sets
switch emotion every two to three seconds (real callers do not), so that carry-over is a large
share of each turn there. Both `magpie-cli eval` and `magpie-cli calib` therefore also report a
**lag-aware** turn stress next to the plain one: the same mean over
`(start + settle, end + 0.2 s]`, with `settle` 1.0 s by default (`--settle <seconds>`). A turn
too short to have any reading in that window keeps its plain turn stress, so both metrics count
the same turns. The eval table prints it as a `TOTAL lag-aware` line (calm, strong, separation,
strong turns read as calm); the JSON report has `stress_settled` per turn and
`affect_settled` per call and in the totals. The call score is not affected. This is a change
of measurement only: the engine is the same, and the plain metric stays the reference that
earlier results were reported on.

On the held-out CREMA-D actors the lag-aware read gives an ordinal correlation of 0.45 and an
AUC of 0.80 where the plain one gives 0.37 and 0.73, for the same engine.

## Phone-channel evaluation

Every evaluation can also be run as if the audio had come over a phone line. `--phone <profile>`
runs each call's audio through a simulated channel before the engine sees it; the speaker turns
of the labels still hold, because the output keeps the length and timing of the input. The same
option works on `analyze`.

```sh
magpie-cli eval --labels LABELS --audio AUDIO --phone phone --json phone.json
magpie-cli eval --labels LABELS --audio AUDIO --phone phone,noise=15,pink
magpie-cli analyze call.wav --phone g711
```

The table starts with a `channel:` line naming the profile and the JSON report records it under
`phone` (the canonical profile, a description, the channel and the noise settings). Compare a
run with `--phone phone` against the same run without it (`none`, the default) to see what the
channel costs each metric.

| Profile | What it models |
|---|---|
| `none` | Nothing: the audio as it is (the default). |
| `narrowband` | The telephone band: a 4th-order Butterworth high-pass at 300 Hz and low-pass at 3400 Hz (cascaded biquads), then 16 kHz to 8 kHz and back with a 127-tap Blackman-windowed sinc low-pass at 3.7 kHz. |
| `g711` | `narrowband` plus G.711 mu-law coding at 8 kHz (8-bit companding, as on the PSTN). |
| `agc` | `narrowband` plus an automatic gain control model at 8 kHz. |
| `phone` | `narrowband`, then the AGC model, then G.711 mu-law: the realistic default for comparison. |

`noise=<snr_db>` adds deterministic pseudo-random noise before the channel (background noise at
the handset), `white` (the default) or `pink`, from a fixed seed (`seed=<n>` to change it). The
SNR is the active level of the clean audio (the mean power of its 20 ms blocks within 40 dB of
the loudest one, a simple stand-in for the ITU-T P.56 active speech level) over the noise
power. Silent audio gets no noise. Noise alone is `--phone noise=20`.

The AGC is a **model, not a measurement**: real handset and network AGC time constants are not
published. It measures the level in 10 ms blocks, aims at -20 dBFS (RMS), lets the gain fall
with a 10 ms time constant and rise with a 500 ms one, limits it to +24 dB (and -24 dB), and
holds it during blocks below -50 dBFS so pauses and line noise are never boosted. Its effect on
the results says how much a cue depends on absolute level, not how a given network behaves.

Every step is deterministic (the same input and profile give the same samples on the same
platform) and implemented in plain Rust inside `magpie-cli` (the G.711 tables are written from
the ITU-T description).

Limits:

- no lossy speech codec yet: AMR-NB, GSM 06.10 and Opus change formants, jitter, shimmer and
  spectral shape much more than G.711 does (see `research/telephone-robustness.md`), so a run
  with `phone` is a best case for a mobile call;
- no packet loss or concealment, no discontinuous transmission or comfort noise, no echo, no
  handset or line frequency response beyond the band edges (no IRS or MSIN filter shape);
- only mu-law, not A-law (the two differ little for these cues);
- audio that is already 8 kHz is upsampled by the WAV reader and then narrowband filtered again,
  which is harmless but not a second real channel.

Permissively licensed options for later, from the research note: Opus narrowband through
libopus (BSD-3-Clause) and the `opus` crate (MIT or Apache-2.0); AMR-NB through opencore-amr
(Apache-2.0); GSM 06.10 through libgsm (a permissive notice); resampling through the `rubato`
crate (MIT or Apache-2.0); AGC through WebRTC audio processing (BSD-3-Clause, the
`webrtc-audio-processing` crate). Each would sit behind an optional cargo feature so the default
build stays pure Rust. The ITU-T STL tools (a copyleft-style licence), FFmpeg builds with
opencore and SoX are usable only as external tools, never vendored.

## Vocal event evaluation

The vocal event detectors have their own evaluation on clip corpora that allow commercial use
(FSD50K CC0 / CC BY clips, BERSt, Thorsten-Voice emotional, and the CREMA-D / Emo-DB calls as
acted negatives): about 8,100 clips, 27 hours of calls with their lead-ins, each run through
the engine with and without the simulated telephone channel. Corpora, splits, metrics, the
calibration done on them and the numbers are in [calibration](calibration.md#vocal-events).
The steps:

```sh
python3 -I train/build_events.py <data root> manifest.csv      # clip list, splits, lead-ins
magpie-cli calib events-dump --manifest manifest.csv --phone phone --out phone.dump
magpie-cli calib events-eval --dump phone.dump                 # engine scores, per split
magpie-cli calib events-why --dump phone.dump --class cry      # per-reason statistics
magpie-cli calib events-fit --fit phone.dump --report phone.dump --report clean.dump
```

(`magpie-cli` built with `--features calib`.) Each clip is played after a short lead-in of the
same speaker's ordinary speech where the corpus has one (BERSt, Thorsten), so the baseline is
the speaker's usual voice; FSD50K clips have none and are cold starts. A detector fires on a
clip when its score passes 0.5 anywhere in the clip; the report gives recall, specificity,
balanced accuracy, false alarms per minute of speech and the AUC of the clip maxima per
detector, a confusion table per class (the share of clips on which each detector fires) and,
for Thorsten, the stress and arousal of each speaking style against the neutral reading of
the same sentence. The WAV reader resamples any rate to 16 kHz (a windowed-sinc filter), so
the 44.1, 48 and 22.05 kHz corpora are read as they are.

## Validating the call score

The call score is a vocal distress level, not a risk assessment, and its bands ("calm / mild",
"noticeable", "moderate", "marked", "severe (vocal)"), floors and timing constants are
**provisional** until they have been compared with human judgement. The plan:

1. **Recordings.** Fictional calls played by actors from written scenarios, or recordings
   whose speakers gave informed consent for this use. Never real calls without that consent.
   Only the caller's voice is scored.
2. **Ratings.** Experienced counsellors, blind to magpie's output, rate each recording on a
   0 to 10 scale anchored like the Distress Thermometer (or on the seven anchors of a
   CGI-Severity style scale): the overall distress of the caller, and the distress at the start
   and at the end of the call. They also mark moments they would want flagged (a scream, a
   third voice shouting, a call cut off, whispering). At least two raters per recording, so
   that agreement between raters is known first.
3. **Agreement.** The score's band against the raters' band (the 0 to 10 rating times 10, cut
   at the same 30 / 50 / 70 / 85), measured with a weighted kappa (quadratic weights), overall
   and per band; the start and end levels and the settled / unchanged / rose direction against
   the raters' start and end ratings; the alerts as events (precision and recall against the
   marked moments, with a tolerance in time).
4. **Tuning.** Only then are the engineering defaults tuned (the episode thresholds and merge
   gap, the noisy-OR weight, the floors, the low-arousal share, the trajectory window), on one
   part of the recordings, with the agreement reported on another part. Alternatives to the
   noisy-OR (for example a duration-weighted rule) are compared on the same ratings before the
   score claims to reflect counsellor judgement.

Until this has been done, documents and user interfaces present the bands as provisional and
the score as something that may help a person notice, never as a decision.
