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

## Second primary evaluation (eval2)

The staged calls (18 calls, about 70 strong turns, evaluation only) are too small to decide a
change alone: one call can move the separation or the call-score error by more than 2 %. A
second primary set, **eval2**, is therefore run next to them, and a change is accepted only
when both agree ([acceptance rule](#acceptance-rule)).

### Construction

`train/build_eval2.py` (standard library only, deterministic) assembles calls of 60 to 120 s
from speakers and sentences that no fit has used, all from corpora that allow commercial use
(attribution in [calibration](calibration.md#data-and-licences)):

| Source | Speakers | Calls | Audio | Turns | What it adds |
|--------|----------|-------|-------|-------|--------------|
| CREMA-D held-out actors (positions 2, 5, 8 of every ten) | 27 | 59 | 94 min | 1,217 | neutral, happy at low intensity, anger / fear / sadness at low, medium, high and unspecified intensity |
| Emo-DB 2.0 held-out speakers (09, 12, 15; ambiguous items left out) | 3 | 3 | 5 min | 45 | German neutral, anger, fear, sadness |
| BERSt test speakers (48 kHz recordings) | 9 | 18 | 28 min | 441 | the same phrase at normal effort, then shouted, recorded on smartphones |
| Thorsten-Voice emotional, sentences not in the vocal event check | 1 | 6 | 10 min | 50 | 30 s of neutral reading, then 45 s or more angry, sleepy or whispered |
| Total | 40 | 86 | 137 min | 1,753 | 949 calm, 514 strong and 290 other turns; 104 shouted, 9 restricted, 6 low-arousal |

A speaker's clips (BERSt: whole recordings) are dealt round-robin over as many calls as it takes
to keep each call at 120 s or less, so every call gets a share of every label. A call opens with
the caller's neutral speech (turns marked `opening`) so the baselines warm up on the usual
voice. A caller turn is up to three consecutive clips with the same label (0.25 s of silence
between clips, 0.6 s between turns). The rest of the caller's turns follow a pattern:
`escalation` (expected stress rising), `de-escalation` (falling) or `mixed` (a fixed
pseudo-random order), one after the other per corpus; a BERSt call plays whole recordings
(normal effort, then the shout) in a fixed pseudo-random order, and a Thorsten call is
`neutral-<style>` with a short neutral return. Every second call, and every call with less than
60 s of caller speech, is a two-speaker call: the call taker (`speaker 1`, role `op`) speaks
neutral clips of the next held-out speaker of the same corpus before every caller turn, as in
the staged calls; 59 of the 86 calls have two speakers.

**Expected stress per turn** (a documented mapping, not a rating):

| Label | Emotion and intensity written | Expected stress | Class in the harness |
|-------|-------------------------------|-----------------|----------------------|
| neutral (any corpus, BERSt normal effort) | neutral, normal | 15 | calm |
| happy at low intensity (CREMA-D), joy at normal effort (BERSt) | happy / joy, low | 20 | calm |
| anger, fear, sadness at low intensity | low | 45 | other |
| the same at medium intensity | medium | 60 | other |
| the same at high intensity | strong | 75 | strong |
| the same at unspecified intensity (CREMA-D other sentences, Emo-DB, Thorsten angry) | normal | 60 | strong |
| BERSt prompted anger, fear or sadness at normal effort | low | 45 | other |
| BERSt raised voice not judged a shout (eval2b), neutral or joy | `raised`, normal (`affect` keeps the prompt) | 45 | other |
| BERSt raised voice not judged a shout (eval2b), anger, fear or sadness | medium | 60 | other |
| shouted (BERSt `shout`), any prompted affect | the affect when it is anger, fear or sadness, else `shout`; strong; `shout: true` | 80 | strong (other for a non-distress affect) |
| screamed (no source labels screams yet) | `scream`, peak, `scream: true` | 90 | as shouted |
| sleepy (Thorsten) | sleepy, `low_arousal: true` | 15 | other |
| whispered (Thorsten) | whisper, `restricted: true` | 45 | other |

Happy and joy at higher intensity, disgust, surprise and boredom are not used. The class column
is what the existing harness rules make of the label (calm: calm, neutral, happy, joy; strong:
anger, fear, sadness at strong or normal intensity); the call taker's neutral turns are calm
turns, as in the staged calls. The labels use the same schema as the staged calls, plus two
optional flags (`restricted`, `low_arousal`) and provenance fields the harness ignores
(`level`, `clips`, `opening`, `affect`, and per call `corpus`, `pattern`, `speakers`). The
output directory holds `calls/<name>.wav` (16-bit mono at the corpus' own rate; the WAV reader
resamples) and `calls/<name>.json`, plus `set.json` with the mapping, every call's duration,
turns and SHA-256 checksums, and the totals, so a rebuilt set can be checked byte for byte.

### eval2b: BERSt effort from the recording order

The actors of BERSt said each phrase at three prompted levels in one recording, in order:
speak, raise the voice, shout. The recording is cut into chunks, and the corpus labels each
chunk only `shout` or `no-shout` (perceived). eval2 took every `no-shout` chunk as normal
effort, so the raised level of a neutral or joyful phrase was a calm turn. In the test split
the second chunk of a recording labelled no-shout, no-shout, shout is 6.5 dB louder than the
first (median, same recording and phone position), and the engine read those calm turns about
5 semitones over the speaker's usual pitch with the shout detector often on: 70 of 81 such
neutral turns held a reading above 60, against 38 of 115 first chunks.

`build_eval2.py` therefore builds **eval2b** by default: a `no-shout` chunk is normal effort
only as the first chunk of its recording; a later one is `raised` (the table above: 45 for a
neutral or joyful prompt, 60 for anger, fear or sadness, class other either way). A recording
that starts with a shout (13 of 176 three-chunk recordings in the test split; the later chunks
are then 1 to 2 dB quieter) also gets `raised` on its later chunks, which takes them out of
the calm class rather than adding to it. Call takers speak only first-chunk neutral clips.
Everything else is built as before; `--berst-binary-effort` rebuilds eval2 byte for byte (its
`set.json` checksums match). eval2b has 86 calls and 1,785 turns (872 calm, 514 strong); one
BERSt call loses its call taker. Both sets are reported while eval2 results exist to compare
with; a change is judged on the same set as its baseline.

| Phone channel, same engine | eval2 | eval2b |
|---|---:|---:|
| calm / strong mean | 45.1 / 59.6 | 41.7 / 59.7 |
| separation (lag-aware) | 14.5 (16.3) | 18.0 (19.5) |
| turn stress error | 21.0 | 18.9 |
| false peaks | 305 / 896 | 206 / 872 |
| call-score error | 8.81 | 9.51 |
| bands | 62 / 86 | 60 / 86 |
| strong turns read as calm | 1 / 514 | 1 / 514 |
| BERSt calm mean, false peaks | 50.2, 161 / 246 | 37.6, 62 / 222 |

The call-score error rises because the expected scores of the BERSt calls change with the
labels (BERSt call error 2.6 to 5.9), not because the engine does.

### Running it

```sh
python3 -I train/build_eval2.py <data root> <eval2b dir>   # add --berst-binary-effort for eval2
magpie-cli eval2 --set <eval2 dir> --phone phone \
    --staged-labels LABELS --staged-audio AUDIO --json after.json [--baseline before.json]
```

It prints, for eval2 and then for the staged calls, the usual table with its `TOTAL` and
`TOTAL lag-aware` lines and a `TOTAL flags` line; for eval2 also one line per source (calls,
turns, separation plain and lag-aware, strong turns read as calm, call-score error, band hits
and the flags); then one `ACCEPT` line per set with the metrics the loop compares:

```text
ACCEPT staged sep ... (lag ...)  MAE ...  bands h/n  strong<30 k/n (lag k)  restricted h/n (read calm k)  low-arousal h/n  calm flagged r+l/n  turnMAE ... (lag ...)  false peaks k/n
ACCEPT eval2  ...
```

With `--baseline` (the `--json` report of the run before the change) it adds every compared
metric before and after and a `VERDICT accepted` or `VERDICT rejected: <reasons>` line; the
JSON report holds the same (`acceptance`, `verdict`), plus every call and the totals per source.

**Turn stress error and false peaks.** Every table also has a `TOTAL turns` line, and the
per-source lines a `tMAE` and `fp` column:

- the *turn stress error* is the mean absolute difference between each turn's stress and its
  `expected_stress`, over the turns that have both (the plain turn stress, and next to it the
  lag-aware one);
- a *false peak* is a calm turn whose highest stress reading (the speaker's frames ending
  inside `(start, end + 0.2 s]`, the window of the plain turn stress) is above 60; the count is
  given against the calm turns with a reading.

The call score is driven by the peaks of the stress track, so a peak inside a calm turn of a
strong call can bring the call score nearer its label while the turn itself is badly wrong
(one staged call reads its expected score mostly because of a peak inside the caller's neutral
closing turn). These two numbers judge the turns themselves. The JSON report has `stress_max`
per turn and `turn_errors` per call, per source and in the totals.

**Restricted and low arousal.** A turn labelled `restricted` is a hit when the engine marks at
least one of its frames as possibly restricted speech; it is also counted when its plain turn
stress is below 30 (read as calm, which the never-calm rule should prevent). A turn labelled
`low_arousal` is a hit when at least one of its frames carries low-arousal evidence above 0.5.
Calm turns flagged either way are counted as false flags (`calm flagged`). Frames are those of
the turn's speaker ending inside `(start, end + 0.2 s]`, as for the turn stress.

### Acceptance rule

A change is accepted when **both evals agree**: on the staged calls and on eval2, with the same
channel (`--phone phone` is the reference) and the same calls,

- the separation (strong minus calm, plain turn stress) does not fall by more than 2 % of its
  earlier value;
- the call-score mean absolute error does not rise by more than 2 % of its earlier value;
- the turn stress error (plain) does not rise by more than 2 % of its earlier value;
- the number of calm turns with a false peak does not go up;
- the number of strong (distressed) turns read as calm does not go up.

**Call-score exception.** When the call-score error of a set rises by more than 2 % while, on
that set, the turn stress error falls and the false peaks fall, the set passes and the verdict
reads `VERDICT accepted with call-MAE exception (false peaks removed)`, followed by the calls
whose score fell while their error rose and a false peak inside one of their calm turns
disappeared or shrank (fewer false peaks, or a highest calm-turn stress that was above 60 and
fell by a point or more), each with its score, error, false peaks and highest calm-turn stress
before and after (or a line saying no call matched). Every other rule still applies, the call
score stays reported, and a reviewer should read those calls: the exception exists because
removing a false peak lowers the score of a strong call whose peak was in the wrong place, not
to excuse a lost peak of a distressed turn. A baseline report made before the turn metrics
existed cannot judge them and is refused; record a new one.

Speed and memory keep their own 2 % rule. The lag-aware separation, band hits and the
restricted and low-arousal hits are reported next to these and should be read, but do not
decide by themselves. `magpie-cli eval2 --baseline` applies the rule (`eval::compare`).

### Limits

- **Acted speech.** Every turn is acted studio or home speech, louder, cleaner and more
  stereotyped than a real caller; acted intensity and a prompted affect are not distress. BERSt
  and Thorsten styles are the speaker's intention and were not validated by listeners.
- **Synthetic call structure.** Calls are clips joined with digital silence: no conversation,
  no overlap or interruptions, no line noise between turns unless `--phone` adds it, call-taker
  turns are another acted speaker's neutral sentences (reused within a call), and emotions
  change every few seconds far more often than in a real call.
- **The expected stress is a mapping**, not a human rating, so the call-score error measures
  agreement with that mapping. Its values differ from the staged calls' own labels.
- **Balance.** CREMA-D holds 69 % of the audio; read the per-source lines before trusting a
  total. Emo-DB has three calls. Restricted (9 turns) and low-arousal (6 turns) come from one
  speaker only, and Thorsten's audio is loudness-normalised, which hides the level drop of a
  real whisper. No source has labelled screams (90 is unused).
- **Not unseen by decisions.** The CREMA-D held-out actors were already used to accept
  calibration changes ([calibration](calibration.md#method)); the Emo-DB, BERSt test and the
  Thorsten sentences used here were not.
- **BERSt.** Each recording has its own phone position (in a pocket, metres away), so the level
  jumps between recordings of one call for reasons other than stress; 44.1 kHz recordings are
  left out (a call keeps one sample rate). Its shout label is binary: in eval2 every chunk not
  judged a shout counts as normal effort, including the raised level; eval2b fixes that (see above).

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
