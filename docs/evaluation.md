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
- results on phone-band audio separately from wideband audio.

Only corpora whose licence allows commercial use are used for anything that ships, and every
corpus is recorded with its source, revision, checksum and licence. Accuracy numbers will be
added here, with the corpus and the commit they were measured on, once the harness runs.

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
