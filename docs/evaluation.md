# Evaluation

## Status

**Accuracy has not been measured yet.** The evaluation harness is the next piece of work;
until it exists, magpie publishes no accuracy numbers, and the thresholds of the default
(`deviation`) rule base are first guesses taken from the notes in `research/`.

What the tests do establish today:

- the ports of the reference implementation (call severity, the `legacy` rule base, the
  trackers) give the same numbers as the reference, pinned by tests;
- the prosody front end behaves as expected on known synthetic signals (the f0 of a sine
  within 2 %, noise unvoiced, silence a pause, a steeper harmonic roll-off giving a more
  negative tilt, a clean voice a higher CPPS than a noisy one), and streaming in any chunk
  size gives identical features.

That is correctness of the code, not accuracy on real speech.

## Plan

The harness (`magpie-cli eval`, see `eval/README.md`) will run magpie on labelled recordings
and report, per cue and per corpus:

- agreement with the labels (for example concordance correlation for arousal, F1 for vocal
  events and for episodes);
- calibration of the uncertainty band (how often the label falls inside it);
- results on phone-band audio separately from wideband audio.

Only corpora whose licence allows commercial use are used for anything that ships, and every
corpus is recorded with its source, revision, checksum and licence. Accuracy numbers will be
added here, with the corpus and the commit they were measured on, once the harness runs.
