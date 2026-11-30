# Introduction

magpie reads vocal affect from speech: stress, arousal, vocal events (crying, laughing,
shouting, screaming), possibly restricted speech and, over a whole call, a severity score.
It does this with signal processing, small Bayesian trackers and readable fuzzy rules, and
with as little neural network as possible. The same audio always gives the same numbers,
and every output says which rules fired.

It is built for the telephone: 8 kHz narrowband audio, often upsampled to 16 kHz, with
automatic gain control. Cues that survive the phone band (spectral balance, voicing, rhythm,
pitch relative to the speaker) matter more than raw level.

## What works today

- The prosody front end: one feature frame every 10 ms (pitch, voicing, level, loudness,
  pauses, spectral shape, CPPS, jitter, shimmer) from 16 kHz samples, streaming.
- Per-speaker running baselines that turn any cue into a deviation from that speaker's own
  normal.
- Trackers (Kalman, Dirichlet, Beta) that smooth gappy readings and say how sure they are.
- A fuzzy stress model with two rule bases and an uncertainty band.
- Call severity from episodes, with reasons and times.

## What does not exist yet

- The engine that wires the front end, baselines, rules and trackers into one stream of
  readings per speaker.
- Vocal event detectors, the WAV reader and the `analyze` / `eval` commands of the CLI.
- The evaluation harness, so there are no accuracy numbers yet (see
  [evaluation.md](evaluation.md)). The thresholds of the default rule base are first guesses.

## Not for

Diagnosing people, lie detection, or any decision about a person made without a human.
magpie gives cues and their reasons to a person who decides.
