# Architecture

## Crates

| Crate | Path | What |
|-------|------|------|
| `magpie-affect` (imported as `magpie`) | `crates/magpie` | the library; no dependencies, no unsafe code |
| `magpie-cli` | `crates/magpie-cli` | command line; a stub until the engine exists |

## Modules of `magpie`

| Module | Role |
|--------|------|
| `frame` | Framing (`Framer`, a ring buffer that calls back every hop) and the prosody front end (`Prosody`), which runs the analysers below on every 10 ms hop and emits one `FrameFeatures` |
| `pitch` | YIN f0 (60 to 600 Hz), voicing probability, semitones, frame-level jitter |
| `energy` | Frame level in dBFS, short-term loudness, shimmer, noise floor and causal pause detection |
| `spectrum` | Phone-band spectral shape (tilt, alpha ratio, Hammarberg, HF ratio, flatness, centroid, roll-off), CPPS, a small radix-2 FFT |
| `baseline` | Robust running baseline per cue (`Baseline`) and per speaker (`SpeakerBaseline`), turning cues into deviations |
| `fuzzy` | The Mamdani engine, the `rule!` macro and the two rule bases (`deviation`, `legacy`) |
| `track` | `Kalman`, `Dirichlet`, `Beta` trackers; `EmotionTracker` is a `Dirichlet` over nine emotion labels |
| `score` | Episodes and call severity: `call_score`, `ScoreBuilder` |

## Data flow

```text
16 kHz mono f32 samples (any chunk size)
  -> frame::Prosody                      25 / 40 / ~49 ms frames, all every 10 ms, centred together
       pitch, energy, spectrum           one FrameFeatures per 10 ms (24 ms latency)
  -> baseline::SpeakerBaseline           per speaker: shift or robust z of each cue
  -> fuzzy::Engine (deviation rules)     per window: stress 0..100, band, constrained, fired rules
  -> track (Kalman / Dirichlet / Beta)   smooth over gaps, uncertainty grows in silence
  -> score::ScoreBuilder                 one Step per hop -> episodes -> CallScore with reasons
```

The stages exist and are tested one by one. The engine that connects them per speaker
(windowing the frames, diarization input, vocal event detectors) is the next piece of work;
until then the arrows above are the intended wiring, not code.

## Design rules

- **Streaming and batch give the same numbers.** The framer's output depends only on the
  sample sequence, never on how it was chunked.
- **Fixed state.** Analysers and trackers allocate in their constructors only; per-speaker
  state is a fixed number of bytes (a baseline is about 1.9 KB per cue).
- **Deterministic.** No randomness, no threads inside the library, summation orders fixed
  (the fuzzy centroid mirrors numpy's pairwise summation so the reference numbers match).
- **Nothing panics on bad input.** Non-finite samples become zero; invalid readings are
  ignored by the trackers and skipped by the rules.
- **Times are `f64` seconds, readings are `f32`.**
