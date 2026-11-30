# Architecture

## Crates

| Crate | Path | What |
|-------|------|------|
| `magpie-affect` (imported as `magpie`) | `crates/magpie` | the library; no dependencies, no unsafe code |
| `magpie-cli` | `crates/magpie-cli` | command line: `analyze` runs the engine on one WAV file (optional speaker turns), `eval` runs the evaluation harness on labelled calls |

## Modules of `magpie`

| Module | Role |
|--------|------|
| `frame` | Framing (`Framer`, a ring buffer that calls back every hop) and the prosody front end (`Prosody`), which runs the analysers below on every 10 ms hop and emits one `FrameFeatures` |
| `pitch` | YIN f0 (60 to 600 Hz), voicing probability, semitones, frame-level jitter |
| `energy` | Frame level in dBFS, short-term loudness, shimmer, noise floor and causal pause detection |
| `spectrum` | Phone-band spectral shape (tilt, alpha ratio, Hammarberg, HF ratio, flatness, centroid, roll-off), CPPS, a small radix-2 FFT |
| `modulation` | Envelope modulation per 10 ms hop (`ModulationAnalyzer`, `ModFeatures`): roughness (30 to 150 Hz, f0 beating excluded), syllabic rhythm (2 to 8 Hz), breathing rhythm and bursts |
| `rate` | Speaking and articulation rate from syllable nuclei in the frame level, and pause statistics (`RateTracker`, `RateFeatures`) |
| `baseline` | Robust running baseline per cue (`Baseline`) and per speaker (`SpeakerBaseline`), turning cues into deviations |
| `fuzzy` | The Mamdani engine, the `rule!` macro and the two rule bases (`deviation`, `legacy`) |
| `events` | Vocal event detectors per frame (`EventDetector`): shouting, screaming, possibly restricted speech; crying and laughing take the modulation features |
| `engine` | The streaming engine (`Engine`): per speaker, both front ends joined hop by hop, events, rate, baselines, deviation rules, trackers, and the call score |
| `track` | `Kalman`, `Dirichlet`, `Beta` trackers; `EmotionTracker` is a `Dirichlet` over nine emotion labels |
| `score` | Episodes and call severity: `call_score`, `ScoreBuilder` |

## Data flow

`engine::Engine` wires the stages together. Each push carries a speaker id (from the caller:
diarization or a separate channel) and a call time; every speaker gets its own copy of the
per-speaker state below.

```text
16 kHz mono f32 samples of one speaker (any chunk size)
  -> frame::Prosody                      25 / 40 / ~49 ms frames, all every 10 ms, centred together
       pitch, energy, spectrum           one FrameFeatures per 10 ms (24 ms latency)
  -> modulation::ModulationAnalyzer      same samples, same span: one ModFeatures per 10 ms,
                                         f0 from Prosody (by hop index) to exclude f0 beating
  per hop, FrameFeatures + ModFeatures joined by index:
  -> events::EventDetector::push_with    cry, laugh, shout, scream, restricted (0..1)
  -> rate::RateTracker                   syllable nuclei, articulation rate over 4 s, pauses
  -> baseline::SpeakerBaseline           learns while calm and no event; frozen otherwise
  every step (100 ms by default):
  -> deviations                          pitch, range, tilt, level, CPPS, pause share and
                                         log articulation rate vs this speaker's baselines
  -> fuzzy::Engine (deviation rules)     stress 0..100, band, constrained, fired rules
  -> track::Kalman                       stress and arousal over time, band grows in silence
  -> engine::Frame                       per speaker step: stress, band, arousal, cues, events
  -> score::ScoreBuilder                 one Step per step -> episodes -> CallScore with reasons
```

The two front ends are joined in sub-chunks of at most 64 hops through two fixed rings (64
queued frames, 64 f0 values), so the engine allocates nothing per 10 ms frame and its output
does not depend on how the samples were chunked. Per speaker the state is about 115 KB:
about 35 KB for `Prosody`, 55 KB for the modulation analyzer, 6 KB for the rate tracker,
15 KB of baselines and a few KB of rings. Each step allocates only its list of fired rules.

## Design rules

- **Streaming and batch give the same numbers.** The framer's output depends only on the
  sample sequence, never on how it was chunked.
- **Fixed state.** Analysers and trackers allocate in their constructors only; per-speaker
  state is a fixed number of bytes (a baseline is about 1.9 KB per cue, a whole speaker in
  the engine about 115 KB).
- **Deterministic.** No randomness, no threads inside the library, summation orders fixed
  (the fuzzy centroid mirrors numpy's pairwise summation so the reference numbers match).
- **Nothing panics on bad input.** Non-finite samples become zero; invalid readings are
  ignored by the trackers and skipped by the rules.
- **Times are `f64` seconds, readings are `f32`.**
