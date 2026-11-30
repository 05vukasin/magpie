# magpie-affect

The magpie library (package `magpie-affect`, imported as `magpie`): deterministic vocal
affect from speech. No dependencies, no unsafe code, no network.

```toml
[dependencies]
magpie-affect = { git = "https://github.com/05vukasin/magpie" }
```

```rust
use magpie::frame::{Prosody, ProsodyConfig};

let mut prosody = Prosody::new(ProsodyConfig::default());
let samples = vec![0.0f32; 16_000]; // one second of 16 kHz mono audio
let frames = prosody.push_vec(&samples); // one FrameFeatures every 10 ms
```

## Modules

| Module | What |
|--------|------|
| `frame` | streaming framer and the prosody front end (`Prosody` -> `FrameFeatures` every 10 ms) |
| `pitch` | YIN f0, voicing, semitones, jitter |
| `energy` | level, loudness, shimmer, pauses |
| `spectrum` | phone-band spectral shape, CPPS, FFT |
| `baseline` | per-speaker robust running baselines |
| `fuzzy` | Mamdani stress rules with fired-rule explanations and an uncertainty band |
| `track` | Kalman, Dirichlet and Beta trackers |
| `score` | episodes and call severity |

The crate-level documentation has a runnable example of `call_score`. Concepts, data flow
and numbers are in [`docs/`](../../docs/).

## Speed

`cargo run --release -p magpie-affect --example prosody_speed`: 6.2 ms per second of audio
(62 us per 10 ms frame) on a 4-core server, see [`docs/performance.md`](../../docs/performance.md).

## Licence

Apache-2.0.
