# magpie-affect (Python)

Python bindings for magpie: deterministic vocal affect from speech. Stress, arousal, vocal
events (crying, laughing, shouting, screaming) and call severity, read from how a voice changes
relative to the same speaker's own baseline in the call. The same audio always gives the same
numbers, and every frame lists the rules that fired.

The distribution is `magpie-affect`; the import name is `magpie`. The wheel is abi3: one build
per platform works on every CPython from 3.9. There are no runtime dependencies; numpy arrays
are accepted when numpy is installed.

## Install from source

Needs a Rust toolchain and [maturin](https://www.maturin.rs/).

```sh
cd crates/magpie-py
python -m venv .venv && . .venv/bin/activate
pip install maturin
maturin develop --release        # builds and installs into the active environment
# or: maturin build --release    # writes a wheel to target/wheels/
```

Run the tests:

```sh
pip install pytest numpy
pytest
```

## Use

Whole call at once, 16 kHz or 8 kHz mono floats (nominally -1 to 1):

```python
import numpy as np
import magpie

rate = 16000
t = np.arange(5 * rate) / rate
audio = (0.1 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)  # a synthetic tone

result = magpie.analyze(audio, sample_rate=rate)
print(len(result["frames"]), "frames")
print(result["call"]["band"], result["call"]["score"])

# Who speaks when: (start_s, end_s, speaker) tuples or {"start", "end", "speaker"} dicts.
result = magpie.analyze(audio, turns=[(0.0, 2.5, 0), (2.5, 5.0, 1)])
```

Streaming, as audio arrives (16 kHz only):

```python
engine = magpie.Engine(step_ms=100)
for frame in engine.push(speaker=0, samples=audio[:16000], t_ms=0):
    print(frame["t_ms"], frame["stress"], frame["fired"][:3])
engine.silence(t_ms=1000, ms=500)           # nobody speaks for half a second
engine.push(1, audio[16000:32000], 1500)     # another speaker
print(engine.call_score())
```

Each frame is a dict with `t_ms`, `speaker`, `speech`, `stress` (None while the speaker's
baseline warms up), `band` (`[low, high]`), `arousal`, `cues`, `events` (cry, laugh, shout,
scream, restricted, each 0 to 1), `restricted_speech` and `fired`. The call score has the keys
of the `call` object printed by `magpie-cli analyze --json`: `score` (None when nobody spoke),
`lo`, `hi`, `band`, `label`, `speaker`, `peak_at`, `episodes`, `confirmed_episodes`,
`reasons`, `alerts`, `crying_s`, `yelling_s`, `screaming_s`, `restricted_s`, `low_arousal_s`,
`low_arousal`, `seconds_high`, `speech_above_pct`, `end_level`, `trajectory`. The score is a
vocal distress level, not a risk assessment; the bands are "calm / mild", "noticeable",
"moderate", "marked" and "severe (vocal)".

Samples can be a one-dimensional numpy array of any float dtype (cast to float32), a list, a
tuple or an `array.array`. The analysis runs in Rust without the GIL, so other Python threads
keep running; an `Engine` can be shared between threads (calls are serialised).

## Licence

Apache-2.0.
