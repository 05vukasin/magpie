# magpie-cli

Command line for magpie: analyse one WAV file, or run the evaluation harness on labelled calls.

```sh
cargo run --release -p magpie-cli -- analyze call.wav
cargo run --release -p magpie-cli -- eval --labels labels/ --audio audio/
```

## `analyze`

```sh
magpie-cli analyze <file.wav> [--speaker-turns turns.json] [--json]
```

Reads a 16-bit PCM or 32-bit float WAV file (mono, or channels averaged to mono) at any rate
from 4 to 384 kHz: 16 kHz is used as it is, 8 kHz is upsampled by linear interpolation and any
other rate (22.05, 44.1, 48 kHz, ...) goes through a deterministic windowed-sinc resampler
(encoded audio needs a WAV copy first, for example `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`). The whole file is speaker 0
unless speaker turns are given:

```json
[{"start": 0.0, "end": 2.4, "speaker": "op"}, {"start": 2.4, "end": 7.9, "speaker": "caller"}]
```

Speakers that are all numbers are used as ids; names get ids 0, 1, ... in order of first
appearance. Audio outside the turns is passed to the engine as silence.

The output is a table with one row per engine step (time, speaker, speech share, stress and its
band, arousal, cry/shout/scream scores, the strongest fired rules) and the call score with its
reasons. With `--json` every step is one JSON object per line, and the last line is
`{"call": {...}}`.

## `eval`

```sh
magpie-cli eval --labels <dir> --audio <dir> [--wav-cache <dir>] [--decode] [--json out.json]
```

Every `<name>.json` in `--labels` (except `TEMPLATE.json`) is one call:

```json
{"source": "...", "duration": 42.3,
 "turns": [{"start": 0.0, "end": 2.08, "role": "op", "speaker": "speaker 1",
            "emotion": "calm", "intensity": "normal", "expected_stress": 8}]}
```

`role`, `intensity` (default normal), `expected_stress`, `crying`, `shout` and `scream` are
optional; other fields are ignored. The audio is the file in `--audio` named `<name>.wav` or
starting with `<name>-`. Encoded audio (mp3 and similar) is not decoded by default: the harness
looks for `<wav-cache>/<name>.wav` and otherwise skips the call with the `ffmpeg` command that
would produce it. `--decode` runs that command itself, writing into `--wav-cache`.

The engine gets the labelled speaker turns (oracle speakers), so speaker errors cannot hide
affect errors. Per call, and in a TOTAL line over all calls:

- **stress per turn**: mean stress of the turn's speaker over the steps ending in
  `(start, end + 0.2]`;
- **calm turns** (calm, neutral, happy, joy) and **strong turns** (fearful, angry, sad and their
  variants at strong or peak intensity; anger, fear and sadness also at normal intensity): mean
  and range, separation (strong minus calm), strong turns read as calm (below 30);
- **call score** against the expected score, which is `magpie::score::call_score` over the
  labels' `expected_stress` as a 10 Hz track; absolute error and whether the band matches;
- **vocal events**: cry/shout/scream detection onsets (score at least 0.5) against labelled
  turns;
- **cost**: seconds of audio, wall time of the engine work, milliseconds per second of audio.

`--json` writes every number above, per turn, per call and in total. The exit code is 0 when the
harness ran, whatever the results.

## Licence

Apache-2.0.
