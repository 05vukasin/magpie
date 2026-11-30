# magpie

Deterministic vocal affect: stress, emotion cues, vocal events and call severity from speech,
with as little neural network as possible.

> Status: early. The prosody front end, per-speaker baselines, trackers, fuzzy stress rules and
> call severity exist and are tested; the engine that wires them together, the vocal event
> detectors and the evaluation harness come next. Not ready for production use.

## Philosophy

1. **Change, not category.** People differ a lot. magpie does not ask "does this voice sound
   angry?" with a classifier trained on someone else's actors. It asks "how has THIS voice changed
   relative to its own normal in this conversation?": pitch level and range, loudness, speaking
   rate, pauses, voicing, jitter and shimmer, spectral tilt and high-frequency energy. Every cue
   is a deviation from a per-speaker running baseline.

2. **Deterministic and explainable.** Signal processing, Kalman / Dirichlet / Beta trackers and
   readable fuzzy rules. The same audio always gives the same numbers. Every output frame lists
   the rules that fired and carries an uncertainty band, so a person can see why a value is high.

3. **As little neural network as possible.** Rules first. Where rules cannot reach the bar (for
   example telling crying from laughing), a tiny head: logistic regression or an MLP of a few
   thousand weights, shipped as readable JSON. Large models (speech emotion recognisers, audio
   tagging networks) are optional plugins behind cargo features, never bundled, never required.

4. **Clean licences only.** Code is Apache-2.0. Anything that ships was trained on data that
   allows commercial use (CC0, CC-BY, CC BY-SA, ODbL, or recordings with a rights assignment),
   and every dataset and model is recorded in a manifest with its source, revision, checksum and
   licence. Outputs of models with non-commercial licences are never used as training labels.

5. **Built for the telephone.** 8 kHz narrowband audio with automatic gain control flattens
   loudness, so cues that survive the phone band (spectral balance, voicing, rhythm, pitch
   relative to the speaker) matter more than raw level.

6. **Judge a call by its worst moments.** People do not average: one or two outbursts change the
   meaning of a whole call. The call score is built from episodes (with hysteresis, minimum
   durations and confirmation on the lower edge of the uncertainty band), combined as
   independent evidence, never as a mean. It is a vocal distress level, not a risk assessment,
   in five provisional bands: calm / mild, noticeable, moderate, marked, severe (vocal). Safety
   alerts (screaming, a third voice shouting, a call cut off after a peak, restricted speech)
   and the change from the start to the end of the call are reported beside it.

7. **Quiet is not calm.** Whispering or very restricted speech can mean the speaker cannot talk
   freely, and a flat, frozen voice can mean shock rather than calm. magpie reports them
   separately and never reads them as a confident calm.

8. **Small and fast.** No ONNX runtime, no network and no unsafe code in the core; a fixed amount
   of state per speaker; every change is measured for speed (ms per second of audio), peak memory
   and accuracy.

## Layout

| Path | What |
|------|------|
| `crates/magpie/` | core library (package `magpie-affect`, imported as `magpie`) |
| `crates/magpie-cli/` | `analyze` a WAV file to JSON, `eval` against labelled recordings (planned) |
| `docs/` | introduction, concepts, architecture, development, evaluation, performance |
| `plugins/` | optional model plugins behind cargo features (off by default, planned) |
| `train/` | scripts for tiny heads, clean data only (planned) |
| `eval/` | evaluation harness documentation |
| `research/` | per-cue notes: smallest existing models, licences, acoustic drivers, sources |

## How good is it?

Not measured yet. The ported parts reproduce the reference implementation's numbers, and the
front end behaves as expected on synthetic signals, but that is correctness, not accuracy on
real speech. The evaluation harness is the next piece of work; accuracy numbers will be
published in [docs/evaluation.md](docs/evaluation.md) with the corpus and commit they were
measured on.

## How fast?

The prosody front end (pitch, energy, pauses, spectral shape, CPPS) runs at 6.2 ms per second
of audio, 62 us per 10 ms frame, with a peak resident memory of 6.6 MB, single thread on a
4-core server (release build, 60 s of synthetic voiced audio). Details and how to reproduce:
[docs/performance.md](docs/performance.md).

## Build

Rust 1.100.0 (pinned in `rust-toolchain.toml`, installed automatically by rustup). No
dependencies.

```sh
make check   # cargo fmt --check, clippy -D warnings, tests
make bench   # speed of the prosody front end
```

## Documentation

- [docs/introduction.md](docs/introduction.md): what magpie is and its state today
- [docs/concepts.md](docs/concepts.md): baseline-relative cues, trackers, fuzzy rules, episodes
- [docs/architecture.md](docs/architecture.md): modules and data flow
- [docs/development.md](docs/development.md): make targets, lints, conventions
- [docs/evaluation.md](docs/evaluation.md) and [docs/performance.md](docs/performance.md)
- [CHANGELOG.md](CHANGELOG.md)
- API documentation: `cargo doc --open -p magpie-affect`

## Not for

Diagnosing people, risk assessment, lie detection, or any decision about a person made without a
human. magpie gives cues and their reasons to a person who decides. It scores whatever voices
it is given: feed it the caller only, never the voice of a product's own staff.

## Licence

Apache-2.0, see [LICENSE](LICENSE).
