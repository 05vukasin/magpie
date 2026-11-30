# magpie

Deterministic vocal affect: stress, emotion cues, vocal events and call severity from speech,
with as little neural network as possible.

> Status: skeleton. Nothing here is usable yet; modules arrive one pull request at a time.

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
   meaning of a whole call. Call severity is built from episodes (with hysteresis, minimum
   durations and confirmation on the lower edge of the uncertainty band), combined as
   independent evidence, never as a mean.

7. **Quiet is not calm.** Whispering or very restricted speech can mean the speaker cannot talk
   freely. magpie reports it separately and never reads it as low stress.

8. **Small and fast.** No ONNX runtime, no network and no unsafe code in the core; a fixed amount
   of state per speaker; every change is measured for speed (ms per second of audio), peak memory
   and accuracy.

## Layout (planned)

| Path | What |
|------|------|
| `magpie/` | core library (package `magpie-affect`, imported as `magpie`) |
| `magpie-cli/` | `analyze` a WAV file to JSON, `eval` against labelled recordings |
| `plugins/` | optional model plugins behind cargo features (off by default) |
| `train/` | scripts for tiny heads, clean data only |
| `eval/` | evaluation harness documentation |
| `research/` | per-cue notes: smallest existing models, licences, acoustic drivers, sources |

## Not for

Diagnosing people, lie detection, or any decision about a person made without a human. magpie
gives cues and their reasons to a person who decides.

## Licence

Apache-2.0, see [LICENSE](LICENSE).
