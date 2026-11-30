# magpie-cli

Command line for magpie. Planned commands:

- `analyze <file.wav>`: per-speaker readings, episodes and the call severity as JSON;
- `eval`: run magpie on labelled recordings and report accuracy (see
  [`docs/evaluation.md`](../../docs/evaluation.md)).

Today it only prints the library version: both commands arrive with the engine.

```sh
cargo run -p magpie-cli
```

## Licence

Apache-2.0.
