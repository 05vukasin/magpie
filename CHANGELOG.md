# Changelog

All notable changes to magpie are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0, minor versions may break the API.

## [Unreleased]

### Changed

- **Repository conventions**: crates live under `crates/` (`crates/magpie`, package
  `magpie-affect`, imported as `magpie`; `crates/magpie-cli`). Edition 2024, resolver 3, the
  compiler pinned in `rust-toolchain.toml` (1.100.0). Workspace lints: `unsafe_code` denied,
  `missing_docs` and clippy `all` + `pedantic` warned, CI fails on any warning. Release,
  profiling and fuzz profiles. `Makefile` (`check`, `fmt`, `lint`, `test`, `deny`, `bench`),
  `deny.toml` (permissive licences only) and a cargo-deny CI job. Documentation in `docs/`,
  a README per crate and a crate-level example that runs as a doctest. No numeric change.

### Added

- **Prosody front end** (#3): a streaming framer (output independent of how the samples are
  chunked), YIN pitch with voicing and frame-level jitter, frame level, short-term loudness,
  shimmer and causal pause detection, phone-band spectral shape (tilt, alpha ratio,
  Hammarberg index, HF ratio, flatness, centroid, roll-off) and CPPS with a hand-written FFT,
  and a robust per-speaker running baseline (histogram median and MAD, warm-up, freeze). One
  `FrameFeatures` every 10 ms, 24 ms latency. 16 tests on synthetic signals.
- **Fuzzy stress rules** (#3): a Mamdani engine with the `rule!` macro, the list of fired
  rules with their strength and an uncertainty band. Two rule bases: `legacy` (the reference
  rules, same numbers) and `deviation` (the default: cues relative to the speaker's own
  baseline; thresholds are first guesses until the eval harness exists). Possibly restricted
  speech (whispering, very quiet) is reported as `constrained` and never read as calm. 26
  tests.
- **Trackers** (#3): a random-walk Kalman filter, a Dirichlet tracker for category mixes
  (const generic, `f64` evidence) and a Beta tracker for yes/no events. Invalid input is
  ignored, nothing allocates after construction. 17 tests.
- **Call severity** (#2): episodes per speaker with hysteresis, merging and minimum durations,
  intensity from the worst seconds, confirmation on the lower edge of the uncertainty band,
  noisy-OR combination, floors for crying, screaming and yelling, a plain-language band and
  reasons with times. `call_score` for a whole call, `ScoreBuilder` for a live score. Every
  reference test with the same numbers, plus edge cases.
- **Research notes** (#2): `research/`, one note per cue (arousal and stress, crying,
  laughing, screaming, shouting, speaking rate and pauses, voice activity, voice changes,
  voice quality, whispering) with sources and licences.
- **Skeleton** (#1): the Cargo workspace, the README with the philosophy, a CLI stub,
  placeholders for `plugins/`, `train/` and `eval/`, and CI (fmt, clippy, test).
