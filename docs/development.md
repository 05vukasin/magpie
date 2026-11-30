# Development

## Toolchain

The compiler is pinned in `rust-toolchain.toml` (1.100.0, with clippy and rustfmt), so a new
clippy release cannot break the build unexpectedly. Bump it deliberately and fix the new
lints in the same change. Edition 2024, resolver 3, no dependencies.

## Make targets

| Target | Command | When |
|--------|---------|------|
| `make check` | fmt + lint + test | before every push |
| `make fmt` | `cargo fmt --all -- --check` | |
| `make lint` | `cargo clippy --workspace --all-targets -- -D warnings` | |
| `make test` | `cargo test --workspace` | unit, integration and doc tests |
| `make deny` | `cargo deny check` | licences, advisories, bans (needs `cargo install cargo-deny`) |
| `make bench` | `cargo run --release -p magpie-affect --example prosody_speed` | speed of the front end, see [performance.md](performance.md) |

CI runs fmt, clippy and the tests on every pull request, and cargo-deny in a separate job.
Changes that touch only Markdown or `docs/` skip the build.

## Lints

Workspace lints (`[workspace.lints]` in the root `Cargo.toml`, `[lints] workspace = true` in
each crate): `unsafe_code` is denied (and the library also has `#![forbid(unsafe_code)]`),
`missing_docs` and clippy `all` + `pedantic` warn, and CI turns every warning into an error.
`module_name_repetitions`, `missing_errors_doc` and `must_use_candidate` are allowed.

An `#[allow]` is placed at the smallest scope with a one-line reason. The DSP modules
(`frame`, `pitch`, `energy`, `spectrum`, `baseline`) allow the `cast_*` lints module-wide:
converting sample counts and bin indices to floats is their arithmetic. Elsewhere `f64` to
`f32` narrowing goes through one helper (`narrow`). Tests that check numbers against the
reference implementation allow `float_cmp`: they compare exactly on purpose.

## One build at a time

magpie is developed on small shared machines. Run one heavy job at a time (a cargo build,
test or clippy, or a benchmark), never two in parallel, and do not run benchmarks while
something else is building: the numbers would be wrong and the machine would swap.

## Profiles

- `release`: fat LTO, one codegen unit, `panic = "unwind"` (a host can catch a panic on one
  stream and keep running), `opt-level = 3`. Speed numbers are measured with it.
- `profiling`: release with debug symbols and thin LTO, for profilers.
- `fuzz`: optimized with debug assertions and overflow checks, for a future fuzzer.

## Test data

Tests use synthetic signals only (sines, harmonic series, seeded noise, silence) and
synthetic stress tracks. No recorded speech is committed to this repository.
