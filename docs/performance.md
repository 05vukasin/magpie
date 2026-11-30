# Performance

## Current numbers

Release profile (fat LTO, portable: no `target-cpu=native`, so x86-64 code is SSE2 only),
single thread, on a shared 4-core server, 60 s of synthetic audio. Each figure is the median
of five runs of the same command, each run itself the best of its inner repetitions.

| Measure | Before | After |
|---------|--------|-------|
| `Engine::push`, whole engine (`engine_speed`) | 7.25 ms per s of audio (72.5 us per frame) | 4.08 ms per s (40.8 us per frame) |
| of which the prosody front end | 6.08 ms per s | 3.28 ms per s |
| of which the modulation analyzer | 0.67 ms per s | 0.48 ms per s |
| of which the rate tracker | 0.07 ms per s | 0.07 ms per s |
| of which the event detector and frame baselines | 0.64 ms per s | 0.33 ms per s |
| prosody front end alone, gliding voiced signal (`prosody_speed`) | 6.09 ms per s (60.9 us per frame) | 2.62 ms per s (26.2 us per frame) |
| `magpie-cli analyze --json` on a 60 s WAV, wall time of the whole process | 394 ms | 223 ms |
| peak resident memory of that process | 8.8 MB | 8.9 MB |

After the changes the engine runs about 245 times faster than real time on one core, and the
command line tool reads, analyses and prints a minute of audio in under a quarter of a
second. Every output is bit for bit the same as before (see below).

## How to measure

```sh
cargo run --release -p magpie-affect --example engine_speed   # whole engine, per stage
cargo run --release -p magpie-affect --example prosody_speed  # front end only (make bench)
```

`engine_speed` synthesises 60 s of voice-like audio in memory (phrases of 1.5 to 3 s with
pauses, an f0 that declines over each phrase and jumps between phrases, a 4 to 6 Hz syllabic
amplitude modulation, a louder and higher last third, light noise), pushes it to
`Engine::push` in 100 ms chunks and prints milliseconds per second of audio and microseconds
per 10 ms frame, best of five runs. The per-stage lines run the front end, the modulation
analyzer, the rate tracker and the event detector (with a learning baseline) separately on the
same signal; the residual (step aggregation, fuzzy rules, trackers, score) is what is left of
the engine time and is within the noise of the measurement.

The command line figure is the wall time of `magpie-cli analyze --json file.wav > /dev/null`
(median of five), peak memory from `/usr/bin/time -v` (maximum resident set size). Run on an
otherwise idle machine: one build or benchmark at a time.

## Where the time goes

Per 10 ms frame (after the changes):

- **Prosody front end, about 33 us.** Three 1024-point FFTs (spectrum, then log spectrum and
  cepstrum for CPPS) at about 3 us each; about 1 200 logarithms in `f64` for the spectral
  shape, the cepstral levels and the cepstral power; YIN, which costs about 5 us on a voiced
  frame and about 16 us on an unvoiced but audible one (every lag must be searched there).
- **Modulation analyzer, about 5 us.** Six biquads per sample in `f64`, a 128-point FFT, the
  27 by 150 syllabic grid and every fifth hop the 27 by 80 breathing grid.
- **Event detector and baselines, about 3 us.** Mostly the six frame baselines, which recompute
  median and MAD after every voiced frame (48 bisection steps on the histogram CDF each).
- **Rate tracker under 1 us, rules and trackers negligible** (they run once per 100 ms step).

## What was changed, and why the outputs do not move

Every change keeps the exact floating-point operations and their order; only the work that
cannot affect a result is skipped, or independent work is reordered. `f32` and `f64` additions
are not reassociated anywhere, and Rust does not contract `a * b + c` into a fused
multiply-add, so the vectorised loops give the same bits as the scalar ones. This was
verified by comparing every frame, modulation hop, engine step and call score on three 40 s
synthetic signals (Debug output, which prints every float exactly), and the full
`analyze --json` output on a 60 s WAV, byte for byte against the previous build. The existing
tests pass unchanged.

| Change | Effect (measured on the part it touches) |
|--------|------------------------------------------|
| FFT: per-stage contiguous twiddle tables and a tabulated bit reversal, butterflies over contiguous slices (vectorisable), first three stages fused in registers | one 1024-point FFT 10.8 us to 3.1 us |
| YIN: the difference function is computed four lags at a time (shared loads, four chains in flight) and only until the first dip below the threshold, the point at which the search stops anyway | voiced frame 14.9 us to 5.3 us; unvoiced frame unchanged (about 15.5 us) |
| CPPS: each in-band log level is computed once instead of twice (once for the mean, once for the log spectrum) | cepstral step 14.7 us to 13.0 us |
| Baseline: cumulative counts updated by one instead of rebuilt, the median bin by binary search over them, the bin position multiplied by the inverse width when the width is a power of two (exact), truncation instead of `floor` for positive values, a branch-free select in the MAD bisection | one baseline update 1.5 us to 0.66 us |
| Modulation: the syllabic and breathing DFT grids sum three grid points per pass (six chains in flight, each in the original order) | modulation analyzer 6.7 us to 4.8 us per hop |

The cost is memory: the FFT tables add about 9 KB per speaker (a 1024-point and a 128-point
transform), so a speaker in the engine now holds about 125 KB instead of 115 KB.

Tried and dropped: computing the bit reversal on the fly instead of a table (x86 has no
bit-reverse instruction: the FFT became 30 % slower); summing two or eight YIN lags at a time
(slower than four with this code generator).

Not done because they would change values: YIN through the FFT autocorrelation identity, a
real-input FFT (packing two real transforms into one complex one) and reassociated or fused
multiply-add sums. Each would gain more, at the price of results that are no longer bit for
bit those of the reference; they are left for a change that also updates the reference
values.

## Rules

Every change that touches the signal path is measured for speed (ms per second of audio),
peak memory and, once the harness exists, accuracy. Accuracy numbers come with the eval
harness (see [evaluation.md](evaluation.md)).
