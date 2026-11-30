# Performance

## Current numbers

Prosody front end (`frame::Prosody`, all analysers on), release profile, single thread, on a
4-core server, 60 s of synthetic voiced audio (a gliding harmonic series with a syllable
envelope and light noise), pushed in 100 ms chunks, best of three runs:

| Measure | Value |
|---------|-------|
| time per second of audio | 6.2 ms (about 160x faster than real time) |
| time per 10 ms frame | 62 us |
| peak resident memory of the whole process | 6.6 MB |

The fuzzy rules, trackers and call severity run a few times per second and cost far less
than the front end; they have not been timed separately yet.

## How to measure

```sh
make bench
# = cargo run --release -p magpie-affect --example prosody_speed
```

The example (`crates/magpie/examples/prosody_speed.rs`) prints frames, milliseconds per
second of audio and microseconds per frame. Peak memory comes from `/usr/bin/time -v` on the
same command (maximum resident set size). Run it on an otherwise idle machine: one build or
benchmark at a time.

## Where the time goes

Per 10 ms frame the front end runs YIN over a 49 ms window, two 1024-point FFTs (spectrum
and cepstrum) and a few passes over 25 ms of samples. The FFT is a simple radix-2 transform
chosen for clarity, not speed; the numbers above leave room for the engine, rules and
trackers on many concurrent calls per core.

## Rules

Every change that touches the signal path is measured for speed (ms per second of audio),
peak memory and, once the harness exists, accuracy. Accuracy numbers come with the eval
harness (see [evaluation.md](evaluation.md)).
