# Evaluation harness

`magpie-cli eval` compares magpie's output with labelled recordings: stress in calm versus strong
turns, call severity versus the expected score, vocal event recall and false alarms per minute,
speed (ms per second of audio) and peak memory. No audio and no labels from research-only corpora
are stored in this repository; the harness reads them from a path given on the command line.
