# Calibration

This page describes how the thresholds of the default (`deviation`) rule base were calibrated
on clean acted speech, which data was used and under which licences, the values that changed,
and the numbers on speakers the fit never saw.

**The result is a calibration on acted studio speech, not a validation.** Acted emotion is
louder, cleaner and more stereotyped than a real caller, and acted intensity is not distress.
The stress values, the call-score bands and the event floors stay **provisional** until
recordings rated by counsellors exist (plan in [evaluation](evaluation.md)).

## Data and licences

Only corpora whose licence allows commercial use are used to fit anything that ships. Every
fitted constant comes from the FIT speakers below; nothing is fitted on the held-out speakers
or on the staged calls.

| Corpus | Licence | What is used |
|--------|---------|--------------|
| CREMA-D | Open Database License 1.0 (database), Database Contents License 1.0 (contents) | 91 actors, 6 emotions (anger, disgust, fear, happy, neutral, sad), 12 sentences, intensity low / medium / high on one sentence |
| Berlin Emo-DB 2.0 | Creative Commons Attribution 4.0 | 10 speakers, 7 emotions (anger, boredom, disgust, fear, happiness, neutral, sadness); the items flagged ambiguous in 2.0 are left out |
| PVQD | Creative Commons Attribution 4.0 | not used in this round (voice-quality ratings, for a later breathiness / strain calibration) |

Attribution:

- H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova, R. Verma. CREMA-D:
  Crowd-sourced Emotional Multimodal Actors Dataset. *IEEE Transactions on Affective
  Computing* 5(4):377-390, 2014. doi:10.1109/TAFFC.2014.2336244. Licensed under the ODbL 1.0
  and the DbCL 1.0. magpie ships fitted numbers (a produced work), never the database.
- F. Burkhardt, A. Paeschke, M. Rolfes, W. F. Sendlmeier, B. Weiss. A database of German
  emotional speech. *Proc. Interspeech 2005*, pp. 1517-1520. Dataset: Berlin EmoDB 2.0,
  Zenodo, 2025, doi:10.5281/zenodo.17651657, CC BY 4.0. The fitted numbers are derived from it.
- P. R. Walden. Perceptual Voice Qualities Database (PVQD): database characteristics.
  *Journal of Voice*, 2020, doi:10.1016/j.jvoice.2020.10.001; dataset version 4, Mendeley
  Data, doi:10.17632/9dz247gnyb.4, CC BY 4.0.

No audio, label or per-speaker value of these corpora is stored in the repository.

## Synthetic calls

`train/build_sets.py` (standard library only) turns each corpus into one-speaker "calls":
a call opens with four neutral clips of one speaker (that speaker's usual voice, on which the
baselines warm up) and continues with the same speaker's other clips in a fixed pseudo-random
order, 0.4 s of silence between clips. Every clip is one labelled turn in the harness label
schema (emotion, intensity, an expected stress) plus the corpus level and an ordinal
intensity. CREMA-D gives two calls per actor (about 100 s each), Emo-DB one per speaker.

Speakers are split by their position in id order: positions 2, 5 and 8 of every ten are
held out. CREMA-D: 64 FIT actors (36 male, 28 female) and 27 held out (12 male, 15 female);
Emo-DB: 7 FIT speakers and 3 held out (speakers 09, 12, 15).

## Method

`magpie-cli calib` (built with the `calib` feature) runs the streaming engine once per call
with a trace of the fuzzy rule inputs of every scored step. The calibration then replays the
rules on those inputs with the engine's stress tracker. With the compiled constants the replay
reproduces the engine's stress to within 0.06 points; it cannot see the feedback of stress on
the baselines (they freeze while stress is high), so every change that was kept was confirmed
by a full engine run.

**Metrics** (all on turns, the opening clips left out):

- *ordinal*: per speaker, the Spearman correlation of the turn's mean stress with its ordinal
  intensity (CREMA-D: neutral 0 < low 1 < medium 2 < high 3 for anger, fear and sadness;
  Emo-DB: neutral and boredom 0 < sadness and disgust 1 < anger and fear 2), averaged over
  speakers;
- *calm* (neutral, boredom, happy at low intensity) against *strong* (anger, fear and sadness
  at high intensity; every Emo-DB anger, fear and sadness): means, separation, area under the
  ROC curve (AUC), strong turns read as calm (below 30);
- *neutral at 50 or more*: neutral turns whose mean stress is 50 or more;
- *event false alarms*: onsets of cry, shout and scream (rising to 0.5) inside neutral turns,
  per minute of neutral speech.

Every table also has a *lag-aware* row ("settle 1.0s"): the same metrics with each turn read
from 1 s after its start (`--settle`), so the stress tracker (time constant about 1 s) is not
charged for the previous clip; see [evaluation](evaluation.md#lag-aware-turn-stress). The
descent still maximises the plain objective.

**Search.** Each input's membership terms are scaled as a whole, one factor for the positive
and one for the negative breakpoints (so every term keeps its shape and order), and the stress
rules' weights take values from 0.2 to 1. The vocal-event rules (crying, screaming, shouting
detected) are not searched, and no rule is switched off. Inputs that only feed the
restricted-speech rules (voicing, speech modulation) are not fitted: the clean sets hold no
whisper and no noise, and those rules keep a whisper out of calm. Coordinate descent, fixed
order, ties keep the current value, on the FIT speakers of both corpora, maximising
`ordinal + AUC + separation / 100 - share of neutral turns at 50 or more`.

**Monotonic constraints.** On 150 real steps used as contexts, the stress is swept along more
pitch (0 to +20 st), a wider pitch range (z 0 to 6), a flatter spectrum (0 to +10 dB), more
loudness (0 to +15 dB) and a faster rate (z 0 to 4), which must never lower it, and along a
rougher voice (HNR -10 to 0 dB), which must never raise it as the voice gets smoother. A
Mamdani base with medium-concluding rules breaks these in some contexts already (a medium rule
that fires while high is active lowers the centroid), so a change may not add violations to
those of the shipped base. A test checks the constraints in a neutral context.

**Acceptance.** A change proposed on FIT is kept only if the held-out CREMA-D objective
improves and, on the staged calls (evaluation only), the separation does not fall by more than
2 % and the call-score error does not rise by more than 2 %; speed and memory may not get worse
by more than 2 %. This uses the held-out speakers as a validation set for accepting changes;
the Emo-DB held-out speakers were never used in a decision.

## Fitted values

| Input or rule | Before | After |
|---------------|--------|-------|
| `pitch_range_dev` normal | `tri(-1.0, 0.0, 1.0)` | `trap(-1.0, 0.0, 0.0, 2.0)` |
| `pitch_range_dev` high (wider range) | `trap(0.5, 1.5, INF, INF)` | `trap(1.0, 3.0, INF, INF)` |
| `pause_ratio_dev` low | `trap(-INF, -INF, 0.05, 0.15)` | `trap(-INF, -INF, 0.025, 0.075)` |
| `pause_ratio_dev` high (more pauses) | `trap(0.15, 0.35, INF, INF)` | `trap(0.075, 0.175, INF, INF)` |
| D10 (flatter spectrum while speaking faster) weight | 1.0 | 0.2 |

Every other membership, rule weight and event threshold keeps its first-guess value.

**Population pitch priors** (`baseline::PITCH_PRIOR_FEMALE`, `PITCH_PRIOR_MALE`), measured
with magpie's own pitch tracker on the neutral clips of the FIT speakers, for a future cold
start that does not let a speaker who is raised from the first word set their own baseline:

| | Speakers | Median of speaker medians | Between-speaker MAD | 10th to 90th percentile | Within-speaker MAD | Within-speaker range (p90 - p10) |
|-|----------|---------------------------|---------------------|-------------------------|--------------------|-------------------------------|
| female | 32 | 10.79 st (186 Hz) | 1.17 st | 8.51 to 13.50 st | 1.83 st | 8.90 st |
| male | 39 | 2.50 st (116 Hz) | 1.33 st | 0.37 to 6.57 st | 1.57 st | 7.45 st |

(semitones re 100 Hz). The engine does not use them yet.

## Results

Full engine runs, before (the first-guess constants) and after (the values above).

| Set | Ordinal | Calm | Strong | Separation | AUC | Strong read calm | Neutral at 50+ | Event FA / min neutral |
|-----|---------|------|--------|------------|-----|------------------|----------------|------------------------|
| CREMA-D held-out (27 actors), before | 0.333 | 52.8 | 60.5 | 7.7 | 0.714 | 2 / 81 | 64 / 105 | 1.11 |
| CREMA-D held-out, after | **0.368** | 52.1 | 60.3 | **8.2** | **0.728** | 2 / 81 | **58 / 105** | 1.11 |
| Emo-DB held-out (3 speakers), before | 0.435 | 50.2 | 62.4 | 12.3 | 0.733 | 2 / 65 | 6 / 12 | 0.00 |
| Emo-DB held-out, after | 0.439 | 49.3 | 62.2 | 12.9 | 0.735 | 2 / 65 | 6 / 12 | 0.00 |
| CREMA-D FIT (64 actors), before | 0.409 | 50.7 | 60.8 | 10.1 | 0.766 | 0 / 192 | 134 / 254 | 1.05 |
| CREMA-D FIT, after | 0.413 | 50.4 | 60.7 | 10.3 | 0.772 | 0 / 192 | 127 / 254 | 1.05 |

Plain and lag-aware rows of the same engine (the constants above), rerun later on the
held-out sets:

| Set | Metric | Ordinal | Calm | Strong | Separation | AUC | Strong read calm | Neutral at 50+ |
|-----|--------|---------|------|--------|------------|-----|------------------|----------------|
| CREMA-D held-out | plain | 0.365 | 52.0 | 60.4 | 8.3 | 0.726 | 2 / 81 | 60 / 105 |
| CREMA-D held-out | lag-aware (1 s) | 0.447 | 49.6 | 63.9 | 14.3 | 0.802 | 1 / 81 | 48 / 105 |
| Emo-DB held-out | plain | 0.440 | 49.1 | 62.2 | 13.1 | 0.734 | 2 / 65 | 6 / 12 |
| Emo-DB held-out | lag-aware (1 s) | 0.650 | 43.9 | 64.7 | 20.8 | 0.847 | 2 / 65 | 4 / 12 |

On the staged calls (evaluation only, not in the repository) the harness totals stay level:
calm 34.5 to 34.1, strong 53.0 to 52.7, separation 18.5 to 18.6, call-score mean absolute
error 27.2 to 27.2, band hits 6 / 18 both. Speed and memory are unchanged within measurement
noise (0.18 s of CPU for 60 s of audio, 8.8 MB peak memory, both builds).

**Logistic regression on the same inputs** (every rule input, missing-value indicators for
pitch, pitch range and rate, standardised, balanced classes, ridge 1; trained on the FIT steps
of calm and strong turns; stress = 100 p through the same tracker):

| Set | Ordinal | Calm | Strong | Separation | AUC | Strong read calm | Neutral at 50+ |
|-----|---------|------|--------|------------|-----|------------------|----------------|
| CREMA-D held-out | 0.373 | 37.0 | 54.9 | 17.8 | 0.767 | 8 / 81 | 13 / 105 |
| Emo-DB held-out | 0.610 | 44.4 | 68.4 | 24.0 | 0.839 | 1 / 65 | 7 / 12 |
| staged calls | - | 22.8 | 40.0 | 17.2 | 0.729 | 29 / 70 | 4 / 30 |

On clean held-out speech the logistic baseline separates calm from strong better than the
rules (AUC +0.04 and +0.10) and reads far fewer neutral turns at 50 or more; on the staged
calls it is worse than the rules (AUC 0.729 against 0.818) and reads 29 of 70 strong turns as
calm, so it does not transfer from acted studio speech to phone-like calls. Its largest
standardised weights are the shout score (+1.7), voicing (-0.7), the HNR (CPPS) deviation
(-0.6), a missing rate (-0.5), the tilt deviation (+0.4) and the loudness deviation (+0.3);
the pitch deviation carries almost nothing once the shout score (which contains it) is in.

## Limits and what is next

- Neutral speech still reads near 50 on these sets (calm mean about 50). The cause is
  structural, not a threshold: steps without a usable pitch (about 30 % of the neutral steps)
  leave only the restricted-speech rules, whose guard puts stress at 50, and those rules fire
  on ordinary speech whose voiced share of the last second is near 0.4. Fixing that needs
  whisper and noise recordings to calibrate the restricted-speech rules safely.
- A larger change (tilt terms twice as wide, D3 at 0.2) gave clearly better held-out numbers
  (CREMA-D ordinal 0.397, AUC 0.745, neutral at 50 or more 44 / 105) but lowered the staged
  separation by 3.2 %, so it was not kept.
- Scream false alarms on neutral speech (about 1 per minute, mostly male voices) are
  consistent with octave errors of the pitch tracker (+12 st) inside the +10 to +14 st scream
  ramp. Moving the ramp to +12 to +16 or +13 to +17 st halves them but loses the only
  scream the staged calls catch, so it was not kept; an octave-jump check in the detector is
  the better fix.
