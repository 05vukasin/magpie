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
| FSD50K | dataset CC BY 4.0; only clips whose own licence is CC0 1.0 or CC BY 3.0 | vocal event clips (crying, screaming, shouting, laughing, whispering, sighs and breathing) and speech negatives; see [Vocal events](#vocal-events) |
| BERSt | Creative Commons Attribution 4.0 | the same speakers' normal and shouted phrases recorded on smartphones; see [Vocal events](#vocal-events) |
| Thorsten-Voice emotional v02 | Creative Commons Zero 1.0 | one speaker, the same sentences neutral, angry, sleepy and whispered; an extra held-out check only |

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

Every other membership and rule weight keeps its first-guess value; the crying and laughing
thresholds were fitted later ([Vocal events](#vocal-events)).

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

## Vocal events

The event detectors (crying, laughing, shouting, screaming, possibly restricted speech) were
evaluated on clip corpora that allow commercial use and two of them (crying, laughing) were
recalibrated. As above, this is acted or crowd-sourced audio, not real callers.

### Data

| Corpus | Licence | Clips used | Split |
|--------|---------|------------|-------|
| FSD50K (Fonseca et al. 2022) | dataset CC BY 4.0; clips CC0 1.0 or CC BY 3.0 only | 3,016: crying 115, screaming 326, shout or yell 355 + 183, laughter or giggle 944 + 151, whispering 220, sigh / gasp / breathing (other) 618, speech negatives 500 | by Freesound uploader (no uploader on both sides): 708 FIT, 305 HELD-OUT uploaders |
| BERSt (Tuttosi et al. 2025) | CC BY 4.0 | 4,520 phrases, shout (shouted or screamed) or no-shout | the corpus' own speaker splits: train and validation FIT, test HELD-OUT |
| CREMA-D, Emo-DB 2.0 | see above | the one-speaker calls of the stress calibration, as hard negatives (acted emotional speech) | their FIT / HELD-OUT speakers |
| Thorsten-Voice emotional v02 (Mueller and Kreutz 2021) | CC0 1.0 | 100 sentences each neutral, angry, sleepy and whispered (one male speaker) | extra held-out check |

Most FSD50K crying clips are infants or small children (about 400 Hz and up, the opposite of
an adult caller). A crying clip whose title names one is reported as `cry-infant` and is
neither a positive nor a negative of the crying detector; the 53 others (adult or unknown) are
the crying positives: 44 FIT, 9 HELD-OUT. The held-out crying numbers are therefore very
uncertain.

Attribution:

- E. Fonseca, X. Favory, J. Pons, F. Font, X. Serra. FSD50K: an open dataset of human-labeled
  sound events. *IEEE/ACM Transactions on Audio, Speech, and Language Processing* 30:829-852,
  2022. Dataset: https://zenodo.org/records/4060432 (CC BY 4.0). Every clip used is credited
  with its Freesound id, title, uploader, link and licence in
  [ATTRIBUTION-FSD50K.md](ATTRIBUTION-FSD50K.md) (CC BY 3.0 clips require it).
- P. Tuttosi et al. BERSting at the Screams: A Benchmark for Distanced, Emotional and Shouted
  Speech Recognition. *Computer Speech and Language*, 2025; arXiv:2505.00059. Dataset:
  Rosie-Lab/BERSt on Hugging Face, CC BY 4.0.
- T. Mueller, D. Kreutz. Thorsten-Voice Dataset 2021.06 emotional (2.0). Zenodo, 2021,
  doi:10.5281/zenodo.5525023, CC0 1.0 (no attribution required; cited as a courtesy).

No audio, label or per-clip value of these corpora is stored in the repository; magpie ships
only the fitted thresholds below.

### Method

`train/build_events.py` (standard library only) writes a manifest: one row per clip with its
classes, split, group and lead-in. The engine reads events relative to the speaker's own
baseline, so where the corpus has the same speaker's ordinary speech the clip is played after
a **lead-in** of it: for BERSt, the first (normal effort) no-shout phrase of each of the
speaker's recordings, the clip's own recording first, up to 4 s; for Thorsten, 12 s of the
neutral reading of other sentences. FSD50K has no same-speaker neutral speech, so every
FSD50K clip is a **cold start**: the baseline warms up on the clip itself after 1 s of voiced
frames, which is how a caller who cries or shouts from the first word is read.

`magpie-cli calib events-dump` (built with the `calib` feature) resamples every clip to
16 kHz (the WAV reader's windowed-sinc resampler), plays it through the simulated telephone
channel (`--phone phone`) or not (`none`), runs the streaming engine and stores the engine's
event scores per 100 ms step of the clip and the detector inputs of every 10 ms frame
(`magpie::events::trace`). `calib events-eval` reports the metrics; `calib events-fit`
searches the settings by replaying the detectors on the recorded inputs (about one second
per evaluation of 6,000 clips). A replay is exact on the settings the dump was made with; with
new settings it misses only the feedback of events on the baseline (the engine freezes it
while an event is active), so every result below is a full engine run.

**Metrics.** A detector fires on a clip when its score goes above 0.5 at any step of the clip.
Recall is the share of the positive clips (crying: `cry`; laughing: laughter and giggle;
shouting: shout or yell and BERSt shouts; screaming: screaming; restricted: whispering) on
which it fires; specificity the share of negative clips on which it stays quiet (speech, the
BERSt no-shout phrases, Thorsten neutral, acted emotional calls and the clips of unrelated
classes: a shout is not a negative of the scream detector, acted anger not a negative of the
shout detector); balanced accuracy the mean of the two; false alarms per minute the onsets on
the speech negatives over their minutes of non-pause frames.

**Objective and constraints.** Coordinate descent (fixed order, ties keep the current value),
per detector, on the FIT clips through the phone channel: balanced accuracy plus a quarter of
the AUC of the per-clip maxima (without that smooth term no single step moves a detector that
never reaches 0.5 yet), minus a steep penalty once the false alarms on speech pass a ceiling:
0.05 per minute for crying (a crying flag on a calm caller is costly), 0.5 for laughing, 1 for
shouting, 0.3 for screaming and restricted speech. Every candidate keeps each membership's
`lo` below its `hi`, so each detector stays a `min` / `max` of ramps that never fall as their
cue grows (the monotonic constraints). A change is kept only if the HELD-OUT metrics improve
with and without the phone channel, and the staged calls (evaluation only) do not lose more
than 2 % of separation or gain more than 2 % of call-score error, and no more strong turns
read as calm.

### Why crying never fired, and the structural change

On the FSD50K adult crying clips through the phone channel the former rule needed, on the
same frames, a paced sob pattern (above 0.5 on 16 % of the frames), a pitch rise over the
speaker's baseline (9 %: in a cold start the baseline is the crying voice itself) and lower
periodicity (10 %: these cries stay harmonic), then 2 s of the last 3 s above 0.6. It fired
on 0 of 44 FIT clips. Three structural changes, each with a setting that turns it off:

- the pitch rise is measured from the lower of the speaker's baseline and the nearer
  population pitch prior (`baseline::PITCH_PRIOR_FEMALE` / `MALE`, measured on CREMA-D and
  Emo-DB, above) plus `cry_prior_st`, so a caller crying from the first word still shows a
  rise;
- the rise counts only while f0 is also high for the population (`cry_abs_lo_st` to
  `cry_abs_hi_st` over the prior median): with the prior anchor alone the read neutral
  sentences of Thorsten fired crying on 11 % of the clips;
- the sob pattern is held (`cry_sob_release_ms`), so the paced bursts and the voice cues need
  not coincide frame by frame.

A branch where pitch alone carries the voice evidence (`cry_pitch_weight`) found more crying
on FSD50K but fired on 9 of the 16 staged calls without crying (emotional film and acted
speech reaches crying pitch); it stays off (0).

### Fitted values

| Setting | Before | After |
|---------|--------|-------|
| `cry_prior_st` (new) | off (infinite) | 1 st over the prior median |
| `cry_abs_lo_st` .. `cry_abs_hi_st` (new) | off | 6 .. 8 st over the prior median (female: 263 to 296 Hz; male: 163 to 183 Hz) |
| `cry_sob_release_ms` (new) | 0 (off) | 1000 |
| `cry_f0_lo_st` .. `cry_f0_hi_st` | 1.5 .. 4.5 | 0 .. 6 |
| `cry_breath_strength_lo` .. `hi` | 0.2 .. 0.4 | 0.15 .. 0.25 |
| `cry_min_bursts` | 2 | 1 |
| `cry_burst_hi_ms` | 300 | 400 |
| `laugh_hz_lo` .. `laugh_hz_hi` | 3.5 .. 7 Hz | 3 .. 8 Hz |
| `laugh_strength_lo` | 0.4 | 0.5 |
| `laugh_cv_lo` .. `laugh_cv_hi` | 0.15 .. 0.35 | 0.3 .. 0.55 |
| `laugh_breathy_lo` .. `laugh_breathy_hi` | 0.2 .. 0.4 | 0.1 .. 0.2 |

Shouting, screaming and restricted speech keep their settings: their fits did not improve the
held-out numbers (shouting: the false-alarm ceiling cost half the recall, the held-out
balanced accuracy fell from 0.656 to 0.577; screaming: 0.501 to 0.506 with more false alarms;
restricted: recall 0 to 14 % of the held-out whispers for three times the false alarms on
speech, while the restricted score feeds the never-calm guard of the stress rules).

### Results

Full engine runs, HELD-OUT clips (FSD50K and BERSt; recall / specificity / balanced accuracy /
false alarms per minute of speech):

| Detector | Channel | Before | After |
|----------|---------|--------|-------|
| crying (9 adult clips) | phone | 0/9, 99.8 %, 0.499, 0.04 | 1/9, 98.8 %, 0.549, 0.07 |
| crying | clean | 0/9, 99.8 %, 0.499, 0.00 | 1/9, 98.6 %, 0.549, 0.03 |
| laughing (208 clips) | phone | 23/208, 99.3 %, 0.552, 0.04 | 42/208, 98.4 %, 0.593, 0.18 |
| laughing | clean | 28/208, 99.2 %, 0.563, 0.07 | 55/208, 97.0 %, 0.617, 0.38 |
| shouting (327 clips) | phone | 114/327, 96.4 %, 0.656, 1.02 | unchanged |
| shouting | clean | 137/327, 95.4 %, 0.687, 1.28 | unchanged (95.2 %, 1.31) |
| screaming (99 clips) | phone / clean | 1/99 / 3/99 | unchanged |
| restricted (35 whisper clips) | phone / clean | 0/35 / 0/35 | unchanged |

Confusion on the HELD-OUT clips through the phone channel, after (share of clips on which
each detector fires):

| Class | Clips | cry | laugh | shout | scream | restricted |
|-------|-------|-----|-------|-------|--------|------------|
| crying (adult) | 9 | 11.1 % | 0 % | 11.1 % | 0 % | 0 % |
| crying (infant) | 10 | 20.0 % | 0 % | 0 % | 0 % | 10.0 % |
| laughing | 208 | 1.0 % | 20.2 % | 3.4 % | 0.5 % | 1.0 % |
| screaming | 99 | 1.0 % | 4.0 % | 6.1 % | 1.0 % | 0 % |
| shouting (FSD50K) | 89 | 2.2 % | 1.1 % | 2.2 % | 1.1 % | 1.1 % |
| shouting (BERSt) | 238 | 0 % | 0 % | 47.1 % | 1.3 % | 0 % |
| whispering | 35 | 5.7 % | 8.6 % | 0 % | 0 % | 0 % |
| sigh, gasp, breathing | 165 | 3.6 % | 3.6 % | 0.6 % | 0 % | 4.8 % |
| speech (FSD50K) | 127 | 1.6 % | 3.9 % | 3.9 % | 3.1 % | 2.4 % |
| speech (BERSt no-shout) | 291 | 0 % | 0 % | 5.5 % | 0.3 % | 0 % |

Acted emotional calls (CREMA-D held-out, 54 calls of about 100 s; before by replay): a cry
event in 0 % before and 1.9 % after through the phone channel (0 % and 0 % clean), a laugh
event in 22 % before and 52 % after (28 % and 61 % clean).

Thorsten (extra check, same sentences, after 12 s of the speaker's neutral reading): angry
reads higher stress than neutral for 98 of 100 sentences (phone) and 100 of 100 (clean), and
fires shouting on 91 % and 90 %; sleepy reads lower arousal than neutral for 63 of 100
(phone) and 30 of 100 (clean) sentences and never sets the low-arousal flag (it needs 10 s of
speech); whispering never fires restricted speech, before or after. Its whispered frames keep a
voicing probability of 0.3 to 0.6 and a flatness below 0.2 on 60 % of the frames, and the
files are loudness-normalised, so neither the unvoiced nor the quiet cue carries.

On the staged calls (phone channel, evaluation only, not in the repository): separation
20.6 to 23.6, call-score error 22.8 to 15.7, band hits 7 to 10 of 18, strong turns read calm
4 of 69 both; lag-aware separation 20.8 to 24.1 and strong read calm 5 to 4 of 69. Crying
onsets: 2 in the 2 crying calls (0 before) and 4 in the 16 others (1 before), 2 of them in a
fear-to-scream call. One calm call loses its band (error 13.7 to 42.7): crying evidence below
the event threshold raises its stress through the crying rule (fixed since, see
[Crying rule input](#crying-rule-input)). Engine speed (4.1 ms per s of audio) and peak memory
(8.3 MB) are unchanged.

### Crying rule input

Before a crying event starts, the crying score grows with the time the frame evidence has
held (0.5 at the 2 s entry time). The stress rule "crying detected" read that growing score,
so a few seconds of sub-threshold evidence raised a calm caller's stress. The rule now reads the
crying score only above 0.45 (1.8 s of the 2 s), and 0 below; the call-score floors, which
count only the event itself, are unchanged. Staged calls (phone channel, evaluation only):

| Rule input | Separation | Call-score error | Band hits | Strong read calm | Lag-aware separation | The calm call |
|------------|-----------:|-----------------:|----------:|-----------------:|---------------------:|--------------:|
| score (before) | 23.6 | 15.7 | 10 / 18 | 4 / 69 | 24.1 | 42.7 |
| cry, shout and scream from 0.5 | 22.6 | 16.3 | 11 / 18 | 5 / 69 | 22.9 | 12.4 |
| cry from 0.5 | 23.1 | 14.1 | 11 / 18 | 4 / 69 | 23.4 | 13.8 |
| **cry from 0.45 (kept)** | **23.2** | **14.1** | **11 / 18** | **4 / 69** | **23.6** | **13.8** |
| cry from 0.4 | 23.6 | 14.3 | 10 / 18 | 4 / 69 | 24.0 | 17.4 |

Gating shouting and screaming too cost separation and one more strong turn read as calm: their
score before the event is held at 0.5 during the hold time and is real evidence on strong
turns. From 0.5 the two crying calls lose their onset evidence (separation -2.1 %). The clean
held-out stress metrics of CREMA-D and Emo-DB do not change (ordinal 0.370 and 0.442, AUC 0.727
and 0.734; lag-aware 0.451 and 0.649).

### Whisper cue

Whispered frames of a loudness-normalised recording keep the speaker's level and often a
voicing probability of 0.3 to 0.6, so the unvoiced, flat and quiet cues miss them. Two cues
after Carlin et al. (2006) were added to the frame features: the energy ratio `er` (2.5 to
3.4 kHz over 0.3 to 1 kHz, their ratio moved inside the phone band) and the CPPS of every frame
`cpps_all` (the front end already computed it on unvoiced frames; the cepstrum whitens the
spectrum, as their LPC residual does). Measured on the dumps (phone channel):

- per unvoiced frame neither separates whisper from speech: unvoiced consonants are just as
  aperiodic and bright (median CPPS 6.1 to 6.2 dB for whisper, 6.5 to 7.4 dB for speech);
- on the frames the pitch tracker calls voiced they do: Thorsten whisper CPPS 6.5 dB against
  8.9 dB neutral, energy ratio -16 dB against -33 dB. So the cue reads every speech frame,
  voiced or not;
- absolute values depend on the speaker and channel (absolute CPPS fired on 57 % of the Emo-DB
  calls, an absolute energy ratio on no whisper of the darker Thorsten voice), so both are
  measured against the speaker's running means over voiced frames (1 s of voiced frames
  first): `min(CPPS drop, energy ratio rise)`, fuzzy OR with the former frame membership,
  then the same 2 s in 3 s window.

FSD50K whispering clips are all cold starts, with no ordinary speech of the speaker before
them, so the FIT positives cannot set the speaker-relative thresholds. They were chosen on the
FIT negatives only: the most permissive point of a grid (CPPS drop from 2, 3 or 4 dB, energy
ratio rise from -5, 0 or 5 dB) that adds no FIT CREMA-D call and keeps false alarms under the 0.3 per minute
ceiling: CPPS drop 2 to 4 dB, energy ratio rise 5 to 15 dB. More permissive points fired on 5
to 51 % of the FIT CREMA-D calls. One FIT Emo-DB call (3 minutes of acted speech) fires once on
every setting until the cue is off. A cold-start form (no clearly periodic frame in 3 s of
speech) found FSD50K whisper on 38 to 45 % of clips but speech on 22 to 40 % and breathing on
26 to 36 %; it was not kept.

Full engine runs (restricted speech; recall / specificity / false alarms per minute of speech):

| Set | Channel | Before | After |
|-----|---------|--------|-------|
| FIT (FSD50K whispers, cold) | phone | 4/185, 99.6 %, 0.02 | 4/185, 99.5 %, 0.02 |
| FIT | clean | 3/185, 99.4 %, 0.03 | 3/185, 99.3 %, 0.05 |
| HELD-OUT (35 FSD50K whispers, cold) | phone | 0/35, 99.5 %, 0.02 | 0/35, 99.0 %, 0.03 |
| HELD-OUT | clean | 0/35, 99.0 %, 0.08 | 0/35, 98.9 %, 0.08 |
| Thorsten whisper after 12 s of neutral reading | phone | 0 / 99 | 33 / 99 |
| Thorsten whisper | clean | 0 / 99 | 41 / 99 |
| Thorsten neutral, angry, sleepy | both | 0 / 300 | 0 / 300 |

Held-out clips that fire through the phone channel: speech 2.4 to 3.1 %, laughing 1.0 to
1.9 %, screaming 0 to 2.0 %, shouting 1.1 to 2.2 %, sigh / gasp / breathing 4.8 % (unchanged),
acted calls and BERSt phrases 0 % (unchanged). The other detectors and the staged calls are
unchanged (the restricted score feeds the never-calm guard; no staged turn changed). Engine
speed 4.33 to 4.37 ms per s of audio (+1 %), peak memory 8.25 to 8.30 MB.

### Limits

- Crying recall stays low (3 of 44 FIT and 1 of 9 HELD-OUT adult clips through the phone
  channel, 2 of 44 and 1 of 9 clean): the detector is tuned to almost never fire on speech. Real adult crying over the phone, recorded with
  consent, is needed to go further.
- Restricted speech: the whisper cue needs about 1 s of the caller's ordinary voiced speech
  first, so a caller who whispers from the first word is still missed (0 of 35 held-out
  FSD50K whispers, all cold starts). Its thresholds rest on one whispering speaker (Thorsten,
  a check set) and on negatives; real whispered calls are needed to set them.
- Shouting from a cold start (FSD50K) is almost never found: every shout cue is relative to
  the speaker's baseline, which a cold start learns from the shout itself.

## Restricted speech and event counts on ordinary speech

The second evaluation set ([evaluation](evaluation.md#second-primary-evaluation-eval2): held-out
CREMA-D, Emo-DB, BERSt and Thorsten speakers in synthetic calls, phone channel) showed two
false-alarm problems that the clip sets could not: possibly restricted speech on 662 of 949
calm turns, and 1,218 scream onsets in a set with no screams.

### Restricted speech held over 3 s

Every one of the 662 calm turns was flagged through the constrained rules (C1 to C4 of the
deviation rule base), none through the restricted-speech event. The rules read the last second
of the speaker's frames, and at the edges of every sentence that second holds speech followed
or preceded by room tone. The room tone is often not a pause: after the phone channel's gain
control lifts it during the silence it sits 1 to 3 dB above the noise floor plus the 9 dB
margin, and digital silence between clips pins the floor of the minimum statistic far below
it. So for 3 to 6 steps (0.3 to 0.6 s) at each sentence edge the "speech" of the last second is
mostly unvoiced, still modulated by the speech-to-tone transition, and 12 to 18 dB under the
speaker's voiced level: whisper-like by C1 and C2, hushed by C3. A whisper or a hushed voice is
sustained instead: on the whispered turns of the set the degree is above 0.5 on almost every
step.

The engine now reports the constrained degree capped by `ramp_up(share, 0.6, 0.8)`, `share`
being the part of the last 3 s of read steps (before the current one) on which the degree was
above 0.5, so about 2 s of whisper-like speech must come first. This changes what is reported
(`Frame::restricted_speech`, `Reading::constrained` and the call score's restricted-speech
seconds and alert); the never-calm guard inside the rules still reads the step's own degree.

| Set (phone channel) | Calm turns flagged restricted, before | After | Whispered turns flagged |
|---------------------|---------------------------------------:|------:|------------------------:|
| eval2, CREMA-D | 532 / 635 | 8 / 635 | - |
| eval2, BERSt | 100 / 268 | 0 / 268 | - |
| eval2, Emo-DB | 14 / 19 | 0 / 19 | - |
| eval2, Thorsten | 16 / 27 | 2 / 27 | 9 / 9 before and after |
| staged calls (evaluation only) | 32 / 103 | 3 / 103 | - |

Stress, separation, call scores and band hits are bit-identical on both sets, and the clip
metrics of the event detectors do not change (the restricted-speech event is not involved).

Two alternatives were measured and not kept:

- **Digital silence out of the noise floor** (frames under -60 dBFS no longer set the minimum
  statistic): calm turns flagged 662 to 654 only, because the lifted room tone stays above the
  margin; call-score error +1.6 % on eval2.
- **The sustained value in the never-calm guard too**: separation 12.6 to 18.0 on eval2 and
  23.2 to 25.7 on the staged calls, but strong turns read as calm rose from 1 to 35 (eval2,
  mostly CREMA-D sadness) and from 4 to 8 (staged). On acted sad and fearful turns the
  sentence-edge guard is what keeps the stress out of calm today; their other cues match the
  neutral turns in the rules. A sadness or withdrawn cue is needed before the guard can
  require sustained evidence. The calm turns' mean stress therefore stays near 47 on eval2.

### Scream and shout counts

The evaluation harness counted a detection when an event score reached 0.5. Shouting and
screaming are held at exactly 0.5 while their hold time runs, which is not an event (the engine,
the call-score floors and `calib events-eval` all use "above 0.5"), so every short pitch spike
counted. Counted above 0.5, eval2 has 6 scream onsets in all (on BERSt shouted or
strongly emotional turns and CREMA-D anger) and the shout detector fires on 75 of 104 shouted
BERSt turns and on 7 of 242 neutral BERSt turns, 0 of 608 neutral CREMA-D turns, 0 of 19
Emo-DB and 0 of 27 Thorsten neutral turns; acted anger is often shouted (CREMA-D anger at
unspecified intensity 62 of 113 turns) and is not a negative of the shout detector.

The pending plateau itself still feeds the stress rule "screaming detected" (0.5 reads as 0.67
"yes"): screaming reaches it on 173 of 608 neutral CREMA-D turns and 23 of 27 Thorsten neutral
turns, from one or two frames where a pitch error meets a consonant. Letting the pending score
grow with the time its entry condition held (0.5 only at the entry time) raised the eval2
separation by 9 % but the call-score error by 6 % (eval2) and 11 % (staged): the strong calls
lose peaks that rested on these plateaus. It was not kept; an octave check inside the scream
pitch path should come first.

### Calm turns: what holds the stress near 47 (measured, nothing shipped)

The calm turns of eval2 read about 47 on average. A round of measurements looked for changes
that lower it without reading distressed speech as calm; none passed the acceptance rule, and
the engine is unchanged. What was learned:

- **The scream plateau is a harmonic-error cue.** On neutral eval2 turns the frames that raise
  the scream score sit 14 to 20 semitones over the speaker's median (quartiles): the pitch
  tracker reports two or three times the true f0 when the phone band removes the fundamental
  (a male voice near 120 Hz reads near 360 Hz). Roughness then reads high too, since the
  analyzer removes only the roughness explained by the (wrong) f0. Frames of acted anger, fear
  and sadness show the same pattern, more often, so the plateau carries part of the strong
  calls' peaks. Requiring the median f0 of the last 500 ms of voiced frames to be raised as
  well, or cutting frames exactly 12 or 19 semitones over that median, lowered the calm mean by
  0.5 to 2 points and raised the call-score error by 2 to 10 %.
- **Sadness after the phone channel** (FIT speakers, `calib dump --phone phone`): acted CREMA-D
  sadness is not lower in pitch than the speaker's neutral (median pitch deviation -0.9 to
  +2.0 st against +0.8 st for neutral) and its loudness difference disappears under the gain
  control. What remains is a lower voiced share of the speech (0.23 to 0.28 against 0.50; Emo-DB
  0.29 against 0.61) and a lower CPPS than the speaker's usual (-0.4 to -1.3 dB against
  +0.85 dB). A low voiced share is what the whisper-like rules read, so the never-calm guard is
  today the main reason acted sad turns stay out of calm.
- A rule "breathier and less voiced than usual, pitch not raised -> medium" with the guard
  reading only sustained restricted speech gave the best balance: eval2 separation +35 % and
  call-score error -1.5 %, staged separation +5.5 %, but strong turns read as calm rose from 1
  to 11 on eval2 (acted sadness just under 30) and from 4 to 6 on the staged calls (a crying
  and a fear-to-scream turn, whose only not-calm cue before their events is the guard), and the
  staged call-score error rose by 2.3 %. A rule on lower pitch with a breathier or slower voice
  fired on calm staged speech (staged separation -13 %). Counting only unvoiced frames within
  15 to 20 dB of the speaker's voiced level in the voiced share (so room tone at sentence edges
  stops reading as little voicing) moved the calm mean by less than one point.

`calib dump` takes `--phone` (as `eval` does) so the rule inputs of the FIT speakers can be
read through the simulated telephone channel.

### Harmonic errors of the pitch tracker (shipped)

On neutral phone-channel speech the f0 the tracker reports, measured against the speaker's own
median, has a second mode 15 to 19 semitones up: two or three times the true f0 when the
fundamental is missing, in runs of one to four frames (10 to 40 ms). With the earlier octave
checks 7.3 % of the voiced frames of neutral turns sat more than 16 semitones over the median
(acted calls of 8 held-out CREMA-D speakers and one Thorsten speaker; 15 to 21 % for the low
male voice). Two additions to the tracker ([`pitch` module docs](../crates/magpie/src/pitch.rs)):

- a **third check** (`3 tau` and `tau / 3`, also in the short continuity term), which corrects a
  synthetic phone-band voice whose third harmonic dominates but moves few real frames: on real
  speech the true period of these frames is rarely better supported than the wrong one;
- a **speaker check**: a frame 16 semitones or more over the median of the speaker's last
  2.5 s of voicing (once 1.5 s is in) is folded to half or a third of its f0 when that lag's
  normalised difference is at most 0.3 above the frame's; from the tenth such frame in a row the
  readings are followed, so a real rise is delayed by about 100 ms, not hidden.

The thresholds were chosen on the two primary evaluations ([acceptance
rule](evaluation.md#acceptance-rule)). A lower threshold (10 or 12 semitones) or a narrower
margin was rejected: 10 and 12 semitones fold real raised voices of acted anger and sadness
in the staged calls (more strong turns read as calm), a speaker check started after 0.5 s of
voicing set a speaker's baseline on folded values (a calm turn then read 83), and margins of
0.1 or less changed almost nothing.

| Phone channel | Before | After |
|---|---:|---:|
| eval2 calm / strong mean | 47.1 / 59.7 | 46.0 / 59.3 |
| eval2 separation | 12.6 | 13.4 |
| eval2 turn stress error (lag-aware) | 21.9 (21.8) | 21.3 (21.1) |
| eval2 false peaks | 382 / 896 | 342 / 896 |
| eval2 call-score error | 8.52 | 8.68 |
| eval2 strong turns read as calm | 1 / 514 | 1 / 514 |
| staged calm / strong mean | 32.5 / 55.7 | 32.3 / 55.9 |
| staged separation | 23.2 | 23.6 |
| staged turn stress error | 21.9 | 21.8 |
| staged false peaks | 11 / 94 | 10 / 94 |
| staged call-score error | 14.06 | 14.08 |
| staged strong turns read as calm | 4 / 69 | 4 / 69 |

Per source on eval2 the calm mean moves 45.6 to 44.2 (CREMA-D), 43.7 to 39.1 (Emo-DB), 51.3 to
45.8 (Thorsten) and 50.6 to 50.7 (BERSt). On the vocal event check, Thorsten neutral reads 45.9
instead of 53.7 through the phone channel; held-out shout recall moves 114 to 113 of 327 clips
through the phone channel (137 of 327 unchanged without it) and scream false alarms 0.08 to 0.10
per minute of speech (0.08 to 0.06 without the channel). On the clean CREMA-D held-out actors
the ordinal correlation stays 0.370, the AUC moves 0.727 to 0.729 and the event false alarms in
neutral turns 1.03 to 0.71 per minute.

### Strong turns: why they read low (measured, nothing shipped)

On eval2 (phone channel) the strong turns read 59.3 on average where the mapping expects 60 to
80 (CREMA-D 57.0, Emo-DB 64.6, BERSt 70.4, Thorsten 77.5), and on the staged calls 55.9. A round
of measurements looked for the cause; no change passed the [acceptance
rule](evaluation.md#acceptance-rule) and the engine is unchanged. What was learned (FIT dumps
through the phone channel, replayed in a mirror of the rules that matches the engine within
0.07):

- **Missing pitch, not the memberships.** On the CREMA-D FIT strong turns the pitch deviation
  has a median of +10.6 st and the tilt deviation +3.6 dB (Emo-DB +7.6 st, +4.6 dB): the HIGH
  terms are saturated wherever pitch is read, and those steps score 83 before the tracker. But
  39 % of the strong steps have no pitch reading (fewer than 20 voiced frames in the last
  second); they score about 52 (the never-calm guard or an event alone). A further 15 % mix a
  medium conclusion (the guard, or D9 below the shouting range) into a high one, 57 to 73.
- **Not the defuzzification range.** High alone gives 84.6 (82.5 at degree 0.5); high 1 with
  medium 0.2 gives 77.2, with medium 0.4 72.9, high and medium both 1 gives 69.0.
- **Not the tracker lag.** The lag-aware strong mean is only 1.2 points above the plain one on
  eval2. A faster tracker (measurement noise 80 instead of 120) helps the clean calibration
  sets, whose emotion changes every 2 to 3 s, but adds false peaks (eval2 342 to 353, staged
  10 to 12) and one more strong staged turn read as calm. Growing the variance four times faster
  while the speaker is not heard, so a new turn is picked up sooner, lowered the eval2
  separation by 2.5 % and raised the staged call-score error by 20 %. The trackers are per
  speaker already, so a turn never starts from the other speaker's state.
- **A pitch reading from 10 % voiced frames** (instead of 20 %) or from the last 2 s when the
  last second has too few: eval2 separation +6 to +14 %, CREMA-D strong 57.0 to 58.3 to 59.1,
  but false peaks 342 to 352 to 387 on eval2. Requiring 10 voiced frames in the current second
  as well keeps the false peaks level, but an acted sad turn of the staged calls drops just
  under 30 (31.8 to 29.8): once its unraised pitch is read, the "pitch near usual" rules call it
  calm. Taking the 2 s reading only when it is raised lifts the calm turns (false peaks 364).
- **The guard raising medium only by the part not already high** (medium floor `c (1 - high)`,
  so restricted-speech evidence never pulls a high reading down): eval2 separation +4 %, false
  peaks 341, staged separation +3.6 %, but one staged calm (joy) turn's peak moves from 59.9
  to 60.4. With the 2 s pitch reading it gives the largest gain (eval2 separation 13.4 to 15.4,
  CREMA-D strong 59.0) but the same sad turn under 30 and, on the clean CREMA-D held-out actors,
  ordinal 0.370 to 0.323 and AUC 0.729 to 0.697.
- **Gating the scream score below 0.5 out of the stress rules** on top of these: eval2 false
  peaks 342 to 311, turn error 21.3 to 21.3, separation 17.1, but acted sad turns lose their only
  not-calm cue (strong turns read as calm 1 to 2 on eval2, 4 to 6 staged).
- **Refitting the memberships and weights on the phone-channel FIT dumps** (the round-9
  search) lowers calm and strong together (FIT strong 61.9 to 53.3, strong turns read as calm 1
  to 8): its objective rewards fewer neutral turns at 50 or more, not a higher strong level.

Raising every strong turn also raises the turns the mapping puts at 45 and 60 (low and
unspecified intensity), whose error then grows: the cues separate the intensities of acted
speech only weakly (with the guard and the 2 s reading, high-intensity turns 63.1, unspecified
60.6, low 56.8). A cue that tells a missing pitch reading from calm speech, or one that
separates sadness from calm after the phone channel, is needed before the strong level can rise
without new errors.

### Calm turns with a stress peak: the tracker carried the previous turn (shipped)

On eval2 (phone channel) 342 of 896 calm turns held a reading above 60, most of them in the
first second of the turn. A step trace of the engine (`magpie-cli calib peaks`, built with the
`calib` feature: every step of every labelled turn with the rule inputs, the fuzzy stress before
the tracker, the rules that fired and their strengths, the never-calm guard's degree and the
tracker before and after) was tabulated by what raised each calm turn's highest reading (352
turns counted on scored steps, the harness's tail window gives 342):

| Cause of the calm turn's highest reading | BERSt | CREMA-D | Thorsten | Emo-DB | staged | All |
|---|---:|---:|---:|---:|---:|---:|
| Carry-over: the turn starts above 60 from the speaker's previous turn | 98 | 44 | 4 | 1 | 4 | 151 |
| Raised pitch over the whole turn (turn median +3 st or more) | 62 | 37 | 1 | 0 | 4 | 104 |
| A high rule output on 40 % or more of the turn's steps | 10 | 25 | 0 | 0 | 0 | 35 |
| A transient in the first second (pitch-error steps, the guard without pitch) | 0 | 28 | 2 | 0 | 1 | 31 |
| A transient later in the turn (mostly the scream plateau) | 4 | 19 | 7 | 0 | 1 | 31 |

So the peaks at turn starts were mostly not single pitch-error steps: the stress tracker, a
random walk, kept a speaker's level unchanged across the other speaker's turn, so a calm turn
following a raised one started high. The raised whole turns are mostly acted neutral clips
spoken with a raised voice (the shout detector fires on them), a property of the clips rather
than an engine error.

Two changes ship together (see "Tracking" in the [`engine` module docs](../crates/magpie/src/engine.rs)):

- **Settling while not heard.** While a speaker is not heard (any gap of 0.3 s or more between
  their steps), a tracked stress above their slow level (an exponential mean of their tracked
  stress over 30 s of scored steps) keeps `exp(-gap / 20 s)` of its distance to that level. A
  stress below the level is left alone. Time constants of 15 and 20 s pass the acceptance rule
  (30 s adds one staged false peak); reverting in both directions, or toward a fixed 40, takes
  the carried stress out of strong calls too (call-score error +6 to +16 %).
- **The never-calm guard raises medium only by the part not already high** (`f c (1 - high)`
  instead of `f c`), so restricted-speech evidence at a sentence edge never pulls a high reading
  down. Measured alone in an earlier round it pushed one staged calm turn from 59.9 to 60.4;
  with the settling that turn no longer starts from its speaker's earlier level.

| Phone channel | Before | After |
|---|---:|---:|
| eval2 calm / strong mean | 46.0 / 59.3 | 45.1 / 59.6 |
| eval2 separation (lag-aware) | 13.4 (15.1) | 14.5 (16.3) |
| eval2 turn stress error (lag-aware) | 21.3 (21.1) | 21.0 (20.8) |
| eval2 false peaks | 342 / 896 | 305 / 896 |
| eval2 call-score error | 8.68 | 8.81 |
| eval2 bands | 61 / 86 | 62 / 86 |
| eval2 strong turns read as calm | 1 / 514 | 1 / 514 |
| staged calm / strong mean | 32.3 / 55.9 | 32.1 / 56.5 |
| staged separation | 23.6 | 24.4 |
| staged turn stress error | 21.8 | 21.4 |
| staged false peaks | 10 / 94 | 10 / 94 |
| staged call-score error | 14.08 | 13.92 |
| staged bands | 10 / 18 | 10 / 18 |
| staged strong turns read as calm | 4 / 69 | 4 / 69 |

Carry-over peaks fall from 151 to 105 (CREMA-D 44 to 21); the other causes stay (raised whole
turns 104 to 102, transients 62 to 67, as the guard change lets a few high readings stay high).
Per source the calm mean moves 50.7 to 50.2 (BERSt), 44.2 to 43.1 (CREMA-D), 39.1 to 41.2
(Emo-DB, 19 turns) and 45.8 to 46.0 (Thorsten). On the clean held-out actors (no phone channel)
the ordinal correlation moves 0.370 to 0.373 and the AUC 0.729 to 0.731 (CREMA-D), 0.436 to
0.439 and 0.734 to 0.737 (Emo-DB). Speed and memory are unchanged within 1 %.

Measured and not kept:

- **Clearing the one-second rule window at a turn start** (its frames are the previous turn's
  tail): the first voiced frames of a new turn carry onset pitch errors that the old window had
  diluted (a calm turn read +11 st for 0.8 s), staged calm mean 32.3 to 38.3, separation -30 %.
- **Weighting a turn's first second by the share of the window that belongs to it**: calm
  turns entering high stay high longer (false peaks 342 to 364), staged call-score error +24 %.
- **Retried on top of the shipped change**: the pitch-free effort rule (no pitch reading, effort
  z 1.5 to 2.5, tracker weight x0.25) adds one staged false peak (eval2 305 to 311); the
  never-calm guard on sustained restricted speech with the sad-like exception (CPPS over all
  speech and voicing within speech under the speaker's own) raises separation to 17.7 but reads
  6 more strong eval2 turns and 3 more staged turns as calm, with or without the veto of the
  shouting-range pitch on a darker spectrum.

### Pitch-free and sadness cues (measured, nothing shipped)

[research/pitch-free-and-sadness-cues.md](../research/pitch-free-and-sadness-cues.md) proposes
cues for the two gaps above: a pitch-free vocal effort term for the steps without a pitch
reading, and phone-robust markers of sad speech. They were implemented and measured; none
passed the [acceptance rule](evaluation.md#acceptance-rule), and the engine is unchanged.

**What was built.** Per 25 ms frame: the spectral flux (the 300 to 3400 Hz magnitude spectrum,
each power bin floored at the frame's peak minus 50 dB, normalised to sum 1, L1 distance from
the previous frame's), the low-band share `10 log10(E 300-800 Hz / E 300-3400 Hz)` and the
slope over 1 to 3.4 kHz of the floored log spectrum. Per step: the quadratic mean of the flux
over the last second, the median alpha ratio, slope and CPPS over every speech frame of the
last second (not only voiced ones), the mean low-band share over 2 s, the voiced share of the
speech and the 10 s articulation rate, each against a step baseline of the speaker's own (cold
start after 1 s, learning under the usual policy). Speech frames more than 15 dB under the
speaker's usual voiced level were left out (room tone lifted by the gain control at turn
starts). The pitch-free effort is the mean of the clipped z of flux, alpha (sign flipped) and
slope, on steps without a pitch reading. The frame cues cost 1.5 to 2.5 % of the analysis time
(f32 arithmetic, one square root per bin), with no reader once the rules were rejected, so they
were removed too.

**What the clean FIT speakers show** (CREMA-D and Emo-DB through the phone channel, step level):

- The steps without a pitch reading are turn starts, not shouted speech the tracker loses: 75 %
  of the steps in the first 0.5 s of a turn have none (7 to 19 % from 1 to 2 s), and their 1 s
  window is mostly the gap before the turn. There the effort term separates high-intensity
  anger and fear from calm only weakly (AUC 0.70 on CREMA-D, 0.71 on Emo-DB; above z 1 on 42 %
  of those steps and on 13 % of calm ones). Where pitch is read, the alpha ratio over all speech
  frames separates strong from calm well (AUC 0.80 to 0.87), the flux less on CREMA-D (0.68)
  than on Emo-DB (0.88).
- The low-band share does not mark sadness after the phone channel: CREMA-D sad steps match
  neutral (median deviation 0.0 against -0.04 dB) and Emo-DB sadness is lower, not higher. It
  falls with arousal instead (anger -1.2 to -2.0 dB).
- Sadness shows as less voicing within speech and a lower CPPS over all speech frames. At the
  turn level, a logistic model on these two inputs fitted on CREMA-D separates Emo-DB sad from
  neutral turns with AUC 0.96.

**Evaluation** (phone channel, eval2 then staged: separation / turn error / false peaks /
call-score error / band hits / strong turns read as calm):

| Change | eval2 | staged |
|---|---|---|
| main | 13.35 / 21.31 / 342 / 8.68 / 61 / 1 | 23.55 / 21.78 / 10 / 14.08 / 10 / 4 |
| effort rule, high from z 1 to 2, tracker weight 0.5 | 13.51 / 21.57 / 371 / 8.12 / 66 / 1 | 23.31 / 21.98 / 11 / 14.09 / 10 / 4 |
| the same from z 1.5 to 2.5, weight 0.25 | 13.44 / 21.41 / 353 / 8.60 / 61 / 1 | 23.48 / 21.85 / 11 / 14.10 / 10 / 4 |
| effort held over two steps in a row | 13.33 / 21.52 / 363 / 8.28 / 65 / 1 | 23.33 / 21.93 / 11 / 14.08 / 10 / 4 |
| effort high and a flatter spectrum | 13.31 / 21.46 / 356 / 8.45 / 62 / 1 | 23.57 / 21.79 / 10 / 14.08 / 10 / 4 |
| sad rule: CPPS of all speech and voicing below usual, pitch not raised (medium) | 12.90 / 21.56 / 338 / 8.67 / 61 / 1 | 22.70 / 22.13 / 10 / 16.56 / 9 / 4 |
| D3 only when the spectrum is not darker than usual | 13.13 / 21.22 / 333 / 8.82 / 57 / 2 | 23.18 / 21.83 / 10 / 14.15 / 10 / 4 |
| the same with the guard medium floor `c (1 - high)` | 13.68 / 21.31 / 330 / 8.59 / 59 / 2 | 23.97 / 21.53 / 11 / 14.39 / 10 / 4 |
| sustained guard with the sad rule | 18.00 / 21.33 / 388 / 8.26 / 64 / 24 | 23.95 / 21.93 / 11 / 14.21 / 11 / 6 |
| sustained guard, held at full strength on sad-like steps, D3 check, guard floor | 16.74 / 21.20 / 366 / 8.55 / 64 / 8 | 24.38 / 21.45 / 11 / 14.36 / 10 / 7 |

- **The effort term** raises calm and strong turns together (CREMA-D calm 44.2 to 45.0, strong
  57.0 to 58.0) and adds false peaks on calm turns at every setting tried: many calm turns
  already peak at 58 to 59, and one or two turn-start steps of raised effort push them over 60.
  It does improve the call scores (bands 61 to 66, call-score error -6.5 %).
- **The sad rule** barely moves sad turns (eval2 sadness 50.4 to 50.6; they already read near
  50 through the never-calm guard) while it raises calm ones (call-taker turns 45.5 to 46.1,
  staged calm 32.3 to 33.0) and moves a staged call over a band edge.
- **Letting the guard read only sustained restricted speech** (as reported) separates far
  better (eval2 +25 to +35 %), and holding it at full strength on sad-like steps cuts the
  strong turns read as calm from 24 to 8, but the guard also dilutes the pitch-error peaks of
  calm turns at sentence edges, so without it false peaks rise by 24 to 46.
- **The guard medium floor** `c (1 - high)` was retried with a check that drops D3 (pitch in
  the shouting range) when the spectrum over all speech is darker than usual, a sign of a
  harmonic error: false peaks fall on eval2 (342 to 330) but one staged calm turn still crosses
  60 (59.9 to 60.3), and one shouted-session fear turn whose only high cue was D3 falls to 27.

The sadness markers are real on clean speech, but the never-calm guard already keeps sad turns
near 50, and a sad rule of its own adds stress to calm speech whose voicing and CPPS dip at
sentence edges. The next step is the calm-peak side: pitch-error peaks at sentence edges are
what both the guard change and the effort term run into.

### Remaining calm peaks: a label fix, the scream plateau again, low voices (round 20)

After the settling change, a step trace of the remaining calm-turn peaks (`calib peaks`, phone
channel) showed about half of them on BERSt clips prompted neutral but spoken at the raised
level of the corpus' speak / raise / shout protocol, which its binary shout label calls
`no-shout`. That is a label error, not an engine one, and was fixed in the evaluation set
([eval2b](evaluation.md#eval2b-berst-effort-from-the-recording-order)): eval2 false peaks
305 of 896, eval2b 206 of 872 with the same engine. The engine is unchanged by this round.

On eval2b the causes (216 calm turns counted on scored steps; the harness counts 206) are: the
tracker entering the calm turn above 60 (78; 38 of them BERSt call-taker turns), raised pitch
over the whole turn (41, CREMA-D 29), a high rule output on 40 % or more of the steps (32,
CREMA-D 29) and single transients (65: the scream plateau feeding "screaming detected" 22,
pitch-error steps D1 to D3 30).

Measured and not kept (eval2 against the round 19 report, eval2b against the same engine on
eval2b; separation / turn error / false peaks / call-score error / bands / strong read calm):

| Change | eval2 | eval2b | staged |
|---|---|---|---|
| none | 14.52 / 20.95 / 305 / 8.81 / 62 / 1 | 18.01 / 18.95 / 206 / 9.51 / 60 / 1 | 24.42 / 21.39 / 10 / 13.92 / 10 / 4 |
| scream rule input 0 unless the scream is an event (above 0.5) | 15.18 / 20.25 / 254 / 9.37 / 59 / 2 | 18.72 / 18.27 / 163 / 10.14 / 58 / 2 | 23.43 / 21.61 / 8 / 15.54 / 11 / 6 |
| the same, but kept while half (or a quarter) of the 300 ms entry frames are in | identical to the line above | identical | identical |
| scream rule input capped at 0.45 below the event (plateau reads 0.5 "yes", not 0.67) | 14.50 / 20.94 / 304 / 8.62 / 63 / 1 | 17.99 / 18.93 / 205 / 9.31 / 61 / 1 | 24.42 / 21.38 / 10 / 13.91 / 10 / 4 |
| the same capped at 0.4 | 14.53 / 20.87 / 297 / 8.86 / 62 / 1 | | 24.35 / 21.39 / 10 / 13.88 / 11 / 5 |
| speaker check folding to 1/4 and 1/5 as well as 1/2 and 1/3 | 14.58 / 20.96 / 305 / 8.80 / 63 / 1 | 18.05 / 18.96 / 207 / 9.50 / 61 / 1 | 24.42 / 21.41 / 10 / 13.92 / 10 / 4 |
| the same, high runs followed from the 30th frame (not the 10th) | 14.57 / 20.95 / 303 / 8.79 / 63 / 1 | 18.04 / 18.95 / 205 / 9.49 / 61 / 1 | 24.42 / 21.41 / 10 / 13.92 / 10 / 4 |

- **The scream plateau** (the pending score held at 0.5) is still the only not-calm cue of some
  distressed turns: gating it out, alone this time on the settled engine, removes a quarter of
  the eval2 false peaks but a staged sad turn falls from 65 to 26 and a shouted fear turn from
  54 to 27. Requiring part of the entry time changes nothing: the plateau comes from the
  smoothed score, almost never with frames over the entry level. A cap at 0.45 passes the rule
  but moves one false peak per set, and 0.4 reads one more staged strong turn as calm: too
  close to the edge to ship.
- **Low voices under the phone band.** 45 of the 62 BERSt false peaks of eval2b are one male
  speaker (mostly as the call taker) whose f0 is 80 to 110 Hz: the 300 Hz high-pass removes the
  fundamental and the second harmonic, and through the phone channel 60 % of his voiced frames
  read 250 to 600 Hz (clean: about a third). His readings then sit 18 to 28 semitones over his
  baseline for a second or more. The speaker check cannot fold them: its median is fed the
  readings themselves, which are mostly harmonics, so the frames are not "over" it; folding to
  a quarter or a fifth, a later follow, or feeding the median the folded values changed nothing
  on his clips. A pitch estimate that finds a missing fundamental (subharmonic summation over
  the phone band, or a check on the spacing of the harmonics) is the next step for these
  voices.

### A missing-fundamental check for low voices (round 21, measured, nothing shipped)

Round 20 traced 45 of the 62 BERSt false peaks of eval2b to one low male voice (f0 80 to
110 Hz) whose phone-channel readings sit at 250 to 600 Hz. This round tried to find the missing
fundamental from the spectrum, as a candidate check inside the pitch path: after the octave
checks, the YIN f0 `f` is compared with its integer sub-multiples `f / k` (k = 2 to 5, not
below 60 Hz) by the support of their harmonics, a harmonic sieve in the sense of Duifhuis,
Willems and Sluyter (1982) and of subharmonic summation (Hermes 1988). The power spectrum is the
40 ms Hann spectrum the CPPS step already computes for the same frame centre (no extra
transform). For each `k` the check compares, inside 300 to 3400 Hz, the mean amplitude at the
harmonics `n f / k` that are harmonics of no coarser candidate (`gcd(n, k) = 1`) with the mean
amplitude at the harmonics of `f` (the *share*), and with the mean amplitude half-way between
consecutive harmonics of `f / k` (the *contrast*, low on a flat or noisy spectrum); the largest
`k` over both thresholds is taken. A second, contextual variant folded a frame whose f0 is `k`
times the f0 reported for the previous voiced frame (within 5 %), so that a harmonic stretch
which starts with an integer jump stays folded.

**What the probe showed.** On that speaker's calls most of the high frames read high on the
clean recording too (2,520 of 4,104 phone frames over 200 Hz read over 140 Hz clean, 1,290 are
unvoiced clean, 294 read low clean). Their spectra hold one dominant harmonic (the third to the
sixth of a 95 to 125 Hz f0) with the others 15 to 25 dB down (the recordings were made from a
distance, some with the phone in a bag behind a wall), and the readings jump by 3.0 or 4.0
times between adjacent frames (119 to 362 Hz). The share of the right divisor on his error
frames (median 0.15 to 0.29) is no higher than on correct frames of other speakers (median
0.17 to 0.25): one frame holds almost no evidence of his fundamental. The context (the integer
jump) holds more, but folding on it is self-sustaining: one wrong low frame drags the rest of
the voiced run, and then the speaker's baseline, down.

Eval2 against the round 19 report, eval2b against the same engine on eval2b; separation / turn
error / false peaks / call-score error / bands / strong read calm (phone channel):

| Change | eval2 | eval2b | staged |
|---|---|---|---|
| none | 14.52 / 20.95 / 305 / 8.81 / 62 / 1 | 18.01 / 18.95 / 206 / 9.51 / 60 / 1 | 24.42 / 21.39 / 10 / 13.92 / 10 / 4 |
| sieve, share 0.75 (no contrast) | 15.29 / 20.92 / 276 / 9.44 / 59 / 0 | 19.12 / 18.79 / 172 / 9.54 / 58 / 0 | 24.43 / 21.48 / 11 / 14.83 / 11 / 4 |
| sieve, share 1.0 | 14.85 / 20.92 / 275 / 9.06 / 61 / 1 | 18.44 / 18.87 / 174 / 9.72 / 59 / 1 | 24.03 / 21.56 / 11 / 14.47 / 11 / 4 |
| sieve, share 0.4, contrast 1.2 | 15.39 / 20.63 / 273 / 9.55 / 59 / 0 | 19.05 / 18.58 / 171 / 9.62 / 58 / 0 | 24.35 / 21.40 / 11 / 14.98 / 11 / 4 |
| sieve, share 0.5, contrast 1.5 | 14.63 / 20.87 / 300 / 8.93 / 60 / 1 | 18.12 / 18.87 / 202 / 9.57 / 58 / 1 | 24.43 / 21.36 / 10 / 13.95 / 10 / 4 |
| integer-jump continuation | 15.15 / 20.82 / 273 / 9.57 / 60 / 0 | 18.67 / 18.83 / 172 / 9.85 / 60 / 0 | 23.90 / 21.87 / 16 / 16.26 / 10 / 4 |
| the same with the sieve (0.5, 1.5) | 14.69 / 21.05 / 282 / 9.29 / 61 / 0 | 18.24 / 19.03 / 177 / 9.58 / 61 / 0 | 23.92 / 21.87 / 16 / 16.69 / 10 / 4 |
| continuation only with sieve support (share 0.15, contrast 1.0), plus the sieve (0.5, 1.5) | 14.36 / 21.01 / 291 / 9.42 / 59 / 1 | 17.74 / 19.07 / 194 / 10.09 / 58 / 1 | 24.66 / 21.29 / 9 / 13.92 / 11 / 4 |

- **Frame-level sieve.** Loose thresholds remove false peaks on eval2 and eval2b (mostly
  CREMA-D, 127 to 97 calm-turn peaks on eval2b, and Thorsten; the BERSt speaker only 62 to 55)
  but fail the staged calls: a MELD anger call loses its 1.6 s shout (score 85 to 55 or 61) and a
  MELD calm turn gains a peak. The contrast gate stops the folds on noisy frames (0.4 % of the
  correct frames of other speakers folded, against 13 % without it) and passes the rule, but its
  gain is at noise level (four false peaks on eval2b, none on the target speaker, two bands
  fewer on each set), the clean held-out CREMA-D actors get worse (ordinal 0.373 to 0.343, AUC
  0.731 to 0.722) and the engine about 1.5 % slower (median 1.95 to 1.98 s of CPU for 600 s of
  audio; peak memory unchanged): not kept.
- **Context.** The integer-jump continuation takes the BERSt false peaks from 62 to 53 but
  breaks the staged calls (six more calm-turn peaks: VIVAE calm turns 22 to 71 after a run was
  folded wrongly and the baseline followed; a RAVDESS call 85 to 45). Requiring sieve support
  for the fold makes it precise (on the probe, 353 frames moved toward the clean reading
  against 43 away) but it then barely touches the target speaker and fails eval2 and eval2b on
  the call-score error (+7 %).

The voice that motivated the round is mostly not a missing-fundamental case: its recordings
carry one strong harmonic, so neither the frame nor the spectrum says which one. A fix for it
would need speaker-level knowledge that does not come from the readings themselves (for
example a low-quantile speaker f0 kept from the frames that do show the fundamental), and it
would have to pass the staged calls, whose shouted and angry MELD turns are what every pitch
fold so far has hurt.

- D. J. Hermes, Measurement of pitch by subharmonic summation, J. Acoust. Soc. Am. 83 (1),
  257-264 (1988).
- H. Duifhuis, L. F. Willems and R. J. Sluyter, Measurement of pitch in speech: an
  implementation of Goldstein's theory of pitch perception, J. Acoust. Soc. Am. 71 (6),
  1568-1580 (1982).

### A sieve-confirmed speaker reference and a pitch reliability weight (round 22, measured, nothing shipped)

Round 21 ended on a speaker-level idea for the low male BERSt voice whose phone-channel
readings lock onto one harmonic: give the speaker check a reference that the harmonic readings
do not move. Two ways were measured, on the same phone channel and baselines as round 21.

**A low reference from confirmed frames.** Next to the speaker's median, the tracker kept a
second ring of 256 voiced frames fed only with frames whose spectrum confirms the reading: at
least two pairs of consecutive harmonics `n f`, `(n + 1) f` inside 300 to 3400 Hz that are both
peaks (amplitude twice the larger one half-way to the neighbours, on the 40 ms CPPS spectrum),
so the harmonic spacing itself says the f0 is not a multiple. Its 25th percentile became the
reference when it lay 8 (or 12) semitones or more under the median (a speaker whose readings
are split between two modes); in that mode the check folded frames 10 semitones over the
reference, to the sub-multiple of 2 to 5 nearest it, without the follow after ten frames. On
the probe (phone and clean tracker side by side) the confirmation separates the voices as
hoped at the speaker level: the target's confirmed frames have a 25th percentile of 111 to
130 Hz against a raw median of 307 Hz, while for every other speaker the confirmed and raw
quantiles agree within 2 to 4 semitones over a whole call. But the fold does not reach the target: his share of readings over 200 Hz
moves from 0.625 to 0.611 (gap 8) or 0.624 (gap 12), because his high runs are not integer
multiples of the reference frame by frame (the reference sits above his true f0 and the
readings wander between the third and the sixth harmonic). Where the gap is met on other
speakers for a while (a 2.5 s ring straddling calm and raised speech) it folds real readings:
with the gap of 8 semitones, on each staged call 0 to 5 of the moved frames went toward the
clean reading against 12 to 268 away (95 on the MELD anger call dia160), and with 12
semitones six staged calls still lost 5 to 82 real readings. A 10th percentile folded more of
every speaker.

**A pitch reliability weight.** Instead of moving readings, the engine kept per speaker a
running share (time constant 500 voiced frame pairs, starting at 0) of consecutive voiced
frames whose f0 jumps by 7 semitones or more. On the probe the target has the highest share
(0.108; CREMA-D speakers 0.02 to 0.10, every staged call 0.04 or less, so the staged shouted
and angry turns are out of reach by construction), and the pitch input of the rules was
scaled by `1 - ramp(share, a, b)`, or dropped below a weight of 0.5.

Eval2 against the round 19 report, eval2b against the same engine on eval2b; separation / turn
error / false peaks / call-score error / bands / strong read calm (phone channel):

| Change | eval2 | eval2b | staged |
|---|---|---|---|
| none | 14.52 / 20.95 / 305 / 8.81 / 62 / 1 | 18.01 / 18.95 / 206 / 9.51 / 60 / 1 | 24.42 / 21.39 / 10 / 13.92 / 10 / 4 |
| confirmed reference, gap 8 st | 14.45 / 20.88 / 302 / 8.70 / 62 / 0 | 17.76 / 18.90 / 207 / 9.30 / 61 / 0 | 24.62 / 21.28 / 10 / 13.76 / 11 / 4 |
| confirmed reference, gap 12 st | 14.70 / 20.87 / 302 / 8.78 / 63 / 0 | 18.07 / 18.91 / 207 / 9.40 / 61 / 1 | 24.50 / 21.36 / 10 / 13.72 / 11 / 4 |
| reliability weight, ramp 0.05 to 0.10 (pitch and range scaled) | 12.87 / 20.89 / 281 / 10.81 / 58 / 9 | 16.17 / 19.09 / 185 / 12.13 / 57 / 9 | 23.80 / 21.61 / 10 / 14.64 / 10 / 5 |
| the same, pitch only | 12.87 / 20.90 / 282 / 10.78 / 58 / 9 | 16.18 / 19.09 / 186 / 12.09 / 57 / 9 | 23.79 / 21.62 / 10 / 14.64 / 10 / 5 |
| the same, pitch dropped under weight 0.5 | 13.10 / 21.83 / 332 / 8.33 / 63 / 0 | 16.78 / 19.69 / 231 / 8.73 / 62 / 0 | 24.52 / 21.36 / 11 / 13.76 / 10 / 4 |
| pitch only, share starting at 0, ramp 0.05 to 0.10 | 13.94 / 20.73 / 297 / 8.82 / 61 / 1 | 17.49 / 18.69 / 195 / 9.56 / 60 / 1 | 24.42 / 21.38 / 10 / 13.91 / 10 / 4 |
| pitch only, share starting at 0, ramp 0.08 to 0.14 | 14.54 / 20.91 / 304 / 8.75 / 62 / 1 | 18.03 / 18.90 / 205 / 9.45 / 60 / 1 | 24.42 / 21.39 / 10 / 13.92 / 10 / 4 |

- **Confirmed reference.** It passes eval2 and the staged calls (staged call-score error 13.92
  to 13.76) but fails eval2b by one false peak, and the BERSt false peaks it was made for stay
  at 62 of 222: the gain is CREMA-D and Thorsten noise, not the target voice.
- **Reliability weight.** The first three lines started the running share at the first pair
  (a single jump read as a share of 1), which reached the staged speakers: strong turns read
  as calm 1 to 9 on eval2. Started at 0, the weight trades separation against false peaks
  monotonically: with the ramp at 0.05 to 0.10 the eval2b false peaks fall 206 to 195 (BERSt
  62 to 59) and the turn error falls, but the separation falls 3 % on both sets (strong turns
  of the same speakers lose their pitch rise too); at 0.08 to 0.14 the rule passes on all
  three sets with one false peak fewer each, noise level. Dropping the pitch input instead of
  shrinking it adds false peaks (a step without pitch reads near 52, as in round 17).
- **Speed.** Median CPU for 600 s of audio 2.03 s (base), 1.99 s (weight), 2.04 s (confirmed
  reference), peak memory 59.4 to 59.8 MB: within tolerance, but nothing to ship.

Neither change helps the voice it was built for: his false peaks stay at 59 to 62 whatever the
reference or the weight. The ambiguity is in the recordings (one strong harmonic per frame,
distant microphone), and the cues that would carry his turns without pitch (loudness and
timing) already read his calm turns as raised, since the corpus' speak level is raised speech
for him. One speaker of one corpus should not drive more pitch logic; the remaining eval2b
false peaks of CREMA-D (raised pitch over the whole turn, high rule output) are the larger
group for the next round.
