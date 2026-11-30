# Speaking rate, articulation rate, pauses and hesitation without ASR

Research notes for magpie (Apache-2.0, deterministic, telephone speech, Bosnian callers).
Compiled 2026-11-30 by a read-only web research pass. Facts carry a citation; anything marked
**Proposal** is our own design and has not been validated. "not reported" means the figure was
not found in the sources read.

## Summary

1. Syllable rate can be estimated without ASR by peak-picking an energy envelope. The best documented classical method (Wang & Narayanan 2007, subband plus temporal correlation with pitch-confidence filtering) reaches **r = 0.745** against hand-segmented syllable rate on Switchboard, which is telephone speech. That is 17 % above the best single estimator and 11 % above Morgan & Fosler-Lussier's multi-estimator mrate. A first-spectral-moment envelope method reached only about 0.4.
2. de Jong & Wempe 2009 (Praat: intensity peaks with dips on both sides, voiced only) reports "high" correlations with human syllable counts on two Dutch corpora (exact r not retrieved). The original script has **no stated licence**; a modified fork is GPL-3.0. Reimplement it from the paper, do not port the code.
3. Stress effects on rate are **mixed**: some studies find faster speech under stress, Kappen 2022 found no rate change, and some find longer or more frequent pauses. Fear and anger are fast and sadness and boredom slow in Scherer 2003. Rate only means something relative to the caller's own baseline.
4. Hesitation (filled pauses "uhm") has a deterministic detector in de Jong, Pacilly & Heeren 2021 (Uhm-o-meter), with no licence found. Bosnian filled pauses ("ovaj", "e", "m") will need their own acoustic check.
5. **Best single deterministic cue (proposal):** articulation rate (voiced syllable nuclei per second of phonation time, pauses excluded) as a robust z against the caller's baseline. Pair it with the silent-pause ratio as the hesitation channel. Expect a correlation with true rate of about 0.7 on telephone speech, not better.

## Smallest models and methods (facts)

| Method | Size | Licence | Data (licence) | Reported accuracy | Input | Ship? |
|---|---|---|---|---|---|---|
| de Jong & Wempe 2009 syllable-nuclei Praat script; v2 (2010) adds silent pauses, speech rate and articulation rate | ~100 lines Praat, no weights | **No licence stated**: the page only asks for citation; "Copyright (C) 2008 Nivja de Jong and Ton Wempe" | Two Dutch corpora (not open) | "High correlations" between human and automatic syllable counts; exact r not retrieved | Any sample rate, intensity in dB | Reimplement from the paper; do not copy the script |
| Quené `tempo` (modified de Jong & Wempe) | Praat script | **GPL-3.0** | n/a | None reported (example: 2.82 syll/s) | Praat | No (GPL is incompatible with Apache distribution) |
| Uhm-o-meter (de Jong, Pacilly & Heeren 2021): rewritten nuclei + silent pause + **filled-pause** detector | Praat scripts | Not found | Filled-pause algorithm built on L2 Dutch subsets | Accuracy "promising" (numbers not retrieved) | Praat | Reimplement ideas only |
| Morgan & Fosler-Lussier 1998 **mrate** (spectral moment of the envelope + wideband peak counting + subband correlation) | DSP only | Paper (no code licence) | Switchboard (LDC) | Correlation "over .6" with transcribed rate (snippet). About 0.67 implied by Wang & Narayanan's +11 % to reach 0.745 (derived, not stated) | 8 kHz telephone | Reimplementable |
| Wang & Narayanan 2007 **RSRE**: subband selection + temporal correlation + pitch-confidence filtering + relative peak thresholds | DSP only | Paper | Switchboard subset with manual phonetic segmentation (LDC) | **r = 0.745** with true syllable rate; +17 % over the best single estimator, +11 % over mrate | 8 kHz telephone | Reimplementable; best documented classical baseline |
| First spectral moment of the broadband envelope (cited in Wang & Narayanan) | DSP | n/a | Switchboard 1 h | r about **0.4** (between-pause spurts) | 8 kHz | Weak baseline |
| Pfitzinger band-pass envelope peak counting (cited in Wang & Narayanan) | DSP | n/a | not reported | 21.8 % syllable-nucleus error rate | n/a | Baseline |
| Envelope modulation spectrum (dominant modulation frequency, 4 to 8 Hz) | DSP | n/a | n/a | Correlation with true rate not reported in the sources read | n/a | Proposal only: use as a second estimate |
| Neural options (e.g. ASR-based syllable counts) | not reviewed | n/a | n/a | n/a | n/a | Out of scope for a deterministic core |

## Acoustic drivers (facts, with citations)

- Scherer 2003, Table 1: speech and articulation rate go **up** for anger/rage and fear/panic, (up) for joy, and **down** for sadness and boredom. No consistent entry for "stress".
- Juslin & Laukka 2003 (as summarised by citing work): fear, anger and happiness are produced at a **fast speaking rate**. Cell values not retrieved.
- Schewski et al. 2025 (systematic review): under stress, rate and duration are mixed. Some studies report faster speech (Pisanski & Sorokowski; Kappen et al. 2024 under one paradigm) or shorter word duration (Griffin & Williams); Kappen et al. 2022 found no effect. The abstract reports reduced speech duration under stress. **Pauses were longer or more frequent** under stress in some studies. For fear (Sobin & Alpert 1999) rate was faster, with inconsistent pause results.
- Giddens et al. 2013: speaking rate rose under a Stroop stressor and stayed elevated; it rose marginally under a pilot workload task; rose significantly in naval aviators (Griffin & Williams); and rose under cold pressor stress in a placebo group. In the 1977 New York blackout recordings, one employee's rate rose and the other's did not. The pattern again depends on the individual.
- Kappen et al. 2022: voiced segments per second (a GeMAPS rate proxy) showed no stress effect (p = 0.12), and neither did mean voiced segment length (p = 0.07).
- Eyben et al. 2016: GeMAPS keeps rate-related temporal features (voiced/unvoiced segment rates and lengths) because "speech and articulation rate was found to be important for all emotional expressions".
- Wang & Narayanan 2007: local rate carries discourse structure. The first run of a paragraph is slower than average in more than 60 % of cases, and people slow down around disfluencies and prominence. So rate has to be compared at similar discourse positions or over windows long enough (seconds) to average this out.

Baseline magnitudes for rate (syllables/s) in Bosnian, and a validated "meaningful change" threshold in z-scores, were **not found**.

## Deterministic recipe (Proposal)

**Syllable-nucleus detector (telephone band), after de Jong & Wempe and Wang & Narayanan:**
1. Filter into 4 to 6 subbands spanning 300 to 3400 Hz. Compute log energy every 10 ms over a 25 ms window.
2. Keep the 2 to 4 subbands with the most modulation energy in 2 to 10 Hz; this is the "prominent subbands" idea of Wang & Narayanan. Combine them by geometric mean (subband correlation), then multiply each frame by its neighbours ±1 to ±2 frames (temporal correlation).
3. Smooth with a low-pass of about 12 Hz. That allows up to about 10 syll/s; confirm the value on data.
4. Peak picking: a peak counts as a nucleus only if
   - it rises ≥ 2 dB above the deeper of its two neighbouring dips (de Jong-style dip criterion; the 2 dB value is a starting point, not a verified script default),
   - it lies within 25 dB of the 99th-percentile level of the last 10 s (a silence gate relative to the running max, which survives AGC),
   - its frame has F0 voicing confidence ≥ 0.5 (pitch-confidence filtering), and
   - it is at least 80 ms from the previous nucleus (refractory period).

**Pauses:**
- A silent pause is a run of frames below the silence gate lasting ≥ 250 ms. Run a sensitivity check at 200 / 300 / 400 ms; no source threshold was verified in this pass.
- A pause at a speaker change (diarisation boundary) is a turn gap, not a hesitation; keep it separate.

**Derived per-speaker features, over 5 s windows with a 1 s hop:**
- `speech_rate` = nuclei / window duration (includes pauses).
- `artic_rate` = nuclei / phonation time (pauses excluded). This is the primary cue.
- `pause_ratio` = silent-pause time / window time; `pause_rate` = pauses per minute; `mean_pause_len`.
- `filled_pause_rate`: frames with a long (≥ 250 ms), stable-F0 (variation < 1 st), stable-spectrum vowel or nasal and no nucleus succession. Validate on Bosnian before trusting it.
- `rate_cv`: coefficient of variation of inter-nucleus intervals (rhythm regularity). Experimental.

**Baseline and scoring:**
- Use the same baseline machinery as in arousal-stress.md: median/MAD, 10 s voiced warm-up, gated updates.
- For `artic_rate` the warm-up needs at least 20 nuclei; about 5 to 10 s at Bosnian rates (unverified).
- Robust z per feature. Rate is measured in log space (`log(artic_rate)`), so a 20 % change is symmetric.

**Fuzzy rules (in words):**
- **Pressured or rushed speech:** articulation rate up (z ≥ 1.5) AND pause ratio down → contributes to arousal. With F0 up, it supports fear/anger-like distress.
- **Hesitant speech:** pause rate up OR mean pause length up (z ≥ 1.5) AND articulation rate roughly normal or down → "hesitation". With F0 down and narrow F0 range, it reads as low arousal (sad/withdrawn).
- **Halting or breaking speech:** many short pauses (pause rate z ≥ 2) AND articulation rate down AND voicing breaks inside nuclei → hand off to voice-changes.md.
- Never label from rate alone: each rule needs at least one non-rate cue (F0 or spectral balance), because individual rate responses diverge.

**Uncertainty:**
- Nucleus counts behave roughly like Poisson. With N nuclei in a window, relative SE ≈ 1/sqrt(N): 50 nuclei gives about ±14 %, 100 nuclei about ±10 %.
- Add the estimator's own error. r = 0.745 means about 45 % of between-utterance rate variance is unexplained, so report rate changes below about 15 to 20 % as "no change".
- Calibrate both on the clean data below.

## Clean data (licences checked)

| Corpus | Licence | Size | Ground truth for rate |
|---|---|---|---|
| **ParlaSpeech-HR** v2.0 (CLARIN.SI 11356/1914); v1.0 (11356/1494) | **CC BY-SA 4.0** | about 3,061 h (v2.0) / 1,816 h (v1.0), Croatian parliamentary speech, FLAC | Transcripts with **word-level alignments**. Syllable count from orthography (count vowels plus syllabic r) gives syllables per aligned stretch. Croatian is very close to Bosnian, so this is the best rate ground truth found. Simulate the telephone channel. |
| LibriSpeech (OpenSLR SLR12) | CC BY 4.0 (OpenSLR listing; not re-verified in this pass) | about 1,000 h read English | Align locally with Montreal Forced Aligner (MIT) to get syllable and pause ground truth. |
| Common Voice | CC0 | per-language; Serbian/Croatian/Bosnian coverage not verified | Short read clips, text only. Rate from orthographic syllables / duration minus VAD silence. |
| Emo-DB 2.0.0 | CC0-1.0 | 1,632 files | Same sentences across emotions: relative rate change per speaker. |
| CREMA-D | ODbL 1.0 + DbCL 1.0 | 7,442 clips | Same 12 sentences across emotions and intensity levels: relative rate. |

Research-only, not usable for shipped thresholds: Switchboard and TIMIT (LDC), Buckeye (non-commercial licence, not re-verified), the Dutch corpora of de Jong & Wempe.

## Sources

- de Jong, N. H., & Wempe, T. (2009). Praat script to detect syllable nuclei and measure speech rate automatically. Behavior Research Methods 41(2), 385 to 390. https://doi.org/10.3758/BRM.41.2.385 ; script page https://sites.google.com/site/speechrate/
- de Jong, N. H., Pacilly, J., & Heeren, W. (2021). PRAAT scripts to measure speed fluency and breakdown fluency in speech automatically. Assessment in Education 28(4), 456 to 476. https://doi.org/10.1080/0969594X.2021.1951162 ; https://sites.google.com/view/uhm-o-meter ; https://lingualab.github.io/speechmetryflow/audio/uhmometer
- Quené, H. tempo (GPL-3.0 fork). https://github.com/hugoquene/tempo
- Morgan, N., & Fosler-Lussier, E. (1998). Combining multiple estimators of speaking rate. ICASSP 1998. https://doi.org/10.1109/ICASSP.1998.675368 ; https://www1.icsi.berkeley.edu/ftp/pub/speech/papers/icassp98-mrate.pdf
- Wang, D., & Narayanan, S. S. (2007). Robust speech rate estimation for spontaneous speech. IEEE TASLP 15(8), 2190 to 2201. https://doi.org/10.1109/TASL.2007.905178 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC2860302
- Yarra, C. et al. (2019). JASA (review of envelope-based rate estimation). https://spire.ee.iisc.ac.in/assets/PDFs/papers_pdf/Yarra_JASA_2019.pdf
- Scherer, K. R. (2003). Speech Communication 40, 227 to 256. https://doi.org/10.1016/S0167-6393(02)00084-5
- Juslin, P. N., & Laukka, P. (2003). Psychological Bulletin 129(5), 770 to 814. https://doi.org/10.1037/0033-2909.129.5.770
- Schewski, L. et al. (2025). PLOS One 20(7):e0328833. https://doi.org/10.1371/journal.pone.0328833
- Giddens, C. L. et al. (2013). Journal of Voice 27(3), 390.e21 to e29. https://doi.org/10.1016/j.jvoice.2012.12.010
- Kappen, M. et al. (2022). Sci. Rep. 12:22022. https://www.nature.com/articles/s41598-022-26375-9
- Eyben, F. et al. (2016). IEEE TAC 7(2), 190 to 202. https://doi.org/10.1109/TAFFC.2015.2457417
- ParlaSpeech-HR: https://www.clarin.si/repository/xmlui/handle/11356/1914 ; https://www.clarin.si/repository/xmlui/handle/11356/1494 ; Ljubešić et al. 2022 https://aclanthology.org/2022.parlaclarin-1.16 ; ParlaSpeech collection https://arxiv.org/pdf/2409.15397
- Emo-DB 2.0.0: https://audeering.github.io/datasets/datasets/emodb.html
- CREMA-D: https://github.com/CheyneyComputerScience/CREMA-D
