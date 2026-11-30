# Sudden changes in one speaker's voice: escalation, breaking voice, de-escalation

Research notes for magpie (Apache-2.0, deterministic, telephone speech, Bosnian callers).
Compiled 2026-11-30 by a read-only web research pass. Facts carry a citation; anything marked
**Proposal** is our own design and has not been validated. "not reported" means the figure was
not found in the sources read.

## Summary

1. Within-speaker affect change detection has a small literature. Huang, Epps & Ambikairajah 2015 frame it as GMM log-likelihood ratios (GLR, no prior emotion knowledge; pair LRs with priors). Huang & Epps 2016 use a martingale exchangeability test that beats GLR on IEMOCAP for neutral to emotional and arousal and valence sign changes. EER and F1 figures were not retrieved.
2. Predicting the *change* (delta) of arousal works about as well as predicting its level on RECOLA, with eGeMAPS: delta CCC 0.74 vs absolute 0.71 (Huang & Epps 2018). Short windows suffice: 2 s feature windows, 4 to 6 s delta windows, about 1.2 s delay.
3. The generic tools are mature. BIC change detection (Chen & Gopalakrishnan 1998) is the standard for segmentation, though offline and windowed. Bayesian online changepoint detection (Adams & MacKay 2007) gives an exact run-length posterior and has an MIT-licensed Rust crate (`changepoint` 0.15.0). CUSUM / Page-Hinkley costs two floats of state.
4. Baseline-relative scoring (see arousal-stress.md) turns affect change detection into a mean-shift problem on a few robust z-scored streams. A two-sided CUSUM on the composite arousal z fits the "few bytes per speaker, 10 ms hop" constraint exactly.
5. **Best single deterministic cue (proposal):** a two-sided CUSUM on the per-block median F0 in semitones, z-scored against the caller's baseline. An upward alarm with spectral balance also up means escalation; a downward alarm back to baseline means de-escalation. "Breaking voice" is a separate short-time event detector (voicing breaks, F0 jumps of 5 st or more), and should carry a low-confidence label.

## Smallest models and methods (facts)

| Method | State / size | Licence | Data | Reported accuracy | Streaming? | Ship? |
|---|---|---|---|---|---|---|
| CUSUM (Page 1954) / Page-Hinkley | 2 floats per stream (S+, S-) | Algorithm, public domain knowledge | n/a | Average-run-length trade-off is standard SPC theory; no affect-specific numbers | Yes, O(1) | Yes (own code) |
| BIC change detection (Chen & Gopalakrishnan 1998, ΔBIC between one Gaussian and two) | A sliding window of feature vectors | Algorithm | Broadcast news (speaker, environment and channel changes) | Affect-specific accuracy not reported | Windowed, with latency of about the window length | Yes (own code); offline or post-call |
| BOCPD (Adams & MacKay 2007) | Run-length distribution; O(t) unless truncated | Algorithm; Rust crate `changepoint` (promised-ai) **MIT**, v0.15.0, includes `Bocpd`, `BocpdTruncated`, `Argpcp` | n/a | Affect-specific accuracy not reported | Yes (truncated variant bounds the state) | Yes (MIT crate or own code) |
| GLR / emotion-pair LR (Huang, Epps & Ambikairajah 2015) | GMMs per emotion | Paper only | IEMOCAP (research licence) | "Promising baseline" (numbers not retrieved) | Windowed | Ideas only |
| Martingale emotion change detection (Huang & Epps 2016) | Running martingale value + threshold λ | Paper only | IEMOCAP | Significantly better than GLR for neutral↔emotional and ± arousal/valence changes (numbers not retrieved) | Yes | Ideas only |
| Emotion change *prediction*, OA-RVM on eGeMAPS deltas (Huang & Epps 2018) | Regression on 176-dim concatenated windows | Paper (CC BY, Frontiers) | RECOLA, SEMAINE (research licences) | Arousal delta CCC 0.74 (RECOLA), 0.22 (SEMAINE) | Windowed (2 s features, 4 to 6 s deltas) | Ideas only |

## Acoustic drivers (facts, with citations)

- What changes is what indexes arousal (see arousal-stress.md): F0 level, intensity, high-frequency energy and rate go up with anger and fear and down with sadness and boredom (Scherer 2003, Table 1). Within one call, a step change in these is the observable form of escalation or de-escalation.
- Huang & Epps 2018: arousal change regression on 88 eGeMAPS functionals works well on RECOLA (delta CCC 0.74) and poorly on SEMAINE (0.22), so the performance depends heavily on the corpus. The paper does not analyse which individual features drive the change.
- Van Puyvelde et al. 2018: F0 level and jitter track bottom-up arousal, while the *range and variance* of F0 track top-down control. A collapse in F0 control (sudden widening, or breaks) is therefore a plausible marker of losing composure. This is the framework's hypothesis, not a measured effect.
- Giddens et al. 2013: responses differ between individuals and stressor types; some speakers lower F0 under stress. Change detection must therefore be **two-sided** and must not assume "up = distress".
- Arantes et al. 2017 used change-point analysis on cumulative F0 statistics (200 ms steps) to find when a speaker's long-term F0 estimate stabilises, at about 8 to 10 s. The same machinery tells us when the baseline is ready.
- Breaking or crying voice: no source read in this pass quantifies the acoustic signature of a "breaking" voice in distress (voicing breaks, F0 jumps, breathiness, sobbing). Not reported. The rules below are proposals and need their own validation.

## Deterministic recipe (Proposal)

**Observation stream:**
- Do not feed raw 10 ms frames into the detector; they are strongly autocorrelated and make CUSUM fire falsely.
- Instead, at every 10 ms hop, update a 1 s ring buffer of voiced frames. Every 250 ms (25 hops), emit one observation vector of robust z-scores from arousal-stress.md: `zF0`, `zSB`, `zAR`, and the composite `A`.
- No observation is emitted when fewer than 30 % of the 1 s buffer is voiced. Silence then neither drifts nor resets the detector.

**Detector 1: escalation and de-escalation (two-sided CUSUM on A, then on zF0 for confirmation):**
- State per speaker: `S_up`, `S_dn` (2 × f32), `last_alarm_t` (u32), `level` (i8: -1 low, 0 baseline, +1 raised, +2 high).
  - Together with the baseline median/MAD for 4 features (8 × f32), that is about **50 bytes per speaker**.
- Update for each observation x (expected 0 at baseline):
  - `S_up = max(0, S_up + x - k)`
  - `S_dn = max(0, S_dn - x - k)`
  - with **k = 0.5**: tuned to detect a 1 σ shift, a common SPC choice.
- Alarm when `S_up > h` or `S_dn > h`, with **h = 5**.
  - At 4 observations/s this needs about 2.5 to 3 s of a sustained +1 σ (roughly +1.5 to 2 st) shift to fire.
  - Tune h on clean data for a target false-alarm rate (for example, at most 1 false alarm per 10 min of neutral speech).
- On an alarm:
  - move `level` one step;
  - set the change time to the last time the CUSUM was 0 (the standard CUSUM change-time estimate);
  - reset both sums;
  - keep the baseline frozen while `level > 0` (see arousal-stress.md).
- De-escalation is the `S_dn` alarm while `level > 0`. It brings `level` back toward 0 and re-enables gated baseline updates after 10 s at level 0.
- Confirmation: label "escalation" only if a parallel CUSUM on `zF0` alone also exceeds h/2 within ±2 s. Otherwise label "change (unspecified)" with lower confidence.

**Detector 2: breaking voice event (short-time, separate from level changes):**
- Within 2 s windows where the speaker is talking (nuclei present), flag `voice_break` when at least 2 of these hold:
  1. ≥ 2 voicing breaks (voiced to unvoiced to voiced in under 150 ms) inside syllable nuclei;
  2. a frame-to-frame F0 jump ≥ 5 st that is not an octave error (reject jumps of 12 ± 1 st);
  3. spectral balance drops (z ≤ -1.5) together with an energy drop (breathy, weak phonation);
  4. pause rate z ≥ 2 with short (under 400 ms) pauses (halting, sob-like pattern).
- Always report it as low confidence. It is a cue for a human counsellor, not a diagnosis.

**Offline or post-call option:**
- Run BIC segmentation (ΔBIC on [zF0, zSB, zAR] Gaussians, penalty λ tuned) over the whole call to produce a clean timeline for the counsellor summary.
- The streaming CUSUM stays the live signal.

**Optional heavier streaming option:**
- `BocpdTruncated` from the MIT `changepoint` crate, with a Normal-Gamma model on `A`, gives a run-length posterior: a probability that a change happened at time t.
- Truncate at about 60 s of run length (240 observations), so state is a few KB per speaker. Use it only if CUSUM proves too crude.

**Uncertainty bands:**
- Change time uncertainty: ± (time from the CUSUM's last zero to the alarm) / 2. Report the interval, not a point.
- Magnitude: report ΔF0 in st between the 10 s before and after the change, ± 2·SE (SE from voiced seconds, as in arousal-stress.md).
- Suppress alarms during the warm-up (the first 10 s of voiced speech), and widen h by 50 % while the baseline is provisional (under 30 s).

## Clean data (licences checked)

No permissively licensed corpus with *annotated within-speaker emotion change points* was found. The practical route is synthetic concatenation:

| Corpus | Licence | Use |
|---|---|---|
| Emo-DB 2.0.0 | CC0-1.0 | Concatenate the same speaker's neutral, then anger/fear, then neutral utterances, with known change times. Simulate the telephone channel and AGC. |
| CREMA-D | ODbL 1.0 + DbCL 1.0 | The same speaker and sentence at Low, Medium and High intensity, concatenated, gives graded escalation and de-escalation ground truth. |
| ParlaSpeech-HR | CC BY-SA 4.0 | Long single-speaker Croatian stretches with no emotion labels. Use it to measure the **false alarm rate** on mostly calm speech, and how fast the baseline converges. |

Research-only: IEMOCAP (used by Huang & Epps), RECOLA and SEMAINE (continuous traces), MSP-Podcast.

Caveat: concatenated acted clips have unnaturally sharp boundaries and no conversational drift. Report detection delay and false alarms per hour, and treat the numbers as an upper bound.

## Sources

- Adams, R. P., & MacKay, D. J. C. (2007). Bayesian online changepoint detection. arXiv:0710.3742. https://arxiv.org/abs/0710.3742
- Chen, S. S., & Gopalakrishnan, P. S. (1998). Speaker, environment and channel change detection and clustering via the Bayesian information criterion. Proc. DARPA Broadcast News Transcription and Understanding Workshop, 127 to 132. Described in https://www.eurecom.fr/publication/564/download/mm-delape-000901.pdf
- Page, E. S. (1954). Continuous inspection schemes. Biometrika 41(1/2), 100 to 115 (CUSUM). https://doi.org/10.1093/biomet/41.1-2.100 (cited from background knowledge; not re-read in this pass)
- Huang, Z., Epps, J., & Ambikairajah, E. (2015). An investigation of emotion change detection from speech. Interspeech 2015. https://www.isca-archive.org/interspeech_2015/huang15d_interspeech.html
- Huang, Z., & Epps, J. (2016). Detecting the instant of emotion change from speech using a martingale framework. ICASSP 2016. https://doi.org/10.1109/ICASSP.2016.7472668
- Huang, Z., & Epps, J. (2018). Prediction of emotion change from speech. Frontiers in ICT 5:11. https://www.frontiersin.org/journals/ict/articles/10.3389/fict.2018.00011/full
- Huang, Z., & Epps, J. (2017). Interspeech 2017 (emotion dynamics with Kalman filtering). https://doi.org/10.21437/Interspeech.2017-1707
- `changepoint` Rust crate (MIT): https://github.com/promised-ai/changepoint ; https://docs.rs/crate/changepoint/latest
- Arantes, P., Eriksson, A., & Gutzeit, S. (2017). Interspeech 2017. https://www.isca-archive.org/interspeech_2017/arantes17_interspeech.pdf
- Scherer, K. R. (2003). Speech Communication 40, 227 to 256. https://doi.org/10.1016/S0167-6393(02)00084-5
- Van Puyvelde, M. et al. (2018). Front. Psychol. 9:1994. https://doi.org/10.3389/fpsyg.2018.01994
- Giddens, C. L. et al. (2013). Journal of Voice 27(3). https://doi.org/10.1016/j.jvoice.2012.12.010
- Emo-DB 2.0.0: https://audeering.github.io/datasets/datasets/emodb.html ; CREMA-D: https://github.com/CheyneyComputerScience/CREMA-D ; ParlaSpeech-HR: https://www.clarin.si/repository/xmlui/handle/11356/1914
