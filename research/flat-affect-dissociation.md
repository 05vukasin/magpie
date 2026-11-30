# Flat affect, blunted affect, dissociation, freezing and depression-like speech

Research notes for magpie (Apache-2.0, deterministic, telephone speech). Compiled 2026-11-30 by a
read-only web research pass. Facts carry a citation. Anything marked **PROPOSAL** is our own design
and has not been validated. "not reported" means the figure was not found in the sources read in
this pass (several full texts were behind PMC or paywall blocks, so some figures exist but were not
retrieved).

## Summary

1. The most replicated "low arousal" speech markers are timing markers, not pitch: in schizophrenia the meta-analytic effects are g = -0.75 to -1.89 for spoken-time proportion, speech rate and pauses, against g = -0.55 for pitch variability (Parola et al. 2020); for depression, speaking rate and pause time track severity at r of about 0.2 (Mundt 2007, 2012).
2. Within-speaker evidence exists and is the relevant kind for magpie: responders to depression treatment speed up, pause less and gain pitch variability against their own baseline, while non-responders do not (Mundt 2007, 2012); Yang et al. 2013 tracked severity change within 57 patients from timing and F0 (about 60 % of variance, kappa 0.53 for 3 levels).
3. Effects are small to moderate and inconsistent across studies: pitch variance did not correlate with severity in Mundt 2007, and in the same data a conversational reanalysis found the opposite sign (Quatieri & Malyska 2012). Do not build a flag on pitch variability alone.
4. No acoustic study of speech during tonic immobility or acute peritraumatic dissociation was found. The nearest evidence: PTSD speech is slower, more monotonous, with less activation (Marmar et al. 2019, AUC 0.954, MDD excluded); speech rate falls with peritraumatic dissociation in trauma narratives (Fernandez-Lansac & Crespo 2015). Freezing may simply stop speech.
5. No study was found that separates "calm" from "flat/dissociated" speech acoustically. Depression and PTSD voices were *tenser* (lower NAQ, Hedges g = -1.06), not more relaxed (Scherer et al. 2013), which is a hint, but the measure needs 16 kHz glottal inverse filtering and does not survive the phone. **PROPOSAL:** call the flag "low vocal arousal, not necessarily calm" and never label it calm.
6. Every small depression or affect model found is research-only (DAIC-WOZ is academic, non-commercial; audEERING and Wav2Small arousal models are CC BY-NC-SA). magpie should reimplement timing and semitone features from published definitions.

## Findings with numbers

### Depression (between- and within-speaker)

**Cummins et al. 2015** (Speech Communication 71:10-49) is the reference review of speech in depression and suicide risk. Its full text was not retrievable in this pass (Augsburg repository refused the connection), so its tables are not quoted here. Secondary sources summarise its depression picture as lower speech rate, less pitch variability, flattened pitch contours and altered formant trajectories, and stress that most studies are small. Per-feature effect sizes from the review: not reported here.

**Cannizzaro et al. 2004** (Brain and Cognition 56:30-35, DOI 10.1016/j.bandc.2004.05.003): cross-sectional, speaking rate correlated negatively with Hamilton Depression Rating Scale (HDRS) score; pitch variability showed a strong correlation that fell short of significance ("nearly significant trend", per the abstract). Sample size and r values: not reported here.

**Mundt et al. 2007** (J. Neurolinguistics 20(1):50-64; PMC3022333), 35 patients, speech recorded at weeks 0, 2, 4, 6 over an IVR telephone system (8 kHz):
- Speaking rate (syllables/s) vs HAMD: r = -0.23, p < .001; test-retest reliability 0.65.
- Rate and pause parameters correlated with HAMD and QIDS at roughly |r| <= 0.20 (p < .05); pitch variance (F0 variability) did not correlate with severity (as summarised by Quatieri & Malyska 2012).
- Within-subject: treatment responders showed significantly greater pitch variability, paused less and spoke faster than at their own baseline; non-responders did not change.

**Mundt et al. 2012** (Biological Psychiatry 72(7):580-587; PMC3409931), 165 patients in a sertraline trial (partly industry-funded), IVR telephone recordings: speech rate and pause measures replicated as correlates of severity; responders (>= 50 % QIDS-C reduction) showed significant within-subject changes in free-speech total pause time, pause variability and speech rate, non-responders did not. Effect sizes: not reported here (full text blocked).

**Quatieri & Malyska 2012** (Interspeech 2012), same 35-subject Mundt data, in-clinic conversational speech and vowels (8 kHz):
- All Spearman correlations were small, magnitudes about 0.10 to 0.20.
- Shimmer rose and HNR fell (more aspiration) with severity and with psychomotor retardation; jitter only r about 0.11 (p about 0.03) with HAMD total.
- Pitch variance and pitch velocity correlated *positively* with severity in conversational speech (contrary to the "monotone" expectation; authors attribute the conflict with Mundt to read vs conversational speech).
- Energy velocity correlated positively (r 0.17 to 0.19, p < .01); energy variance negatively (r -0.15, p < .01 with HAMD psychomotor retardation).
- Average pitch and average energy: no significant correlation in any condition.

**Yang, Fairbairn & Cohn 2013** (IEEE Trans. Affective Computing 4(2):142-150, DOI 10.1109/T-AFFC.2012.38; PMC4791067): 57 patients, seven-week intervals, HLM within-person. Participant plus interviewer prosody (switching pauses, F0) explained about 60 % of variation in HAMD; ordinal severity (low, mild, moderate-to-severe) detected in 69 % of cases, kappa = 0.53. Switching pauses (turn latency) were longer and more variable when depression was most severe. Per-feature coefficients: not reported here.

**Wadle et al. 2024** (JMIR Mental Health 11:e49222): ambulatory, 30 depressed inpatients, 3 weeks, smartphone voice samples paired with momentary mood. Pitch variability, speech pauses and speech rate were associated with momentary depression severity, positive affect, valence and energetic arousal; pauses negatively and speech rate positively with improved momentary state. This is the closest evidence that the markers move on a timescale of hours, not only weeks. Coefficients: not reported here.

**Scherer, Stratou, Gratch & Morency 2013** (Interspeech 2013, pp. 847-851), semi-structured virtual-human interviews, 16 kHz:
- Depression (PHQ-9 > 10, N = 18) vs not (N = 18): NAQ 0.067 (0.034) vs 0.100 (0.027), p = 0.003, Hedges g = -1.063; peakSlope -0.362 vs -0.403, p = 0.007; QOQ 0.292 vs 0.367, p = 0.016. Direction: voice **more tense**, not breathier.
- PTSD (N = 20) vs not (N = 23): NAQ p = 0.007; peakSlope p = 0.051 (g = 0.603); QOQ p = 0.021.
- Leave-one-speaker-out SVM on 4 voice-quality features: depression 75.0 % (all data), 58.3 % (negative questions only); PTSD 69.8 % (all) to 72.1 % (neutral questions); baselines 50 % and 53.5 %.
- Groups overlap heavily (comorbid depression and PTSD).

### Flat / blunted affect (schizophrenia literature)

- **Alpert et al.** A 2001 Alpert paper on flat affect vocal measures was not found under that year. The related papers: Alpert, Rosenberg, Pouget & Shaw 2000 (Psychiatry Research 97): flat-affect patients spoke with less inflection and less fluency than non-flat patients and controls; computer measures of inflection and speech rate discriminated 14 flat-affect patients from 19 controls (46 non-flat patients also studied). Alpert, Shaw, Pouget & Lim 2002 (J. Psychiatric Research 36): correlations between clinical ratings (SANS vocal inflection) and acoustic F0 variance were weak. Alpert, Kotsaftis & Pouget 1997: pause duration correlated strongly with clinician ratings of flat affect and alogia. Exact r values: not reported here.
- **Cohen, Mitchell & Elvevag 2014** (Schizophrenia Research 159(2-3):533-538, DOI 10.1016/j.schres.2014.09.013), meta-analysis of objective measures: speech production (alogia) d = -0.80 (k = 13); speech variability (blunted affect) d = -0.36 (k = 2 only).
- **Parola et al. 2020** (Schizophrenia Research; PubMed 31839552), Bayesian meta-analysis, 55 studies, 1254 patients, 699 controls: pitch variability g = -0.55; proportion of spoken time, speech rate and pauses g = -0.75 to -1.89, pause duration the largest; large heterogeneity. A 2023 cross-linguistic follow-up (Schizophrenia Bulletin) replicated reduced pitch variability in all languages, but longer pauses and slower rate only in some.

Takeaway (fact): clinicians' "flat" ratings track pauses and rate at least as strongly as F0 variability, and F0 variability is the weaker and less consistent acoustic correlate.

### PTSD, trauma narratives, dissociation, freezing

- **Marmar et al. 2019** (Depression and Anxiety, DOI 10.1002/da.22890; PMC6602854): 52 PTSD vs 77 control warzone veterans (MDD excluded), clinical interview audio, 40,526 features, random forest with 18 features: AUC 0.954, 89.1 % correct at one cut point. PTSD probability rose with "slower, more monotonous speech, less change in tonality, and less activation". The 18 features and sample rate: not reported here. Not tested against depression, which shares the pattern.
- **Fernandez-Lansac & Crespo 2015** (PLoS ONE; PMC4640581): 50 women exposed to partner violence vs 50 controls, neutral/positive/traumatic narratives. Traumatic narratives were longer in the trauma group; speech rate (words/min) was inversely associated with anxiety and with peritraumatic dissociation. The authors note long pauses have been proposed as a marker of a dissociative response. Coefficients: not reported here.
- **Tonic immobility / freezing:** no acoustic study of human speech during tonic immobility was found. Tonic immobility involves loss of intentional motor control including speech (Rubin & Bell 2024, Traumatology, as summarised). Freezing in animals can reduce vocalisation under acute threat. Implication (reasoning, not a citation): during freezing the observable is more likely silence, very short answers or long latencies than a measurable voice change.

### Calm vs flat / dissociated

- No study found compares acoustically "calm/relaxed" speech with "flat/dissociated" speech from the same speakers. RAVDESS includes a "calm" category but the listening study we found discarded it (Lahaie et al. 2017).
- Scherer 2003 / Johnstone & Scherer 2000 (see research/arousal-stress.md): sadness lowers F0, intensity, high-frequency energy and rate; boredom lowers F0 variability, F0 range and rate. Both are low arousal; neither is "calm" and no calm row exists.
- Depressed and PTSD voices are tenser (Scherer et al. 2013) and show longer, more variable turn latencies (Yang et al. 2013), whereas a relaxed voice would be expected to be laxer and fluent (expectation, not verified).
- Codecs hurt low-arousal emotions most: EMO-Codec (Ren et al., APSIPA ASC 2024, arXiv 2407.15458) found codec resynthesis degraded SER most for sadness, depression, fear and disgust.

### How quickly do markers appear?

- Weeks: Mundt 2007/2012 and Yang 2013 measured at 1 to 7 week intervals.
- Hours: Wadle et al. 2024 links speech features to momentary mood ratings.
- Within one interview: Scherer et al. 2013 classify by question polarity inside 5 to 15 minute interviews, with best results on neutral questions.
- Minutes or seconds after onset of acute dissociation or freezing: not reported (no study found).

## Proposal for magpie

All of this is **PROPOSAL**, uncalibrated. It reuses the baseline machinery proposed in research/arousal-stress.md and research/speaking-rate-pauses.md.

**Name and meaning.** Flag `low_vocal_arousal` with text "low vocal arousal, not necessarily calm". It means "this caller now sounds flatter, slower and more hesitant than they did earlier in this call". It never means calm, safe, depressed or dissociated. Emit reason codes (which sub-cues fired) and durations, nothing else.

**Baseline.** Robust median and MAD of each feature over the caller's first 30 to 60 s of voiced speech (at least 20 s voiced; Arantes et al. 2017 show F0 statistics stabilise after about 10 s voiced). Freeze it once the flag is active so a long flat stretch does not become the new normal. If the call *starts* flat, the flag cannot fire (no relative evidence): report "baseline possibly low-arousal" only if absolute floors below are also met.

**Features per 10 s analysis window (voiced speech from the caller only):**
1. `F0_SD_st`: SD of F0 in semitones (re 1 Hz or re speaker median), voiced frames only, after octave-error cleaning.
2. `F0_range_st`: 90th minus 10th percentile of F0 in semitones.
3. `AR`: articulation rate (syllable nuclei per second of phonation time).
4. `PAUSE_RATIO`: silent pause time / window time, pauses >= 250 ms inside the caller's turns.
5. `LATENCY`: median switching pause (helper turn end to caller turn start), when the helper channel is available.
6. `SB`: telephone spectral balance, 10*log10(E 1000 to 3400 Hz / E 300 to 1000 Hz).

**Trigger (PROPOSAL, thresholds to be tuned):** all of the following for at least 3 of the last 4 windows (>= 30 s of call time, >= 15 s voiced):
- Pitch flattening: `F0_SD_st` <= 0.6 x baseline, or z <= -1.5 vs baseline MAD-scaled; and `F0_range_st` reduced by >= 2 semitones (the order of the pitch-difference threshold in 't Hart 1981, 1.5 to 3 st).
- Plus at least one timing cue: `AR` <= 0.85 x baseline, or `PAUSE_RATIO` >= 1.5 x baseline (and >= 0.35 absolute), or `LATENCY` >= 2 x baseline.
- Arousal not raised: median F0 not more than +1 st above baseline and `SB` not more than +2 dB above baseline (to avoid flagging tense, controlled high arousal).
- Clear when two consecutive windows fail the pitch and timing tests.

**Absolute floors (only for "baseline possibly low-arousal"):** `F0_SD_st` < 1.5 st and `PAUSE_RATIO` > 0.4 over the first 60 s. These numbers are guesses to be replaced by values measured on clean and phone-simulated neutral speech (see research/telephone-robustness.md); no published normative semitone SD for conversational telephone speech was retrieved.

**Calm vs flat (PROPOSAL, untested):** a sub-code `fluent_low` when pitch flattens but pauses, latency and rate stay within +/-15 % of baseline (more consistent with calming down); `hesitant_low` when pitch flattens and timing cues fire (closer to the depression, PTSD and flat-affect pattern). Report both as low arousal; the sub-code is a hint for the human listener, not a diagnosis.

**Silence handling.** Very short answers, long latencies and long caller silences after a question are reported as timing events; they may be freezing, thinking, line problems or the helper talking. magpie should not infer dissociation from them.

**Do not use:** jitter, shimmer, NAQ/QOQ/glottal features (codec and band-limit fragile; see telephone-robustness.md), absolute loudness (AGC).

**Validation plan (PROPOSAL):** within-speaker acted corpora with neutral, sad, bored and calm takes (RAVDESS has calm; Emo-DB has boredom and sadness, CC0), passed through the phone-channel simulator, scoring the flag against "neutral earlier in the same speaker"; report false positive rate on neutral-to-neutral and neutral-to-calm sequences separately.

## Smallest models / tools with licences

| Model / resource | Size | Licence | Data (licence) | Reported result | Ship in magpie? |
|---|---|---|---|---|---|
| Scherer et al. 2013 voice-quality SVM (NAQ, QOQ, peakSlope, OQNN) | 4 features + RBF SVM | Paper only; features computed with COVAREP (licence not checked this pass) | Distress interviews, DAIC precursor (academic only) | 75.0 % depression, 72.1 % PTSD, leave-one-speaker-out | No: glottal features need 16 kHz clean audio |
| Marmar et al. 2019 random forest | 18 of 40,526 features | Not released | Veteran interviews (not public) | AUC 0.954 PTSD vs control | No (not available) |
| Yang et al. 2013 prosody HLM | Switching pause + F0 features, linear model | Paper only | Clinical trial interviews (not public) | ~60 % variance in HAMD, kappa 0.53 | Feature ideas only |
| DAIC-WOZ / E-DAIC corpora (and models trained on them) | 189 / 275 interviews (sizes per AVEC docs, not re-verified) | Academic and non-profit only; commercial use forbidden; no redistribution | n/a | AVEC 2016/2017/2019 baselines (numbers not retrieved) | No (research only) |
| audEERING w2v2-L-robust-12 dim (arousal) | ~0.2 B params | CC BY-NC-SA 4.0 | MSP-Podcast (academic) | Arousal CCC 0.745 (see arousal-stress.md) | No |
| Wav2Small (arousal) | 72K params | CC BY-NC-SA 4.0 | Distillation data, licence unclear | Arousal CCC 0.66 MSP-Podcast | No |
| Reimplemented timing + semitone features (this proposal) | a few hundred lines of Rust | Apache-2.0 (ours) | Published definitions (GeMAPS paper CC BY) | not validated | Yes |

No small, permissively licensed depression, flat-affect or dissociation model was found.

## Sources

- Cummins N., Scherer S., Krajewski J., Schnieder S., Epps J., Quatieri T.F. (2015). A review of depression and suicide risk assessment using speech analysis. Speech Communication 71:10-49. https://dblp.org/rec/journals/speech/CumminsSKSEQ15.html ; https://opus.bibliothek.uni-augsburg.de/opus4/frontdoor/index/index/docId/66429
- Cannizzaro M., Harel B., Reilly N., Chappell P., Snyder P.J. (2004). Voice acoustical measurement of the severity of major depression. Brain and Cognition 56:30-35. https://doi.org/10.1016/j.bandc.2004.05.003
- Mundt J.C., Snyder P.J., Cannizzaro M.S., Chappie K., Geralts D.S. (2007). Voice acoustic measures of depression severity and treatment response collected via interactive voice response (IVR) technology. J. Neurolinguistics 20(1):50-64. https://pmc.ncbi.nlm.nih.gov/articles/PMC3022333
- Mundt J.C., Vogel A.P., Feltner D.E., Lenderking W.R. (2012). Vocal acoustic biomarkers of depression severity and treatment response. Biological Psychiatry 72(7):580-587. https://pmc.ncbi.nlm.nih.gov/articles/PMC3409931
- Quatieri T.F., Malyska N. (2012). Vocal-source biomarkers for depression: a link to psychomotor activity. Interspeech 2012. https://www.isca-archive.org/interspeech_2012/quatieri12_interspeech.pdf
- Yang Y., Fairbairn C., Cohn J.F. (2013). Detecting depression severity from vocal prosody. IEEE Trans. Affective Computing 4(2):142-150. DOI 10.1109/T-AFFC.2012.38. https://pmc.ncbi.nlm.nih.gov/articles/PMC4791067
- Wadle L.-M. et al. (2024). Speech features as predictors of momentary depression severity in patients with depressive disorder undergoing sleep deprivation therapy: ambulatory assessment pilot study. JMIR Mental Health 11:e49222. https://mental.jmir.org/2024/1/e49222 (title as listed in the journal index; not re-verified)
- Scherer S., Stratou G., Gratch J., Morency L.-P. (2013). Investigating voice quality as a speaker-independent indicator of depression and PTSD. Interspeech 2013, pp. 847-851. http://www.isca-speech.org/archive/interspeech_2013/i13_0847.html
- Alpert M., Rosenberg S.D., Pouget E.R., Shaw R.J. (2000). Prosody and lexical accuracy in flat affect schizophrenia. Psychiatry Research 97. ; Alpert M., Shaw R.J., Pouget E.R., Lim K.O. (2002). A comparison of clinical ratings with vocal acoustic measures of flat affect and alogia. J. Psychiatric Research 36. https://experts.umn.edu/en/publications/a-comparison-of-clinical-ratings-with-vocal-acoustic-measures-of-
- Cohen A.S., Mitchell K.R., Elvevag B. (2014). What do we really know about blunted vocal affect and alogia? A meta-analysis of objective assessments. Schizophrenia Research 159(2-3):533-538. https://doi.org/10.1016/j.schres.2014.09.013 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC4254038
- Parola A., Simonsen A., Bliksted V., Fusaroli R. (2020). Voice patterns in schizophrenia: a systematic review and Bayesian meta-analysis. Schizophrenia Research. https://www.pubmed.gov/31839552/
- Marmar C.R. et al. (2019). Speech-based markers for posttraumatic stress disorder in US veterans. Depression and Anxiety. DOI 10.1002/da.22890. https://pmc.ncbi.nlm.nih.gov/articles/PMC6602854
- Fernandez-Lansac V., Crespo M. (2015). Narrative length and speech rate in battered women. PLoS ONE. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4640581/
- Rubin and Bell (2024), Traumatology, on tonic immobility (summarised via a secondary search result; not read directly). Volchan E. et al., human tonic immobility lab study: https://www.bps.org.uk/research-digest/when-humans-play-dead
- Lahaie O., Lefebvre R., Gournay P. (2017). Influence of audio bandwidth reduction on speech emotion recognition by human subjects. IEEE GlobalSIP 2017 (slides). https://sigport.org/sites/all/modules/pubdlcnt/pubdlcnt.php?fid=2336
- Ren W. et al. (2024). EMO-Codec. APSIPA ASC 2024. https://arxiv.org/abs/2407.15458
- 't Hart J. (1981). Differential sensitivity to pitch distance. JASA 69(3):811-821 (via research/arousal-stress.md).
- Arantes P., Eriksson A., Gutzeit S. (2017). Interspeech (via research/arousal-stress.md).
- DAIC-WOZ access terms: https://dcapswoz.ict.usc.edu/

Note: author lists for Cannizzaro 2004, Mundt 2007/2012 and the Quatieri & Malyska title were taken from the citation as commonly given; journal, volume and DOI were confirmed by search, the author order was not re-checked against the full texts.
