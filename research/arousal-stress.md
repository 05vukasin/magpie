# Arousal, acute stress, fear and distress from the voice

Research notes for magpie (Apache-2.0, deterministic, telephone speech, Bosnian callers).
Compiled 2026-11-30 by a read-only web research pass. Facts carry a citation; anything marked
**Proposal** is our own design and has not been validated. "not reported" means the figure was
not found in the sources read.

## Summary

1. Arousal is the affect dimension the voice carries best: a 72K-parameter student reaches CCC 0.66 on MSP-Podcast, an 88-feature eGeMAPS + linear SVM reaches CCC .796 (dev) / .648 (test) on RECOLA, and eGeMAPS reaches 79.7 % UAR for binary arousal across five corpora. So a hand-built DSP arousal score is realistic; valence is not.
2. Across reviews, the most consistent stress marker is **a rise in mean F0**: 15 of 19 stress studies in a 2025 systematic review found it, and a 2025 meta-analysis gives SMD 0.55 (95 % CI 0.30 to 0.80). That SMD drops to 0.17 (not significant) after correction for publication bias, and the review sees no universal stress marker.
3. Jitter, shimmer and HNR effects are inconsistent in direction across studies, and "microtremor" voice stress analysers perform at chance. Do not build on them, least of all over a telephone channel.
4. None of the small pretrained arousal models is shippable. The audEERING w2v2 dim model, Wav2Small and RAVDESS-trained heads are all CC BY-NC-SA, and emotion2vec weights carry an unnamed "model-license". openSMILE itself is not licensed for commercial products. The GeMAPS paper is CC BY, though, so its feature definitions can be reimplemented from the text.
5. **Best single deterministic cue (proposal):** median F0 in semitones relative to the caller's own robust baseline, held for at least 2 to 3 s of voiced speech. Spectral balance (energy above 1 kHz against below it, within the telephone band) and articulation rate support it. Absolute loudness does not, because AGC destroys it.

## Smallest models (facts)

| Model | Size | Weights licence | Training data (licence) | Reported result | Input | Ship? |
|---|---|---|---|---|---|---|
| eGeMAPS (88 functionals) + linear SVM, AVEC 2016 audio baseline (Valstar et al. 2016) | 88 features + linear model | features need openSMILE (research/private/education only; commercial products need a paid licence) | RECOLA (research licence; exact terms not verified) | Arousal CCC .796 dev / .648 test; valence .455 / .375; 4 s window (arousal), 2.8 s label delay | 16 kHz audio via openSMILE | Not as is. Reimplementing the GeMAPS definitions from the CC BY paper in Rust is fine. |
| eGeMAPS + SVM, Eyben et al. 2016 (Table 2) | 88 features | same openSMILE caveat | FAU AIBO, TUM-AVIC, EMO-DB, GEMEP, GeSiE, VAM (mixed licences) | Binary arousal **79.71 % UAR** (GeMAPS 62 features: 79.59 %, ComParE 6373 features: 78.00 %); binary valence 66.44 % | openSMILE | Same as above |
| Wav2Small (Kounadis-Bastian et al. 2024) | **72K params**, 9 MB RAM; quantised ONNX 60 KB (v1) or 120 KB (later versions) | CC BY-NC-SA 4.0 (HF tag) | Distilled from a teacher on in-house action-movie audio + AudioSet / MSP-Podcast mixes (licence not stated) | Arousal CCC **0.66** MSP-Podcast Test-1, **0.56** IEMOCAP; valence 0.37 | 16 kHz raw audio, log-Mel inside the ONNX graph | Research only |
| Wav2Small teacher (WavLM + w2v2) | 483.9 M params | CC BY-NC-SA 4.0 | MSP-Podcast v1.7 (academic licence) | Arousal .762, dominance .684, valence .676 CCC, MSP-Podcast Test-1 | 16 kHz | Research only |
| audEERING `wav2vec2-large-robust-12-ft-emotion-msp-dim` (Wagner et al. 2023) | ~0.2 B params, F32, pruned from 24 to 12 layers | **CC BY-NC-SA 4.0**, "research purpose only" | MSP-Podcast v1.7 (academic licence) | Full w2v2-L-robust: arousal CCC **.745** MSP-Podcast, **.663** IEMOCAP cross-corpus; valence .635 / .448; dominance .634 / .518 | 16 kHz raw | Research only |
| CNN14 baseline (same paper, log-Mel, trained from scratch) | not reported | n/a | MSP-Podcast | Arousal CCC .658 MSP-Podcast, .431 IEMOCAP; valence .248 | 64 Mel, 32 ms / 10 ms | n/a |
| emotion2vec / emotion2vec+ base | ~90 M (plus base); ~300 M (plus large) | Code MIT; weights "model-license" with no text on the HF card | Self-supervised pretraining data not described; plus-models fine-tuned on 201 h / 4,788 h / 42,526 h of pseudo-labelled data | Categorical (9 classes); no arousal regression reported | 16 kHz, 50 Hz frames | Not until the weights licence is clear |
| SpeechBrain `emotion-recognition-wav2vec2-IEMOCAP` | wav2vec2 base (~95 M per Wagner et al.) | Apache-2.0 | IEMOCAP (research licence) | 78.7 % acc. IEMOCAP test (4 classes) | 16 kHz | Weights are Apache, but they derive from research-only data and give no arousal output. Treat as research only. |

Licence notes (facts):
- openSMILE: per audEERING's README and licence, the open-source version is "freely available for private, research and educational use"; using it in a commercial product needs a commercial licence. Its config files fall under the same licence, so do not copy them.
- GeMAPS paper (Eyben et al. 2016) is CC BY 4.0 on OPUS Augsburg and CC BY 3.0 at IEEE. Its parameter definitions can be reimplemented. That is an engineering reading, not legal advice.

## Acoustic drivers (facts, with citations)

**Scherer 2003, Table 1** (synthesis of Johnstone & Scherer 2000). Arrows give the direction of change relative to neutral speech. A blank cell means no consistent finding.

| Parameter | Stress | Anger/rage | Fear/panic | Sadness | Joy/elation | Boredom |
|---|---|---|---|---|---|---|
| Intensity | up | up | up | down | up | |
| F0 floor/mean | up | up | up | down | up | |
| F0 variability | | up | | down | up | down |
| F0 range | | up | up (down) | down | up | down |
| Sentence contours | | down | | down | | |
| High-frequency energy | | up | up | down | (up) | |
| Speech and articulation rate | | up | up | down | (up) | down |

Scherer adds that F0, energy and rate mostly index arousal, while valence may live more in source and articulation (spectral) characteristics. Listeners recognise vocal fear at 61 % (recent Western studies) and anger at 77 %.

**Juslin & Laukka 2003** (meta-analysis, 104 vocal-expression studies). A citing summary says fear, anger and happiness are produced with moderate to high mean F0 and fast rate, anger and happiness with high F0 variation, and fear and sadness with less F0 variation. The cue-by-cue table itself was not retrieved, so its cell values are not reported here.

**Eyben et al. 2016, GeMAPS rationale.** Parameters were chosen for (a) their potential to index physiological changes in voice production, (b) proven value in earlier studies and automatic extractability, and (c) theoretical significance. The paper says intensity, F0 mean, variability and range and high-frequency energy correlate with prototypical affect, and lists stress as "intensity, F0 mean". The minimal set matches large brute-force sets for arousal (Table 2 above). Implementation details useful to magpie: F0 is taken by subharmonic summation on 60 ms windows with a 10 ms hop and expressed in semitones relative to 27.5 Hz. Loudness, spectral slope, alpha ratio and Hammarberg index use 20 ms windows with a 10 ms hop. Alpha ratio = energy 50 to 1000 Hz / 1 to 5 kHz, and Hammarberg index = peak 0 to 2 kHz / peak 2 to 5 kHz. Both bands reach above the 3.4 kHz telephone limit and have to be redefined for magpie.

**Stress reviews:**
- Giddens et al. 2013 (J. Voice 27(3):390.e21 to e29) reviewed more than 50 studies. A rise in F0 is the most commonly reported effect in well-controlled trials, "but not universal". Lower jitter (less "noise") is reported less often. Stress type, gender and individual differences in baseline autonomic tone explain the equivocal findings, and the authors recommend single-subject designs where each speaker is their own control. Examples from the review: speaking rate rose under a Stroop task; a public-speaking stressor in 54 women *lowered* F0; high altitude gave no F0 change; and one of three pilots *lowered* F0 during spacecraft docking. Under a cognitive workload task, F0 rose and jitter fell in 82 students. Vocal "microtremor" analysers (PSE, LVA, CVSA): with the PSE, trained examiners' accuracy was "no greater than 52 % or chance"; the LVA scored at or below chance.
- Kirchhübel, Howard & Stedmon 2011 (Int. J. Speech Language and the Law 18(1):75 to 98) is a review. Its abstract expects F0, intensity and speaking/articulation rate to be affected by stress, and stresses that methods vary. Detailed numbers not retrieved.
- Van Puyvelde et al. 2018 (Front. Psychol. 9:1994) proposes MoVE: F0 level and jitter reflect bottom-up arousal and effort, while F0 range and variance reflect top-down control. No single universal stress parameter is likely, and large inter-individual differences are a problem.
- Veiga et al. 2025 (Stress and Health 41(5):e70112) is a meta-analysis of 10 studies (15 arms), all pre/post-stress. Pooled F0 SMD 0.55 (0.30 to 0.80), I² = 69 %. After trim-and-fill the SMD is 0.17 (not significant), and Egger p = 0.011. By subgroup: spontaneous speech 0.79, read/standardised speech 0.14 (n.s.); women 0.71; naturalistic stressors 0.73, laboratory 0.45. No Hz or semitone magnitudes are reported.
- Schewski et al. 2025 (PLOS One 20(7):e0328833) is a systematic review. F0 mean rose in 15/19 stress studies and intensity rose in several; rate and duration findings are mixed and pauses longer in some. Jitter is mostly unchanged; shimmer and HNR are mixed in direction. Formant and spectral measures look promising but few studies test them. For fear (Sobin & Alpert 1999), F0, volume and rate all rose and pause results were inconsistent. Anxiety shows no consistent pattern.
- Kappen et al. 2022 (Sci. Rep. 12:22022) is within-subject, read Dutch text, n about 70, negative vs control feedback, eGeMAPS. Under stress F0 rose (d = 0.65), HNR rose (d = 0.68) and shimmer fell (d = 0.68). Jitter and the speech-rate proxy (voiced segments/s) did not change.
- Pisanski, Nowak & Sorokowski 2016 (Physiol. Behav. 163:234 to 238), oral exam stress: the cortisol rise predicted the F0 rise. On average, stress-induced F0 increases appeared only when cortisol more than doubled. Hz magnitudes were not retrieved.

**Size of a meaningful deviation:**
- 't Hart 1981 (JASA 69(3):811 to 821): only pitch differences of more than about 3 semitones play a part in communication. Pitch-distance "discriminators" reached a JND of 1.5 to 2 semitones, and the other listener group could not discriminate below about 4 semitones.
- A loudness JND in dB was not verified in this pass, so not reported. It is moot under AGC anyway.
- No study read here gives a validated z-score threshold for stress. Everything below is proposal.

**Baseline length:**
- Arantes, Eriksson & Gutzeit 2017 (Interspeech, 7 languages, 70 speakers): the long-term F0 mean stabilises after **9.76 s** of voiced speech on average, the median after **9.67 s**, and the "base value" (mean minus 1.43 SD, about the 7th percentile) after **8.01 s**. Ranges across languages: 7.1 to 11.4 s. Spontaneous speech varies the most. Other work suggests 14 s to 2 min. The base value is reported to vary minimally with simulated attitude and to be robust to channel and vocal effort.
- Barry et al. 1990 (Proc. IOA): about 80 s of speech is a useful point; they caution against less than 2 minutes.
- Busso et al. 2009 / 2013 (IFN): normalise each speaker using only frames detected as neutral, iterating until stable. On their data accuracy was 69.8 % without normalisation, 71.8 % with IFN and 72.8 % with perfect normalisation (Rahman & Busso 2012).

**Telephone channel (facts):**
- Oates et al. 2019 (Interspeech): with AMR-NB and SILK codecs, arousal and valence drop little when training and test conditions match, and more when they are mismatched.
- Lech et al. 2020 (Front. Comput. Sci.): going from 16 kHz to 8 kHz cost about 3.3 % SER accuracy (CNN).

## Deterministic recipe (Proposal)

All of this is our design, to be calibrated on clean data (see below) before any threshold is trusted.

**Front end (16 kHz input that is really 8 kHz band-limited):**
- Band-pass 300 to 3400 Hz. Framing: 25 ms Hann window, 10 ms hop for energy and spectral features; 40 ms window, 10 ms hop for F0 (two periods of a 60 Hz voice need 33 ms).
- F0: a normalised-autocorrelation or YIN-style tracker with harmonic recovery, because the fundamental itself is attenuated below 300 Hz. Report F0 in semitones: `st = 12*log2(f0/27.5)` (eGeMAPS convention). Per frame, keep a voicing confidence from 0 to 1.
- Features per frame, aggregated over 1 s blocks (100 frames) of voiced frames only:
  1. `F0med`: median semitones.
  2. `F0rng`: p90 minus p10 semitones.
  3. `SB` (telephone alpha ratio): 10*log10(E 1000 to 3400 Hz / E 300 to 1000 Hz). It is level-invariant, so AGC cancels out.
  4. `H` (telephone Hammarberg): max dB 300 to 2000 Hz minus max dB 2000 to 3400 Hz.
  5. `AR`: articulation rate, from speaking-rate-pauses.md.
  6. `VR`: voiced ratio of the block.
  7. `L`: frame RMS dB. Use it only as a relative short-term contrast (for example the 90th minus the 10th percentile within a 3 s window). Never use absolute level, because AGC flattens it.
- Leave out jitter, shimmer, HNR and tremor (inconsistent across studies, fragile under codecs).

**Speaker baseline:**
- Per speaker (diarised channel), keep a streaming robust location and scale for each feature. Option A: a fixed histogram (F0: 0.5 st bins over 60 st = 120 u16 counters = 240 bytes). Option B: a frugal streaming median and MAD (2 to 4 f32 per feature).
- Score as a robust z: `z = (x - median) / (1.4826*MAD)`, with a floor on MAD (for F0, 1 st).
- Warm-up: no affect output for the first **10 s of voiced speech** (Arantes et al.). Report as "provisional" until 30 s, and treat as stable after 60 to 120 s (Barry et al.). Until warm-up ends, emit `unknown`, not neutral.
- Anchor: also track the F0 base value (p7). It moves little with emotion, so it is a safer anchor if the caller is already distressed at call start. Report `F0med - baseP7` as a second view.
- Keeping the baseline from absorbing distress (IFN-like gating):
  1. Update the baseline only from blocks whose composite |z| < 1.0.
  2. Use asymmetric learning: blocks above baseline update at 1/4 of the rate of blocks below it.
  3. After warm-up, freeze the baseline for as long as the arousal state is `raised` or `high`.
  4. Cap the cumulative drift at ±2 st from the warm-up estimate.
  5. If the whole call starts aroused, say so. Flag `baseline_suspect` when the warm-up F0 base value sits more than 3 st above a population prior for the detected register (prior taken from clean data by sex/register, not from callers).

**Composite arousal score:**
- `A = 0.45*z(F0med) + 0.20*z(F0rng) + 0.20*z(SB) + 0.15*z(AR)`. The weights are illustrative; fit them once, offline, on CREMA-D intensity levels and Emo-DB, then freeze them.
- Smooth with an EMA over about 2 s: alpha = 0.05 per 100 ms block.

**Fuzzy rules (in words):**
- **Calm or neutral:** F0 shift is small (|ΔF0| < 1.5 st) AND spectral balance is near baseline.
- **Raised arousal:** F0 shift is moderate (≥ 2 st, held ≥ 3 s), OR F0 shift is small but spectral balance (z ≥ 1.5) and articulation rate (z ≥ 1) both rise.
- **High arousal or acute distress:** F0 shift is large (≥ 3 st, 't Hart's communicative threshold) AND (spectral balance rises OR F0 range widens z ≥ 1.5), held ≥ 2 s.
- **Fear-like distress (low confidence):** high F0 shift AND F0 range *narrow or unchanged* AND rate fast. This follows Scherer's up/(down) range entry for fear and the citing summary's "less F0 variation" in fear.
- **Anger-like (low confidence):** high F0 shift AND F0 range wide AND spectral balance strongly up.
- **Low arousal or withdrawn:** F0 shift ≤ -1.5 st AND rate down (z ≤ -1) AND F0 range narrow. This matches sadness and boredom in Scherer.
- Fuzzy memberships: trapezoids on the semitone and z axes, min for AND and max for OR, defuzzified to {calm, raised, high} with a membership degree.

**Uncertainty bands:**
- Baseline standard error: `SE_med ≈ 1.253 * σ / sqrt(n_eff)`, with `n_eff ≈ voiced seconds × 2`. This assumes about 0.5 s decorrelation for F0 and needs verifying on data.
- Report ΔF0 ± 2·SE. Emit no label whose decision margin is below 2·SE.
- Confidence = (fraction of the 4 cues agreeing in sign) × min(1, voiced_s/30) × mean voicing confidence.
- Always emit `unknown` when voiced speech in the last 3 s is under 1 s.

## Clean data (licences checked)

| Corpus | Licence | Size | Use for magpie |
|---|---|---|---|
| Emo-DB 2.0.0 (audEERING packaging of Burkhardt et al. 2005) | **CC0-1.0** (audeering datasets page) | 1,632 files, ~1 h 15 min, 10 actors, German, 16 kHz | Within-speaker neutral vs anger/fear/joy/sadness/boredom. Simulate the telephone channel (band-pass plus codec). |
| CREMA-D | **ODbL 1.0 + DbCL 1.0** | 7,442 clips, 91 actors (48 m / 43 f, ages 20 to 74), 6 emotions, English; intensity levels Low/Medium/High/Unspecified; per-clip crowd ratings (2,443 raters) | Ordinal arousal check: within the same speaker and sentence, does the score rise from Low to High intensity? |
| Stress corpora with a permissive licence | **none found** | | |

Research-only, not for anything shipped:

| Corpus | Licence |
|---|---|
| StressID | custom non-commercial licence |
| MuSE | CC BY-NC |
| VOCE | CC BY-NC 4.0 |
| StressDat (Slovak) | EULA |
| BESST (Czech, 79 cases) | licence not verified |
| SUSAS | LDC |
| RAVDESS | CC BY-NC-SA 4.0 |
| MSP-Podcast | academic licence |
| IEMOCAP, RECOLA | research licences, terms not verified |

Caveat: all clean corpora are acted. No permissively licensed corpus of real acute stress was found. Report results on them as "expression of arousal", not as "stress detection".

## Sources

- Scherer, K. R. (2003). Vocal communication of emotion: A review of research paradigms. Speech Communication 40, 227 to 256. https://doi.org/10.1016/S0167-6393(02)00084-5 (open copy: https://archive-ouverte.unige.ch/unige:102083)
- Juslin, P. N., & Laukka, P. (2003). Communication of emotions in vocal expression and music performance. Psychological Bulletin 129(5), 770 to 814. https://doi.org/10.1037/0033-2909.129.5.770
- Eyben, F. et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS). IEEE Trans. Affective Computing 7(2), 190 to 202. https://doi.org/10.1109/TAFFC.2015.2457417 (CC BY copy: https://opus.bibliothek.uni-augsburg.de/opus4/files/38554/0214.pdf)
- Giddens, C. L. et al. (2013). Vocal indices of stress: a review. Journal of Voice 27(3), 390.e21 to e29. https://doi.org/10.1016/j.jvoice.2012.12.010
- Kirchhübel, C., Howard, D. M., & Stedmon, A. W. (2011). Acoustic correlates of speech when under stress. Int. J. Speech, Language and the Law 18(1). https://doi.org/10.1558/ijsll.v18i1.75
- Van Puyvelde, M. et al. (2018). Voice stress analysis: a new framework for voice and effort in human performance. Front. Psychol. 9:1994. https://doi.org/10.3389/fpsyg.2018.01994
- Veiga, D. d. L. et al. (2025). The fundamental frequency of voice as a potential stress biomarker: systematic review and meta-analysis. Stress and Health 41(5):e70112. https://doi.org/10.1002/smi.70112 (https://pmc.ncbi.nlm.nih.gov/articles/PMC12531429/)
- Schewski, L. et al. (2025). Measuring negative emotions and stress through acoustic correlates in speech: a systematic review. PLOS One 20(7):e0328833. https://doi.org/10.1371/journal.pone.0328833
- Kappen, M. et al. (2022). Acoustic speech features in social comparison: how stress impacts the way you sound. Sci. Rep. 12:22022. https://www.nature.com/articles/s41598-022-26375-9
- Pisanski, K., Nowak, J., & Sorokowski, P. (2016). Individual differences in cortisol stress response predict increases in voice pitch during exam stress. Physiol. Behav. 163, 234 to 238. https://www.pubmed.gov/27188981/
- 't Hart, J. (1981). Differential sensitivity to pitch distance, particularly in speech. JASA 69(3), 811 to 821 (DOI not verified in this pass). https://scilit.com/publications/c7d54f67ee6d5e24421f363bc1735878
- Arantes, P., Eriksson, A., & Gutzeit, S. (2017). Effect of language, speaking style and speaker on long-term F0 estimation. Interspeech 2017. https://www.isca-archive.org/interspeech_2017/arantes17_interspeech.pdf
- Barry, W. J. et al. (1990). Stability of average laryngeal frequency in speech. Proc. IOA. https://www.ioa.org.uk/system/files/publications/WJ%20BARRY%20M%20GOLDSMITH%20AJ%20FOURCIN%20H%20FULLER%20STABILITY%20OF%20AVERAGE%20LARYNGEAL%20FREQUENCY%20IN%20SPEECH.pdf
- Busso, C., Lee, S., & Narayanan, S. (2009). Analysis of emotionally salient aspects of fundamental frequency for emotion detection. IEEE TASLP 17(4). Busso, C., Mariooryad, S., Metallinou, A., & Narayanan, S. (2013). Iterative feature normalization scheme for automatic emotion detection from speech. IEEE TAC 4(4), 386 to 397. https://sail.usc.edu/publications/html/b2hd-Busso2013IterativeFeatureNormalizationScheme.html
- Valstar, M. et al. (2016). AVEC 2016: depression, mood, and emotion recognition workshop and challenge. https://arxiv.org/abs/1605.01600
- Wagner, J. et al. (2023). Dawn of the transformer era in speech emotion recognition: closing the valence gap. IEEE TPAMI. https://arxiv.org/abs/2203.07378
- audEERING model card: https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim
- Kounadis-Bastian, D. et al. (2024). Wav2Small: distilling Wav2Vec2 to 72K parameters for low-resource speech emotion recognition. https://arxiv.org/abs/2408.13920 ; weights: https://huggingface.co/dkounadis/wav2small
- emotion2vec: https://github.com/ddlBoJack/emotion2vec ; https://huggingface.co/emotion2vec/emotion2vec_base ; https://huggingface.co/emotion2vec/emotion2vec_plus_base ; paper https://arxiv.org/abs/2312.15185
- SpeechBrain IEMOCAP model: https://huggingface.co/speechbrain/emotion-recognition-wav2vec2-IEMOCAP
- openSMILE licence: https://github.com/audeering/opensmile ; https://audeering.github.io/opensmile
- Oates, C. et al. (2019). Robust speech emotion recognition under different encoding conditions. Interspeech. https://opus.bibliothek.uni-augsburg.de/opus4/files/71710/oates19_interspeech.pdf
- Lech, M. et al. (2020). Frontiers in Computer Science, speech emotion recognition at 16 vs 8 kHz (title not verified). https://doaj.org/article/25a23466471947f5a7a377b567ec4dba
- Emo-DB 2.0.0 licence: https://audeering.github.io/datasets/datasets/emodb.html ; Burkhardt, F. et al. (2005) https://www.doi.org/10.21437/INTERSPEECH.2005-446
- CREMA-D: https://github.com/CheyneyComputerScience/CREMA-D ; Cao, H. et al. (2014) IEEE TAC, https://pmc.ncbi.nlm.nih.gov/articles/PMC4313618
- RAVDESS: https://zenodo.org/records/1188976
- StressID / MuSE / VOCE / StressDat / BESST licence notes: https://arxiv.org/html/2510.08586v2 ; https://www.ui.sav.sk/w/wp-content/uploads/EULA_stressDat_.pdf ; https://doi.org/10.1038/s41597-024-03991-w
- MSP-Podcast: https://arxiv.org/html/2509.09791v1
