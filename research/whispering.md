# Whispering and restricted speech on telephone audio

Research date: 2026-11-30. Read-only web research; nothing downloaded or run.
Convention: "Fact" lines are from the cited source. "Proposal" lines are our own design and are
not validated. "not reported" means the source did not give the figure (or we could not reach it).

## Summary

1. Whisper has no glottal vibration: no f0 and no harmonics, a flatter (less sloped) spectrum, less low-frequency energy, higher F1, and a level 15 to 20 dB below voiced speech (Ito et al. 2005; Carlin et al. 2006; Joysingh et al. 2024; Traunmuller and Eriksson 2000 as cited).
2. The one study done on simulated phone calls with office noise (Diment et al., EUSIPCO 2016) reached 91.8 % frame accuracy with a small DNN, and found that quiet whispering is "indistinguishable under the noise floor" after GSM coding (SDR -7.9 dB). Loud (stage) whispering is detectable; quiet whispering on a phone may not be.
3. An unsupervised energy-ratio plus periodicity detector (Carlin et al. 2006, 8 kHz telephone-band audio) found 40 of 41 whispered segments (97.5 %) with a 2.5 s persistence rule, with no training. This is the closest model for magpie.
4. No small whisper classifier ships with permissive weights AND permissive training data. All published detectors are trained on wTIMIT (licence not specified), CHAINS (LDC or BY-ND per a third-party table), or in-house data.
5. Best single deterministic cue: a sustained lack of periodicity (no voicing) in frames that otherwise look like speech (syllable-rate modulation, above the line noise floor), held for 2 s or more. AGC breaks absolute-level cues, so level only counts relative to the speaker's own voiced baseline.

## Smallest models

| Model | Link | Size | Weights licence | Training data (licence) | Reported accuracy | Input | Ship? |
|---|---|---|---|---|---|---|---|
| Carlin WSD (unsupervised, ER + LPC-residual autocorrelation + k-means) | [Interspeech 2006](https://www.isca-archive.org/interspeech_2006/carlin06_interspeech.pdf) | no weights (algorithm) | n/a, re-implement from paper | none needed; tested on an Air Force database (not public) | 40/41 whispered segments (97.5 %) found | 8 kHz, band-limited to about 2.8 kHz | OK (own implementation) |
| Diment et al. DNN (2 hidden layers x 50 units, maxout) on APGD + 40 MFCC + centroid + bandwidth | [PDF](https://homepages.tuni.fi/tuomas.virtanen/papers/Diment16_WHI.pdf) | about 72 inputs, 2x50 hidden: tiny; exact params not reported | no weights released (not reported) | in-house 4 h, 42 speakers, GSM-coded + DCASE office noise (not public) | 91.8 % frame acc, 93.8 % 3 s block acc, F1 88.6 (30-frame context) | 8 kHz, 2048-sample window, hop 512 | research only (no weights, no data) |
| LSTM whisper detector (Amazon), 2 layers x 64 cells | [arXiv 1809.07832](https://arxiv.org/abs/1809.07832) | params not reported | not released | in-house Alexa data (proprietary) | 93.5 % frame acc (LFBE only), 96.0 % with 6 engineered features; live FPR 0.1 % | 16 kHz, 64 LFBE, 25 ms | research only |
| QCSE + 1D-CNN | [arXiv 2408.14777](https://arxiv.org/abs/2408.14777) | about 2.9 M params | not reported | wTIMIT (licence N.A.), CHAINS | wTIMIT acc 0.991 clean, 0.972 at 0 dB white noise; 100 % on CHAINS | 16 kHz | research only |
| Zhang and Hansen entropy-based whisper-island detection | [IEEE TASLP 19(4):883-894, 2011](https://dblp.uni-trier.de/rec/journals/taslp/ZhangH11.html) | algorithm | n/a | UT-VE corpora (licence N.A.) | 97.37 % detection rate (LP-residual entropy variant, ICASSP 2010 as cited) | not reported here | algorithm OK to re-implement; data research only |

No pretrained whisper-vs-normal classifier with MIT/Apache/BSD weights and CC0/CC-BY/ODbL training data was found.

## Acoustic drivers (facts, with citations)

- No f0, no harmonics: "whispered speech ... lacks pitch and pitch harmonics" because the glottis is not vibrating (Joysingh, Vijayalakshmi, Nagarajan 2024). Carlin et al. (2006) measure this as the peak of the autocorrelation of the cubed 14th-order LPC residual (32 ms frames, peak searched between lag 30 and 90 at 8 kHz): voiced frames show a clear peak, whispered frames a noisy low curve.
- Energy shifts upward in frequency: Carlin et al. (2006) define the Energy Ratio ER = E(>2.5 kHz) / E(<1 kHz) over about 2 s windows (50 % overlap); it rises during whisper and falls during normal phonation. Ito, Takeda and Itakura (Speech Communication 45(2):139-152, 2005) report lower energy below 1.5 kHz in whispered voiced consonants and greater spectral flatness. The Amazon detector uses a high/low ratio of 6875-8000 Hz vs 310-620 Hz (not usable on phone band).
- Flatter spectral tilt: whispered speech has a less sloped tilt than normal speech (Ito et al., cited by Carlin 2006); about +6 dB/octave tilt (Schwartz 1970, as cited in a whisper perception paper).
- Lower level: "typically about 15 to 20 dB softer than voiced speech" (Traunmuller and Eriksson 2000, as cited; primary not checked).
- Formants: F1 rises in whisper for male and female speakers in Serbian (Jovicic 1998, Acustica 84:739-743, five male and five female Serbian speakers) and English (Wilson 1985); Jovicic also found wider bandwidths for all five whispered Serbian vowels; Wilson did not. Exact Hz shifts: not reported in what we could reach. Higher formants, lower formant amplitudes, wider bandwidths are summarised in Joysingh et al. 2024.
- Entropy: whisper has higher spectral entropy, especially in the low band (Zhang and Hansen 2008-2011; Amazon 2018 paper as summary).
- Telephone and noise: in Diment et al. (2016), after DCASE office noise and GSM coding, average SDR was -4.7 dB (normal), -5.0 dB (loud whisper), -7.9 dB (quiet whisper); quiet whisper was "indistinguishable under the noise floor" and dropped from development. Plain features did badly in that setting: RMS energy alone 57.6 % frame accuracy, zero-crossing rate 64.1 %, spectral centroid 56.8 % (decision tree), vs 73.5 % for the combined set; "a simple energy thresholding or similar techniques are not applicable".
- Phone band: F1 measured on telephone speech is pushed upward by the 300 Hz high-pass slope for all vowels except /a/ (Kunzel 2001, IJSLL 8(1)). So "F1 raised" is confounded with the channel: do not use absolute F1 as a whisper cue on phone audio; only within-call change against the speaker's own voiced frames.
- Survives phone band and AGC: absence of periodicity (yes, harmonics of f0 >= 100 Hz still sit inside 300-3400 Hz from the 2nd or 3rd harmonic up); high/low band energy ratio (yes, if bands are moved inside 300-3400 Hz); spectral flatness (yes, but line noise is also flat); absolute level (no, AGC lifts whisper; only the level relative to the speaker's voiced baseline and to the line noise floor survives, and only partly); F1 (no, see Kunzel).
- Not verified: whether mobile VAD/DTX/comfort-noise in AMR/GSM cuts quiet whisper. Plausible (DTX keys on frame energy) but no source found.

## Deterministic recipe (proposal, not validated)

Input: 16 kHz upsampled phone audio, so only 300-3400 Hz carries information.

Frame features (32 ms Hann frames, 10 ms hop; segment features over 0.5 s, decisions over 2-3 s):
1. `voicing` = max normalised autocorrelation of the LPC residual (order 12-14 on a 8 kHz-equivalent band) over lags 2.5-12.5 ms (80-400 Hz), as in Carlin 2006; or the cepstral peak prominence in the same quefrency range. Speaker-relative: z-score against the speaker's own voiced frames.
2. `er_phone` = 10 log10( E(2000-3400 Hz) / E(300-1000 Hz) ). Carlin's ER moved inside the phone band. Speaker-relative delta in dB.
3. `flatness` = spectral flatness (geometric/arithmetic mean) over 300-3400 Hz.
4. `rel_level` = frame level minus the speaker's median voiced level (dB), AND `snr_floor` = frame level minus the line noise floor estimated in non-speech frames (dB). Both relative, so AGC partly cancels.
5. `syllabic` = energy of the 2-8 Hz band of the 300-3400 Hz envelope over 1 s (speech-like modulation), to separate whisper from stationary noise.

Fuzzy rules in words:
- R1 WHISPER: IF speech-like (syllabic HIGH and snr_floor >= about 6 dB) AND voicing VERY LOW for most frames AND er_phone HIGHER than speaker baseline AND flatness HIGH, THEN whisper. Persistence: at least 2 s of whisper-labelled frames inside a 3 s window (Carlin used 2-2.5 s, Diment a 3 s median filter). Release after 1 s of clearly voiced frames.
- R2 HUSHED (soft but voiced): IF speech-like AND voicing PRESENT AND rel_level LOW (for example 8 dB or more under the speaker's median voiced level, after AGC) AND er_phone not raised, THEN hushed. Persistence 2 s.
- R3 RESTRICTED: whisper OR hushed OR (long gaps with syllabic bursts near the noise floor) THEN restricted. Restricted is never mapped to calm, whatever the arousal rules say; when evidence is weak the output is "possible restricted / unknown", never "calm".
- R4 POSSIBLE INAUDIBLE: IF syllabic modulation present but snr_floor < 3 dB for more than 3 s, THEN "possible quiet speech under noise" (Diment showed quiet whisper can sit below the floor). Not calm.

Known confusions and cues:
- Unvoiced consonants (s, sh, f, h) are whisper-like per frame: only persistence over 2 s separates them.
- Whisper vs background noise: noise is stationary or has no 2-8 Hz syllabic modulation; whisper has syllable bursts and onsets. Check that the "speech" segment differs from the floor measured in the same call's pauses.
- Whisper vs far-away speaker or speaker turned from the phone: a distant talker is quiet and reverberant but still VOICED (voicing present, harmonics in 300-1000 Hz). Low level with voicing is R2 (hushed or distant), not whisper. Distance and hushing cannot be separated acoustically with confidence: both count as "restricted possible", which is the safe side.
- Whisper vs breathy voice: breathy voice keeps f0; whisper has none.
- Whisper vs codec artefacts or comfort noise: comfort noise is stationary and spectrally smooth; check for constant level and no modulation.
- Bandwidth: never use the 6.9-8 kHz band (empty on phone audio).

## Clean data

| Corpus | Content | Size | Licence | Usable? |
|---|---|---|---|---|
| wTIMIT | parallel whispered/normal English, 48 speakers | 29.44 h | N.A. (unspecified) per WhispSynth survey; parent TIMIT is LDC | no (unclear) |
| CHAINS (UCD / LDC2008S09) | 36 speakers, 6 styles incl. whisper | 2.55 h whisper subset | LDC user agreement; BY-ND per WhispSynth table; 2006 overview allows share-alike redistribution | no for training; evaluation only if BY-ND is confirmed (no derivatives) |
| Whi-Spe (Serbian) | 10 speakers x 50 words x 10 reps, normal and whisper | <5 h | N.A. | ask the authors; language closest to Bosnian |
| AISHELL6-Whisper | 30 h whisper + 30 h parallel normal Mandarin | 59.5 h | CC BY-NC-SA 4.0, gated | no |
| EARS (whisper subset), Expresso (whisper subset) | studio English | 3.22 h, 1.32 h | CC BY-NC 4.0 | no |
| WhispNJU | Mandarin | 45.24 h | BY-NC | no |
| WhispSynth | synthetic whisper, en+zh | about 118 h | MIT (per its paper) | licence OK, but synthetic; check its source data before use |
| UTVE-I/II, wSPIRE, CIAIR, AV-Whisper | various | various | N.A. | no |

Conclusion: no CC0/CC-BY whisper corpus of real speech was found. Proposal: record a small in-house fictional-script whisper/normal set with consenting staff over a real phone line (Bosnian), released CC BY, and use WhispSynth only as a sanity check after licence review.

## Sources

- Carlin, Smolenski, Wenndt. "Unsupervised Detection of Whispered Speech in the Presence of Normal Phonation." Interspeech 2006, pp. 685-688. DOI 10.21437/Interspeech.2006-240. https://www.isca-archive.org/interspeech_2006/carlin06_interspeech.pdf
- Diment, Parviainen, Virtanen, Zelov, Glasman. "Noise-Robust Detection of Whispering in Telephone Calls Using Deep Neural Networks." EUSIPCO 2016, pp. 2310-2314. https://homepages.tuni.fi/tuomas.virtanen/papers/Diment16_WHI.pdf ; https://dblp1.uni-trier.de/rec/conf/eusipco/DimentPVZG16.html
- "LSTM-based Whisper Detection." arXiv 1809.07832 (2018, Amazon authors; venue not checked). https://arxiv.org/abs/1809.07832
- Joysingh, Vijayalakshmi, Nagarajan. "Quartered Chirp Spectral Envelope for Whispered vs Normal Speech Classification." arXiv 2408.14777 (2024). https://arxiv.org/abs/2408.14777
- Ito, Takeda, Itakura. "Analysis and recognition of whispered speech." Speech Communication 45(2):139-152, 2005 (abstract only read).
- Zhang, Hansen. "Whisper-Island Detection Based on Unsupervised Segmentation With Entropy-Based Speech Feature Processing." IEEE TASLP 19(4):883-894, 2011. https://dblp.uni-trier.de/rec/journals/taslp/ZhangH11.html ; Interspeech 2008 entropy feature https://dblp.uni-trier.de/rec/conf/interspeech/ZhangH08.html
- Jovicic. "Formant feature differences between whispered and voiced sustained vowels." Acustica 84:739-743, 1998 (via secondary sources). https://enauka.gov.rs/handle/123456789/751923?locale=en
- Traunmuller, Eriksson 2000 (whisper 15-20 dB softer) and Schwartz 1970 (tilt), as cited in a whisper perception paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC4670443 (primary sources not checked)
- Kunzel. "Beware of the 'telephone effect': the influence of telephone transmission on the measurement of formant frequencies." IJSLL 8(1), 2001. https://journal.equinoxpub.com/IJSLL/article/view/6373 (Nolan response)
- WhispSynth survey table of whisper corpora and licences. arXiv 2603.14853. https://arxiv.org/html/2603.14853v1
- CHAINS corpus: https://catalog.ldc.upenn.edu/LDC2008S09 ; https://chains.ucd.ie/ftpaccess.php
- Whi-Spe: Markovic et al., TSD 2013, LNCS. https://api.crossref.org/works/10.1007%2F978-3-642-40585-3_74
- AISHELL6-Whisper: https://huggingface.co/datasets/SMIIP-lab/AISHELL6-Whisper ; https://arxiv.org/html/2509.23833v1
