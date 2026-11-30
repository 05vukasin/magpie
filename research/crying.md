# Vocal event: crying / sobbing (adult caller, telephone)

Research date: 2026-11-30. Read-only web research. Facts carry a citation; anything marked
**PROPOSAL** is the author's own design suggestion and is not taken from a paper.

## Summary

1. No small, permissively licensed model exists that detects *adult* crying; every off-the-shelf detector is a generic AudioSet tagger ("Crying, sobbing" class) with YouTube-derived (amber) training data, or an infant-cry model.
2. The acoustic literature on adult crying is thin: the best concrete data are one-speaker measurements (Erickson et al. 2009: sad crying /o/ F0 243 Hz vs neutral 190 Hz) and qualitative descriptions (longer voiced syllables paced by breathing; voiced inhalations; less periodic, tense phonation, vocal fry, diplophonia).
3. The most robust deterministic cue is **respiratory-paced alternation of voiced/breathy bursts with audible (often voiced) inhalations**, combined with **f0 raised and less stable relative to the speaker's own baseline** and **reduced periodicity (HNR down, jitter/shimmer up)**.
4. Main confusion is laughter (same voiced/unvoiced bout structure and ingressive breaths); the disambiguator is tempo: laughter syllables repeat about every 210 ms (about 5 Hz), crying syllables are longer and paced at breathing rate.
5. Clean data for crying is scarce: FSD50K "Crying_and_sobbing" clips with CC0/CC-BY per-clip licences are the only clean source found; VocalSound has no crying; Nonspeech7k and ASVP-ESD are not usable for shipping (non-commercial or unclear).

## Smallest models

| Model | Size | Weights licence | Training data (licence) | Reported accuracy | Input | SR | Ship status |
|---|---|---|---|---|---|---|---|
| EfficientAT mn04_as (MobileNetV3, width 0.4) | 0.983 M params, 0.11 GMACs | MIT (repo licence; no separate weights statement) | AudioSet (YouTube audio; labels CC BY 4.0) | AudioSet mAP 43.2 (all 527 classes; per-class "Crying, sobbing" AP not reported in README) | log-mel, 128 bins, 10 ms hop | 32 kHz (PaSST/EfficientAT default; README does not state SR, not verified) | AMBER (AudioSet) |
| EfficientAT dymn04_as | 1.97 M params, 0.12 GMACs | MIT | AudioSet | mAP 45.0 | log-mel | as above | AMBER |
| YAMNet (MobileNetV1) | about 3.7 M weights | Apache-2.0 (tensorflow/models) | AudioSet-YouTube | balanced mAP 0.306, d-prime 2.318 on 20,366-clip eval | log-mel 64 bins, 125-7500 Hz, 25 ms win, 10 ms hop, 0.96 s patches | 16 kHz | AMBER; has class 19 "Crying, sobbing", 20 "Baby cry, infant cry", 21 "Whimper", 22 "Wail, moan" |
| PANNs MobileNetV2 | 4,075,343 params | MIT repo; weights licence not stated | AudioSet | mAP 0.383 | log-mel | 32 kHz | AMBER |
| PANNs MobileNetV1 | 4,796,303 params | as above | AudioSet | mAP 0.389 | log-mel | 32 kHz | AMBER |
| PANNs CNN6 / CNN10 | 4,837,455 / 5,219,279 params | as above | AudioSet | mAP 0.343 / 0.380 | log-mel | 32 kHz | AMBER |
| PANNs CNN14 at 8 kHz | about 80 M (CNN14) | as above | AudioSet resampled to 8 kHz | mAP 0.406 (vs 0.427 at 16 kHz, 0.431 at 32 kHz) | log-mel | 8 kHz | AMBER; useful evidence that tagging survives telephone bandwidth with modest loss |
| CED-Tiny | 5.5 M params | Apache-2.0 | AudioSet (distilled) | AS-2M mAP 48.1, AS-20K 36.5 | 64-bin mel, 16x16 patches | 16 kHz | AMBER |
| BEATs (for scale only) | about 90 M params | not verified | AudioSet | mAP 50.6 (AS-2M) | fbank | 16 kHz | too big; AMBER |
| Classical SVM/RF on openSMILE features | tiny (kB) | your own | depends on data | No adult-crying benchmark found. Infant-cry detectors (random forest over openSMILE features) exist; one smartphone study put *adult crying* in the negative class (Frontiers in Pediatrics 2021) | eGeMAPS/ComParE functionals | 16 kHz | OK if trained on clean data |

Notes: no model trained specifically on adult crying was found. Per-class AP for "Crying, sobbing" was not found in the sources read; report it as "not reported".

## Acoustic drivers (with citations)

- **Raised F0 and changed formants in crying speech.** Erickson, Menezes & Sakakibara (APSIPA ASC 2009) measured one speaker's spontaneous happy (laugh), sad (crying) and neutral speech on /o/: mean F0 298 Hz (happy), 243 Hz (sad crying), 190 Hz (neutral); F2 1662 / 1673 / 1541 Hz; F4 3996 / 3908 / 4125 Hz; H1-A3 15.8 / 33.2 / 33.7 dB; H1-H2 8.2 / 4.9 / 5.2 dB. Conclusions: F0 significantly higher for emotional (happy and sad crying) speech; F2 higher; F4 tends lower (lowered larynx); breathiness (H1-H2 larger) mainly for laugh speech. They also cite earlier work reporting lowered F2, F3, F4 for sad crying speech on /i/. Caveat: single speaker, few tokens.
- **Less periodic, tense phonation; voiced inhalations; fry; diplophonia.** Mazo, Sakakibara, Imagawa, Tayama & Erickson (InterSinging 2010) used high-speed imaging: in lamenting (ritual crying) the vocal folds are longer, thinner, more tense and less periodic than in singing or speaking; acoustic summaries report higher F0, smaller H1-A3, more instability, voiced inhalations and exhalations, vocal fry and diplophonia.
- **Temporal structure.** Anikin, Baath & Persson (J. Nonverbal Behav. 2018) describe crying as longer voiced syllables repeated at intervals approximately corresponding to respiratory cycles, with pronounced harmonic structure; laughter, by contrast, at about five syllables per second. No numeric syllable duration for crying was reported in the text read.
- **Ingressive phonation signals intensity.** Anikin & Reby (Bioacoustics 2022) studied ingressive syllables from 109 vocalizations (55 laughs, 21 cries, 33 moans): ingressive phonation occurs across many nonverbal vocalizations and typically conveys intense emotion; replacing it by quiet unvoiced breaths changes perception.
- **Arousal and F0 range.** Reviews of arousal in adult voice report F0 range as likely the most robust F0 correlate of encoded arousal (PMC3957436, found via search; not read in full).
- **Infant cry analogues (do not transfer directly).** Infant distress vs ordinary cry: F0 max, F0 SD, F1-F3, hyperphonation share (F0 > 1000 Hz), jitter and shimmer all higher (Frontiers in Neuroscience 2023). Child tantrums: crying, whining and fussing form one acoustic cluster separate from screaming and yelling; acoustic classification of cries was only 26% correct (Green, Whitney & Potegal, Emotion 2011), which shows crying is acoustically heterogeneous.
- **Not found / not reported:** numeric sob rate (bursts per second), inhalation noise level, or adult crying jitter values. Treat any such threshold as a tuning parameter.

## Deterministic recipe (PROPOSAL)

All features are relative to a per-call speaker baseline (median and robust spread, MAD, of the first 20-30 s of voiced speech judged calm, updated slowly while no event is active). Telephone input: analyse 300-3400 Hz only; ignore anything above 3.6 kHz in the 16 kHz upsampled signal.

Features (frame 25 ms, hop 10 ms unless stated):
1. **f0 (YIN/pYIN or autocorrelation, 60-800 Hz search).** `df0 = (median f0 over 1 s) / baseline_median_f0`. Crying: df0 > 1.2 (Erickson single-speaker ratio was 1.28; PROPOSAL threshold).
2. **f0 instability.** Local jitter (period-to-period, %) and short-time f0 SD in semitones over 300 ms. Crying: z-score vs baseline > +2.
3. **Periodicity.** HNR (autocorrelation, per voiced frame) and voicing probability. Crying: HNR z < -1.5 together with voicing present (breathy or creaky voiced sound, not silence).
4. **Breathing-paced burst rhythm.** Compute an envelope (RMS, 10 ms hop), low-pass at 10 Hz, then its modulation spectrum over a 4 s window. Crying: dominant envelope modulation 0.3-1.5 Hz (breathing pace) with bursts longer than 300 ms; laughter would show a peak near 4-6 Hz. (Rates are PROPOSAL thresholds informed by the "about 5 per second" laugh figure and the "respiratory cycle" crying description.)
5. **Inhalation events.** Short (100-600 ms) segments between bursts with broadband noise in 1-3.4 kHz, low energy relative to the bursts, and either no voicing or high, unstable voicing (ingressive phonation). Count per 4 s.
6. **Creak / fry fraction.** Share of voiced frames with f0 below 0.6 x baseline median or with irregular periods (subharmonic detection). Crying: z > +2.
7. **Spectral tilt / H1-H2 proxy.** Alpha ratio adapted to phone band: `10 log10(E[300-1000 Hz] / E[1000-3400 Hz])`. Crying direction is inconsistent in the literature (Erickson: H1-A3 near neutral for sad crying), so use it only to separate crying from shouting (shouting flattens tilt strongly).

Fuzzy rules (in words):
- IF f0 is raised AND f0 is unstable AND periodicity is low (but voicing present) THEN crying-voice is likely.
- IF bursts are paced at breathing rate AND inhalation events are frequent THEN sobbing-pattern is likely.
- crying = max(min(crying-voice, sobbing-pattern), 0.7 x sobbing-pattern-with-voiced-inhalations).
- IF burst rate is near 4-6 Hz THEN reduce crying and hand evidence to laughter.
- IF spectral tilt is strongly flattened AND energy is high relative to the call THEN reduce crying (shouting).

Persistence and hysteresis: enter "crying" when the fused score > 0.6 for 2.0 s of the last 3 s; exit when < 0.4 for 3 s. Minimum event length 2 s. Crying in calls often alternates with crying speech (talking while crying), so allow speech frames inside an event (do not break the event on intelligible speech alone).

Known confusions and disambiguation:
- **Cry vs laugh:** both have voiced/unvoiced bouts and ingressive breaths. Use tempo (laugh about 5 Hz syllables vs crying at breathing pace with longer syllables), and F1/jaw-opening cue (laughter vowels have high F1, Szameitat et al. 2007, see laughing.md). A small learned head is justified here if rules fail.
- **Cry vs breathy distressed speech / heavy breathing:** require the burst rhythm plus voiced segments with raised f0; breathing alone is not crying.
- **Cry vs background TV / baby crying:** infant cry F0 typically 250-700 Hz (vs adult speech 85-200 Hz, as quoted in an infant-cry classification paper), and lies far outside the caller's baseline f0 track; reject events whose f0 is not continuous with the caller's voice and whose level is far below the caller's speech level.
- **Phone AGC:** AGC boosts quiet sobs and inhalations, which helps detection of inhalations but makes absolute level useless; rely on ratios and rhythm only.

## Clean data (only CC0 / CC-BY / CC BY-SA / ODbL)

| Dataset | Crying content | Size | Licence | Usable? |
|---|---|---|---|---|
| FSD50K (Fonseca et al., 2020/2022) | class "Crying_and_sobbing" (also "Sigh", "Breathing", "Gasp") | 51,197 clips, about 108.3 h total; per-class count for crying not found (tally from dev.csv/eval.csv) | dataset CC BY 4.0; each clip CC0, CC-BY, CC-BY-NC or Sampling+ (see *_clips_info_FSD50K.json) | YES, only the CC0 and CC-BY clips; filter per clip |
| VocalSound (Gong et al., ICASSP 2022) | no crying (laughter, sigh, cough, throat clearing, sneeze, sniff) | 21,024 clips, 3,365 speakers | CC BY-SA 4.0 | Only as negatives (sigh, sniff are useful hard negatives) |
| Nonspeech7k (Rashid et al., IET Signal Processing 2023) | crying class | 7,014 events | CC BY-NC-SA 4.0 (non-commercial) | NO for shipping; research only |
| ASVP-ESD (Zenodo) | cry, sigh, sniffle, "suffering" | 7,812 files (+1,204 baby) in one version | licence not stated on pages read | NO until licence confirmed |
| ESC-50 | "crying baby" only | 40 clips per class | CC BY-NC (dataset terms) | NO |
| AudioSet | "Crying, sobbing" | large | labels CC BY 4.0, audio is YouTube | AMBER, research only |

No clean adult-crying corpus recorded over the telephone was found. **PROPOSAL:** build an internal evaluation set by passing FSD50K CC0/CC-BY crying clips through a narrowband simulation (300-3400 Hz band-pass, 8 kHz resample, AMR-NB or G.711 codec, AGC) and mixing with clean speech; record consented, fictional acted crying for a second set.

## Sources

- Erickson, D., Menezes, C., Sakakibara, K. (2009). Are you laughing, smiling or crying? APSIPA ASC 2009, pp. 529-537. https://hdl.handle.net/2115/39760 (PDF: https://eprints.lib.hokudai.ac.jp/repo/huscap/all/39760/TP-SS3-4.pdf)
- Mazo, M., Sakakibara, K., Imagawa, H., Tayama, N., Erickson, D. (2010). Vocal fold vibration in vocal expression of sadness: lamenting, speaking and singing. InterSinging 2010. https://www.isca-archive.org/intersinging_2010/mazo10_intersinging.html
- Anikin, A., Baath, R., Persson, T. (2018). Human non-linguistic vocal repertoire: call types and their meaning. Journal of Nonverbal Behavior 42(1), 53-80. https://doi.org/10.1007/s10919-017-0267-y (PMC5816134)
- Anikin, A., Reby, D. (2022). Ingressive phonation conveys arousal in human nonverbal vocalizations. Bioacoustics 31(6), 680-695. https://doi.org/10.1080/09524622.2022.2039295 ; summary https://bioacoustics.info/article/ingressive-phonation-conveys-arousal-human-nonverbal-vocalizations
- Green, J. A., Whitney, P. G., Potegal, M. (2011). Screaming, yelling, whining, and crying: categorical and intensity differences in vocal expressions of anger and sadness in children's tantrums. Emotion 11(5), 1124-1133. https://doi.org/10.1037/a0024173 (PMC3192404)
- How can cry acoustics associate... (2023). Frontiers in Neuroscience. https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2023.1266873/full
- Smartphone infant-cry detector with adult crying as negatives (2021). Frontiers in Pediatrics. https://www.frontiersin.org/journals/pediatrics/articles/10.3389/fped.2021.651356/full
- f0 and arousal review: https://pmc.ncbi.nlm.nih.gov/articles/PMC3957436 (abstract-level only)
- Schmid, F., Koutini, K., Widmer, G. EfficientAT (2023). https://github.com/fschmid56/EfficientAT ; paper https://arxiv.org/abs/2211.04772
- YAMNet. https://github.com/tensorflow/models/tree/master/research/audioset/yamnet ; class map https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv ; licence https://raw.githubusercontent.com/tensorflow/models/master/LICENSE
- Kong, Q. et al. (2020). PANNs: Large-scale pretrained audio neural networks for audio pattern recognition. IEEE/ACM TASLP. https://arxiv.org/abs/1912.10211 ; code https://github.com/qiuqiangkong/audioset_tagging_cnn
- Dinkel, H. et al. CED: Consistent ensemble distillation for audio tagging. https://huggingface.co/mispeech/ced-tiny
- Chen, S. et al. (2023). BEATs: Audio pre-training with acoustic tokenizers. ICML. https://arxiv.org/abs/2212.09058
- Fonseca, E. et al. FSD50K. https://zenodo.org/records/4060432 ; https://arxiv.org/abs/2010.00475 ; vocabulary https://huggingface.co/datasets/Fhrozen/FSD50k/raw/main/labels/vocabulary.csv
- Gong, Y., Yu, J., Glass, J. (2022). VocalSound. ICASSP 2022. https://arxiv.org/abs/2205.03433 ; https://github.com/YuanGongND/vocalsound
- Rashid et al. (2023). Nonspeech7k dataset. IET Signal Processing. https://zenodo.org/records/6967442
- ASVP-ESD. https://zenodo.org/records/7132783 ; https://zenodo.org/records/3782416
