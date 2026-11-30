# Vocal event: laughing (adult caller, telephone)

Research date: 2026-11-30. Read-only web research. Facts carry a citation; anything marked
**PROPOSAL** is the author's own design suggestion and is not taken from a paper.

## Summary

1. Laughter is the best-studied of the four events and the only one with a telephone-band benchmark: Gillick et al. (Interspeech 2021) trained on Switchboard telephone speech at 8 kHz; their ResNet-18 reached frame F1 0.752 on Switchboard but only 0.573 to 0.608 on noisy AudioSet clips (an MFCC baseline: 0.688 and 0.359).
2. A small MFCC neural network reached 7.9% EER on ICSI meetings (Knox & Mirghafori 2007); a PLP-GMM reached 13.4% EER (Truong & van Leeuwen, as cited there). These are cheap baselines, but trained on LDC/ICSI data that is not openly licensed.
3. The single best deterministic cue: **a periodic energy/voicing envelope at about 5 Hz** (laugh syllables repeated about every 210 ms, Provine; "about five syllables per second", Anikin et al. 2018), with aspiration (h) phases at least as long as the vowels, inside one exhalation.
4. Supporting cues: f0 far above the speaker's speech f0 (Szameitat et al. 2007: means 199 Hz male, 476 Hz female, peaks up to 1245 / 2083 Hz), high F1 (open jaw: 728 Hz male, 924 Hz female), many unvoiced laughs (about half of laughs unvoiced, 30% voiced, 22% mixed, Bachorowski et al. 2001 as summarised by Trouvain 2003).
5. Clean data is good for laughter: VocalSound (CC BY-SA 4.0, 3,504 laughter clips; 3,365 speakers across the whole dataset) and FSD50K Laughter/Giggle/Chuckle_and_chortle clips with CC0/CC-BY licences (FSD50K has 1,186 Laughter clips in total, licences mixed).

## Smallest models

| Model | Size | Weights licence | Training data (licence) | Reported accuracy | Input | SR | Ship status |
|---|---|---|---|---|---|---|---|
| Knox & Mirghafori 2007, MLP on MFCC/AC-peak/F0/RMS | small MLP (hidden units about 200; exact params not reported) | no public weights | ICSI Meeting corpus (LDC licence) | EER 7.9% (score fusion); MFCC+RMS 8.59%, MFCC+AC PEAK+RMS 8.19% | 25 ms frames, 10 ms hop, context window | not reported | Recipe only; retrain on clean data |
| Truong & van Leeuwen 2007, PLP + GMM | GMM (tiny) | none | ICSI (LDC) | 13.4% EER (as cited by Knox & Mirghafori) | PLP | not reported | Recipe only |
| Ryokai et al. 2018 baseline: 3-layer feed-forward on 39 MFCC+delta | small | MIT code (jrgillick/laughter-detection) | Switchboard (LDC, licensed) | Switchboard F1 0.688; AudioSet F1 0.359 (trained on SWB) | 39 MFCC+delta, 1 s context | 8 kHz | RED/AMBER: weights trained on LDC data |
| Gillick et al. 2021 ResNet-18 (+augmentation) | ResNet-18 (about 11 M params for standard ResNet-18; not stated in paper) | MIT code; checkpoint licence not stated | Switchboard (LDC) or AudioSet (YouTube) | SWB-trained: Switchboard F1 0.752, AudioSet F1 0.608 | 128-bin mel spectrogram | 8 kHz (AudioSet downsampled to 8 kHz) | AMBER/RED for weights; recipe is valuable because it is telephone-band |
| EfficientAT mn04_as | 0.983 M params | MIT | AudioSet | mAP 43.2 overall (Laughter AP not reported) | log-mel | see crying.md | AMBER |
| YAMNet | about 3.7 M | Apache-2.0 | AudioSet | balanced mAP 0.306 overall | log-mel 64 | 16 kHz | AMBER; classes 13 "Laughter", 14 "Baby laughter", 15 "Giggle", 17 "Belly laugh", 18 "Chuckle, chortle" |
| PANNs MobileNetV1/V2, CNN6/10 | 4.1 to 5.2 M | MIT repo, weights licence not stated | AudioSet | mAP 0.343 to 0.389 | log-mel | 32 kHz | AMBER |
| CED-Tiny | 5.5 M | Apache-2.0 | AudioSet | AS-2M mAP 48.1 | 64 mel | 16 kHz | AMBER |
| BEATs | about 90 M | not verified | AudioSet | mAP 50.6 | fbank | 16 kHz | too big |
| VocalSound baselines (Gong et al. 2022) | EfficientNet-based (size not checked) | VocalSound repo (licence of code not checked) | VocalSound CC BY-SA 4.0 | 6-class accuracy reported in paper (not extracted here) | log-mel | 16 kHz | Data OK; check code/weight licence before use |

**Most promising clean path (PROPOSAL):** retrain a Knox-style tiny MLP or logistic model on the deterministic features below, using VocalSound laughter (CC BY-SA) plus FSD50K CC0/CC-BY laughter as positives and VocalSound other classes plus speech as negatives, all passed through a telephone simulation.

## Acoustic drivers (with citations)

- **Rhythm about 5 Hz.** Provine concluded laughter is a series of short syllables repeated approximately every 210 ms (cited in Knox & Mirghafori 2007), i.e. about 4.8 per second. Anikin, Baath & Persson (2018) cite about five syllables per second (Provine 2001; Bryant & Aktipis 2014). Knox & Mirghafori note that the autocorrelation-peak (AC PEAK) feature had the second lowest EER, consistent with laughter's periodicity. The deep structure is often described as a 5 Hz vocal cadence of voiced/unvoiced notes (Provine & Yong 1991, secondary citation).
- **Syllable = aspiration + vowel; aspiration longer than vowel.** Trouvain (ICPhS 2003): typical laugh is alternating unvoiced/voiced, like CV syllables; the aspiration phase is markedly longer than the vowel, inverse to speech. A bout is a sequence of laugh syllables within one exhalation; bouts are separated by inhalations; events are often separated by about 300 ms pauses; laughs frequently end with strong, voiced, high-pitched inhalations.
- **Voicing mix.** Bachorowski, Smoski & Owren (JASA 2001; 1,024 bouts from 97 young adults): only 30% of laughs predominantly voiced, about half unvoiced, 22% mixed (as summarised by Trouvain 2003). Laughter acoustics are variable, not stereotyped; a press release reports some male F0 values above 1000 Hz and some female values above 2000 Hz.
- **Very high, variable F0.** Szameitat et al. (Interdisciplinary Workshop on the Phonetics of Laughter 2007): mean laugh F0 199 Hz (male), 476 Hz (female); maxima up to 1245 Hz (male), 2083 Hz (female); prior literature means 160-502 Hz (male) and 126-424 Hz (female).
- **High F1 (open jaw).** Same paper: mean F1 728 Hz (male), 924 Hz (female) vs Bachorowski et al. 2001: 535 / 653 Hz; 26% of vowel elements had F1 above 1000 Hz (up to 1300 Hz male, 1500 Hz female). Vowels are mostly central (schwa-like), in agreement with Bachorowski's "huh-huh" description.
- **Voice quality in laugh speech.** Erickson et al. (APSIPA 2009, one speaker): laugh speech /o/ F0 298 Hz vs neutral 190 Hz; H1-H2 larger (8.2 vs 5.2 dB) suggesting breathier phonation; H1-A3 smaller (15.8 vs 33.7 dB) suggesting abrupt glottal closure; H2 significantly lower.
- **Authenticity cues.** Spontaneous laughter: higher pitch, more spectral variability and less voicing than volitional laughter (Pinheiro, Anikin, Lima et al., as summarised in search results; full text not read).
- **Robustness on telephone audio.** Gillick et al. 2021 worked at 8 kHz; models trained on clean telephone laughter (Switchboard) dropped sharply in noisy real-world audio (F1 0.752 to 0.573 for ResNet, 0.688 to 0.359 for the MFCC baseline). Telephone band does not prevent detection; noise and domain shift are the bigger problem.

## Deterministic recipe (PROPOSAL)

Baseline per caller: median f0, f0 MAD, median F1 of voiced frames, median voicing rate, from calm speech at call start.

Features:
1. **Envelope periodicity at 3.5-7 Hz.** RMS envelope in 300-3400 Hz, 10 ms hop. Over a sliding 1.0-1.5 s window, autocorrelation of the mean-removed envelope; take the peak in lag 140-290 ms (3.5-7 Hz). `laugh_rhythm = peak_value` (0..1). Laughter: > 0.5 with at least 3 consecutive peaks. Speech syllable rate is also 3-6 Hz but much less regular; require regularity: SD of inter-peak intervals < 25% of mean (PROPOSAL thresholds).
2. **Aspiration/vowel alternation.** Per syllable (peak to peak) compute the fraction of frames that are unvoiced-but-energetic (high zero-crossing rate / high spectral flatness, energy above 10th percentile of call). Laughter: unvoiced fraction >= 0.4 inside syllables (Trouvain: aspiration longer than vowel).
3. **f0 jump relative to baseline.** For voiced laugh frames: `df0_st = 12 log2(f0 / baseline_median)`. Laughter: often > +5 semitones (female mean 476 Hz vs typical speaking f0 near 200 Hz implies about +15 st; PROPOSAL threshold +5 st to stay conservative). Not required, because about half of laughs are unvoiced.
4. **High F1.** LPC formant tracking (order 10 at 8 kHz effective band) on voiced frames. Laughter: F1 > baseline F1 x 1.3 or F1 > 700 Hz (Szameitat: 728 / 924 Hz means). Warning: high F0 biases LPC formants; only use frames with f0 < 350 Hz or use the F1 cue as weak evidence.
5. **No lexical continuity.** Low spectral change across syllables (repeated same vowel): mean cosine similarity of successive syllable MFCC vectors > 0.85 (speech changes vowels each syllable).
6. **Bout structure.** Total bout length 0.4-3 s, ending in an inhalation (noisy, sometimes voiced high-pitched).

Fuzzy rules:
- IF rhythm is strongly periodic near 5 Hz AND syllables are repetitive AND aspiration fraction is high THEN laughter is very likely.
- IF rhythm is periodic near 5 Hz AND (f0 is far above baseline OR F1 is high) THEN laughter is likely.
- IF the same pattern is present but energy is low and syllables are short (< 3) THEN "chuckle" (weak laughter).
- Speech-laugh (laughing while talking): IF speech is ongoing AND aspiration bursts are superimposed with raised f0 THEN mark "speech-laugh" at lower confidence.

Persistence: one bout is enough (min 0.4 s, >= 3 syllables) to emit an event; merge events separated by < 500 ms (Trouvain: about 300 ms pauses inside complex laughs). Exit after 700 ms without a periodic syllable.

Known confusions and disambiguation:
- **Laugh vs sob:** sobbing bursts follow breathing pace and syllables are longer; laughter syllables at about 5 Hz within a single exhalation. Use envelope periodicity frequency as the primary split. Valence context (crying speech before/after) helps.
- **Laugh vs coughing / throat clearing:** coughs are single or few explosive bursts with very sharp onsets and no regular 5 Hz train; VocalSound cough and throat-clearing clips are ideal hard negatives.
- **Laugh vs fast repeated syllables in speech ("da-da-da") or stuttering:** require aspiration fraction and vowel repetitiveness.
- **Laugh vs TV laughter / laugh track:** TV laughter is often many people (crowd), lower level relative to caller, f0 not continuous with caller; check that the event's level and spectrum match the caller's channel (AGC makes this harder: prefer f0 continuity and the presence of the caller's speech within 1-2 s).
- **Nervous laughter in a distressed call:** acoustically still laughter; magpie should report the event, not interpret it as positive affect.

## Clean data (only CC0 / CC-BY / CC BY-SA / ODbL)

| Dataset | Laughter content | Size | Licence | Usable? |
|---|---|---|---|---|
| VocalSound (Gong, Yu & Glass, ICASSP 2022) | Laughter class (3,504 clips), plus sigh, cough, throat clearing, sneeze, sniff as negatives | 21,024 clips from 3,365 speakers, with age, gender, native language, country metadata | CC BY-SA 4.0 | YES (share-alike applies to the data and derived datasets; check whether trained weights are treated as derivatives before shipping weights) |
| FSD50K | Laughter (1,186 clips total per VocalSound paper table), Giggle, Chuckle_and_chortle | 51,197 clips, 108.3 h | dataset CC BY 4.0; per-clip CC0 / CC-BY / CC-BY-NC / Sampling+ | YES, CC0 and CC-BY clips only |
| Nonspeech7k | laughing class | 7,014 events | CC BY-NC-SA 4.0 | NO (non-commercial) |
| ESC-50 | "laughing" | 40 clips | CC BY-NC | NO |
| AudioSet strong laughter labels from Gillick et al. 2021 | 1,492 laugh events, 58 min, AudioSet test | annotations in jrgillick repo | audio is YouTube | AMBER, research evaluation only |
| Switchboard laughter annotations | 22,490 training laugh events, 289 min | LDC | NO (LDC licence) |

## Sources

- Gillick, J., Deng, W., Ryokai, K., Bamman, D. (2021). Robust laughter detection in noisy environments. Interspeech 2021, 2481-2485. https://www.isca-archive.org/interspeech_2021/gillick21_interspeech.html ; code (MIT) https://github.com/jrgillick/laughter-detection
- Knox, M. T., Mirghafori, N. (2007). Automatic laughter detection using neural networks. Interspeech 2007. https://www.isca-archive.org/interspeech_2007/knox07_interspeech.pdf
- Truong, K. P., van Leeuwen, D. A. (2007). Automatic discrimination between laughter and speech. Speech Communication 49(2), 144-158. https://dblp.dagstuhl.de/rec/journals/speech/TruongL07.html
- Bachorowski, J.-A., Smoski, M. J., Owren, M. J. (2001). The acoustic features of human laughter. JASA 110(3), 1581-1597. https://doi.org/10.1121/1.1391244 ; press summary https://sciencedaily.com/releases/2001/10/011004065312.htm
- Trouvain, J. (2003). Segmenting phonetic units in laughter. ICPhS 2003, Barcelona. https://www.coli.uni-saarland.de/~trouvain/trouvain_2003_icphs.pdf
- Szameitat, D. P., Darwin, C. J., Szameitat, A. J., Wildgruber, D., Sterr, A., Dietrich, S., Alter, K. (2007). Formant characteristics of human laughter. Interdisciplinary Workshop on the Phonetics of Laughter, Saarbruecken. https://www.coli.uni-saarland.de/conf/laughter-07/files/SZAMEITAT_ET_AL.pdf
- Erickson, D., Menezes, C., Sakakibara, K. (2009). Are you laughing, smiling or crying? APSIPA ASC 2009. https://hdl.handle.net/2115/39760
- Anikin, A., Baath, R., Persson, T. (2018). Human non-linguistic vocal repertoire: call types and their meaning. J. Nonverbal Behav. 42, 53-80. https://doi.org/10.1007/s10919-017-0267-y
- Anikin, A., Lima, C. F. (2018). Perceptual and acoustic differences between authentic and acted nonverbal emotional vocalizations. QJEP 71(3), 622-641. https://doi.org/10.1080/17470218.2016.1270976
- Provine, R. R., Yong, Y. L. (1991). Laughter: a stereotyped human vocalization. Ethology 89, 115-124 (secondary citation, not read).
- Gong, Y., Yu, J., Glass, J. (2022). VocalSound. ICASSP 2022. https://arxiv.org/abs/2205.03433 ; https://github.com/YuanGongND/vocalsound ; https://sls.csail.mit.edu/downloads/vocalsound
- Fonseca, E. et al. FSD50K. https://zenodo.org/records/4060432 ; https://arxiv.org/abs/2010.00475
- Rashid et al. (2023). Nonspeech7k. https://zenodo.org/records/6967442
- EfficientAT https://github.com/fschmid56/EfficientAT ; YAMNet https://github.com/tensorflow/models/tree/master/research/audioset/yamnet ; PANNs https://arxiv.org/abs/1912.10211 ; CED https://huggingface.co/mispeech/ced-tiny ; BEATs https://arxiv.org/abs/2212.09058
