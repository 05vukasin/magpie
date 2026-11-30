# Vocal event: screaming (adult caller, telephone)

Research date: 2026-11-30. Read-only web research. Facts carry a citation; anything marked
**PROPOSAL** is the author's own design suggestion and is not taken from a paper.

## Summary

1. The defining acoustic property of screams is **roughness**: temporal amplitude modulation at about 30-150 Hz, a region speech does not use (speech envelope modulates at about 4-5 Hz); screams, alarms and dissonant intervals fall in it, and roughness (not pitch or loudness alone) predicted perceived alarm (Arnal et al., Current Biology 2015).
2. Frühholz et al. (PLOS Biology 2021) found scream modulation energy concentrated near 60 Hz (50-70 Hz) and 160 Hz (140-180 Hz); low-band power predicted alarm ratings (beta 15.665, R squared 0.399), and an SVM on 88 eGeMAPS-type features classified 6 scream types plus neutral at 79.8% (chance 14.3%).
3. Listeners call a sound a scream when it is high-pitched and rough, with wide F0 variability and narrow bandwidth, and peak-frequency slope (Schwartz, Engelberg & Gouzoules, J. Nonverbal Behav. 2020); a whistle was labelled a scream by 71%, so pitch plus roughness is the core.
4. Single best deterministic cue: **envelope roughness (30-150 Hz modulation power relative to 2-20 Hz) not explained by a steady f0, together with f0 far above the caller's baseline or loss of periodicity.** Both survive the telephone band, because they are modulation and pitch properties inside 300-3400 Hz.
5. No permissively licensed scream model was found; classical MFCC+SVM scream detectors report about 74-85% accuracy on unnamed data; clean data is limited to FSD50K "Screaming" CC0/CC-BY clips (Nonspeech7k and VIVAE are non-commercial).

## Smallest models

| Model | Size | Weights licence | Training data (licence) | Reported accuracy | Input | SR | Ship status |
|---|---|---|---|---|---|---|---|
| MFCC + SVM scream detectors (Huang et al.; Lei & Mak home surveillance; UGM thesis Raspberry Pi; Saeed et al. 2021 burning sites) | kB | none public | small in-house / web clips (licences unclear) | UGM thesis: 85% average model accuracy, 74% in real-time test; Saeed et al.: SVM slightly better than LSTM (numbers not extracted) | MFCC (+GFCC in Lei & Mak) | not reported | Recipe only |
| Frühholz et al. 2021 SVM on 88 acoustic features | kB | none | 12 speakers' produced screams (data availability unclear) | 79.8% across 7 classes (scream types + neutral) | openSMILE eGeMAPS-like 88 features | not reported | Recipe only; shows eGeMAPS separates scream types |
| RISC baselines (scream inside "Shout-H/L" classes) | not reported | not stated | RISC (licence not stated) | binary shouted vs normal F1 0.925; screams not separated | spectrogram + cepstrogram | 16 kHz | research only |
| EfficientAT mn04_as | 0.983 M params | MIT | AudioSet | mAP 43.2 overall (Screaming AP not reported) | log-mel | see crying.md | AMBER |
| YAMNet | about 3.7 M | Apache-2.0 | AudioSet | balanced mAP 0.306 | log-mel 64 | 16 kHz | AMBER; class 11 "Screaming" |
| PANNs MobileNetV1 / V2 / CNN6 / CNN10 | 4.8 / 4.1 / 4.8 / 5.2 M | MIT repo, weights licence not stated | AudioSet | mAP 0.389 / 0.383 / 0.343 / 0.380 | log-mel | 32 kHz | AMBER |
| CED-Tiny | 5.5 M | Apache-2.0 | AudioSet | AS-2M mAP 48.1 | 64 mel | 16 kHz | AMBER |
| BEATs | about 90 M | not verified | AudioSet | mAP 50.6 | fbank | 16 kHz | too big |

Note: AudioSet "Screaming" includes horror films, games, roller coasters and children at play; false alarms on TV audio are a real risk for any AudioSet-trained head.

## Acoustic drivers (with citations)

- **Roughness 30-150 Hz (Arnal, Flinker, Kleinschmidt, Giraud & Poeppel, Current Biology 25(15), 2051-2056, 2015).** Using the modulation power spectrum (MPS), screams cluster at about 30-150 Hz temporal modulation; MPS in that range was much stronger in screams than in sung (t-test p = 6e-19) or spoken (p = 8e-27) vocalizations. Screamed sentences ("It's right behind you!") fell in the roughness range, normal sentences and non-screamed "aahhh" did not. Rated alarm grew with roughness; fMRI showed amygdala engagement. Normal speech modulates at about 4-5 Hz. The authors (via MPG press release) say pitch and loudness are not what sets screams apart; the modulation pattern is. Earlier work cited there reports jitter and shimmer modulated in screams.
- **Two roughness bands (Frühholz, Dietziker, Staib & Trost, PLOS Biology 2021).** 420 sounds; MPS temporal modulation concentrated near 60 Hz (50-70 Hz) and 160 Hz (140-180 Hz); low-band power predicted alarm ratings (beta 15.665) and high-band too (beta 4.903), F = 138.24, R squared 0.399. Six scream types (pain, anger, fear, pleasure, sadness, joy) plus neutral; SVM 79.8% (sadness 65.8%, joy 89.7%, neutral 100%). Non-alarm (joy, pleasure) screams are common; a scream detector must not equate scream with fear.
- **Perceptual definition (Schwartz, Engelberg & Gouzoules, J. Nonverbal Behav. 44, 233-252, 2020).** 75 sounds; 26 judged screams by > 90% of listeners, but not acoustically homogeneous; 27 parameters; scream judgement correlated with a dimension of high pitch and roughness, a dimension of wide F0 variability and narrow interquartile bandwidth, and peak frequency slope. A whistle was judged a scream by 71%.
- **Nonlinear phenomena (Anikin and colleagues).** Subharmonics, amplitude modulation, chaos (deterministic noise) and pitch jumps make vocalizations sound harsh; harshness occurs in screams, roars, moans (Anikin, Pisanski & Reby 2020; Anikin et al. Proc. R. Soc. B 2021). Listeners interpret them flexibly, depending on vocalization type (Anikin et al., Bioacoustics 2020). Nonverbal vocalizations vary enormously in pitch and often show irregular phonation, unlike speech (Anikin et al., iScience 2023).
- **Children (Green, Whitney & Potegal 2011):** screams and yells form one acoustic cluster; screams were the most acoustically distinctive tantrum sound (79% classified correctly).
- **f0 above 500 Hz?** No paper read gives an absolute f0 threshold for adult screams; "not reported". Laughter can also exceed 1000-2000 Hz (Szameitat et al. 2007), so absolute f0 alone does not identify screams.
- **Telephone band (reasoning, not a citation):** roughness is an envelope modulation, so it is present in every sub-band inside 300-3400 Hz; codecs at 8 kHz keep envelope modulations up to well above 150 Hz. High f0 (e.g. 500-1500 Hz) is inside the passband. AGC compresses level but does not remove 30-150 Hz modulation; very fast AGC or the codec's noise suppression could slightly smooth it (measure on real calls).

## Deterministic recipe (PROPOSAL)

Baseline per caller: median f0 and range, median HNR, median roughness index of calm speech (computed with the same method, so a low male voice's own pitch modulation is in the baseline).

Features:
1. **Roughness index (envelope modulation).** Split 300-3400 Hz into 4-6 bands (e.g. ERB-spaced gammatone or Butterworth). For each band compute the Hilbert envelope, downsample to 1 kHz, take 256 ms windows (hop 50 ms) and an FFT of the mean-removed envelope. `R = sum P(30-150 Hz) / sum P(2-20 Hz)`, averaged over bands, in dB. Also report sub-bands 50-70 Hz and 140-180 Hz (Frühholz). Scream: R - baseline_R > +6 dB (PROPOSAL threshold).
2. **Periodicity-corrected roughness.** A steady voiced sound with f0 in 30-150 Hz (low male voice, vocal fry) also puts envelope energy at f0 in wide bands. Subtract or ignore modulation power within +-10% of the tracked f0 and its 2nd harmonic when voicing is strong and f0 < 160 Hz; or compute roughness only in narrow bands (bandwidth < f0) where a single harmonic cannot beat. A scream's roughness comes from irregular/subharmonic phonation and fast amplitude modulation, not from a stable f0.
3. **f0 extreme.** `df0_st = 12 log2(f0 / baseline_f0)`; scream evidence when > +12 st (one octave) or when f0 tracking fails with high energy and harmonic fragments present (pitch jumps). (PROPOSAL; Raitio's shouts were +9 to +16 st, so f0 must be combined with roughness or periodicity loss.)
4. **Nonlinear phonation.** Subharmonic-to-harmonic ratio (SHR), pitch-jump rate (> 5 st jumps per second), HNR drop vs baseline (z < -2), jitter and shimmer up (z > +2).
5. **Non-lexical, sustained vowel.** Long voiced or quasi-voiced segment > 400 ms with low spectral change (one vowel), high F1 (open mouth), as opposed to shouted words.
6. **Spectral tilt flat** (alpha ratio up, as in shouting.md); weak supporting cue.

Fuzzy rules:
- IF roughness is high (periodicity-corrected) AND f0 is far above baseline THEN scream is very likely.
- IF roughness is high AND periodicity is low AND the segment is a sustained vowel THEN scream is likely.
- IF f0 is far above baseline AND periodicity is high AND roughness is low AND there is a 5 Hz syllable train THEN prefer laughter (giggle / shriek of laughter), not scream.
- IF f0 is raised AND tilt is flat AND words are present AND roughness is low THEN prefer shouting.
- IF the source is not the caller (f0 track discontinuous, level well below caller speech, spectrum different) THEN mark "background scream" with lower confidence, do not drop it entirely (a scream in the room matters on a helpline).

Persistence: screams are short; emit an event after >= 300 ms of high score (score > 0.65) within a 500 ms window; merge events within 1 s; exit when < 0.4 for 500 ms. Do not require long persistence, but require two consistent windows to avoid click/transient false alarms.

Known confusions and disambiguation:
- **Scream vs shout:** shouts are lexical, periodic and smooth; screams are rough and often non-lexical. Split on periodicity-corrected roughness and HNR. Graded cases (screamed sentences) exist (Arnal: screamed sentences fell into the roughness range); label them scream if roughness is high.
- **Scream vs laughter (shrieks of laughter, joy screams):** laughter keeps a 5 Hz syllable train; joy/pleasure screams exist (Frühholz), so magpie should report "scream" acoustically and leave valence to other cues.
- **Scream vs loud TV / film / game:** check channel and speaker continuity (f0 range, long-term spectrum, level relative to caller speech, reverberation). TV screams are often accompanied by music, which shows stable harmonic structure across many seconds.
- **Scream vs alarms, sirens, whistles, squealing brakes, feedback:** these are also rough or high-pitched (Arnal: artificial alarms fall into the roughness range; Schwartz: a whistle was judged a scream by 71%). Use voice-likeness: formant structure, vibrato/jitter, breath onsets, and short duration (< 3 s per scream); a siren sweeps periodically for many seconds with very regular f0 contour.
- **Scream vs codec artefacts / clipping distortion:** hard clipping of a shout creates harmonics, not 30-150 Hz envelope modulation; packet loss creates gaps (sharp zeroes) that can create broadband modulation: ignore windows with detected packet-loss concealment or digital silence.

## Clean data (only CC0 / CC-BY / CC BY-SA / ODbL)

| Dataset | Content | Size | Licence | Usable? |
|---|---|---|---|---|
| FSD50K | "Screaming" (and "Shout", "Yell") | 51,197 clips total; per-class count not found (tally from dev.csv/eval.csv) | dataset CC BY 4.0; per-clip CC0/CC-BY/CC-BY-NC/Sampling+ | YES, CC0/CC-BY clips only |
| Nonspeech7k | screaming class | 7,014 events overall | CC BY-NC-SA 4.0 | NO (non-commercial) |
| VIVAE (Holz, Larrouy-Maestri & Poeppel 2022) | fear, pain, anger, etc. at varying intensity, many screams likely | 1,085 files, 11 speakers, 44.1 kHz | CC BY-NC 4.0 (per mirrors; check Zenodo) | NO |
| ASVP-ESD | screaming code 16 in non-speech files | about 7,812 files in one version | licence not stated on pages read | NO until confirmed |
| RISC | angry shouts, screams, cheers (not separately labelled) | 5,000 utterances | not stated | NO until confirmed |
| Frühholz 2021 scream stimuli | 6 scream types | 420 sounds | article CC BY 4.0; audio availability not stated | Ask authors |
| AudioSet "Screaming" | | large | YouTube | AMBER |

## Sources

- Arnal, L. H., Flinker, A., Kleinschmidt, A., Giraud, A.-L., Poeppel, D. (2015). Human screams occupy a privileged niche in the communication soundscape. Current Biology 25(15), 2051-2056. https://doi.org/10.1016/j.cub.2015.06.043 ; PMC https://pmc.ncbi.nlm.nih.gov/articles/PMC4562283 ; press release https://www.mpg.de/9323826/acoustic-signature-screams ; repository record https://archive-ouverte.unige.ch/unige:75898
- Frühholz, S., Dietziker, J., Staib, M., Trost, W. (2021). Neurocognitive processing efficiency for discriminating human non-alarm rather than alarm scream calls. PLOS Biology 19(4): e3000751. https://doi.org/10.1371/journal.pbio.3000751
- Schwartz, J. W., Engelberg, J. W. M., Gouzoules, H. (2020). Was that a scream? Listener agreement and major distinguishing acoustic features. J. Nonverbal Behav. 44, 233-252. https://doi.org/10.1007/s10919-019-00325-y
- Anikin, A., Pisanski, K., Reby, D. (2020). Do nonlinear vocal phenomena signal negative valence or high emotion intensity? Royal Society Open Science (cited via search: https://pmc.ncbi.nlm.nih.gov/articles/PMC7813245)
- Anikin, A. et al. (2021). Harsh is large: nonlinear vocal phenomena lower voice pitch and exaggerate body size. Proc. R. Soc. B. https://comm.ucla.edu/wp-content/uploads/2026/01/Anikin-et-al.-2021-Harsh-is-large-nonlinear-vocal-phenomena-lower-vo.pdf
- Anikin, A. et al. (2020). The perceptual effects of manipulating nonlinear phenomena in synthetic nonverbal vocalizations. Bioacoustics. https://lup.lub.lu.se/record/c00a9e34-256f-41ad-802f-ba7f04549728
- Anikin, A. et al. (2023). iScience (vocal domains; speech vs singing vs nonverbal). https://doaj.org/article/a8407aa3c8e4428681d77cd47e129a82
- Green, J. A., Whitney, P. G., Potegal, M. (2011). Screaming, yelling, whining, and crying. Emotion 11(5), 1124-1133. https://doi.org/10.1037/a0024173
- Szameitat, D. P. et al. (2007). Formant characteristics of human laughter. https://www.coli.uni-saarland.de/conf/laughter-07/files/SZAMEITAT_ET_AL.pdf
- Lei, B., Mak, M.-W. Robust scream sound detection via sound event partitioning. https://ira.lib.polyu.edu.hk/bitstream/10397/107008/1/Mak_Robust_Scream_Sound.pdf
- Saeed, F. et al. (2021). An initial machine learning-based victim's scream detection analysis for burning sites. Applied Sciences 11(18), 8425. https://mdpi.com/2076-3417/11/18/8425
- UGM thesis, Raspberry Pi SVM scream surveillance. https://etd.repository.ugm.ac.id/penelitian/detail/246373
- Fukumori, T. et al. RISC. https://arxiv.org/html/2306.04143v2
- Raitio, T. et al. (2013). Analysis and synthesis of shouted speech. https://www.pure.ed.ac.uk/ws/files/14560064/Raitio_Suni_et_al_2013_Analysis_and_Synthesis_of_Shouted_Speech.pdf
- Holz, N., Larrouy-Maestri, P., Poeppel, D. (2022). The Variably Intense Vocalizations of Affect and Emotion (VIVAE) corpus. Emotion 22(1), 213-225. https://zenodo.org/records/4066235
- Rashid et al. (2023). Nonspeech7k. https://zenodo.org/records/6967442
- ASVP-ESD. https://zenodo.org/records/7132783
- FSD50K. https://zenodo.org/records/4060432
- Models: EfficientAT https://github.com/fschmid56/EfficientAT ; YAMNet https://github.com/tensorflow/models/tree/master/research/audioset/yamnet ; PANNs https://arxiv.org/abs/1912.10211 ; CED https://huggingface.co/mispeech/ced-tiny ; BEATs https://arxiv.org/abs/2212.09058
