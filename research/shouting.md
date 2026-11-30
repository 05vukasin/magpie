# Vocal event: shouting / yelling (adult caller, telephone with AGC)

Research date: 2026-11-30. Read-only web research. Facts carry a citation; anything marked
**PROPOSAL** is the author's own design suggestion and is not taken from a paper.

## Summary

1. Shouting is well described acoustically: versus normal speech, shouting raises SPL by about 18-20 dB, mean F0 by 71% (female) and 152% (male), lengthens sentences by 20-24% (Raitio et al. 2013), raises F0 about 5 Hz per dB and F1 about 3.5 Hz per dB of vocal effort, and flattens spectral tilt (+10 dB overall gives A1/A2/A3 +11/+12.4/+13 dB; Lienard & Di Benedetto 1999).
2. Phone AGC removes most of the SPL cue, so magpie must rely on **level-independent** cues: f0 rise relative to the caller's baseline (in semitones), F1 rise, flatter spectral tilt (energy 1-3.4 kHz vs 0.3-1 kHz), reduced F0 dynamics (F0 saturates high), longer syllables, and codec/AGC artefacts (clipping, gain pumping).
3. The single best deterministic cue: **f0 raised by several semitones over the caller's own baseline together with a flatter spectral tilt (alpha ratio up), while periodicity stays high** (this last part separates shouting from screaming).
4. Small models: no permissively licensed shout detector was found; AudioSet taggers ("Shout", "Yell", "Children shouting") are amber. Pohjalainen et al. (JASA 2013) showed that features capturing F0 and its harmonics let a simple Bayesian detector match human shout detection even in heavy noise; RISC (2023/2024) reached binary F1 0.925 with a CNN.
5. Clean data: FSD50K "Shout" and "Yell" CC0/CC-BY clips are the only clean source found; RISC licence is not stated; no clean shouted-speech corpus with a normal-voice baseline from the same speaker was found under an open licence.

## Smallest models

| Model | Size | Weights licence | Training data (licence) | Reported accuracy | Input | SR | Ship status |
|---|---|---|---|---|---|---|---|
| Pohjalainen, Raitio & Alku 2011: GMM on MFCC | tiny | none public | Finnish read sentences, normal vs shouted (in-house) | at moderate noise the machine outperformed humans; in severe noise humans better (numbers not extracted) | MFCC | not reported | Recipe only |
| Pohjalainen, Raitio, Yrttiaho & Alku 2013: Bayesian detector with spectral fine-structure features | tiny | none | same corpus with added noise | matched human detection even in noisiest conditions when features captured F0 and harmonics (numbers not extracted) | spectral fine structure (F0 + harmonics) | not reported | Recipe only |
| Fukumori et al. 2016 (IEICE): GMM/HMM/DNN | small | none | Japanese | MFCC and rahmonic features effective in noise (numbers not extracted) | MFCC, rahmonic (cepstral peak) | not reported | Recipe only |
| RISC baselines (Fukumori et al., arXiv 2306.04143; IEEE/ACM TASLP 32, 2024) | DNN/CNN/GRU/CNN-GRU (sizes not reported) | not stated | RISC: 50 speakers (29 M, 21 F), 2,500 normal + 2,500 shouted | binary shouted vs normal F1 0.925 (CNN, spectrogram + cepstrogram); 4-class weighted F1 about 0.534; intensity RMSE 1.214 on 1-7 scale | spectrogram, cepstrogram, MFCC, mel | recorded 48 kHz, used at 16 kHz | Licence of corpus not stated: treat as research only |
| EfficientAT mn04_as | 0.983 M | MIT | AudioSet | mAP 43.2 overall (Shout/Yell AP not reported) | log-mel | see crying.md | AMBER |
| YAMNet | about 3.7 M | Apache-2.0 | AudioSet | balanced mAP 0.306 | log-mel 64 | 16 kHz | AMBER; classes 6 "Shout", 9 "Yell", 10 "Children shouting" |
| PANNs MobileNetV1 / V2 / CNN6 / CNN10 | 4.8 / 4.1 / 4.8 / 5.2 M | MIT repo, weights licence not stated | AudioSet | mAP 0.389 / 0.383 / 0.343 / 0.380 | log-mel | 32 kHz | AMBER |
| CED-Tiny | 5.5 M | Apache-2.0 | AudioSet | AS-2M mAP 48.1 | 64 mel | 16 kHz | AMBER |
| BEATs | about 90 M | not verified | AudioSet | mAP 50.6 | fbank | 16 kHz | too big |

Note: AudioSet "Shout" on TV/YouTube includes crowd shouting and sports, which is a poor match for a single caller on a phone; even an amber model would need re-thresholding.

## Acoustic drivers (with citations)

- **Raitio, Suni, Pohjalainen, Airaksinen, Vainio & Alku (Interspeech 2013), Table 1**, normal vs shouted, female / male:
  - SPL: 61.6 vs 79.2 dB (F), 63.0 vs 82.7 dB (M); average increase 17.6 dB (F), 19.6 dB (M); range of differences 17-28 dB (F), 15-33 dB (M).
  - Mean F0: 209.9 vs 359.7 Hz (F, +71%), 102.4 vs 259.4 Hz (M, +152%). In semitones (derived here): about +9.3 st (F), +16.1 st (M).
  - H1-H2: 11.56 vs 9.26 dB (F, -2.3 dB, more pressed/flatter tilt); 9.01 vs 9.44 dB (M, +0.4 dB).
  - NAQ 23% (F) and 1% (M) lower in shouting.
  - Duration: shouted sentences 20% (F) and 24% (M) longer.
  - F0 contour shows less variety because F0 saturates toward high values; shouting has reduced dynamics of formant frequencies and decreased spectral tilt.
- **Lienard & Di Benedetto (JASA 1999)**, French vowels, 10 speakers, three distances (0.4, 1.5, 6 m): F0 and F1 highly correlated with vocal effort, rising about 5 Hz/dB (F0) and 3.5 Hz/dB (F1); F2, F3 did not change significantly; for +10 dB overall, A1, A2, A3 rose 11, 12.4, 13 dB, i.e. high-frequency formants grow faster (spectral tilt change). Derived here: for a 20 dB shout, expect about +100 Hz F0, +70 Hz F1, and A3 relative to A1 about +4 dB.
- **Traunmueller & Eriksson (JASA 2000)**, speaker-addressee distances 0.3-187.5 m: increased effort raises F0 and moves phonation from breathy toward tense/pressed with more energy in harmonics; spectral emphasis (overall level minus level of the first partial, L - L0, Eriksson et al. Eurospeech 2001) is a measure of effort that is not affected by F0 itself.
- **Pohjalainen et al. (JASA 2013)**: shouting shows large F0 differences from normal speech (citing Rostolland) and a systematic amplitude increase for higher formants, i.e. decreased spectral tilt; detectors using spectral fine structure (F0 and harmonics) reach human-level detection in noise.
- **Child tantrums (Green, Whitney & Potegal, Emotion 2011)**: screaming and yelling form one acoustic cluster; yells were the hardest to classify (46% correct) and screams the easiest (79%), so shout vs scream is a graded continuum.
- **AGC.** No paper was found that measures shout detection after telephone AGC. Reasoning (not a citation): AGC normalises long-term level, so SPL differences of 18-20 dB are largely removed, but AGC is (by design) slow and does not change the spectral balance, F0 or F1; the effort cues that are ratios inside one frame (tilt, H1-H2, alpha ratio, Hammarberg index) and pitch cues therefore survive. The CNN14 tagger lost only 0.021 mAP when trained at 8 kHz instead of 16 kHz (PANNs), which suggests narrowband audio keeps most event information in general.

## Deterministic recipe (PROPOSAL)

Baseline per caller (first 20-30 s of calm voiced speech; robust median and MAD; update slowly only while no event is active): f0 median (Hz and semitones), F1 median on open vowels, alpha ratio, Hammarberg index, H1-H2 proxy, f0 range (5th to 95th percentile), syllable rate, clipping rate.

Features (25 ms frames, 10 ms hop, voiced frames only unless stated; evaluated over 500 ms windows):
1. **f0 rise:** `df0_st = 12 log2(median_f0 / baseline_f0)`. Shout: > +4 st (Raitio averages are +9 to +16 st; Lienard 5 Hz/dB means about +6 st for a +10 dB raise from 110 Hz; threshold PROPOSAL).
2. **F1 rise:** `dF1 = median_F1 / baseline_F1`. Shout: > 1.15 (Lienard: about +35 Hz per 10 dB). Use only on frames with f0 < 300 Hz to avoid LPC bias from high F0.
3. **Spectral tilt (phone-band alpha ratio):** `alpha = 10 log10(E[1000-3400 Hz] / E[300-1000 Hz])`; shout: alpha - baseline > +3 dB (Lienard derived about +2 dB per 10 dB effort; PROPOSAL threshold).
4. **Phone-band Hammarberg index:** `max dB in 0-2 kHz minus max dB in 2-3.4 kHz`; shout: decrease by > 3 dB vs baseline (eGeMAPS defines it with a 2-5 kHz upper band; here capped at 3.4 kHz).
5. **H1-H2 proxy** (harmonic amplitudes at f0 and 2 f0 from a 40 ms FFT, corrected for F1 if possible): decrease vs baseline supports shout (female evidence stronger than male in Raitio).
6. **Periodicity:** HNR and voicing probability must stay near or above baseline (shouting is pressed but periodic). If HNR drops strongly and roughness rises, hand over to screaming.
7. **F0 range compression:** f0 SD in semitones over 1 s lower than baseline while f0 is high (Raitio: F0 saturates).
8. **Lengthening:** voiced segment durations > 1.15 x baseline (Raitio +20-24% sentence duration).
9. **AGC/codec artefacts:** rate of samples within 1% of full scale (clipping) and fast gain drops after onsets (the AGC "pumping" envelope: energy falls by > 6 dB within 200 ms of a strong onset while f0 and tilt stay shouted). These are strong hints that the true input level exceeded the AGC range.
10. **Onset level before AGC reacts:** the first 50-150 ms of a shouted phrase often shows a level jump relative to the preceding speech, before gain is pulled down (depends on AGC attack time; measure on real calls).

Fuzzy rules:
- IF f0 is high (vs baseline) AND tilt is flat (alpha up) AND voicing is periodic THEN shouting is likely.
- IF f0 is high AND F1 is high AND segments are lengthened THEN shouting is likely (supports the above).
- IF clipping or AGC pumping is present AND (f0 high OR tilt flat) THEN raise shouting confidence by one step.
- IF f0 is high but tilt is not flatter AND F1 not raised THEN it is more likely excited/high-pitched speech or singing; do not fire shouting.
- IF periodicity drops AND envelope roughness (30-150 Hz modulation) rises THEN prefer screaming.

Persistence and hysteresis: enter "shouting" when the fused score > 0.6 for at least 600 ms within a 1 s window (one shouted phrase); exit when < 0.4 for 1.5 s. Report shouting per phrase with start, end and peak score. Keep the baseline frozen during events, otherwise a caller who shouts for long periods will "normalise" the shout.

Known confusions and disambiguation:
- **Shout vs scream:** shouting keeps a periodic, speech-like signal (words present, HNR near baseline; note f0 alone does not separate them, since Raitio's male shouts were already 2.5x the speech f0, about +16 st) whereas screams are rough (30-150 Hz modulation), less periodic and often non-lexical. Use HNR and roughness as the split.
- **Shout vs loud TV / other person shouting in the room:** a background shouter is spectrally different from the caller (different f0 track, more reverberation, lower direct-to-reverberant ratio, often lower level after the phone's noise suppression). Require f0 continuity with the caller's baseline voice range (within plausible effort-driven raise) and channel similarity (long-term spectrum close to the caller's). TV audio is often compressed music/speech with stable level and no AGC pumping linked to the caller's own onsets.
- **Shout vs close-talking / phone moved near mouth:** level and low-frequency boost (proximity effect) rise, but f0 and F1 do not; tilt may get *steeper* (more bass). Require the pitch and F1 cues.
- **Shout vs excited happy speech:** f0 rises in both; excited speech has wider f0 range rather than compressed, and less tilt flattening. Use f0 range compression and tilt.

## Clean data (only CC0 / CC-BY / CC BY-SA / ODbL)

| Dataset | Content | Size | Licence | Usable? |
|---|---|---|---|---|
| FSD50K | "Shout", "Yell" (also "Speech", "Screaming") | 51,197 clips total; per-class counts not found (tally from dev.csv/eval.csv) | dataset CC BY 4.0; per-clip CC0/CC-BY/CC-BY-NC/Sampling+ | YES, CC0/CC-BY clips only. Mostly isolated shouts without the same speaker's normal baseline |
| RISC (Ritsumeikan Shout Corpus) | 50 speakers, 2,500 normal + 2,500 shouted (Shout-H, Shout-L, Shout-H/L), intensity ratings | 5,000 utterances | not stated (the CC BY-NC-ND on arXiv covers the paper only) | NO until licence checked at t-fukumori.net/corpus/RISC |
| Raitio/Pohjalainen Finnish shouted corpus | normal and shouted sentences per speaker | not reported | not public as far as found | NO |
| VIVAE (Holz et al. 2022) | anger vocalizations at several intensities (non-lexical) | 1,085 files, 11 speakers | CC BY-NC 4.0 per mirrors | NO |
| AudioSet "Shout"/"Yell" | | large | YouTube audio | AMBER |

**PROPOSAL:** the most valuable clean evaluation set is in-house: consented actors reading fictional Bosnian sentences at normal, raised and shouted effort through a real phone line with AGC (same speaker gives the baseline). Until then, simulate AGC on FSD50K shouts mixed after normal speech of a different clip, and report that the speaker baseline is mismatched.

## Sources

- Raitio, T., Suni, A., Pohjalainen, J., Airaksinen, M., Vainio, M., Alku, P. (2013). Analysis and synthesis of shouted speech. Interspeech 2013, 1544-1548. https://www.pure.ed.ac.uk/ws/files/14560064/Raitio_Suni_et_al_2013_Analysis_and_Synthesis_of_Shouted_Speech.pdf
- Lienard, J.-S., Di Benedetto, M.-G. (1999). Effect of vocal effort on spectral properties of vowels. JASA 106(1), 411-422. https://perso.lisn.upsaclay.fr/wiki/_media/lienard/publis/lienard_dibenedetto_jasa99.pdf
- Traunmueller, H., Eriksson, A. (2000). Acoustic effects of variation in vocal effort by men, women, and children. JASA 107(6), 3438-3451. https://doi.org/10.1121/1.429414
- Eriksson, A., Thunberg, G. C., Traunmueller, H. (2001). Syllable prominence: a matter of vocal effort, phonetic distinctness and top-down processing. Eurospeech 2001. https://www.isca-archive.org/eurospeech_2001/eriksson01_eurospeech.pdf
- Pohjalainen, J., Raitio, T., Yrttiaho, S., Alku, P. (2013). Detection of shouted speech in noise: human and machine. JASA 133(4), 2377-2389. https://doi.org/10.1121/1.4794394
- Pohjalainen, J., Raitio, T., Alku, P. (2011). Detection of shouted speech in the presence of ambient noise. Interspeech 2011. https://www.isca-archive.org/interspeech_2011/pohjalainen11_interspeech.html
- Fukumori, T. et al. (2016). IEICE Tech. Rep. SP2016-127. https://repository.kulib.kyoto-u.ac.jp/dspace/bitstream/2433/228957/1/IEICE_tec.rep_SP2016-127.pdf
- Fukumori, T., Ishida, T., Yamashita, Y. (2023/2024). RISC: a corpus for shout type classification and shout intensity prediction. arXiv 2306.04143; IEEE/ACM TASLP 32, 4434-4444. https://arxiv.org/html/2306.04143v2
- Green, J. A., Whitney, P. G., Potegal, M. (2011). Emotion 11(5), 1124-1133. https://doi.org/10.1037/a0024173
- Eyben, F. et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. IEEE Trans. Affective Computing 7(2), 190-202 (alpha ratio and Hammarberg index definitions; not re-read for this note).
- Kong, Q. et al. (2020). PANNs (8 kHz vs 16 kHz vs 32 kHz mAP 0.406 / 0.427 / 0.431). https://arxiv.org/abs/1912.10211
- Model pages: EfficientAT https://github.com/fschmid56/EfficientAT ; YAMNet https://github.com/tensorflow/models/tree/master/research/audioset/yamnet ; CED https://huggingface.co/mispeech/ced-tiny ; BEATs https://arxiv.org/abs/2212.09058
- Data: FSD50K https://zenodo.org/records/4060432 ; VIVAE https://zenodo.org/records/4066235
