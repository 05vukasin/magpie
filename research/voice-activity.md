# Voice activity detection on telephone audio

Research date: 2026-11-30. Read-only web research; nothing downloaded or run.
Convention: "Fact" content is from the cited source. "Proposal" is our own design, not validated.
"not reported" means the figure was not given (or we could not reach it).

## Summary

1. Silero VAD is MIT (LICENSE file: "MIT License, Copyright (c) 2020-present Silero Team", although the README badge says CC BY-NC 4.0: the LICENSE file governs), about 2 MB JIT, about 0.24-0.31 M parameters, native 8 kHz and 16 kHz, under 1 ms per 30 ms chunk on one CPU thread. Its training data is not disclosed.
2. On the Silero project's own benchmark, the "Calls" set (Earnings 21) gives ROC-AUC 0.95 for Silero v4/v5/v6 and TEN, 0.86 for WebRTC; on noise-only calls Silero v6 correctly rejects 71 % of audio vs 15 % for WebRTC. Vendor numbers, not independently reproduced.
3. WebRTC VAD (BSD) is a fixed GMM on log energy of six bands (80-250, 250-500, 500-1k, 1-2k, 2-3k, 3-4k Hz) with a likelihood ratio test; fully deterministic and phone-band native, but weak on non-stationary noise (ESC-50 noise rejection 0 % in Silero's table).
4. Classical LTSD (Ramirez et al. 2003/2004) beat G.729, AMR and ETSI AFE VADs on AURORA: average non-speech hit rate 47.28 % and speech hit rate 98.15 % over clean to -5 dB SNR. An RMS energy baseline reaches only ROC-AUC 0.75-0.77 on noisy LibriSpeech vs 0.917 for TEN (Kumar et al. 2026).
5. Best single deterministic cue: long-term spectral divergence against an adaptively tracked noise spectrum, restricted to 300-3400 Hz, with a hangover; plus a harmonicity/syllabic-modulation check so that whisper (unvoiced) is still caught and stationary line noise is not.

## Smallest models

| Model | Link | Size / params | Weights licence | Training data (licence) | Reported accuracy | Input | Ship? |
|---|---|---|---|---|---|---|---|
| WebRTC VAD (GMM, 6 subbands, LRT) | [vad_filterbank.h](https://webrtc.googlesource.com/src/+/HEAD/common_audio/vad/vad_filterbank.h), [py-webrtcvad](https://github.com/wiseman/py-webrtcvad) | hard-coded GMM means/stds, a few hundred numbers | BSD-style (+ PATENTS grant) | not disclosed | Silero table: Earnings21 AUC 0.86, acc 0.89; noise-only calls 0.15; ESC-50 0; MSDWild 0.62; VoxConverse 0.65; LibriParty 0.79 | 8/16/32/48 kHz, 10/20/30 ms frames, mode 0-3 | OK (BSD, deterministic) |
| Silero VAD v5/v6 | [github](https://github.com/snakers4/silero-vad), [LICENSE](https://raw.githubusercontent.com/snakers4/silero-vad/master/LICENSE), [metrics](https://github.com/snakers4/silero-vad/wiki/Quality-Metrics) | about 2 MB JIT (2.16 MB JIT / 2.22 MB ONNX per TEN table); 0.24 M params (Qualcomm listing), about 309 K (another export) | MIT | "over 6000 languages", domains and noise; corpora and licences not disclosed | Earnings21 AUC 0.95, acc 0.92; noise-only calls 0.71 (v6) / 0.44 (v5); ESC-50 0.87 (v6); VoxConverse 0.94 | 8 kHz or 16 kHz, 256/512-sample chunks | weights OK (MIT); data provenance not reported |
| TEN VAD | [github](https://github.com/TEN-framework/ten-vad), [LICENSE](https://raw.githubusercontent.com/TEN-framework/ten-vad/main/LICENSE) | library 306 KB (Linux) | Apache 2.0 WITH extra conditions: may not deploy in a way that competes with Agora or "enabling any third party to develop or deploy Applications" | not disclosed; test set from LibriSpeech, GigaSpeech, DNS | Silero table: Earnings21 AUC 0.95; noise-only calls 0.47; ESC-50 0.42. Kumar et al.: AUC 0.917, AP 0.968, F1 0.913 on LibriVAD-small; near chance on low-SNR babble | 16 kHz only, hop 160/256 | NO (not Apache-compatible for a library) |
| NVIDIA Frame-VAD Multilingual MarbleNet v2.0 | [HF card](https://huggingface.co/nvidia/frame_vad_multilingual_marblenet_v2.0) | 91.5 K params | NVIDIA Open Model License | 2600 h real + 1000 h synthetic + 330 h noise; includes Fisher (LDC), ICSI, AMI, MLS, Common Voice, MUSAN, Freesound, etc. | ROC-AUC: VoxConverse-test 96.65, AMI-test 96.25, Earnings21 97.11, CH109 94.44, AVA-Speech 95.26 | 16 kHz, 20 ms frames | NO (licence not MIT/Apache/BSD; LDC data) |
| NeMo vad_telephony_marblenet | [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/vad_telephony_marblenet) | not reported here | NGC Terms of Use | not checked | not reported here | 8 kHz telephony (by name) | NO (licence) |
| pyannote segmentation-3.0 | [HF](https://huggingface.co/pyannote/segmentation-3.0) | checkpoint about 5.9 MB (mirror); params not stated | MIT, gated download | AISHELL, AliMeeting, AMI, AVA-AVD, DIHARD, Ego4D, MSDWild, REPERE, VoxConverse (DIHARD/REPERE are LDC/ELRA licensed) | no VAD metric on card | 10 s chunks, 16 kHz | weights MIT, training data partly restricted: research-only by magpie's rule |
| LTSD VAD (Ramirez et al.) | [Eurospeech 2003](https://www.isca-archive.org/eurospeech_2003/ramirez03_eurospeech.pdf); Speech Communication 42(3):271-287, 2004 | algorithm | n/a (re-implement) | none | AURORA TIdigits avg clean to -5 dB: HR0 (non-speech) 47.28 %, HR1 (speech) 98.15 %; G.729 31.77/93.00, AMR1 31.31/98.18, AMR2 42.77/93.76, AFE 28.74/97.70 | 8 kHz in AURORA | OK (own implementation) |
| Statistical model VAD (Sohn, Kim, Sung 1999) | IEEE SPL 6(1):1-3 | algorithm | n/a | none | not reported here | any | OK (own implementation) |
| Spectral entropy endpointing (Shen, Hung, Lee 1998) | [ICSLP 1998](https://dblp.org/rec/conf/interspeech/ShenHL98a) | algorithm | n/a | none | not reported here | any | OK (own implementation) |
| RMS energy baseline | Kumar et al. 2026 | trivial | n/a | none | ROC-AUC 0.75-0.77 (LibriVAD-small, -5 to 20 dB) | any | OK, but weak |

Note on Silero and windowing: Kumar et al. (2026) saw Silero fall to AUC 0.63 at 20 ms windows and match TEN only near its native 32 ms input; they attribute this to their fixed-frame protocol (padding/state), not the model. McKinnon et al. (2026) report Silero "significantly outperforms WebRTC and RMS" and that hysteresis helps WebRTC (numbers on the paper, not the abstract).

## Acoustic drivers (facts, with citations)

- Speech vs noise lives in the spectral envelope over time: LTSD compares the maximum spectrum over 2N+1 frames (long-term spectral envelope) with the average noise spectrum, LTSD = 10 log10( mean_k LTSE(k)^2 / N(k)^2 ). Threshold adapts linearly with noise energy between gamma0 = 6 (clean, E0 = 30 dB) and gamma1 = 2.5 (noisy, E1 = 50 dB); noise spectrum updated in pauses with alpha = 0.95 over K = 3 neighbour frames; hangover HO = 8 frames used only at low SNR, turned off when LTSD > LTSD0 = 25 (Ramirez et al., Eurospeech 2003).
- WebRTC uses log10 band energies in six bands to 4 kHz with per-band speech/noise Gaussians and a weighted log-likelihood ratio (weights 6, 8, 10, 12, 14, 16), plus local per-band tests (source code and a 2020 arXiv description).
- Sohn et al. (1999): Gaussian statistical model per DFT bin, decision-directed a priori SNR, likelihood ratio test, HMM-based hangover.
- Spectral entropy (Shen et al. 1998): speech spectra are peaky (low entropy), noise flatter (high entropy). Caution for magpie: whisper is also flat/high entropy, so pure entropy VAD will drop whispers.
- Energy alone is weak in noise: RMS baseline ROC-AUC 0.75-0.77 (Kumar et al. 2026); Diment et al. 2016 found RMS energy at 57.6 % frame accuracy for whisper vs non-whisper on phone-coded office audio.
- Telephone specifics (our analysis): only 300-3400 Hz carries signal after upsampling, so features must ignore 3.4-8 kHz (otherwise the empty band biases entropy and flatness). AGC lifts the noise floor in pauses ("breathing"/pumping), so fixed energy thresholds fail; the noise estimate must adapt but be frozen during speech. Mobile DTX may replace pauses with comfort noise (stationary, smooth spectrum).
- Eval caveat: F1 at a fixed 0.5 threshold is weak when speech dominates: an all-speech detector scores 0.854 on LibriVAD-small (Kumar et al. 2026). Report ROC-AUC, MCC, or speech and non-speech hit rates separately.

## Deterministic recipe (proposal, not validated)

Frames 32 ms (512 samples at 16 kHz; content 300-3400 Hz), hop 10 ms. Decisions per 10 ms with smoothing.

Features:
1. `ltsd`: LTSD over 2N+1 = 13 frames (N = 6), bins 300-3400 Hz only, noise spectrum N(k) tracked with alpha = 0.95 in frames labelled non-speech and with minimum-statistics fallback (lowest smoothed value over the last 1.5 s) so AGC pumping does not freeze it.
2. `band_llr`: WebRTC-style log energies in four phone-band channels (300-500, 500-1000, 1000-2000, 2000-3400 Hz) relative to the noise estimate.
3. `harm`: normalised autocorrelation peak at 2.5-12.5 ms lag (voicing), shared with the whisper and voice-quality modules.
4. `syllabic`: 2-8 Hz modulation energy of the band-limited envelope over 0.5-1 s.
5. `flatness`: spectral flatness 300-3400 Hz (high for noise and for whisper).

Rules in words:
- SPEECH (voiced): ltsd HIGH OR (harm HIGH AND band_llr above floor).
- SPEECH (unvoiced or whispered): ltsd MEDIUM AND syllabic HIGH (syllable-rate bursts), even if harm LOW. This is what keeps whisper inside the VAD so the whisper module can see it.
- NON-SPEECH: ltsd LOW AND syllabic LOW; or a stationary high-flatness segment with constant level (comfort noise, hiss, AGC-lifted floor).
- Hangover: 8 frames (80 ms) after speech at low SNR, as in Ramirez; minimum speech segment 100 ms; merge gaps under 200 ms within a turn.
- Optional neural head: Silero (MIT weights) run in parallel as a second opinion, only to flag disagreements for evaluation; the shipped decision stays deterministic. Its data provenance is undisclosed, so keep it out of the default build until that is accepted.

Known confusions:
- Whisper vs noise: see whispering.md; syllabic modulation and onsets, not level or entropy, are the cue.
- Background TV/other talkers vs caller: VAD says speech; speaker-relative baselines (f0 range, level) are needed downstream, not in the VAD.
- AGC-lifted silence: rises slowly and is stationary; LTSD with adaptive noise handles it, fixed energy thresholds do not.
- Line clicks, DTMF: DTMF is two pure tones (very high harmonicity, no syllabic modulation): add a DTMF notch check.

## Clean data

| Corpus | Use | Size | Licence | Note |
|---|---|---|---|---|
| LibriSpeech | clean read speech, base for synthetic VAD mixtures | about 1000 h, 16 kHz | CC BY 4.0 | need forced alignments for frame labels |
| MUSAN | noise (Freesound part public domain, SoundBible part CC), music, LibriVox speech (public domain) | about 109 h, 11 GB | per-file CC or US public domain, all allowing commercial use; OpenSLR lists CC BY 4.0 | check per-subdirectory LICENSE files |
| VoxConverse | diarization labels on real broadcast/online audio | dev + test (RTTM) | CC BY 4.0 (research-purpose wording; video copyright stays with owners) | usable for eval; check the "research purposes" wording with the user |
| AVA-Speech | dense speech activity labels, 185 movies, 45 h (15 min clips) | 45 h | CC BY 4.0 (labels; audio from YouTube) | audio must be fetched from YouTube; some videos gone |
| AMI | meetings | about 100 h | CC BY 4.0 (not re-checked here) | far-field speech, useful for distant-talker confusions |
| Earnings-21 | earnings calls, "Calls" domain in Silero's table | 39 h (not re-checked) | CC BY-SA 4.0 (claimed, not verified in this session) | closest to telephone speech among open sets |
| LibriVAD (asteroid-team) | LibriSpeech + WHAM!/DEMAND/DNS noise, -5 to 20 dB | 15 GB / 150 GB / 1.5 TB | dataset licence not stated; noise parts have their own terms (WHAM! is CC BY-NC) | generate our own analogue from LibriSpeech + MUSAN instead |
| TEN VAD test set | manually annotated, LibriSpeech/GigaSpeech/DNS | small | inside an Apache-with-conditions repo | avoid |
| Fisher, CallHome, CH109, DIHARD | telephone/conversational | large | LDC | no |
| VoxCeleb | celebrity speech | large | research only | no |

Proposal for magpie's VAD eval: LibriSpeech test-clean + MUSAN noise (public-domain and CC subsets only), passed through a 300-3400 Hz band-pass, 8 kHz resampling, mu-law or an open codec simulation, and a simple AGC model; report non-speech and speech hit rates separately (as Ramirez) plus ROC-AUC. Add a whisper stress set once a clean whisper corpus exists (see whispering.md).

## Sources

- Silero VAD: https://github.com/snakers4/silero-vad ; LICENSE https://raw.githubusercontent.com/snakers4/silero-vad/master/LICENSE ; metrics https://github.com/snakers4/silero-vad/wiki/Quality-Metrics ; Qualcomm listing https://huggingface.co/qualcomm/Silero-VAD
- TEN VAD: https://github.com/TEN-framework/ten-vad ; LICENSE https://raw.githubusercontent.com/TEN-framework/ten-vad/main/LICENSE ; third-party comparison https://www.cekura.ai/blogs/what-is-silero-vad
- WebRTC VAD source: https://webrtc.googlesource.com/src/+/HEAD/common_audio/vad/vad_filterbank.h ; https://webrtc.googlesource.com/src/+/HEAD/common_audio/vad/vad_core.c ; py-webrtcvad https://github.com/wiseman/py-webrtcvad ; DNN+GMM description arXiv 2005.08184 https://arxiv.org/pdf/2005.08184
- NVIDIA MarbleNet: https://huggingface.co/nvidia/frame_vad_multilingual_marblenet_v2.0 ; https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/vad_telephony_marblenet
- pyannote segmentation-3.0: https://huggingface.co/pyannote/segmentation-3.0
- Ramirez, Segura, Benitez, de la Torre, Rubio. "A New Adaptive Long-Term Spectral Estimation Voice Activity Detector." Eurospeech 2003, pp. 3041-3044. https://www.isca-archive.org/eurospeech_2003/ramirez03_eurospeech.pdf ; journal version: "Efficient voice activity detection algorithms using long-term speech information." Speech Communication 42(3):271-287, 2004. DOI 10.1016/j.specom.2003.10.002
- Sohn, Kim, Sung. "A statistical model-based voice activity detection." IEEE Signal Processing Letters 6(1):1-3, 1999.
- Shen, Hung, Lee. "Robust entropy-based endpoint detection for speech recognition in noisy environments." ICSLP 1998. https://dblp.org/rec/conf/interspeech/ShenHL98a
- Kumar et al. "Window Size Matters: Benchmarking Voice Activity Detectors in Noise." arXiv 2610.14607 (2026, CC BY 4.0). https://arxiv.org/abs/2610.14607
- McKinnon, Khaki, Reddy, Huang. "Window Size Versus Accuracy Experiments in Voice Activity Detectors." arXiv 2601.17270 (2026). https://arxiv.org/abs/2601.17270
- Stylianou et al. "LibriVAD: A Scalable Open Dataset with Deep Learning Benchmarks for Voice Activity Detection." arXiv 2512.17281. https://arxiv.org/abs/2512.17281 ; https://github.com/asteroid-team/Libri_VAD
- Ghosh, Tsiartas, Narayanan, LTSD critique: https://ict.usc.edu/pubs/Robust%20voice%20activity%20detection%20using%20long-term%20signal%20variability.pdf
- LibriSpeech: https://www.openslr.org/12/ ; MUSAN: https://www.openslr.org/17/ and Snyder, Chen, Povey arXiv 1510.08484 https://arxiv.org/abs/1510.08484
- VoxConverse: https://mm.kaist.ac.kr/datasets/voxconverse/ ; AVA-Speech: Chaudhuri et al., Interspeech 2018, https://arxiv.org/abs/1808.00606
- Diment et al. 2016 (energy feature result on phone audio): https://homepages.tuni.fi/tuomas.virtanen/papers/Diment16_WHI.pdf
