# Telephone channel robustness of prosodic and spectral features

Research notes for magpie (Apache-2.0, deterministic, telephone speech). Compiled 2026-11-30 by a
read-only web research pass. Facts carry a citation. Anything marked **PROPOSAL** is our own design
and has not been validated. "not reported" means the figure was not found in the sources read in
this pass. Nothing was downloaded or built; tool usage lines are documentation, not tested commands.

## Summary

1. F0 survives narrowband coding well: under AMR-NB at all 8 bit rates (4.75 to 12.2 kbps) mean F0 error was about 0 % for men and 0 to -1 % for women and children (Ireland et al. 2015). The risk is the tracker, not the codec: the fundamental is weak or absent below about 300 Hz, so octave errors rise unless the tracker uses harmonic structure (Wang & Seneff 2000; Zahorian & Hu 2008).
2. Jitter and shimmer do not survive: AMR-NB changed jitter by -18 to -33 % and shimmer by -18 to -92 % (SD 26 to 59 %), and even AMR-WB at 23.85 kbps did not fix them (Ireland et al. 2015). VoIP and lossy compression also shift them (Moran 2006 found amplitude perturbation the most robust of the three on phone speech, but accuracy fell from 89.1 % to 74.2 %).
3. Formants and tilt shift: mobile transmission raised F1 by 29 % on average while F2 was largely unaffected (Byrne & Foulkes 2004); AMR-NB shifted F1 by 11 to 44 % and F2 by 16 to 31 % depending on speaker group, AMR-WB by 0 to 5 % (Ireland et al. 2015). Spectral-balance bands must be redefined inside 300 to 3400 Hz and used only relative to the same call.
4. Emotion recognition loses a few points: 16 to 8 kHz cost about 3.3 % accuracy, mu-law companding 3.8 %, both together about 7 % (Lech et al. 2020); listeners lose recognition only for happiness (about 80 % to 58 to 63 %) and need more replays on narrowband (Lahaie et al. 2017); codecs hurt sadness and other low-arousal emotions most (Ren et al. 2024). Matched train/test conditions largely close the gap (Oates et al. 2019).
5. No study isolating handset or network AGC on emotion features was found; AGC compresses level dynamics by design, so absolute loudness and long-term intensity variability are unusable, while within-frame ratios (spectral balance, F0, timing) are not affected by a slow gain change (reasoning).
6. A fully permissive simulation chain exists: G.711 (implement from the free ITU spec), Opus NB via libopus (BSD-3) and the `opus` crate (MIT/Apache-2.0), AMR-NB via opencore-amr (Apache-2.0), GSM 06.10 via libgsm (TU Berlin permissive notice), resampling via `rubato` (MIT/Apache-2.0), AGC via WebRTC (BSD-3). ITU-T STL (G.191) is copyleft-style and FFmpeg-with-opencore is LGPLv3/GPLv3: use them only as external evaluation tools, never vendored.

## Findings with numbers

### Band limitation and the missing fundamental

- The PSTN/GSM narrowband channel passes roughly 300 to 3400 Hz (standard narrowband telephony; ITU-T IRS and MSIN filter masks in G.191/P.48/P.341 are the formal shapes; exact masks not re-quoted here). Male F0 (typically below 150 Hz) and much of female F0 fall below the lower edge, so the first harmonic is attenuated or gone.
- Zahorian & Hu 2008 (JASA 123(6):4559-4571, YAAPT): "the fundamental frequency is often weak or missing for telephone speech"; NCCF alone gave gross errors, mostly octave doubling, on telephone speech; nonlinear processing (squaring the signal) restores a component at F0; combining spectral and temporal candidates with dynamic programming gave lower error than YIN, Praat, RAPT and cepstrum methods on noisy telephone speech. Gross error percentages: not reported here (full text not retrieved).
- Wang & Seneff 2000 (ICASSP): telephone-robust F0 by matching harmonic templates (2F0, 4F0 and higher) with negative lobes to suppress doubling.
- Dhiman et al. 2017 (Interspeech): the telephone channel removes the F0 component, which defeats zero-frequency-filtering F0 methods; they propose a Riesz-transform estimator.
- Ireland, Knuepffer & McBride 2015 (Front. Bioeng. Biotechnol. 3:118), Hillenbrand vowels (45 men, 48 women, 46 children) through OpenCORE-AMR, Praat measures; mean (SD) percent error against uncoded:

| Feature | AMR-NB (4.75 to 12.2 kbps) | AMR-WB (6.6 to 23.85 kbps) |
|---|---|---|
| F0 | ~0 men; 0 to -1 women and children (SD up to 9) | ~0; -1 (9) at 6.6 kbps |
| Jitter | men -24 to -18; women -33 to -27; children -33 to -22 (SD 26 to 44) | men -27 to -12; women -37 to -14; children -38 to -13 |
| Shimmer | men -68 to -18; women -92 to -27; children -80 to -22 (SD up to 59) | men -83 to -32; women -105 to -37; children -91 to -28 |
| HNR | men 2 (3); women 4 to 5; children 6 to 9 | ~0 (SD 1 to 3) |
| F1 | men 11 to 16; women 29 to 36; children 38 to 44 | 0 to 5 |
| F2 | men 16 to 20; women 28 to 30; children 30 to 31 | ~0 to 2 |
| MFCC1 to 3 | 23 to 101 | 1 to 28 |

  Authors' conclusion: F0 and HNR are the only viable measures under AMR-NB; avoid jitter and shimmer in cellular monitoring; be cautious with formants and MFCCs on AMR-NB. Note: the paper's sign convention is internally inconsistent (text vs tables), so trust magnitudes more than signs.

### Formants and spectral tilt

- Byrne & Foulkes 2004 (Int. J. Speech, Language and the Law): simultaneous direct vs mobile-phone recordings; F1 averaged 29 % higher in the mobile condition, larger than the landline effect of Kunzel 2001; F2 not significantly affected; F3 mostly unaffected except for speakers with high F3.
- Vankova & Boril (IAFPA abstract): formant and spectral measures vary across AMR conditions, AMR-WB better than AMR-NB. Numbers: not reported here.
- GeMAPS alpha ratio (50 to 1000 Hz vs 1 to 5 kHz) and Hammarberg index (0 to 2 kHz vs 2 to 5 kHz) reach above 3.4 kHz and must be redefined (see research/arousal-stress.md).
- Spectral flatness under codecs: no study found. CPP under codecs: no codec-specific study found; one VoIP study found H1-H2c, H1c, CPP and f0 most reliable across studio vs VoIP (Xu et al. 2024, see research/voice-quality.md).

### Perturbation and noise measures

- Moran, Reilly, de Chazal & Lacy 2006 (IEEE Trans. Biomed. Eng. 53(3):468-477): linear classifier on pitch perturbation, amplitude perturbation and HNR; normal vs pathological 89.1 % on controlled sustained phonation, 74.2 % on telephone-quality speech; amplitude perturbation measures were the most robust on telephone speech.
- Fernandes & Ferreira 2017 (AES Int. Conf. Audio Forensics; and DSP 2017): 20 women and 17 men, contemporaneous high-quality, GSM and VoIP recordings, F0 mean/SD, jitter, shimmer, HNR on 5 vowels. Results: not reported here (paywalled).
- A VoIP study (PMC2945273, details not retrieved) found VoIP transmission and lossy compression (MP3, WMA) increased percent jitter and shimmer; lossless FLAC had no effect.
- Quatieri & Malyska 2012 deliberately excluded the telephone recordings of the Mundt depression corpus "to avoid telephone-channel effects" on jitter, shimmer and aspiration.

### AGC and loudness dynamics

- AGC compresses the dynamic range into a limited amplitude band, boosting low-power and attenuating high-power segments (patent description, US 6363343 etc.). AGC can reduce the accuracy of sound-level measurement, while effects on specific frequency components may or may not occur (mobile-microphone feature study, Int. J. Speech Technology 2021, DOI 10.1007/s10772-021-09877-1); in that study time-based, frequency-based and sustained-vowel features were robust across 11 devices except shimmer.
- No study isolating AGC on emotion, stress or depression features was found. AGC attack and release times of handsets and networks: not reported.

### Emotion and stress recognition, wideband vs narrowband and codecs

- Lech, Stolar, Best & Bolia 2020 (Front. Comput. Sci. 2:14, DOI 10.3389/fcomp.2020.00014): AlexNet on spectrogram images, EMO-DB 7 classes, baseline 82 % at 16 kHz; 8 kHz cost about 3.3 %; mu-law companding about 3.8 %; both about 7 %.
- Lahaie, Lefebvre & Gournay 2017 (IEEE GlobalSIP, slides): RAVDESS, 42 listeners, ITU-processed narrowband IRS, narrowband MSIN, WB, SWB, FB. No significant difference among FB, SWB and WB; happiness fell from about 80 % to 63 % (MSIN) and 58 % (IRS), significant at 5 %; other emotions no remarkable trend; listeners needed significantly more replays on narrowband. Under narrowband IRS, happiness was most often confused with neutral (27 of 168) and fear (20).
- Albahri, Lech & Cheng 2016 (Int. J. Signal Processing Systems 4(1):55-61, DOI 10.12720/ijsps.4.1.55-61): AMR, AMR-WB, AMR-WB+ and MP3 all reduced automatic emotion recognition; size depended on codec and features; TEO-PWP features were the most robust; AMR-WB was the best codec. Albahri & Lech, ICSPCS 2016: band reduction and coding effects; artificial bandwidth extension improved SER (RMIT repository). Exact numbers: not reported here.
- Albin & Moore 2015 (Interspeech, pp. 1319-1323, DOI 10.21437/Interspeech.2015-328): AMR-WB+; clean-trained classifiers drop significantly on codec speech and vice versa; a codec-robust shared feature subset gives more comparable results.
- Oates et al. 2019 (Interspeech; Augsburg repository): AMR-NB and SILK; arousal and valence drop little when train and test conditions match, more when mismatched; their review credits Siegert et al. with finding little loss when features come from voiced segments, and the Opus psychoacoustic model sometimes improving accuracy. Numbers: not reported here (repository unreachable in this pass).
- Siegert, Lotz, Maruschke, Jokisch & Wendemuth 2016 (ITG Speech Communication): emotion intelligibility (UAR, 7 emotions) under codec compression and reduced bandwidth; conclusions on tolerable bandwidths. Numbers: not reported here.
- Niebuhr & Siegert 2023 (Front. Commun. 8:972182): AMR-WB, MP3, Opus, Speex at strong compression make emotion profiles more similar to each other, especially MP3.
- Ren et al. 2024 (EMO-Codec, APSIPA ASC; arXiv 2407.15458): legacy and neural codecs degrade SER, most for sadness, depression, fear and disgust.

### Features most robust to the phone channel (synthesis of the above)

| Feature | Robustness | Basis |
|---|---|---|
| F0 level and contour in semitones, relative to the caller | High, if the tracker handles the missing fundamental | Ireland 2015; Zahorian & Hu 2008 |
| Timing: articulation rate, pauses, turn latency | High (needs good VAD; codec DTX and comfort noise can fake pauses) | Rate on Switchboard telephone, r = 0.745 (research/speaking-rate-pauses.md); DTX is reasoning |
| HNR / CPP, within-call relative | Medium: HNR small shift under AMR-NB; CPP untested on codecs | Ireland 2015; Xu 2024 |
| Spectral balance inside 300 to 3400 Hz, relative | Medium: level-invariant, but codec and handset shape it; usable as within-call change | reasoning; Byrne & Foulkes 2004 |
| F1 / F2 absolute | Low (F1 +29 % mobile) | Byrne & Foulkes 2004 |
| MFCC absolute | Low (23 to 101 % error under AMR-NB) | Ireland 2015 |
| Jitter, shimmer | Very low | Ireland 2015; Moran 2006 |
| Absolute loudness, intensity range | Very low (AGC) | reasoning; AGC description |
| Glottal inverse filtering (NAQ, QOQ) | Very low (needs wideband phase-faithful audio) | research/voice-quality.md |

## Proposal for magpie

All **PROPOSAL**.

**Front end.**
- Treat input as 8 kHz narrowband even when delivered at 16 kHz; analyse 300 to 3400 Hz; ignore energy above 3.6 kHz.
- F0: subharmonic summation or NCCF on the band-passed signal plus a squared (or half-wave rectified) copy to regenerate F0; candidate range 60 to 500 Hz; Viterbi smoothing with an octave-jump penalty; report F0 only in semitones relative to the caller's running median. Validate octave-error rate on phone-simulated speech before trusting any F0 variability feature.
- Drop jitter, shimmer, glottal features and absolute loudness. Keep HNR/CPP and spectral balance only as within-call change, never as absolute values.
- Detect channel events and pause them out of baselines: digital silence or comfort noise (DTX), packet-loss concealment, codec switches (step change in CPP floor and spectral balance together), clipping.

**Evaluation chain (simulate the phone channel on clean, licensed corpora):**
1. Clean 16 kHz (or higher) speech, e.g. Emo-DB (CC0).
2. Optional handset or IRS-like response: 4th-order band-pass 300 to 3400 Hz (two biquads written from the public RBJ cookbook formulas), plus variants 200 to 3400 and 300 to 3100.
3. Resample to 8 kHz with `rubato`.
4. AGC: WebRTC AGC through `webrtc-audio-processing`, plus a simple deterministic compressor (target -26 dBFS, attack 10 ms, release 500 ms, values to be varied) because real AGC time constants are unknown.
5. Codec, one per run: G.711 mu-law and A-law (own Rust code from the ITU spec); AMR-NB at 4.75, 7.4 and 12.2 kbps (opencore-amr; 12.2 is the EFR-compatible mode per 3GPP, not re-verified); GSM-FR 06.10 (libgsm); Opus NB at 8 and 12 kbps with `OPUS_SET_BANDWIDTH(NARROWBAND)` (libopus); optional random packet loss 1 to 5 %.
6. Decode, resample to magpie's working rate, run magpie, compare each feature's *within-speaker change* (neutral to emotion) with the clean-audio change. Success criterion: sign agreement >= 90 % and correlation of deltas >= 0.8 per feature (thresholds to be set by the team).

## Smallest models / tools with licences

| Tool | Licence | What it gives | How to use (not tested) | Fit for magpie |
|---|---|---|---|---|
| G.711 mu-law / A-law | ITU-T G.711 spec is freely downloadable; algorithm is a short table/segment computation | 8 kHz 64 kbps companding | Write ~60 lines of Rust from the spec; or `sox in.wav -r 8000 -e mu-law out.wav` | Implement in magpie test utilities (Apache-2.0) |
| libopus (Xiph) | BSD-3-Clause; royalty-free patent licences from Xiph, Broadcom, Microsoft | Opus NB (4 kHz audio bandwidth, 8 kHz effective; SILK or CELT modes; NB speech sweet spot 8 to 12 kbps per RFC 6716) | Rust: `opus` crate 0.4.0 (MIT or Apache-2.0, binds libopus via `opusic-sys`, needs cmake + C compiler); set bandwidth to narrowband. CLI: `ffmpeg -i in.wav -c:a libopus -b:a 12k -application voip -cutoff 4000 out.opus` | Yes, as dev-dependency |
| opencore-amr | Apache-2.0 (PacketVideo/Android OpenCORE code; one third-party page says GPL, likely wrong) | AMR-NB encoder and decoder (8 modes 4.75 to 12.2 kbps), AMR-WB decoder | CLI: `ffmpeg -i in.wav -ar 8000 -ac 1 -c:a libopencore_amrnb -b:a 12.2k out.amr` (FFmpeg must be built with `--enable-libopencore-amrnb --enable-version3`, making that FFmpeg build LGPLv3/GPLv3). Rust: FFI to the C library (no maintained crate verified) | Yes via FFI or external tool; library itself is Apache-2.0 |
| vo-amrwbenc | Apache-2.0 (per opencore-amr SourceForge project page) | AMR-WB encoder | Only needed for wideband comparisons | Optional |
| libgsm (Degener & Bormann, TU Berlin) | Permissive notice: "Any use of this software is permitted provided that this notice is not removed" (Debian labels it TU-Berlin-2.0); historic note of Philips patent claims on GSM 06.10 | GSM 06.10 full-rate, 13 kbps | CLI: `toast` (ships with libgsm) or `sox in.wav -r 8000 out.gsm`; FFmpeg `--enable-libgsm`. Rust: FFI | Yes |
| GSM-EFR / AMR reference code (3GPP/ETSI) | 3GPP/ETSI copyright terms (not verified as open source) | Bit-exact reference codecs | Not recommended | Avoid; use opencore AMR 12.2 mode instead |
| ITU-T STL (G.191), github.com/openitu/STL | "ITU-T General Public License" (modified GPL, copyleft); some subdirectories (is54, rpeltp) have extra terms | Reference G.711/G.726/G.722, IRS/MSIN/P.341 filters, level tools (module list not verified on the repo page) | `cmake . && cmake --build .`, then command-line tools | External evaluation tool only; never copy code into magpie |
| FFmpeg | LGPL-2.1+ by default; GPL or LGPLv3/GPLv3 depending on build flags | Resampling, codecs (pcm_mulaw, pcm_alaw, libopus, libopencore_amrnb, libgsm) | CLI as above | External tool only |
| SoX | GPL for the `sox` program, LGPL for libsox (per SoX distribution; not re-verified) | Resample, band-pass (`sinc 300-3400`), GSM, mu-law | `sox in.wav -r 8000 out.wav sinc 300-3400` | External tool only |
| `rubato` crate 5.1.0 | MIT or Apache-2.0 | Sync FFT and async sinc resampling | `Fft` resampler 16 kHz to 8 kHz and back | Yes |
| `webrtc-audio-processing` crate (tonarino) | BSD-3-Clause (crate repo); wraps PulseAudio's repackaging of WebRTC APM (WebRTC is BSD-style; bundled C++ licence not re-checked) | AGC, noise suppression, VAD | `bundled` feature builds the C++ statically (heavy build: run through the server's serial queue) | Yes as dev-dependency, or reimplement a simple AGC |

No permissive pretrained "phone-robust emotion" model was found; see research/arousal-stress.md for the model licence table.

## Sources

- Zahorian S.A., Hu H. (2008). A spectral/temporal method for robust fundamental frequency tracking. JASA 123(6):4559-4571. https://typeset.io/pdf/a-spectral-temporal-method-for-robust-fundamental-frequency-4zlpypwr4b.pdf
- Wang C., Seneff S. (2000). Robust pitch tracking for prosodic modeling in telephone speech. ICASSP 2000. https://sls.csail.mit.edu/archives/root/publications/2000/Wang-ICASSP2000.pdf
- Dhiman J.K. et al. (2017). Interspeech 2017. https://www.isca-archive.org/interspeech_2017/dhiman17_interspeech.pdf
- Ireland D., Knuepffer C., McBride S.J. (2015). Adaptive multi-rate compression effects on vowel analysis. Frontiers in Bioengineering and Biotechnology 3:118. https://doi.org/10.3389/fbioe.2015.00118
- Byrne C., Foulkes P. (2004). The "mobile phone effect" on vowel formants. Int. J. Speech, Language and the Law. https://journal.equinoxpub.com/IJSLL/article/view/9955
- Moran R.J., Reilly R.B., de Chazal P., Lacy P.D. (2006). Telephony-based voice pathology assessment using automated speech analysis. IEEE Trans. Biomed. Eng. 53(3):468-477. https://research-information.bris.ac.uk/en/publications/telephony-based-voice-pathology-assessment-using-automated-speech/
- Fernandes V., Ferreira A. (2017). On the relevance of F0, jitter, shimmer and HNR acoustic parameters in forensic voice comparisons using GSM, VOIP and contemporaneous high-quality voice recordings. AES Int. Conf. on Audio Forensics. https://www.aes.org/e-lib/browse.cfm?elib=18745
- Quatieri T.F., Malyska N. (2012). Interspeech 2012. https://www.isca-archive.org/interspeech_2012/quatieri12_interspeech.pdf
- Mobile microphone robust acoustic feature identification (2021). Int. J. Speech Technology. https://link.springer.com/article/10.1007/s10772-021-09877-1
- Lech M., Stolar M., Best C., Bolia R. (2020). Real-time speech emotion recognition using a pre-trained image classification network: effects of bandwidth reduction and companding. Frontiers in Computer Science 2:14. https://doi.org/10.3389/fcomp.2020.00014
- Lahaie O., Lefebvre R., Gournay P. (2017). Influence of audio bandwidth reduction on speech emotion recognition by human subjects. IEEE GlobalSIP 2017. https://sigport.org/sites/all/modules/pubdlcnt/pubdlcnt.php?fid=2336
- Albahri A., Lech M., Cheng E. (2016). Effect of speech compression on the automatic recognition of emotions. Int. J. Signal Processing Systems 4(1):55-61. DOI 10.12720/ijsps.4.1.55-61. https://research-repository.rmit.edu.au/articles/journal_contribution/Effect_of_speech_compression_on_the_automatic_recognition_of_emotions/27489372
- Albin A., Moore E. (2015). Interspeech 2015, pp. 1319-1323. DOI 10.21437/Interspeech.2015-328. https://www.isca-archive.org/interspeech_2015/albin15_interspeech.html
- Oates et al. (2019). Interspeech 2019. https://opus.bibliothek.uni-augsburg.de/opus4/files/71710/oates19_interspeech.pdf
- Siegert I., Lotz A.F., Maruschke M., Jokisch O., Wendemuth A. (2016). Emotion intelligibility within codec-compressed and reduced bandwidth speech. ITG Speech Communication. https://www.vde-verlag.de/proceedings-en/454275041.html
- Niebuhr O., Siegert I. (2023). Frontiers in Communication 8:972182. https://www.frontiersin.org/articles/10.3389/fcomm.2023.972182
- Ren W. et al. (2024). EMO-Codec. APSIPA ASC 2024. https://arxiv.org/abs/2407.15458
- Xu C. et al. (2024). Voice quality in telephone speech. Interspeech 2024. DOI 10.21437/Interspeech.2024-2240 (via research/voice-quality.md)
- Valin J.-M., Vos K., Terriberry T. (2012). RFC 6716, Definition of the Opus Audio Codec. https://www.rfc-editor.org/rfc/rfc6716
- Opus licence page: https://opus-codec.org/license/
- opencore-amr: https://sourceforge.net/projects/opencore-amr/ ; Debian copyright: https://metadata.ftp-master.debian.org/changelogs/main/o/opencore-amr/stable_copyright
- libgsm copyright: https://metadata.ftp-master.debian.org/changelogs/main/libg/libgsm/libgsm_1.0.13-4_copyright
- ITU-T STL: https://github.com/openitu/STL ; ITU-T G.191: https://www.itu.int/rec/T-REC-G.191
- FFmpeg codec documentation: https://ffmpeg.org/ffmpeg-codecs.html
- `opus` crate: https://docs.rs/crate/opus/latest ; `rubato` crate: https://docs.rs/crate/rubato/latest ; `webrtc-audio-processing`: https://github.com/tonarino/webrtc-audio-processing
