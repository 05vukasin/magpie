# Tense vs breathy voice quality (pressed, creaky, breathy phonation) on telephone audio

Research date: 2026-11-30. Read-only web research; nothing downloaded or run.
Convention: "Fact" content is from the cited source. "Proposal" is our own design, not validated.
"not reported" means the figure was not given (or we could not reach it).

## Summary

1. Breathy voice: higher H1-H2 (more energy in the first harmonic), lower CPP, lower HNR, more aspiration noise high in the spectrum. CPP correlates about -0.92 with breathiness ratings for sustained vowels (Hillenbrand, Cleveland, Erickson 1994, as cited). Pressed/tense voice: smaller open quotient, lower H1-H2, stronger high-frequency harmonics (Kadiri and Alku 2021 literature review).
2. The one telephone study found (Xu et al., Interspeech 2024, studio vs simultaneous VoIP line) reports H1-H2c, H1c, CPP and f0 as the most reliable voice-quality measures across conditions. VoIP may be wider than 300-3400 Hz, so H1-H2 on narrowband PSTN/GSM remains unproven; CPP is the safer core.
3. eGeMAPS tilt measures (alpha ratio 50-1000 vs 1000-5000 Hz; Hammarberg 0-2 vs 2-5 kHz) reach above 3.4 kHz and must be re-banded for phone audio.
4. No small phonation classifier ships with permissive weights and data. Best published: 80.6 % (speech) breathy/modal/pressed with glottal + MFCC features and an SVM (Kadiri and Alku 2021). Tools: Praat/parselmouth are GPL-3 (not linkable into Apache magpie); COVAREP is per-file mixed licences; VoiceSauce licence unclear; PraatSauce GPL-2+.
5. Best single deterministic cue: CPPS on voiced frames, relative to the speaker's own baseline, gated by the line SNR measured in the same call's pauses (so a noisy line is not read as breathiness).

## Smallest models and tools

| Name | Link | Size | Licence (code/weights) | Training data (licence) | Reported accuracy | Input / rate | Ship? |
|---|---|---|---|---|---|---|---|
| Kadiri and Alku 2021, SVM on QCP/ZFF glottal features + MFCC | [CSL 70:101232, CC BY paper](https://doi.org/10.1016/j.csl.2021.101232) | SVM, size not reported | no weights released (not reported) | breathy/modal/pressed speech + neck accelerometer recordings (availability not verified) | 80.6 % speech, 86.9 % accelerometer (3 classes) | speech; rate not checked | research only |
| COVAREP full feature set (2017 study, acoustic + EGG) | [COVAREP](https://covarep.github.io/covarep) | n/a | per-method licences (GPL, LGPL, Apache, MIT mix) | n/a | 79.97 % best for full COVAREP set (as cited in search result, primary not checked) | MATLAB | per file; mostly not shippable |
| Kane, Drugman, Gobl creak detector | CSL 27(4):1028-1047, 2013; code in [Voice_Analysis_Toolkit](https://github.com/jckane/Voice_Analysis_Toolkit) | small ANN | toolkit licence not verified | not reported here | not reported in what we read | speech | check licence before use |
| DeepFry (creaky voice) | [ar5iv 2203.17019](https://ar5iv.labs.arxiv.org/html/2203.17019) | not reported | not checked | not checked | not reported here | raw audio | not checked |
| Praat (CPPS, HNR, spectral tilt) | [Praat licence](https://www.fon.hum.uva.nl/praat/manual/License.html) | n/a | GPL v3 or later | n/a | n/a | any | no linking into Apache crate; reference only |
| parselmouth | [docs](https://parselmouth.readthedocs.io/) | n/a | GPL v3 or later | n/a | n/a | any | reference/eval scripts only, not shipped |
| VoiceSauce / opensauce | [UCLA](https://phonetics.ucla.edu/voicesauce), [opensauce](https://github.com/voicesauce/opensauce) | n/a | unclear ("other"); project materials CC BY-NC-SA 3.0 | n/a | n/a | any | reference only; re-implement formulas (H1*-H2* formant correction from Iseli and Alwan) |
| PraatSauce | [github](https://github.com/kirbyj/praatsauce) | n/a | GPL-2.0+ | n/a | n/a | any | reference only |
| openSMILE eGeMAPS | Eyben et al. 2016 | n/a | openSMILE licence is not Apache (not checked here) | n/a | n/a | any | re-implement definitions in Rust |

## Acoustic drivers (facts, with citations)

- Mechanism (Kadiri and Alku 2021, review section): breathy phonation has weaker laryngeal tension and partial glottal closure, giving turbulent noise and a stronger low-frequency harmonic structure; pressed phonation has more adductive and longitudinal tension and sharper glottal closure, giving more prominent high-frequency harmonics. Breathy voices have larger open quotients, pressed voices smaller. Breathy and tense/pressed are the two ends of the voice quality continuum (Kane and Gobl 2013; Airas and Alku 2007, cited there).
- H1-H2: the H1*-H2* (formant-corrected) measure distinguished phonation in all four languages in Keating et al. 2011, with breathy/lax voice showing the highest values. Pressed has lower H1-H2. H1-H2 is effectively a low-frequency spectral tilt.
- CPP: Hillenbrand, Cleveland and Erickson (1994) reported r = -0.92 between breathiness ratings and CPP for sustained vowels (as summarised in a CPP review); Hillenbrand and Houde (1996, JSHR 39:311-321) introduced smoothed CPP (CPPS) for continuous speech. A later study reports Spearman -0.83 between CPPS and perceived breathiness. Caveat from the same literature: CPP separates normal from dysphonic voices but not individual dysphonic qualities (breathy vs rough vs hoarse). Garellek and Esposito (2021, White Hmong) argue CPP is more robust than H1*-H2* in variable corpora; Keating et al. 2011 found CPP did not separate Gujarati phonations.
- CPP reference values (clinical, not phonation type): Murton, Hillman, Mehta 2020 (AJSLP) cutoffs for voice disorder: running speech 6.11 dB (ADSV) / 9.33 dB (Praat); sustained /a/ 11.46 dB (ADSV) / 14.45 dB (Praat); up to 94.5 % accuracy. Values depend on software and task, so magpie must use speaker-relative CPP, not absolute cutoffs.
- HNR: has potential to separate modal and breathy, worse for pressed (Kadiri and Alku review).
- NAQ (normalised amplitude quotient, from glottal inverse filtering) explained phonation type best (R2 38.1 %, Airas and Alku 2007). Inverse filtering is unreliable on codec-processed phone audio and at high f0 (our caveat; Kadiri and Alku note GIF degrades for high pitch).
- eGeMAPS definitions (Eyben et al. 2016, IEEE TAC 7(2):190-202, DOI 10.1109/TAFFC.2015.2457417, via openSMILE documentation): alpha ratio = summed energy 50-1000 Hz over 1-5 kHz; Hammarberg index = strongest peak in 0-2 kHz over strongest peak in 2-5 kHz; spectral slope = regression slope of the log power spectrum in 0-500 Hz and 500-1500 Hz; H1-H2 and H1-A3 harmonic energy ratios; HNR. Frame sizes are reported differently by secondary sources (60 ms for the pitch-related set vs 20-30 ms for spectral features); primary not reachable from this server.
- Tense/pressed direction (proposal derived from the mechanism above, no numbers found): lower H1-H2, lower alpha ratio (more energy above 1 kHz), lower Hammarberg index, flatter 500-1500 Hz slope, CPP at or above baseline.
- Telephone: Xu, Wormald, Foulkes, Harrison, Hughes, Kelly, van der Vloed, Welch (Interspeech 2024, pp. 1570-1574, DOI 10.21437/Interspeech.2024-2240) compared breathy, creaky and modal English recorded simultaneously in studio and over VoIP: H1H2c, H1c, CPP and f0 most reliable across conditions; some measures were channel-sensitive (which ones: not reported on the abstract page).
- Phone-band reasoning (our analysis): PSTN/GSM high-passes at about 300 Hz. For f0 near 100-200 Hz, H1 lies on the filter slope, so H1-H2 is biased down, and the bias changes as f0 moves; a rising f0 alone can raise measured H1-H2. Alpha ratio and Hammarberg upper bands (to 5 kHz) are cut at 3.4 kHz. CPP depends on harmonic regularity across the band and is the least affected by a fixed band-pass; it is affected by additive noise and by codec noise. AGC changes level, not ratios, so ratio features survive AGC but loudness does not.

## Deterministic recipe (proposal, not validated)

Voiced frames only (voicing from the VAD/f0 tracker). Frames 40 ms, hop 10 ms.

Features:
1. `cpps`: cepstrum of the log spectrum (Hann 40 ms), smoothed over 7 frames in time and 3 bins in quefrency (Hillenbrand and Houde style; exact smoothing to be tuned), peak in quefrency 2.5-16.7 ms (60-400 Hz) above a linear regression line fitted over that range. Use only 300-3400 Hz by zeroing out-of-band bins before the cepstrum.
2. `h1h2`: H1 and H2 from the spectrum at the tracked f0 (Iseli-Alwan formant correction optional); trusted only when f0 >= 180 Hz (H1 inside the passband); otherwise use `h2h4` (H2 >= 300 Hz when f0 >= 150 Hz) as the low-tilt proxy; flagged as low-confidence for low male voices.
3. `alpha_phone` = 10 log10( E(300-1000 Hz) / E(1000-3400 Hz) ).
4. `hamm_phone` = peak dB in 300-2000 Hz minus peak dB in 2000-3400 Hz.
5. `slope_500_1500`: regression slope of log power spectrum, 500-1500 Hz (GeMAPS band, fully in passband).
6. `hf_noise`: harmonicity of 2000-3400 Hz (comb-filter or autocorrelation HNR on a band-passed signal): breathiness adds aspiration noise there.
7. `line_snr`: speech level minus noise floor measured in the call's non-speech frames, and `floor_drift` over the last 10 s.

All features as z-scores against the speaker's own baseline (first 20-30 s of voiced speech in the call, updated slowly; baseline must exclude segments flagged restricted).

Fuzzy rules in words:
- BREATHY: cpps LOW (z <= about -1.5) AND (hf_noise HIGH or h1h2/h2h4 HIGH) AND alpha_phone HIGH (energy shifted down) AND line_snr OK (>= about 20 dB) AND floor_drift small. Persistence 1.5 s of voiced speech.
- TENSE/PRESSED: cpps NOT LOW (z >= 0) AND alpha_phone LOW AND hamm_phone LOW AND slope_500_1500 FLATTER AND h1h2/h2h4 LOW. Persistence 1.5 s. Often co-occurs with raised f0 (arousal), which must not alone trigger it.
- CREAKY: f0 very low or halving, irregular periods (high jitter, subharmonics), low h1h2; treat separately and do not call it breathy.
- MODAL: none of the above.
- UNCERTAIN: line_snr below about 15 dB or floor rising: output "voice quality unknown", never breathy.

Known confusions and cues:
- Breathy vs noisy line: line noise is present in the pauses too. If CPP falls together with a rise of the pause noise floor, blame the line. Breathy voice lowers CPP while the pause floor stays put.
- Breathy vs codec at low bitrate: codecs smear harmonics, lowering CPP for all speakers in a call. Speaker-relative baselining from the same call handles a constant codec; mid-call codec switches show up as a step in floor and CPP together.
- Breathy vs whisper: breathy keeps f0; whisper has no voicing.
- Pressed vs loud: loud speech also tilts flatter. Loudness is unreliable with AGC, so pressed needs CPP not lowered plus h1h2/h2h4 lowered; flatter tilt alone is "effortful", not pressed.
- H1-H2 vs f0 movement on the 300 Hz slope: compare only within similar f0 ranges, or prefer h2h4.

## Clean data

| Corpus | Content | Size | Licence | Use |
|---|---|---|---|---|
| PVQD (Perceptual Voice Qualities Database), Walden 2020 | sustained /a/, /i/ and CAPE-V sentences rated for breathiness, strain (CAPE-V) and GRBAS; interrater ICC breathiness .827, strain .829 | 296 files | CC BY 4.0 (Voice Foundation page and York catalogue; Mendeley page did not display it; confirm per version) | best clean evaluation set for breathy vs strained ratings; mostly dysphonic, wideband: downsample and phone-filter for magpie tests |
| VOICED (PhysioNet) | 208 sustained /a/, 150 pathological, 58 healthy | 208 x 5 s | Open Data Commons Attribution v1.0 (ODC-By, per AWS registry) | supplementary; vowels only, no quality labels by type |
| UCLA voice quality project materials | various | various | CC BY-NC-SA 3.0 | no |
| Saarbruecken Voice Database, Kadiri/Alku data | phonation recordings | various | not verified | no until checked |

No CC0/CC-BY corpus of acted breathy vs modal vs pressed connected speech was found. Proposal: synthesise controlled test items (e.g. LF-model source with set open quotient and aspiration noise into fixed formants), which is our own data and licence-clean, plus PVQD for perceptual validation.

## Sources

- Kadiri, Alku. "Glottal features for classification of phonation type from speech and neck surface accelerometer signals." Computer Speech and Language 70:101232, 2021 (CC BY). https://doi.org/10.1016/j.csl.2021.101232 ; https://acris.aalto.fi/ws/portalfiles/portal/65141125/ELEC_Kadiri_etal_Glottal_features_for_classification_of_phonation_Computer_Speech_Language_2021_finalpublishedversion.pdf
- Xu et al. "Voice quality in telephone speech: Comparing acoustic measures between VoIP telephone and high-quality recordings." Interspeech 2024, pp. 1570-1574. DOI 10.21437/Interspeech.2024-2240. https://chenzixu.rbind.io/publication/interspeech24/
- Eyben et al. "The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing." IEEE Trans. Affective Computing 7(2):190-202, 2016. DOI 10.1109/TAFFC.2015.2457417. https://research.utwente.nl/en/publications/the-geneva-minimalistic-acoustic-parameter-set-gemaps-for-voice-r/ ; definitions via https://lingualab.github.io/speechmetryflow/audio/opensmile and https://emvoice.readthedocs.io/en/latest/algorithms.html
- Hillenbrand, Cleveland, Erickson. "Acoustic correlates of breathy vocal quality." JSHR 37, 1994 (r = -0.92, as cited). Hillenbrand, Houde. "Acoustic correlates of breathy vocal quality: dysphonic voices and continuous speech." JSHR 39:311-321, 1996. https://www.fon.hum.uva.nl/praat/manual/Hillenbrand___Houde__1996_.html ; CPP software review https://pmc.ncbi.nlm.nih.gov/articles/PMC4630216
- Murton, Hillman, Mehta. "Cepstral Peak Prominence Values for Clinical Voice Evaluation." AJSLP 2020. https://pubs.asha.org/doi/10.1044/2020_AJSLP-20-00001 ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7893528/
- Keating, Esposito, Garellek, Khan, Kuang. "Phonation contrasts across languages." UCLA WPP 2011. https://www.reed.edu/linguistics/khan/assets/Keating%20ea%202011%20Phonation%20contrasts%20across%20languages.pdf
- Garellek. "The phonetics of voice." Routledge Handbook of Phonetics, 2019. https://pages.ucsd.edu/~mgarellek/files/Garellek_Phonetics_of_Voice_Handbook_final.pdf
- Garellek, Esposito. "Phonetics of White Hmong vowel and tonal contrasts." JIPA 2021. https://www.cambridge.org/core/services/aop-cambridge-core/content/view/42CAB2CD61855791611A1DFFD5BC407C/S0025100321000104a.pdf
- Airas, Alku. "Comparison of multiple voice source parameters in different phonation types." Interspeech 2007. https://www.isca-archive.org/interspeech_2007/airas07_interspeech.pdf
- Kane, Drugman, Gobl. "Improved automatic detection of creak." Computer Speech and Language 27(4):1028-1047, 2013. Toolkit: https://github.com/jckane/Voice_Analysis_Toolkit
- Degottex, Kane, Drugman, Raitio, Scherer. "COVAREP: A collaborative voice analysis repository for speech technologies." ICASSP 2014, pp. 960-964. DOI 10.1109/ICASSP.2014.6853739. https://covarep.github.io/covarep
- Jadoul, Thompson, de Boer. "Introducing Parselmouth: A Python interface to Praat." Journal of Phonetics 71:1-15, 2018. DOI 10.1016/j.wocn.2018.07.001. https://parselmouth.readthedocs.io/ ; Praat licence https://www.fon.hum.uva.nl/praat/manual/License.html
- VoiceSauce: https://phonetics.ucla.edu/voicesauce ; opensauce https://github.com/voicesauce/opensauce ; PraatSauce https://github.com/kirbyj/praatsauce
- PVQD: https://data.mendeley.com/datasets/9dz247gnyb ; https://voicefoundation.org/health-science/videos-education/pvqd/ ; https://catalogue.yorvoice.york.ac.uk/catalogue/ENHYQ2UP
- VOICED: https://registry.opendata.aws/voiced/ ; https://archive.physionet.org/pn6/voiced/
