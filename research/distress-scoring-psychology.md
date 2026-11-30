# Distress scoring: what psychology, psychiatry and crisis-line research say

Scope: grounding magpie's moment STRESS level (0..100, bands) and CALL SEVERITY score in clinical
rating practice. Read-only web research, 2026-11-30. Numbers are quoted only where a source was
read or an abstract-level record confirmed them; otherwise "not reported" or "not retrieved".
Facts and PROPOSALS are kept apart: every design suggestion is labelled PROPOSAL.

## Summary

1. Clinical distress scales are anchored self- or clinician-ratings with few, coarse cut-offs: SUDS 0-100 (0 "complete calmness", 80-100 "approaching panic"), Distress Thermometer 0-10 (>= 4 = moderate to severe, 8-10 severe), K10 four bands, CGI-S 7 anchors. None is a vocal measure; magpie can borrow their wording and band count, not their validity.
2. Crisis-line risk frameworks rate RISK from content (desire, intent, capability, buffers; DASH 24 items, 14+ = high risk; Danger Assessment bands 8/14/18), not from the voice. Distress is one input, not the risk.
3. Current guidance (NICE NG225, 2022) says do not use tools or low/medium/high stratification to predict suicide or decide care: positive predictive values are low (under 5% per a cited 2018 report). magpie must present a vocal distress level, never a risk level.
4. Helpline studies measure callers at the START and END of the call: distress, crisis state and suicidality fall during calls (Kalafat 2007, Gould 2007, Mishara 2007), and intent to die at the END of the call best predicted later suicidality. Trajectory is clinically meaningful.
5. The peak-end rule is robust for single episodes (Kahneman 1993: 22 of 32 chose more pain with a better end; meta-analysis Alaybek 2022, 174 effects), but for multi-episode events averages predict as well or better (Miron-Shatz 2009). Judging a call only by its worst moments is partly, not fully, supported.
6. Emotion-duration research works at seconds-to-hours scales (sadness longest, fear and irritation among the shortest; self-reported crying about 6 min for women, 2 to 3 for men). magpie's 1 s / 2 s / hysteresis values are acoustic engineering choices with no psychological basis yet.
7. Quiet, flat or frozen speech is NOT calm in this population: 70% of sexual-assault survivors reported significant tonic immobility (Möller 2017); dissociation can present as calm or flat while physiology shows distress.
8. Ethics: scores should support, not replace, counsellor judgement (Lifeline 2007: risk rating "should not interfere with" empathic contact); EU AI Act bans emotion recognition of workers, so the counsellor channel must never be scored.

## Distress scales and anchors

| Scale (source) | Range and anchors | Cut-offs / bands | Possible mapping onto magpie bands |
|---|---|---|---|
| SUDS, Subjective Units of Distress (Wolpe 1969; anchored bands Wolpe and Wolpe 1981; review Mattera and Zaboski 2025) | 0-100, self-rated current anxiety/distress. 0 = "no anxiety at all; complete calmness"; 100 = worst anxiety ever experienced; 80-100 = "very severe anxiety; approaching panic". Intermediate anchors exist (descriptive bands per 10-20 points), full wording not reproduced. Wolpe 1990 also proposed 0-10. | No validated cut-offs; idiographic (relative to the person's own worst). Validity weak: r = .28 with BDI and r = .31 with state anxiety in Wolpe's own data; 2025 review lists construct under-representation and poorly defined occasions. | Closest analogue: same 0-100 range and person-relative logic (magpie uses the caller's own baseline). "Calm" at 0-30 and "approaching panic" at 80+ are consistent with SUDS wording. |
| NCCN Distress Thermometer (Roth et al. 1998; NCCN guidelines; meta-analysis Ma et al. 2014) | 0-10 single item, 0 = "no distress", 10 = "extreme distress", past week. | Original cut-off 5 (scale midpoint); NCCN now uses >= 4 = moderate to severe distress. Referral tiers reported: < 4 mild (managed by primary team), 4-7 moderate, 8-10 severe. Ma 2014 (42 studies, 14,808 patients): at cut-off 4 sensitivity 0.81, specificity 0.72, AUC 0.83. Some samples favour 3. | x10: DT 4 = 40, DT 8 = 80. magpie's "distressed" from 50 is one DT point stricter than the clinical cut-off; "highly distressed" 70-85 straddles the DT moderate/severe border at 80. |
| Emotion Thermometers (Mitchell et al. 2010, Psycho-Oncology 19(2) parts I and II) | Five 0-10 visual-analogue thermometers: distress, anxiety, depression, anger, plus need for help. | Developer's site: 0-3 low, 4-10 high on any thermometer; or specific: DT >= 4, depression >= 5, anxiety >= 6, help >= 4. Part II: combining depression, anger and help thermometers beat DT alone. | Supports reporting separate dimensions (e.g. fear-like vs sadness-like vs anger-like) rather than one number, and a separate "needs help now" signal. |
| Kessler K10 / K6 (Kessler et al. 2002, 2003; ABS groupings after Andrews and Slade 2001) | K10: 10 items, total 10-50, past 30 days. K6: 6 items, 0-24. | K10 (ABS): 10-15 low, 16-21 moderate, 22-29 high, 30-50 very high. Other schemes differ (e.g. 20+ likely disorder). K6: 13-24 = probable serious mental illness. | Population screening over 30 days: not a moment scale. Useful only as precedent for four bands (low/moderate/high/very high). |
| Perceived Stress Scale (Cohen, Kamarck, Mermelstein 1983) | PSS-10, 0-40, appraisal of stress over the last month. | The authors' lab: "not a diagnostic instrument; there are no score cut-offs"; compare within sample or against norms (Cohen and Janicki-Deverts 2012). Commonly circulated 0-13/14-26/27-40 bands: no official source found. | Precedent for refusing absolute cut-offs and scoring relative to a reference population or person. |
| CGI-Severity (Guy 1976; Busner and Targum 2007) | Clinician-rated 1-7: 1 normal, not at all ill; 2 borderline ill; 3 mildly; 4 moderately; 5 markedly; 6 severely; 7 among the most extremely ill. | Anchors are the scale; it is relative to the clinician's experience with the population. | Wording "mild / moderate / marked / severe / extreme" is the clinician vocabulary; maps well onto 5 bands. |
| GAF (DSM-III-R / DSM-IV axis V) | 1-100 in 10-point bands, combining symptoms and functioning; lowest band = persistent danger of hurting self or others. | Removed from DSM-5 (2013) for conceptual lack of clarity and questionable psychometrics. | Cautionary precedent: mixing symptom severity and danger into one 0-100 number was abandoned. |
| Peritraumatic Distress Inventory (Brunet et al. 2001) | 13 items, 0-52, distress during and right after a traumatic event (fear, helplessness, horror, loss of control, etc.). | English version (Guardia et al. 2013, motor-vehicle victims): cut-off 14 for PTSD at 6 weeks, sensitivity 84%, specificity 47%, AUC 0.6; > 28: 90% developed PTSD or partial PTSD; < 7: 90% did not. Japanese version: 23. | Shows peritraumatic distress is multi-faceted and only modestly predictive even with self-report; a vocal proxy should not claim more. |

## Crisis-line and GBV risk levels

Facts:

- Crisis Triage Rating Scale (Bengelsdorf, Levy, Emerson, Barile 1984, J Nerv Ment Dis 172(7):424-430). Clinician rates three dimensions (dangerousness, support system, ability/motivation to cooperate), each 1-5, total 3-15; LOW scores mean more need for admission. A cut-off of 9 (or below) is widely cited (Turner and Turner 1991); a Mandarin validation found 8 optimal (sensitivity 0.748, specificity 0.712). Danger is only one third of the triage decision; support and cooperation weigh equally.
- Lifeline Suicide Risk Assessment Standards (Joiner et al. 2007, Suicide Life Threat Behav 37(3):353-365). Four core principles: suicidal desire, suicidal capability, suicidal intent, buffers/connectedness. Levels: desire + capability + intent = HIGH risk "regardless of the presence of buffers"; desire with intent or capability = moderate to high (buffers raise or lower); any single factor alone = moderate to low. Intent includes attempt in progress, plan, preparatory behaviour, expressed intent to die. The paper says suicidal desire "is best viewed as an indicator of acute distress" and alone does not entail significant risk. It also states that assigning risk status "should not interfere with or take precedence over establishing empathic contact". Superseded by the 988 Suicide Safety Policy (2024), which keeps safety assessment with all contacts and emergency services only when harm is imminent or in progress and a less invasive plan is not enough. Emergency interventions are "less than 2%" of calls historically (Drapeau 2024, Vibrant white paper).
- Kalafat, Gould, Munfakh, Kleinman 2007 (Part 1, non-suicidal callers, SLTB 37(3):322-337): 1,617 callers at 8 centres, standardised measures near the start and at the end of the call, follow-up of 801 (49.5%). Crisis states and hopelessness fell during the call and kept falling to follow-up; at follow-up 6.5% (52) of "non-suicidal" callers reported suicidal thoughts at the time of the call; they had been more distressed than other callers.
- Gould, Kalafat, Munfakh, Kleinman 2007 (Part 2, suicidal callers, SLTB 37(3):338-352): 1,085 suicidal callers; suicidality fell during the call, hopelessness and psychological pain kept falling to the 3-week follow-up (35% reached); 11.6% said the call prevented them from harming themselves; intent to die at the END of the call was the strongest predictor of later suicidality.
- Mishara et al. 2007 (SLTB 37(3):308-321): silent monitoring of 2,611 calls to 14 helplines, 1,431 crisis calls analysed. Empathy, respect, supportive approach, good contact and collaborative problem solving were related to better short-term outcomes; active listening alone was not. At the end of calls 52.3% of callers were rated less confused/more decided, 48.7% less helpless, 40% more hopeful (as summarised in Joiner et al. 2007). 723 of 1,431 were not asked about suicide.
- Samaritans-type services (listening model): affiliates describe volunteer active listening and supervisor involvement when imminent risk is judged; no formal numeric risk scale found. Exact UK policy not retrieved.
- GBV: DASH risk checklist (SafeLives, 24 yes/no items). 14 or more "yes" normally meets MARAC referral criteria ("visible high risk"); also refer below 14 on professional judgement (especially if top indicators such as fear, strangulation, escalation are present) or on "potential escalation" (common starting point 3 or more police call-outs in 12 months; local thresholds vary). A young-people version uses 10+.
- Danger Assessment (Campbell; validation Campbell, Webster, Glass 2009, J Interpers Violence 24(4):653-674). 20 weighted yes/no items on intimate-partner femicide risk. Levels: variable danger < 8, increased danger 8-13, severe danger 14-17, extreme danger 18+. Weights differ between versions; check the current scoring sheet.
- NICE NG225 (2022, self-harm): do not use risk tools and scales to predict suicide or repetition, do not use them to decide who gets treatment or discharge, and do not use global stratification into low/medium/high risk to predict suicide. Rationale: poor positive predictive value (a cited 2018 HQIP report: under 5%). Large et al. 2016 (PLoS One): high-risk groups had pooled odds 4.84 of suicide vs lower-risk, but 44% of suicides occurred in lower-risk groups.

What triggers escalation in these frameworks: intent, plan, means/capability, attempt in progress, third-party threat (weapons, strangulation, threats to kill, escalation in frequency), the victim's own fear, and professional judgement. Vocal distress appears nowhere as a trigger on its own; it is context that prompts the counsellor to ask.

## Peak-end and episode evidence

Facts:

- Kahneman, Fredrickson, Schreiber, Redelmeier 1993 (Psychological Science 4(6):401-405): 32 men, cold water 14 C for 60 s vs same plus 30 s with the water warmed to about 15 C. 22 of 32 (69%) chose to repeat the LONGER trial. Choice correlated .80 with remembered overall discomfort and only .16 with remembered duration.
- Fredrickson and Kahneman 1993 (JPSP): duration neglect in retrospective ratings of film clips. Fredrickson 2000 (Cognition and Emotion 14:577-606, review): peak and end predict global evaluations; argues the personal MEANING of moments and specific emotions matter, not only intensity.
- Redelmeier and Kahneman 1996 (Pain): colonoscopy and lithotripsy patients; retrospective total pain tracked the peak and the last 3 minutes, not the procedure length (sample sizes not retrieved here). Redelmeier, Katz, Kahneman 2003 (Pain 104:187-194): randomised, n = 682; adding a short milder ending lowered rated final pain (1.7 vs 2.5 on 0-10) and the whole procedure was remembered as less unpleasant.
- Alaybek et al. 2022 (OBHDP 170:104149, meta-analysis, 174 effect sizes): peak-end effect is large and robust; BUT the overall average predicts global evaluations about as well as peak-end, which weakens strict duration neglect.
- Miron-Shatz 2009 (Emotion 9:206-213): for multi-episode events (whole days), duration-weighted averages predicted evaluations better than peak-end; endings were largely ignored, lows still counted.
- Emotion duration: Verduyn et al. 2009 (Emotion, two experience-sampling studies, 5 emotions): episodes last longer when the event is more important, onset intensity is higher, and the trigger reappears physically or in thought. Durations range from seconds to hours or longer (exact distribution not retrieved). Verduyn and Lavrijsen 2015 (Motivation and Emotion 39:119-127; 233 students, 27 emotions): sadness lasted longest (popular coverage: about 120 h), fear, irritation, shame, surprise, disgust among the shortest; rumination explains much of the difference. Ekman 1992: brief duration is a defining feature of emotion; longer states are "a series of briefer emotion episodes", with multiple bursts while the situation continues.
- Crying: Vingerhoets' cross-cultural survey (about 5,700 people, 37 countries, self-report, press summaries): women report about 6 min per crying episode, men 2-3 min; under 5 min is the most common answer.

What this means for magpie: worst-moment judgement is supported for single, coherent episodes and for how the CALLER (and counsellor) will remember the call; it is NOT the same as clinical severity, and for calls with several episodes an average or time-above-threshold is at least as predictive. No literature supports the specific values GAP 2 s, MIN 1 s, start 60/end 50, or noisy-OR weight 0.5; psychological episodes are measured in tens of seconds to minutes, and a single emotional episode often contains several vocal bursts with quiet between them.

## Clinical vocal and behavioural markers

Facts:

- France et al. 2000 (IEEE TBME 47(7):829-837): men (24 controls, 21 depressed, 22 high-risk suicidal) and women (10 controls, 17 dysthymic, 21 depressed); formant and power-spectral-density features discriminated best; amplitude-modulation features strong for men. Small samples, read speech/interviews.
- Cummins et al. 2015 (Speech Communication 71:10-49): review of depression and suicide-risk speech markers (prosody, source/voice quality, formants, spectral, timing). Details not retrieved here; the review is the standard reference. A 2022 JMIR Biomed Eng systematic review: timing patterns (median accuracy 95%) and PSD sub-bands (90.3%) performed best, on small, imbalanced data. A 2025 arXiv systematic review: multimodal (acoustic + linguistic + metadata) beats acoustic alone; results rarely reported per group.
- Scherer, Stratou, Gratch, Morency 2013 (Interspeech): voice quality on a breathy-to-tense axis separated distressed (depression, PTSD) from controls in interviews (about 90% control vs depressed, GMM). PTSD associated with tenser voice.
- Laukka et al. 2008 (J Nonverbal Behav 32(4):195-214): 71 social-phobia patients giving speeches; reductions in state anxiety after treatment went with lower mean and maximum pitch and less high-frequency energy.
- Dissociation and freezing: Möller, Söndergaard, Helström 2017 (Acta Obstet Gynecol Scand, DOI 10.1111/aogs.13174): of 298 women seen after sexual assault, 70% reported significant and 48% extreme tonic immobility; extreme TI linked to 2.75x PTSD and 3.42x severe depression risk. Griffin, Resick, Mechanic 1997 (Am J Psychiatry 154:1081): high-dissociation rape survivors showed a discrepancy between self-reported distress and physiological indicators. Clinical guides list long pauses, slowed or flat speech, trouble tracking the conversation as possible dissociative signs, while warning they are non-specific (also anxiety, depression, medication, fatigue).
- Crisis-line practice: Kalafat 2007 found unassessed "non-suicidal" callers who were in fact suicidal were the more distressed ones; quiet or composed callers are not systematically safer. In GBV contexts whispering or restricted speech can mean the perpetrator is nearby (operational knowledge of DV services; no quantitative study retrieved).

Which signs could reasonably raise a floor, and which must never read as calm:

- Raise attention: screaming (possible ongoing violence), sustained crying, shouting by a third voice. These are SAFETY or acute-distress cues, but crying in particular is also common and often a sign of engagement and release in helpline calls (not a validated risk marker).
- Never read as calm: whispering, very quiet or monotone speech, long silences, flat prosody, sudden drop in arousal after a peak. These may be dissociation, freezing, exhaustion or a caller who cannot speak freely.

## Ethics and limits

Facts:

- Lifeline standards (2007): risk rating must not take precedence over empathic contact; caller self-rating can outperform clinician judgement (citing Joiner et al. 1999).
- Mishara 2007: what helps callers is empathy, respect, collaboration; a score that distracts the counsellor could cost exactly these.
- NICE NG225 and NHS England: risk stratification is flawed because suicidal impulses change within minutes; prefer individual formulation.
- Ethics literature on AI suicide-risk tools (Kaiser Permanente stakeholder framework 2022, PMC9665102; Hastings Center; Oxford OxSATS responses): tools are decision support; clinicians must know what a score does and does not mean; misclassification can lead to stigma, inappropriate treatment or false reassurance ("low risk" does not mean no need for support); unintended consequences must be monitored.
- EU AI Act (briefly): Article 5(1)(f) prohibits emotion recognition in the workplace and education except for medical or safety reasons; Commission guidelines give a call centre tracking its EMPLOYEES' emotions as a prohibited example, while emotion recognition on customers falls outside the ban and is high-risk under Annex III; Article 50 adds transparency duties for emotion recognition (text not retrieved here).

## Critique of magpie's score (PROPOSALS)

Well supported:
- Person-relative baseline (like SUDS and PSS norms logic) and an uncertainty band.
- Not averaging the whole call; episodes plus peak are consistent with peak-end evidence for coherent episodes.
- Reporting seconds above 60, end level, and restricted speech BESIDE the score rather than inside it (matches the Emotion Thermometers' multi-dimension approach and NICE's warning against single global stratification).
- Using a lower-edge confirmation (55) to limit false alarms, given low base rates.

Arbitrary or contestable:
- Episode parameters (start 60, end 50, gap 2 s, min 1 s speech, worst 2 s): no psychological source; they are signal-processing choices. Psychological emotion episodes last tens of seconds to minutes.
- Noisy-OR with weight 0.5 (85, 91, 95): no literature; Alaybek 2022 and Miron-Shatz 2009 suggest accumulation over the call matters, but no source gives a combination rule.
- Floors (crying 90, screaming 92, shouting 85): they place one vocal event in "acute crisis" territory although no clinical scale treats crying as acute crisis; they mix distress with danger.
- Band names "acute crisis" and "highly distressed": "crisis" is a clinical/risk judgement in every framework reviewed (intent, plan, capability, third-party threat), which audio cannot see.
- "Calm calls scored from the worst 3 s on the lower edge": risks false reassurance for flat, frozen or whispering callers.

PROPOSAL 1 (anchors): Keep 0-100 but anchor in SUDS and Distress Thermometer language and cut-offs, e.g. 0-30 "calm / mild" (DT 0-3), 30-50 "noticeable distress" (DT 3-4 border), 50-70 "moderate distress" (DT 5-7), 70-85 "marked distress", 85+ "severe distress (vocal)". Drop the word "crisis" from band names; document that 40 corresponds to the DT >= 4 screening threshold and 80 to DT "severe".

PROPOSAL 2 (separate safety alerts from severity): Split the output into (a) vocal distress severity and (b) SAFETY ALERTS shown as events with timestamps: screaming, third-party shouting, sudden call cut-off after a peak, whispering/restricted speech. Replace the numeric floors with these alerts, or keep a softer floor (crying >= 1 s sets at least "marked", 70) and let screaming set an alert plus a floor. Never label any output "risk"; follow NICE NG225 and say "vocal distress level, not a risk assessment".

PROPOSAL 3 (flat / quiet / possibly dissociated flag): Add a flag when caller speech is markedly quieter, flatter, slower or more paused than the caller's own earlier speech, or when arousal drops sharply right after a high episode, or whispering is detected. While the flag is on, a calm-looking score is shown as "low vocal arousal, not necessarily calm" and the calm-call lower-edge rule is suspended. Grounded in tonic immobility (70%) and dissociation evidence.

PROPOSAL 4 (trajectory start vs end): Report caller distress in the first and last N seconds of caller speech (e.g. 60 s, to be tuned) and the direction of change (settled / unchanged / rose), mirroring how helpline studies assess callers near the start and at the end (Kalafat 2007, Gould 2007) and the finding that end-of-call state predicted later outcome. Show it beside the score; a call that ends higher than it began deserves a prompt to check in, independent of its peak.

PROPOSAL 5 (episode timing on psychological scale): Treat gap and minimum duration as tunable parameters validated on annotated (fictional or consented) data, and test longer merge gaps (e.g. 5-15 s) so that sobbing or crying with short pauses forms one episode, consistent with Ekman's "series of briefer episodes" and crying episodes lasting minutes. State plainly in docs that 1 s / 2 s are engineering defaults, not clinical constants.

PROPOSAL 6 (combination rule): Keep "never an average" for the headline, but report a duration-weighted companion (seconds above 60 already exists; add proportion of caller speech above 50) because the meta-analysis shows averages predict as well as peaks for multi-episode experiences. Document noisy-OR 0.5 as a design choice and test alternatives on rated calls before claiming it reflects counsellor judgement.

PROPOSAL 7 (validate against counsellors): Calibrate bands by having counsellors give a CGI-S-style or DT-style 0-10 rating of fictional or consented test recordings, then check agreement (e.g. weighted kappa) per band. Until then, publish the bands as provisional.

PROPOSAL 8 (scope guard, EU AI Act): Score only the caller channel; never compute or store emotion outputs for the counsellor (workplace emotion recognition ban). Make the UI wording supportive ("may help you notice"), keep the counsellor's own judgement primary, and avoid alerts during the call that interrupt empathic contact unless they are safety alerts.

## Sources

Distress scales
- Wolpe J. (1969) The Practice of Behavior Therapy. Pergamon. Wolpe J., Wolpe D. (1981) Our Useless Fears. Anchors via: Mattera and Zaboski (2025) Rethinking the Subjective Units of Distress Scale, Clinics and Practice 15(7):123. https://www.mdpi.com/2039-7283/15/7/123 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC12293913/
- Benjamin C.L. et al. (2010) Patterns and predictors of subjective units of distress in anxious youth. Behav Cogn Psychother (not read).
- Roth A.J. et al. (1998) Rapid screening for psychologic distress in men with prostate carcinoma. Cancer 82:1904-1908. NCCN Distress Thermometer: https://www.nccn.org/docs/default-source/patient-resources/nccn_distress_thermometer.pdf ; cut-off discussion: https://ons.org/onf/44/3/distress-thermometer-cutoff-points-and-clinical-use
- Ma X. et al. (2014) The diagnostic role of a short screening tool, the distress thermometer: a meta-analysis. Support Care Cancer 22:1741-1755. https://link.springer.com/doi/10.1007/s00520-014-2143-1
- Mitchell A.J. et al. (2010) Emotion Thermometers parts I and II, Psycho-Oncology 19(2):125-133, 134-140. Developer site: https://psycho-oncology.info/ET.htm
- Kessler R.C. et al. (2003) Screening for serious mental illness in the general population. Arch Gen Psychiatry 60(2):184-189. https://www.hcp.med.harvard.edu/ncs/k6_scales.php ; ABS K10 groupings: https://www.abs.gov.au/ausstats/abs@.nsf/lookup/4817.0.55.001Chapter92007-08 ; Andrews G., Slade T. (2001) Aust N Z J Public Health 25:494-497.
- Cohen S., Kamarck T., Mermelstein R. (1983) A global measure of perceived stress. J Health Soc Behav 24:385-396. FAQ: https://www.cmu.edu/dietrich/psychology/stress-immunity-disease-lab/scales
- Guy W. (1976) ECDEU Assessment Manual. Busner J., Targum S.D. (2007) The Clinical Global Impressions Scale. Psychiatry (Edgmont) 4(7):28-37. https://pmc.ncbi.nlm.nih.gov/articles/PMC2880930
- American Psychiatric Association (2013) DSM-5 (removal of GAF).
- Brunet A. et al. (2001) The Peritraumatic Distress Inventory. Am J Psychiatry 158:1480-1485. Guardia D. et al. (2013) cut-off: https://www.psychiatrist.com/pcc/prediction-trauma-related-disorders-proposed-cutoff ; INSPQ sheet: https://www.inspq.qc.ca/en/post-disaster-mental-health-impacts-surveillance-toolkit/standardized-measurement-instruments/information-sheets-standardized-measurement-instruments-recommended/immediate-impact-trauma

Crisis lines and GBV risk
- Bengelsdorf H. et al. (1984) A crisis triage rating scale. J Nerv Ment Dis 172(7):424-430. https://www.mcgill.ca/mappro/node/774 ; Mandarin validation: https://www.mdpi.com/1660-4601/18/24/13392
- Joiner T. et al. (2007) Establishing standards for the assessment of suicide risk among callers to the National Suicide Prevention Lifeline. SLTB 37(3):353-365. https://988lifeline.org/wp-content/uploads/2016/09/Joiner-et-al-2007.pdf
- 988 Suicide and Crisis Lifeline Suicide Safety Policy (2024). https://988lifeline.org/wp-content/uploads/2024/09/988-Suicide-and-Crisis-Lifeline-Suicide-Safety-Policy-2024.pdf
- Drapeau C.W. (2024) What happens when people are actively suicidal? Vibrant Emotional Health. https://www.vibrant.org/wp-content/uploads/2024/07/Imminent-Risk-Data-White-Paper-Final-Version.pdf
- Kalafat J., Gould M.S., Munfakh J.L., Kleinman M. (2007) An evaluation of crisis hotline outcomes. Part 1. SLTB 37(3):322-337. doi:10.1521/suli.2007.37.3.322 https://pubmed.ncbi.nlm.nih.gov/17579544/
- Gould M.S., Kalafat J., Munfakh J.L., Kleinman M. (2007) Part 2: Suicidal callers. SLTB 37(3):338-352. doi:10.1521/suli.2007.37.3.338 https://pubmed.ncbi.nlm.nih.gov/17579545/
- Mishara B.L. et al. (2007) Which helper behaviors and intervention styles are related to better short-term outcomes in telephone crisis intervention? SLTB 37(3):308-321. doi:10.1521/suli.2007.37.3.308 https://pubmed.ncbi.nlm.nih.gov/17579543/
- Gould M.S. et al. review of crisis line research: https://pmc.ncbi.nlm.nih.gov/articles/PMC3838495
- Cape Cod Samaritans crisis line description: https://capesamaritans.org/crisis-lines/
- SafeLives DASH risk checklist and guidance: https://safelives.org.uk/resources-for-professionals/dash-resources/ ; https://safelives.org.uk/wp-content/uploads/Dash-risk-checklist-for-Idvas.pdf ; MARAC referral example: https://www.bcpcouncil.gov.uk/Communities/Crime-and-disorder/MARAC-Multi-Agency-Risk-Assessment-Conference/Risk-assessment-and-how-to-refer-to-the-MARAC.aspx
- Campbell J.C., Webster D.W., Glass N. (2009) The Danger Assessment: validation of a lethality risk assessment instrument for intimate partner femicide. J Interpers Violence 24(4):653-674. Scoring: https://www.dangerassessment.org/uploads/DA_NewScoring_2019.pdf ; https://ok.gov/dac/documents/11.%20Danger%20Assessment.pdf
- Bennett L. et al. (2004) Effectiveness of hotline, advocacy, counseling and shelter services for victims of domestic violence. J Interpers Violence 19(7):815-829. doi:10.1177/0886260504265687
- NICE NG225 (2022) Self-harm: assessment, management and preventing recurrence. https://www.nice.org.uk/guidance/ng225 ; NHS England, Staying safe from suicide: https://www.england.nhs.uk/long-read/staying-safe-from-suicide/
- Large M. et al. (2016) Meta-analysis of longitudinal cohort studies of suicide risk assessment among psychiatric patients. PLoS One. https://pmc.ncbi.nlm.nih.gov/articles/PMC4902221

Peak-end and emotion duration
- Kahneman D., Fredrickson B.L., Schreiber C.A., Redelmeier D.A. (1993) When more pain is preferred to less. Psychol Sci 4(6):401-405. https://mrbartonmaths.com/resourcesnew/8.%20Research/Cognitive%20Psychology/When%20more%20pain%20is%20preferred%20to%20less.pdf
- Fredrickson B.L., Kahneman D. (1993) Duration neglect in retrospective evaluations of affective episodes. JPSP 65:45-55. https://bear.warrington.ufl.edu/brenner/mar7588/Papers/fredr-kahneman-jpsp1993.pdf
- Fredrickson B.L. (2000) Extracting meaning from past affective experiences. Cognition and Emotion 14:577-606. doi:10.1080/026999300402808
- Redelmeier D.A., Kahneman D. (1996) Patients' memories of painful medical treatments. Pain 66:3-8.
- Redelmeier D.A., Katz J., Kahneman D. (2003) Memories of colonoscopy: a randomized trial. Pain 104:187-194. https://pubmed.ncbi.nlm.nih.gov/12855328/
- Alaybek B. et al. (2022) All's well that ends (and peaks) well? A meta-analysis of the peak-end rule and duration neglect. OBHDP 170:104149. https://ideas.repec.org/a/eee/jobhdp/v170y2022ics0749597822000334.html
- Miron-Shatz T. (2009) Evaluating multiepisode events: boundary conditions for the peak-end rule. Emotion 9:206-213. doi:10.1037/a0015295
- Verduyn P. et al. (2009) Predicting the duration of emotional experience: two experience sampling studies. Emotion 9:83-91. doi:10.1037/a0014610
- Verduyn P., Lavrijsen S. (2015) Which emotions last longest and why. Motivation and Emotion 39:119-127. https://ppw.kuleuven.be/okp/_pdf/Verduyn2015WELLA.pdf
- Ekman P. (1992) An argument for basic emotions. Cognition and Emotion 6:169-200. https://sanlab.psych.ucla.edu/wp-content/uploads/sites/31/2016/03/Ekman-1992-An-argument-for-basic-emotions.pdf
- Vingerhoets crying survey (press summary): https://www.sbs.com.au/news/why-do-women-cry-more-than-men

Vocal and behavioural markers
- France D.J. et al. (2000) Acoustical properties of speech as indicators of depression and suicidal risk. IEEE TBME 47(7):829-837.
- Cummins N. et al. (2015) A review of depression and suicide risk assessment using speech analysis. Speech Communication 71:10-49. doi:10.1016/j.specom.2015.03.004 https://opus.bibliothek.uni-augsburg.de/opus4/frontdoor/index/index/docId/66429
- Scherer S., Stratou G., Gratch J., Morency L.-P. (2013) Investigating voice quality as a speaker-independent indicator of depression and PTSD. Interspeech 2013. https://researchr.org/publication/SchererSGM13/bibtex
- Laukka P. et al. (2008) In a nervous voice. J Nonverbal Behav 32(4):195-214. https://link.springer.com/doi/10.1007/s10919-008-0055-9
- Detection of suicide risk using vocal characteristics: systematic review (2022), JMIR Biomed Eng. https://pubmed.ncbi.nlm.nih.gov/38875684/
- Acoustic and machine learning methods for speech-based suicide risk assessment: a systematic review (2025). https://arxiv.org/abs/2505.18195
- Möller A., Söndergaard H.P., Helström L. (2017) Tonic immobility during sexual assault. Acta Obstet Gynecol Scand. doi:10.1111/aogs.13174 https://kvinfo.dk/wp-content/uploads/2020/05/Tonic-immobility-during-sexual-assault.pdf
- Griffin M.G., Resick P.A., Mechanic M.B. (1997) Objective assessment of peritraumatic dissociation. Am J Psychiatry 154:1081-1088. https://ajp.psychiatryonline.org/doi/10.1176/ajp.154.8.1081

Ethics and regulation
- Kaiser Permanente research team (2022) Ethical framework for suicide risk prediction models (stakeholder study). https://pmc.ncbi.nlm.nih.gov/articles/PMC9665102
- Hastings Center: Ethical considerations for using AI to predict suicide risk. https://www.thehastingscenter.org/ethical-considerations-for-using-ai-to-predict-suicide-risk
- Protecting life while preserving liberty: ethical recommendations for suicide prevention with AI (2018). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6287030/
- EU AI Act Article 5(1)(f) and Recital 44: https://artificialintelligenceact.eu/recital/44/ ; Future of Privacy Forum analysis: https://fpf.org/blog/red-lines-under-eu-ai-act-unpacking-the-prohibition-of-emotion-recognition-in-the-workplace-and-education-institutions/ ; CMS summary of Commission guidelines: https://cms.law/en/mkd/legal-updates/eu-commission-issues-guidelines-on-prohibited-ai-practices-part-ii
