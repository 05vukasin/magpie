//! The two rule bases: [`deviation`] (the default) and [`legacy`].

/// The default rule base, on signal-processing deviations from the speaker's own baseline.
///
/// Every input is relative to the same speaker earlier in the call (robust median and spread,
/// see the research notes on arousal and stress), measured in the telephone band (300 to
/// 3400 Hz). Inputs that a front end cannot provide stay `None` and their rules are skipped.
///
/// The thresholds started as first guesses from the literature summaries in the research
/// notes. Round 9 calibrated part of them on clean acted data that allows commercial use
/// (CREMA-D and Emo-DB, FIT speakers only; see docs/calibration.md): the widening side of the
/// pitch range terms is twice as wide, the pause-share terms half as wide, and rule D10 weighs
/// 0.2. Every other value is still the first guess. All of them stay provisional until rated
/// calls exist.
///
/// * Pitch: about 3 semitones is the smallest change listeners treat as meaningful ('t Hart);
///   under 1.5 st counts as unchanged. Shouting raises pitch by about +9 to +16 st on average
///   (Raitio), and +4 st is the proposed shouting threshold.
/// * Spectral tilt (phone-band alpha ratio, `10 log10(E 1000-3400 Hz / E 300-1000 Hz)`, so it
///   is also the high-frequency energy deviation): shouting flattens it by about +3 dB;
///   whispering also raises it (no voiced low harmonics).
/// * Loudness is weak evidence: phone gain control (AGC) flattens it, so its rules carry low
///   weights. About 8 dB under the usual level counts as hushed.
/// * Restricted speech (whisper, hushed, halting) feeds `constrained`, and the base keeps it out
///   of calm ([`RuleBase::constrained_floor`](crate::fuzzy::RuleBase::constrained_floor) = 1).
pub mod deviation {
    use crate::fuzzy::{
        Engine, HIGH, INF, LOW, MEDIUM, Mf, NORMAL, Rule, RuleBase, STRESS_TERMS, Var, VarDef, YES,
        trap, tri,
    };

    /// Pitch, semitones above (+) or below (-) the speaker's baseline median.
    pub const PITCH_DEV: Var = Var(0);
    /// The same pitch deviation, on a scale for the shouting range (fed from the same input).
    pub const PITCH_LARGE: Var = Var(1);
    /// Pitch range (p90 - p10 in semitones) as a robust z against the baseline.
    pub const PITCH_RANGE_DEV: Var = Var(2);
    /// Spectral tilt (phone-band alpha ratio) minus baseline, dB; + is flatter (more highs).
    pub const TILT_DEV: Var = Var(3);
    /// Loudness minus the speaker's median voiced level, dB (weak: AGC).
    pub const LOUDNESS_DEV: Var = Var(4);
    /// Articulation rate as a robust z against the baseline.
    pub const RATE_DEV: Var = Var(5);
    /// Pause ratio minus the baseline pause ratio (shares, so -1 to 1).
    pub const PAUSE_RATIO_DEV: Var = Var(6);
    /// Voicing: share of voiced frames (or mean voicing confidence) in the speech, 0 to 1.
    pub const VOICING: Var = Var(7);
    /// HNR or cepstral peak prominence minus baseline, dB; - is rougher or breathier.
    pub const HNR_DEV: Var = Var(8);
    /// Speech-like 2 to 8 Hz envelope modulation (syllables present), 0 to 1.
    pub const SPEECH_MOD: Var = Var(9);
    /// Probability of crying, 0 to 1.
    pub const CRY: Var = Var(10);
    /// Probability of screaming, 0 to 1.
    pub const SCREAM: Var = Var(11);
    /// Probability of shouting, 0 to 1.
    pub const SHOUT: Var = Var(12);
    /// Number of input slots.
    pub const N_VARS: usize = 13;

    /// Event probability: no below 0.3, yes from 0.6 (as the reference's crying input).
    const EVENT: [Mf; 3] = [
        trap(-INF, -INF, 0.30, 0.60),
        Mf::Zero,
        trap(0.30, 0.60, INF, INF),
    ];

    /// The input variables (first-guess thresholds, see the module docs).
    pub static VARS: [VarDef; N_VARS] = [
        VarDef {
            name: "pitch_dev_st",
            // unchanged within about 1.5 st; 3 st is the meaningful change ('t Hart)
            terms: [
                trap(-INF, -INF, -3.0, -1.5),
                trap(-2.5, -1.0, 1.0, 2.5),
                trap(1.5, 3.0, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "pitch_dev_st (shouting range)",
            // shouting: > +4 st proposed, +9 to +16 st on average (Raitio)
            terms: [
                trap(-INF, -INF, 4.0, 9.0),
                Mf::Zero,
                trap(4.0, 9.0, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "pitch_range_dev",
            // a widening marks high arousal, narrow for fear and sadness; the widening side was
            // calibrated (round 9): high from z 1 to 3 (first guess 0.5 to 1.5)
            terms: [
                trap(-INF, -INF, -1.5, -0.5),
                trap(-1.0, 0.0, 0.0, 2.0),
                trap(1.0, 3.0, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "tilt_dev_db",
            // shouting flattens the tilt by more than about +3 dB (Lienard: +2 dB per 10 dB)
            terms: [
                trap(-INF, -INF, -3.0, -1.0),
                tri(-2.0, 0.0, 2.0),
                trap(1.0, 3.0, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "loudness_dev_db",
            // hushed: 8 dB or more under the usual voiced level; weak because of AGC
            terms: [
                trap(-INF, -INF, -8.0, -4.0),
                tri(-5.0, 0.0, 5.0),
                trap(3.0, 8.0, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "rate_dev_z",
            // faster from z >= 1, slower (withdrawn) from z <= -1
            terms: [
                trap(-INF, -INF, -1.0, -0.5),
                tri(-1.0, 0.0, 1.0),
                trap(0.5, 1.0, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "pause_ratio_dev",
            // many more pauses; calibrated (round 9): +0.075 to +0.175 of the window more than
            // usual (first guess +0.15 to +0.35)
            terms: [
                trap(-INF, -INF, 0.025, 0.075),
                Mf::Zero,
                trap(0.075, 0.175, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "voicing",
            // whisper: voicing very low for most frames
            terms: [
                trap(-INF, -INF, 0.20, 0.40),
                tri(0.30, 0.50, 0.70),
                trap(0.50, 0.70, INF, INF),
            ],
            direction: 0,
        },
        VarDef {
            name: "hnr_dev_db",
            // a strong drop hands shouting over to screaming or breaking voice
            terms: [
                trap(-INF, -INF, -6.0, -3.0),
                tri(-4.0, 0.0, 4.0),
                trap(2.0, 5.0, INF, INF),
            ],
            direction: -1,
        },
        VarDef {
            name: "speech_mod",
            // syllabic modulation separates whisper from stationary noise
            terms: [
                trap(-INF, -INF, 0.20, 0.40),
                Mf::Zero,
                trap(0.30, 0.60, INF, INF),
            ],
            direction: 0,
        },
        VarDef {
            name: "cry",
            terms: EVENT,
            direction: 1,
        },
        VarDef {
            name: "scream",
            terms: EVENT,
            direction: 1,
        },
        VarDef {
            name: "shout",
            terms: EVENT,
            direction: 1,
        },
    ];

    /// The rules.
    pub static RULES: [Rule<'static>; 19] = [
        crate::rule!("D1", "pitch well above the speaker's usual and a flatter spectrum",
            and(PITCH_DEV.is(HIGH), TILT_DEV.is(HIGH)) => stress.is(HIGH)),
        crate::rule!("D2", "pitch well above the speaker's usual with a wider pitch range",
            and(PITCH_DEV.is(HIGH), PITCH_RANGE_DEV.is(HIGH)) => stress.is(HIGH)),
        crate::rule!("D3", "pitch in the shouting range",
            PITCH_LARGE.is(HIGH) => stress.is(HIGH), weight = 0.8),
        crate::rule!("D4", "crying detected", CRY.is(YES) => stress.is(HIGH)),
        crate::rule!("D5", "screaming detected", SCREAM.is(YES) => stress.is(HIGH)),
        crate::rule!("D6", "shouting detected", SHOUT.is(YES) => stress.is(HIGH)),
        crate::rule!("D7", "fear-like: pitch up, narrow pitch range, speaking faster",
            and(PITCH_DEV.is(HIGH), PITCH_RANGE_DEV.is(LOW), RATE_DEV.is(HIGH))
                => stress.is(HIGH), weight = 0.6),
        crate::rule!("D8", "louder than usual with raised pitch (weak: phone gain control)",
            and(LOUDNESS_DEV.is(HIGH), PITCH_DEV.is(HIGH)) => stress.is(HIGH), weight = 0.5),
        crate::rule!("D9", "pitch above the speaker's usual, below the shouting range",
            and(PITCH_DEV.is(HIGH), not(PITCH_LARGE.is(HIGH))) => stress.is(MEDIUM)),
        crate::rule!("D10", "flatter spectrum while speaking faster",
            and(TILT_DEV.is(HIGH), RATE_DEV.is(HIGH)) => stress.is(MEDIUM), weight = 0.2),
        crate::rule!("D11", "rough or breathy voice with raised pitch",
            and(HNR_DEV.is(LOW), PITCH_DEV.is(HIGH)) => stress.is(MEDIUM)),
        crate::rule!("D12", "withdrawn: lower pitch, slower, narrow range (not calm)",
            and(PITCH_DEV.is(LOW), RATE_DEV.is(LOW), PITCH_RANGE_DEV.is(LOW))
                => stress.is(MEDIUM)),
        crate::rule!("D13", "many more pauses than usual while speaking slower",
            and(PAUSE_RATIO_DEV.is(HIGH), RATE_DEV.is(LOW)) => stress.is(MEDIUM)),
        crate::rule!("D14", "pitch and spectrum near the speaker's usual",
            and(PITCH_DEV.is(NORMAL), TILT_DEV.is(NORMAL)) => stress.is(LOW)),
        crate::rule!("D15", "pitch and speaking rate near the speaker's usual",
            and(PITCH_DEV.is(NORMAL), RATE_DEV.is(NORMAL)) => stress.is(LOW), weight = 0.8),
        crate::rule!("C1", "whisper-like: little voicing with speech-like modulation",
            and(VOICING.is(LOW), SPEECH_MOD.is(HIGH)) => constrained),
        crate::rule!("C2", "whisper-like: little voicing with a brighter spectrum than usual",
            and(VOICING.is(LOW), TILT_DEV.is(HIGH)) => constrained, weight = 0.8),
        crate::rule!("C3", "hushed: much quieter than usual but still speaking",
            and(LOUDNESS_DEV.is(LOW), SPEECH_MOD.is(HIGH)) => constrained, weight = 0.7),
        crate::rule!("C4", "much quieter than usual with many more pauses",
            and(LOUDNESS_DEV.is(LOW), PAUSE_RATIO_DEV.is(HIGH)) => constrained),
    ];

    /// The rule base (restricted speech is never calm: `constrained_floor` = 1).
    pub static BASE: RuleBase<'static> = RuleBase {
        name: "deviation",
        vars: &VARS,
        rules: &RULES,
        stress_terms: STRESS_TERMS,
        constrained_floor: 1.0,
    };

    /// An engine on [`BASE`] with the default settings.
    pub fn engine() -> Engine<'static> {
        Engine::new(BASE)
    }

    /// Named inputs (or their standard deviations, for [`Engine::infer_band`]).
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Inputs {
        /// See [`PITCH_DEV`] (feeds [`PITCH_LARGE`] too).
        pub pitch_dev_st: Option<f32>,
        /// See [`PITCH_RANGE_DEV`].
        pub pitch_range_dev: Option<f32>,
        /// See [`TILT_DEV`].
        pub tilt_dev_db: Option<f32>,
        /// See [`LOUDNESS_DEV`].
        pub loudness_dev_db: Option<f32>,
        /// See [`RATE_DEV`].
        pub rate_dev_z: Option<f32>,
        /// See [`PAUSE_RATIO_DEV`].
        pub pause_ratio_dev: Option<f32>,
        /// See [`VOICING`].
        pub voicing: Option<f32>,
        /// See [`HNR_DEV`].
        pub hnr_dev_db: Option<f32>,
        /// See [`SPEECH_MOD`].
        pub speech_mod: Option<f32>,
        /// See [`CRY`].
        pub cry: Option<f32>,
        /// See [`SCREAM`].
        pub scream: Option<f32>,
        /// See [`SHOUT`].
        pub shout: Option<f32>,
    }

    impl Inputs {
        /// The input slice in variable order.
        pub fn to_array(&self) -> [Option<f32>; N_VARS] {
            [
                self.pitch_dev_st,
                self.pitch_dev_st,
                self.pitch_range_dev,
                self.tilt_dev_db,
                self.loudness_dev_db,
                self.rate_dev_z,
                self.pause_ratio_dev,
                self.voicing,
                self.hnr_dev_db,
                self.speech_mod,
                self.cry,
                self.scream,
                self.shout,
            ]
        }
    }
}

/// A faithful port of the research prototype's rules and memberships, on its original inputs.
///
/// Negative emotion is the summed probability of angry, disgusted, fearful and sad from a
/// categorical emotion model; arousal and valence are 0 to 1 from a dimensional model; the
/// prosodic inputs are shifts from the speaker's median. Rule names, texts, memberships and the
/// fired threshold are the reference's, so its tests give the same numbers here. Restricted
/// speech is only reported (`constrained_floor` = 0), as in the reference.
pub mod legacy {
    use crate::fuzzy::{
        Engine, FAST, HIGH, INF, LOW, MEDIUM, Mf, NEUTRAL, NO, NORMAL, Rule, RuleBase,
        STRESS_TERMS, Var, VarDef, YES, trap, tri,
    };

    /// p(angry) + p(disgusted) + p(fearful) + p(sad).
    pub const NEG_EMOTION: Var = Var(0);
    /// Arousal, 0 to 1.
    pub const AROUSAL: Var = Var(1);
    /// Valence, 0 to 1.
    pub const VALENCE: Var = Var(2);
    /// Pitch, semitones vs the speaker's median.
    pub const PITCH_SHIFT: Var = Var(3);
    /// Loudness, dB vs the speaker's median.
    pub const LOUDNESS_SHIFT: Var = Var(4);
    /// Relative change of syllables per second vs the speaker's median.
    pub const RATE_SHIFT: Var = Var(5);
    /// Share of the window without speech energy.
    pub const PAUSE_RATIO: Var = Var(6);
    /// Probability of crying.
    pub const CRYING: Var = Var(7);
    /// Probability of whispering.
    pub const WHISPER: Var = Var(8);
    /// Number of input slots.
    pub const N_VARS: usize = 9;

    /// The input variables. Directions are the reference's for the uncertainty band.
    pub static VARS: [VarDef; N_VARS] = [
        VarDef {
            name: "neg_emotion",
            terms: [
                trap(-INF, -INF, 0.15, 0.30),
                tri(0.20, 0.40, 0.60),
                trap(0.45, 0.65, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "arousal",
            terms: [
                trap(-INF, -INF, 0.30, 0.40),
                tri(0.30, 0.45, 0.60),
                trap(0.50, 0.65, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "valence",
            terms: [
                trap(-INF, -INF, 0.30, 0.42),
                tri(0.35, 0.50, 0.65),
                trap(0.58, 0.70, INF, INF),
            ],
            direction: -1,
        },
        VarDef {
            name: "pitch_shift",
            terms: [
                trap(-INF, -INF, -2.0, 0.0),
                tri(-1.5, 0.0, 1.5),
                trap(1.0, 3.0, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "loudness_shift",
            terms: [
                trap(-INF, -INF, -6.0, -3.0),
                tri(-4.0, 0.0, 4.0),
                trap(3.0, 6.0, INF, INF),
            ],
            direction: 1,
        },
        VarDef {
            name: "rate_shift",
            terms: [
                trap(-INF, -INF, -0.30, -0.15),
                tri(-0.20, 0.0, 0.20),
                trap(0.15, 0.30, INF, INF),
            ],
            direction: 0,
        },
        VarDef {
            name: "pause_ratio",
            terms: [
                trap(-INF, -INF, 0.20, 0.35),
                Mf::Zero,
                trap(0.40, 0.60, INF, INF),
            ],
            direction: 0,
        },
        VarDef {
            name: "crying",
            terms: [
                trap(-INF, -INF, 0.30, 0.60),
                Mf::Zero,
                trap(0.30, 0.60, INF, INF),
            ],
            direction: 0,
        },
        VarDef {
            name: "whisper",
            terms: [
                trap(-INF, -INF, 0.40, 0.60),
                Mf::Zero,
                trap(0.50, 0.70, INF, INF),
            ],
            direction: 0,
        },
    ];

    /// The rules, in the reference's order.
    pub static RULES: [Rule<'static>; 15] = [
        crate::rule!("R1", "negative emotion and high arousal",
            and(NEG_EMOTION.is(HIGH), AROUSAL.is(HIGH)) => stress.is(HIGH)),
        crate::rule!("R2", "crying detected", CRYING.is(YES) => stress.is(HIGH)),
        crate::rule!("R3", "pitch and loudness both well above the speaker's usual",
            and(PITCH_SHIFT.is(HIGH), LOUDNESS_SHIFT.is(HIGH)) => stress.is(HIGH)),
        crate::rule!("R4", "strongly negative emotion with negative tone",
            and(NEG_EMOTION.is(HIGH), VALENCE.is(LOW)) => stress.is(HIGH)),
        crate::rule!("R5", "agitated and negative (fear or anger quadrant)",
            and(AROUSAL.is(HIGH), VALENCE.is(LOW)) => stress.is(HIGH)),
        crate::rule!("R6", "some negative emotion", NEG_EMOTION.is(MEDIUM) => stress.is(MEDIUM)),
        crate::rule!("R7", "moderate arousal with negative tone",
            and(AROUSAL.is(MEDIUM), VALENCE.is(LOW)) => stress.is(MEDIUM)),
        crate::rule!("R8", "pitch above the speaker's usual",
            PITCH_SHIFT.is(HIGH) => stress.is(MEDIUM)),
        crate::rule!("R9", "low energy and negative tone (withdrawn, sad: not calm)",
            and(AROUSAL.is(LOW), VALENCE.is(LOW)) => stress.is(MEDIUM)),
        crate::rule!("R10", "many pauses with negative emotion",
            or(and(PAUSE_RATIO.is(HIGH), NEG_EMOTION.is(MEDIUM)),
               and(PAUSE_RATIO.is(HIGH), NEG_EMOTION.is(HIGH))) => stress.is(MEDIUM)),
        crate::rule!("R11", "speaking faster with raised pitch",
            and(RATE_SHIFT.is(FAST), PITCH_SHIFT.is(HIGH)) => stress.is(MEDIUM)),
        crate::rule!("R12", "no negative emotion, neutral or positive tone, no crying",
            or(and(NEG_EMOTION.is(LOW), VALENCE.is(NEUTRAL), CRYING.is(NO)),
               and(NEG_EMOTION.is(LOW), VALENCE.is(HIGH), CRYING.is(NO))) => stress.is(LOW)),
        crate::rule!("R13", "no negative emotion, low arousal, usual pitch",
            and(NEG_EMOTION.is(LOW), AROUSAL.is(LOW), PITCH_SHIFT.is(NORMAL)) => stress.is(LOW)),
        crate::rule!("C1", "whispering", WHISPER.is(HIGH) => constrained),
        crate::rule!("C2", "much quieter than usual with many pauses",
            and(LOUDNESS_SHIFT.is(LOW), PAUSE_RATIO.is(HIGH)) => constrained),
    ];

    /// The rule base.
    pub static BASE: RuleBase<'static> = RuleBase {
        name: "legacy",
        vars: &VARS,
        rules: &RULES,
        stress_terms: STRESS_TERMS,
        constrained_floor: 0.0,
    };

    /// An engine on [`BASE`] with the default settings.
    pub fn engine() -> Engine<'static> {
        Engine::new(BASE)
    }

    /// Named inputs (or their standard deviations, for [`Engine::infer_band`]).
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Inputs {
        /// See [`NEG_EMOTION`].
        pub neg_emotion: Option<f32>,
        /// See [`AROUSAL`].
        pub arousal: Option<f32>,
        /// See [`VALENCE`].
        pub valence: Option<f32>,
        /// See [`PITCH_SHIFT`].
        pub pitch_shift: Option<f32>,
        /// See [`LOUDNESS_SHIFT`].
        pub loudness_shift: Option<f32>,
        /// See [`RATE_SHIFT`].
        pub rate_shift: Option<f32>,
        /// See [`PAUSE_RATIO`].
        pub pause_ratio: Option<f32>,
        /// See [`CRYING`].
        pub crying: Option<f32>,
        /// See [`WHISPER`].
        pub whisper: Option<f32>,
    }

    impl Inputs {
        /// The input slice in variable order.
        pub fn to_array(&self) -> [Option<f32>; N_VARS] {
            [
                self.neg_emotion,
                self.arousal,
                self.valence,
                self.pitch_shift,
                self.loudness_shift,
                self.rate_shift,
                self.pause_ratio,
                self.crying,
                self.whisper,
            ]
        }
    }
}
