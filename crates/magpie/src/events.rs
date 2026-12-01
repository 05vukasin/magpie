//! Vocal events: crying, laughing, shouting, screaming, and possibly restricted speech.
//!
//! Every score is 0 to 1, relative to the speaker's own baseline, with persistence applied
//! (see `research/`). The detectors are deterministic: piecewise linear memberships of the
//! frame cues, combined with `min` (AND) and `max` (OR), then smoothed and held over time.
//! Memory is fixed (under 2 KB per speaker) and nothing is allocated per frame.
//!
//! [`EventDetector::push`] uses the frame cues only: shouting, restricted speech and screaming.
//! [`EventDetector::push_with`] also takes the envelope modulation cues of the same hop
//! ([`ModFeatures`]); they add roughness to screaming and drive the crying and laughing
//! detectors, which stay at exactly 0 without them.
//!
//! # Shouting
//!
//! Per voiced frame, after the speaker's baseline is warm:
//!
//! - **pitch**: f0 above the baseline median, from [`EventConfig::shout_f0_lo_st`] (0) to
//!   [`EventConfig::shout_f0_hi_st`] (1); shouts measure +9 to +16 st (research/shouting.md).
//! - **spectral balance**: the alpha ratio (low band over high band, it FALLS with vocal
//!   effort) below its baseline, OR both the Hammarberg index below its baseline and the share
//!   of energy above 2 kHz above its running mean.
//! - **periodic**: the frame is voiced, its voicing probability is high and its CPPS has not
//!   collapsed relative to the baseline (a collapse points to screaming, not shouting).
//!
//! `core = min(pitch, spectral, periodic)`. Level above the baseline is supporting evidence
//! only, because phone AGC removes most of it: `raw = core * (0.85 + 0.15 * level)`.
//!
//! # Possibly restricted speech (whisper, hushed voice)
//!
//! Per frame that still looks like speech (not a pause, above [`EventConfig::restricted_floor_db`]):
//! unvoiced (low voicing probability, no CPPS), flat-ish spectrum, and, once the baseline is
//! warm, a level below the speaker's voiced median. The frame memberships are summed over the
//! last 3 s; the score passes 0.5 only when more than [`EventConfig::restricted_hold_ms`] (2 s)
//! of whisper-like frames sit inside that window (Carlin et al. 2006 used 2.5 s). Before the
//! baseline is warm a weaker absolute version runs without the level cue, each frame capped at
//! [`EventConfig::restricted_cold_cap`], so it needs about 2.7 s of 3 s to pass 0.5 and never
//! goes above about 0.63. Pause frames never count: silence is not restricted speech.
//!
//! **Whisper cue** (fuzzy OR with the frame membership above): phone AGC or loudness
//! normalisation removes the quiet cue, and whispered frames often keep a voicing probability
//! of 0.3 to 0.6 and a spectrum that is not flat, so the cues above miss level whisper. After
//! Carlin et al. (2006: energy ratio above 2.5 kHz over below 1 kHz, plus the periodicity of
//! the LPC residual), on every frame that looks like speech, voiced or not:
//! `min(aperiodic, bright)` with aperiodic the drop of the frame's CPPS
//! ([`EventInput::cpps_all`], a periodicity measure of the spectrally whitened signal, like the
//! LPC residual) under the speaker's running CPPS of voiced frames, from
//! [`EventConfig::whisper_cpps_drop_lo_db`] (2 dB) to [`EventConfig::whisper_cpps_drop_hi_db`]
//! (4 dB), and bright the rise of the energy ratio ([`EventInput::er`], 2.5 to 3.4 kHz over
//! 0.3 to 1 kHz) over the speaker's running ratio, from
//! [`EventConfig::whisper_er_rise_lo_db`] (5 dB) to [`EventConfig::whisper_er_rise_hi_db`]
//! (15 dB). Both references need 1 s of voiced frames; before that the cue is 0 (on cold-start
//! clips its absolute form found whisper no better than it found speech and breathing). An
//! unvoiced consonant is aperiodic and bright too: only the 2 s in 3 s persistence separates
//! them. Breathy voice keeps most of its periodicity.
//!
//! # Screaming (first, conservative version)
//!
//! Per frame: very high pitch on this frame's own f0: more than +12 st over the baseline
//! once the f0 baseline reports, or above about 450 Hz absolute only while there is no
//! baseline yet (no paper gives an absolute scream f0, research/screaming.md, and raised
//! female speech reaches it); AND irregular phonation (voicing barely periodic, CPPS
//! collapsed relative to the baseline, a jump of flatness or high-band share over their
//! running means, or roughness) on
//! a frame that still carries some periodic energy (an unvoiced consonant is not a loss of
//! periodicity while phonating); AND not quiet relative to the baseline. Misses are preferred
//! to false alarms.
//!
//! **Roughness** (30 to 150 Hz envelope modulation, Arnal et al. 2015), when [`ModFeatures`]
//! are given: broadband noise already reads about 0.4, so the cue is the rise of
//! [`ModFeatures::roughness`] over the speaker's running roughness level (learned only from
//! voiced frames with no event), from [`EventConfig::scream_rough_lo`] (0) to
//! [`EventConfig::scream_rough_hi`] (1), on frames with some periodic energy. Roughness
//! explained by a steady f0 is removed by the analyzer. It counts as one more form of
//! irregular phonation, so it never fires a scream without the pitch and level conditions.
//!
//! # Laughing
//!
//! Laughter is reported as an event only; it is never read as positive affect. Per frame
//! (research/laughing.md):
//!
//! - **rhythm**: a syllabic peak [`ModFeatures::syll_hz`] inside [`EventConfig::laugh_hz_lo`]
//!   to [`EventConfig::laugh_hz_hi`] (3 to 8 Hz);
//! - **strength**: [`ModFeatures::syll_strength`] high (0.55 gives 0.5);
//! - **regular**: [`ModFeatures::syll_regularity`] (a coefficient of variation, lower is
//!   more regular) low (fitted: 1 up to 0.3, 0 from 0.55; laughs in the clean clips are less
//!   metronomic than the 0.25 proposed in research); it exists only with at least three
//!   syllables;
//! - **voice**: the share of breathy or unvoiced (but not silent) frames over the last 300 ms
//!   (aspiration phases, 0.15 gives 0.5), OR, weighted 0.8, f0 raised over the baseline.
//!
//! `frame = min(rhythm, strength, regular, voice)`, then a fast smoother. A bout is the time
//! the smoothed value spends above 0.5, with gaps shorter than [`EventConfig::laugh_merge_ms`]
//! merged; the event starts once the bout lasts [`EventConfig::laugh_min_bout_ms`] and at
//! least [`EventConfig::laugh_min_syllables`] syllable periods, and ends after
//! [`EventConfig::laugh_exit_ms`] below 0.5. Outside an event the score stays at or below 0.5.
//!
//! # Crying
//!
//! Per frame (research/crying.md; thresholds fitted on clean-licence clips, see
//! docs/calibration.md):
//!
//! - **sob pattern**: bursts paced by breathing, [`ModFeatures::breath_hz`] present (0.3 to
//!   1.5 Hz) with [`ModFeatures::breath_strength`] decent, AND at least
//!   [`EventConfig::cry_min_bursts`] bursts of about 300 ms or more in the last 4 s; held
//!   (rising within 100 ms, decaying with [`EventConfig::cry_sob_release_ms`]) so that the
//!   bursts and the voice cues need not fall on the same frames;
//! - **pitch**: f0 raised (a 500 ms running mean over voiced frames) over a reference that is
//!   the speaker's baseline median, or, when that baseline is itself high, the median of the
//!   nearer population pitch prior ([`crate::baseline::PitchPrior`]) plus
//!   [`EventConfig::cry_prior_st`]: a caller who cries from the first word has a baseline taken
//!   from the crying voice and would show no rise over it. The rise counts only while f0 is
//!   also high for the population ([`EventConfig::cry_abs_lo_st`] to
//!   [`EventConfig::cry_abs_hi_st`] over the prior median): a rise inside the usual range of
//!   speech (emphasis, a question) is not crying pitch. Frame-to-frame f0 instability (a
//!   jitter-like cue) is not used: jitter and shimmer do not survive phone codecs
//!   (research/telephone-robustness.md), jitter falls rather than rises under stress (Kappen
//!   et al. 2024), and the former "unstable" branch changed no score on the clean or the phone
//!   evaluation sets;
//! - **aperiodic**: lower periodicity while voiced (low voicing probability or CPPS collapsed
//!   relative to the baseline), as a 300 ms running mean over voiced frames;
//! - **inhale**: the share of noisy, unvoiced, quieter frames over about 2 s (inhalations
//!   between bursts).
//!
//! `fused = min(sob, max(min(pitch, aperiodic), w * pitch, 0.7 * min(inhale, max(pitch,
//! aperiodic))))` with `w` = [`EventConfig::cry_pitch_weight`] (0 by default).
//! A syllabic peak near 4 to 6 Hz with some strength moves evidence from crying to laughing,
//! and a flattened spectrum at a raised level moves it to shouting: `fused` is capped by
//! `1 - laugh_like` and `1 - shout_like`. The event starts when `fused` has been above
//! [`EventConfig::cry_enter`] for [`EventConfig::cry_enter_ms`] (2 s) of the last 3 s and ends
//! after [`EventConfig::cry_exit_ms`] (3 s) below [`EventConfig::cry_exit`], lasting at least
//! [`EventConfig::cry_min_ms`]; speech inside an event does not break it. Before the event
//! the score grows with that time and stays at or below 0.5.
//!
//! # Persistence
//!
//! Shouting and screaming: each frame score goes through an attack/release smoother; the
//! reported value cannot exceed 0.5 until the smoothed value has stayed above 0.5 for the hold
//! time (300 ms for shouting, 150 ms for screaming). A scream also needs its frame score above
//! [`EventConfig::scream_enter`] (0.65) for [`EventConfig::scream_enter_ms`] (300 ms) of the
//! last 500 ms (research/screaming.md), since the hold counts the smoothed value, whose
//! release carries a single spike above 0.5 for about 200 ms. Laughing and crying use the bout and
//! window rules above; inside an event their score is `0.5 + 0.5 * smoothed` (at least 0.55).

use crate::baseline::{PitchPrior, SpeakerBaseline};
use crate::frame::FrameFeatures;
use crate::modulation::ModFeatures;

/// Duration of one frame (the front-end hop), ms.
const HOP_MS: f32 = 10.0;
/// Frames in the restricted-speech window (3 s).
const RESTRICTED_WINDOW: usize = 300;
/// [`RESTRICTED_WINDOW`] as a `u32`.
const RESTRICTED_WINDOW_U32: u32 = 300;
/// Time constant of the running means of flatness and high-band share, ms.
const SPECTRUM_MEAN_MS: f32 = 5000.0;
/// Voiced frames needed before those running means are used.
const SPECTRUM_MEAN_READY: u32 = 100;
/// Frame scores below this count as "no event" when updating the running means.
const QUIET_CORE: f32 = 0.2;
/// Frames in the scream persistence window (500 ms, research/screaming.md).
const SCREAM_WINDOW: usize = 50;
/// [`SCREAM_WINDOW`] as a `u32`.
const SCREAM_WINDOW_U32: u32 = 50;
/// Frames in the crying window (3 s).
const CRY_WINDOW: usize = 300;
/// [`CRY_WINDOW`] as a `u32`.
const CRY_WINDOW_U32: u32 = 300;
/// Frames in the window of breathy or unvoiced frames used by laughing (300 ms).
const BREATHY_WINDOW: usize = 30;
/// [`BREATHY_WINDOW`] as a `u32`.
const BREATHY_WINDOW_U32: u32 = 30;
/// Time constant of the f0 rise tracker, ms.
const F0_TRACK_MS: f32 = 500.0;
/// Time constant of the periodicity tracker, ms.
const APERIODIC_TRACK_MS: f32 = 300.0;
/// Time constant of the inhalation share, ms.
const INHALE_TRACK_MS: f32 = 2000.0;
/// Attack time constant of the held sob pattern, ms.
const SOB_ATTACK_MS: f32 = 100.0;
/// Laughing and crying scores inside an event never go below this.
const EVENT_FLOOR: f32 = 0.55;
/// Number of entries of [`EventDetector::last_reasons`].
pub const REASONS: usize = 31;
/// Names of the entries of [`EventDetector::last_reasons`], in order.
pub const REASON_NAMES: [&str; REASONS] = [
    "shout.pitch",
    "shout.spectral",
    "shout.periodic",
    "shout.level",
    "shout.frame",
    "restricted.unvoiced",
    "restricted.flat",
    "restricted.quiet",
    "restricted.frame",
    "scream.pitch",
    "scream.irregular",
    "scream.loud",
    "scream.frame",
    "scream.rough",
    "laugh.rhythm",
    "laugh.strength",
    "laugh.regular",
    "laugh.breathy",
    "laugh.pitch",
    "laugh.frame",
    "cry.sob",
    "cry.pitch",
    "cry.aperiodic",
    "cry.inhale",
    "cry.laugh_like",
    "cry.shout_like",
    "cry.frame",
    "cry.window",
    "restricted.aperiodic",
    "restricted.bright",
    "restricted.whisper",
];
/// Index of `scream.rough` in [`REASON_NAMES`].
const R_SCREAM_ROUGH: usize = 13;
/// Index of `laugh.rhythm`; the other laughing entries follow in order.
const R_LAUGH: usize = 14;
/// Index of `cry.sob`; the other crying entries follow in order.
const R_CRY: usize = 20;
/// Index of `restricted.aperiodic`; `restricted.bright` and `restricted.whisper` follow.
const R_WHISPER: usize = 28;

/// Per-frame event scores for one speaker, 0 to 1, after persistence and hysteresis.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EventScores {
    /// Crying or sobbing.
    pub cry: f32,
    /// Laughing (reported as an event, never read as positive affect).
    pub laugh: f32,
    /// Shouting (raised pitch and flatter spectrum relative to the speaker, robust to AGC).
    pub shout: f32,
    /// Screaming (roughness, very high pitch or loss of periodicity).
    pub scream: f32,
    /// Possibly restricted speech: whispering or very hushed voice. Never read as calm.
    pub restricted: f32,
}

/// Everything the detectors read from one frame: the frame cues, the deviations from the
/// speaker's baseline at that frame and the modulation cues of the same hop.
///
/// [`EventDetector::push_with`] builds it from a frame and a baseline
/// ([`EventInput::new`]) and passes it to [`EventDetector::push_input`]; a calibration can
/// record it (`trace`, with the `calib-trace` feature) and replay the detectors on it with
/// other settings. A replay is exact as long as the baseline would have evolved the same way
/// (the engine freezes the baseline while an event is active, so new settings that change the
/// events also change later deviations a little).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "the frame flags as the front end reports them"
)]
pub struct EventInput {
    /// The frame is voiced.
    pub voiced: bool,
    /// The frame is a pause.
    pub pause: bool,
    /// Level, dBFS.
    pub db: f32,
    /// Voicing probability, 0 to 1.
    pub voicing_p: f32,
    /// f0, semitones re 100 Hz.
    pub f0_st: Option<f32>,
    /// Share of energy above 2 kHz.
    pub hf_ratio: f32,
    /// Energy ratio 2.5 to 3.4 kHz over 0.3 to 1 kHz, dB.
    pub er: f32,
    /// Spectral flatness.
    pub flatness: f32,
    /// The frame has a CPPS value.
    pub has_cpps: bool,
    /// CPPS of the frame, voiced or not, dB.
    pub cpps_all: f32,
    /// The speaker's f0 baseline is warm.
    pub warm: bool,
    /// Level minus the baseline median, dB.
    pub level: Option<f32>,
    /// Robust z of the CPPS against the baseline.
    pub cpps_z: Option<f32>,
    /// f0 minus the baseline median, semitones.
    pub f0_dev: Option<f32>,
    /// Alpha ratio minus the baseline median, dB.
    pub alpha_dev: Option<f32>,
    /// Hammarberg index minus the baseline median, dB.
    pub hammarberg_dev: Option<f32>,
    /// Median of the speaker's f0 baseline once warm, semitones.
    pub f0_base: Option<f32>,
    /// Modulation cues of the same hop.
    pub modf: Option<ModFeatures>,
}

impl EventInput {
    /// The input of one frame against the speaker's baseline as it is now.
    #[must_use]
    pub fn new(
        frame: &FrameFeatures,
        modf: Option<&ModFeatures>,
        baseline: &SpeakerBaseline,
    ) -> Self {
        let warm = baseline.is_warm();
        Self {
            voiced: frame.voiced,
            pause: frame.pause,
            db: frame.db,
            voicing_p: frame.voicing_p,
            f0_st: frame.f0_st,
            hf_ratio: frame.hf_ratio,
            er: frame.er,
            flatness: frame.flatness,
            has_cpps: frame.cpps.is_some(),
            cpps_all: frame.cpps_all,
            warm,
            level: baseline.db.diff(frame.db),
            cpps_z: frame.cpps.and_then(|c| baseline.cpps.z(c)),
            f0_dev: frame.f0_st.and_then(|st| baseline.f0_st.diff(st)),
            alpha_dev: baseline.alpha.diff(frame.alpha),
            hammarberg_dev: baseline.hammarberg.diff(frame.hammarberg),
            f0_base: baseline.f0_st.median().filter(|_| baseline.f0_st.is_warm()),
            modf: modf.copied(),
        }
    }
}

/// Recording of the [`EventInput`] of every frame on this thread, for the calibration tooling
/// (`magpie-cli calib events-dump`), which replays the detectors with other settings. Compiled
/// only with the `calib-trace` feature and off until [`trace::start`] is called.
#[cfg(feature = "calib-trace")]
pub mod trace {
    use super::EventInput;
    use std::cell::{Cell, RefCell};

    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static BUF: RefCell<Vec<EventInput>> = const { RefCell::new(Vec::new()) };
    }

    /// Starts recording on this thread (and drops anything recorded before).
    pub fn start() {
        BUF.with(|b| b.borrow_mut().clear());
        ON.with(|on| on.set(true));
    }

    /// Stops recording on this thread and drops what was recorded.
    pub fn stop() {
        ON.with(|on| on.set(false));
        BUF.with(|b| b.borrow_mut().clear());
    }

    /// Takes the inputs recorded since the last call (oldest first).
    pub fn take() -> Vec<EventInput> {
        BUF.with(|b| std::mem::take(&mut *b.borrow_mut()))
    }

    pub(super) fn record(input: &EventInput) {
        if ON.with(Cell::get) {
            BUF.with(|b| b.borrow_mut().push(*input));
        }
    }
}

/// Settings of the event detectors. Pitch values are semitones, levels and ratios dB, times
/// ms; `lo` is where a membership starts to rise from 0 and `hi` where it reaches 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventConfig {
    /// Shout: f0 rise over the baseline median where the pitch membership leaves 0.
    pub shout_f0_lo_st: f32,
    /// Shout: f0 rise where the pitch membership reaches 1.
    pub shout_f0_hi_st: f32,
    /// Shout: alpha drop below the baseline median where the membership leaves 0.
    pub shout_alpha_lo_db: f32,
    /// Shout: alpha drop where the membership reaches 1.
    pub shout_alpha_hi_db: f32,
    /// Shout: Hammarberg drop below the baseline median where the membership leaves 0.
    pub shout_hammarberg_lo_db: f32,
    /// Shout: Hammarberg drop where the membership reaches 1.
    pub shout_hammarberg_hi_db: f32,
    /// Shout: rise of the high-band share (0 to 1) over its running mean, membership 0.
    pub shout_hf_lo: f32,
    /// Shout: rise of the high-band share where the membership reaches 1.
    pub shout_hf_hi: f32,
    /// Shout smoother attack time constant.
    pub shout_attack_ms: f32,
    /// Shout smoother release time constant.
    pub shout_release_ms: f32,
    /// Shout: time above 0.5 before the reported score may exceed 0.5.
    pub shout_hold_ms: f32,
    /// Restricted: whisper-like time inside the 3 s window needed to exceed 0.5.
    pub restricted_hold_ms: f32,
    /// Restricted: level below the speaker's voiced median (dB) at which the quiet
    /// membership reaches 1 (it is 0 at the median).
    pub restricted_quiet_db: f32,
    /// Restricted: frames below this level (dBFS) are not speech-like.
    pub restricted_floor_db: f32,
    /// Restricted: flatness where the membership leaves 0.
    pub restricted_flat_lo: f32,
    /// Restricted: flatness where the membership reaches 1.
    pub restricted_flat_hi: f32,
    /// Restricted: largest frame membership before the baseline is warm.
    pub restricted_cold_cap: f32,
    /// Whisper cue: drop of the frame's CPPS ([`EventInput::cpps_all`]) under the speaker's
    /// running CPPS of voiced frames where the aperiodic membership leaves 0, dB.
    pub whisper_cpps_drop_lo_db: f32,
    /// Whisper cue: CPPS drop where the aperiodic membership reaches 1, dB.
    pub whisper_cpps_drop_hi_db: f32,
    /// Whisper cue: rise of the energy ratio ([`EventInput::er`]) over the speaker's running
    /// energy ratio of voiced frames where the bright membership leaves 0, dB. Not finite:
    /// no whisper cue.
    pub whisper_er_rise_lo_db: f32,
    /// Whisper cue: energy ratio rise where the bright membership reaches 1, dB.
    pub whisper_er_rise_hi_db: f32,
    /// Scream: f0 rise over the baseline median where the membership leaves 0.
    pub scream_rel_lo_st: f32,
    /// Scream: f0 rise where the membership reaches 1.
    pub scream_rel_hi_st: f32,
    /// Scream: absolute f0 (semitones re 100 Hz) where the membership leaves 0 (400 Hz).
    pub scream_abs_lo_st: f32,
    /// Scream: absolute f0 where the membership reaches 1 (about 500 Hz; 0.5 at 450 Hz).
    pub scream_abs_hi_st: f32,
    /// Scream smoother attack time constant.
    pub scream_attack_ms: f32,
    /// Scream smoother release time constant.
    pub scream_release_ms: f32,
    /// Scream: time above 0.5 before the reported score may exceed 0.5.
    pub scream_hold_ms: f32,
    /// Scream: frame scores above this count towards the persistence window.
    pub scream_enter: f32,
    /// Scream: time above [`EventConfig::scream_enter`] within the last 500 ms before the
    /// reported score may exceed 0.5 (research/screaming.md: 300 ms above 0.65 within 500 ms).
    pub scream_enter_ms: f32,
    /// Scream: rise of the roughness (0 to 1) over the speaker's running level, membership 0.
    pub scream_rough_lo: f32,
    /// Scream: rise of the roughness where the membership reaches 1.
    pub scream_rough_hi: f32,
    /// Laugh: lowest syllable rate, Hz (the rhythm membership is 1 from here up).
    pub laugh_hz_lo: f32,
    /// Laugh: highest syllable rate, Hz (the rhythm membership is 1 up to here).
    pub laugh_hz_hi: f32,
    /// Laugh: syllabic strength where the membership leaves 0.
    pub laugh_strength_lo: f32,
    /// Laugh: syllabic strength where the membership reaches 1.
    pub laugh_strength_hi: f32,
    /// Laugh: coefficient of variation of the syllable intervals where the regularity
    /// membership starts to fall from 1.
    pub laugh_cv_lo: f32,
    /// Laugh: coefficient of variation where the regularity membership reaches 0.
    pub laugh_cv_hi: f32,
    /// Laugh: share of breathy or unvoiced frames (last 300 ms) where the membership leaves 0.
    pub laugh_breathy_lo: f32,
    /// Laugh: share of breathy or unvoiced frames where the membership reaches 1.
    pub laugh_breathy_hi: f32,
    /// Laugh: f0 rise over the baseline median where the pitch membership leaves 0.
    pub laugh_f0_lo_st: f32,
    /// Laugh: f0 rise where the pitch membership reaches 1.
    pub laugh_f0_hi_st: f32,
    /// Laugh smoother attack time constant.
    pub laugh_attack_ms: f32,
    /// Laugh smoother release time constant.
    pub laugh_release_ms: f32,
    /// Laugh: shortest bout that starts an event.
    pub laugh_min_bout_ms: f32,
    /// Laugh: fewest syllable periods in a bout that starts an event.
    pub laugh_min_syllables: f32,
    /// Laugh: gaps shorter than this are merged into the bout.
    pub laugh_merge_ms: f32,
    /// Laugh: time below 0.5 that ends an event.
    pub laugh_exit_ms: f32,
    /// Cry: breathing strength where the membership leaves 0.
    pub cry_breath_strength_lo: f32,
    /// Cry: breathing strength where the membership reaches 1.
    pub cry_breath_strength_hi: f32,
    /// Cry: bursts in the last 4 s for the burst membership to reach 1 (0 one burst less).
    pub cry_min_bursts: f32,
    /// Cry: mean burst length where the membership leaves 0, ms.
    pub cry_burst_lo_ms: f32,
    /// Cry: mean burst length where the membership reaches 1, ms.
    pub cry_burst_hi_ms: f32,
    /// Cry: f0 rise over the baseline median where the pitch membership leaves 0.
    pub cry_f0_lo_st: f32,
    /// Cry: f0 rise where the pitch membership reaches 1.
    pub cry_f0_hi_st: f32,
    /// Cry: frame scores above this count towards starting an event.
    pub cry_enter: f32,
    /// Cry: frame scores below this count towards ending an event.
    pub cry_exit: f32,
    /// Cry: time above [`EventConfig::cry_enter`] inside the last 3 s that starts an event.
    pub cry_enter_ms: f32,
    /// Cry: continuous time below [`EventConfig::cry_exit`] that ends an event.
    pub cry_exit_ms: f32,
    /// Cry: shortest event.
    pub cry_min_ms: f32,
    /// Cry smoother attack time constant (the score inside an event).
    pub cry_attack_ms: f32,
    /// Cry smoother release time constant.
    pub cry_release_ms: f32,
    /// Cry: reference of the pitch rise when the speaker's baseline itself is high, semitones
    /// over the median of the nearer population pitch prior ([`crate::baseline::PitchPrior`]).
    /// The rise is measured from the lower of the speaker's baseline median and this value, so
    /// a caller who cries from the first word (whose baseline is the crying voice) still shows
    /// a rise. Infinite: the speaker's baseline only.
    pub cry_prior_st: f32,
    /// Cry: release time constant of the sob pattern (it rises within about 100 ms and decays
    /// with this), so that the paced bursts and the voice cues need not coincide frame by
    /// frame. At most one hop: the frame's own sob pattern.
    pub cry_sob_release_ms: f32,
    /// Cry: f0 over the median of the nearer population pitch prior (a 500 ms running mean
    /// over voiced frames) where the absolute pitch membership leaves 0, semitones. Crying is
    /// high for the population as well as for the speaker; a rise that stays inside the
    /// usual range of the population (emphasis, a question) is not enough.
    pub cry_abs_lo_st: f32,
    /// Cry: where the absolute pitch membership reaches 1. Not finite (or a non-finite
    /// [`EventConfig::cry_abs_lo_st`]): no absolute condition.
    pub cry_abs_hi_st: f32,
    /// Cry: weight of the pitch cues alone in the voice evidence (crying can stay harmonic,
    /// research/crying.md: "pronounced harmonic structure"); 0: pitch counts only together
    /// with lower periodicity or inhalations.
    pub cry_pitch_weight: f32,
}

impl EventConfig {
    /// The module defaults: proposals from `research/`; the crying and laughing thresholds
    /// were fitted on clean-licence clips under a phone-channel simulation
    /// (docs/calibration.md, "Vocal events"). Not validated on real calls.
    pub const DEFAULT: EventConfig = EventConfig {
        shout_f0_lo_st: 4.0,
        shout_f0_hi_st: 9.0,
        shout_alpha_lo_db: 1.0,
        shout_alpha_hi_db: 4.0,
        shout_hammarberg_lo_db: 1.0,
        shout_hammarberg_hi_db: 4.0,
        shout_hf_lo: 0.03,
        shout_hf_hi: 0.10,
        shout_attack_ms: 150.0,
        shout_release_ms: 600.0,
        shout_hold_ms: 300.0,
        restricted_hold_ms: 2000.0,
        restricted_quiet_db: 6.0,
        restricted_floor_db: -60.0,
        restricted_flat_lo: 0.2,
        restricted_flat_hi: 0.35,
        restricted_cold_cap: 0.75,
        whisper_cpps_drop_lo_db: 2.0,
        whisper_cpps_drop_hi_db: 4.0,
        whisper_er_rise_lo_db: 5.0,
        whisper_er_rise_hi_db: 15.0,
        scream_rel_lo_st: 10.0,
        scream_rel_hi_st: 14.0,
        scream_abs_lo_st: 24.0,
        scream_abs_hi_st: 28.0,
        scream_attack_ms: 50.0,
        scream_release_ms: 300.0,
        scream_hold_ms: 150.0,
        scream_enter: 0.65,
        scream_enter_ms: 300.0,
        scream_rough_lo: 0.1,
        scream_rough_hi: 0.25,
        laugh_hz_lo: 3.0,
        laugh_hz_hi: 8.0,
        laugh_strength_lo: 0.5,
        laugh_strength_hi: 0.6,
        laugh_cv_lo: 0.3,
        laugh_cv_hi: 0.55,
        laugh_breathy_lo: 0.1,
        laugh_breathy_hi: 0.2,
        laugh_f0_lo_st: 3.0,
        laugh_f0_hi_st: 6.0,
        laugh_attack_ms: 80.0,
        laugh_release_ms: 300.0,
        laugh_min_bout_ms: 400.0,
        laugh_min_syllables: 3.0,
        laugh_merge_ms: 500.0,
        laugh_exit_ms: 700.0,
        cry_breath_strength_lo: 0.15,
        cry_breath_strength_hi: 0.25,
        cry_min_bursts: 1.0,
        cry_burst_lo_ms: 200.0,
        cry_burst_hi_ms: 400.0,
        cry_f0_lo_st: 0.0,
        cry_f0_hi_st: 6.0,
        cry_enter: 0.6,
        cry_exit: 0.4,
        cry_enter_ms: 2000.0,
        cry_exit_ms: 3000.0,
        cry_min_ms: 2000.0,
        cry_attack_ms: 300.0,
        cry_release_ms: 1500.0,
        cry_prior_st: 1.0,
        cry_sob_release_ms: 1000.0,
        cry_abs_lo_st: 6.0,
        cry_abs_hi_st: 8.0,
        cry_pitch_weight: 0.0,
    };
}

impl Default for EventConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// 0 below `lo`, 1 above `hi`, linear between (a step at `lo` when `hi <= lo`).
fn ramp_up(x: f32, lo: f32, hi: f32) -> f32 {
    if x.is_nan() || x <= lo {
        0.0
    } else if x >= hi {
        1.0
    } else {
        (x - lo) / (hi - lo)
    }
}

/// 1 below `lo`, 0 above `hi`, linear between.
fn ramp_down(x: f32, lo: f32, hi: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else {
        1.0 - ramp_up(x, lo, hi)
    }
}

/// A duration in ms as a whole number of frames (at least 1).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is finite, clamped to 1..=1e6 and rounded first"
)]
fn frames(ms: f32) -> u32 {
    let n = if ms.is_finite() { ms / HOP_MS } else { 1.0 };
    n.round().clamp(1.0, 1.0e6) as u32
}

/// Per-frame coefficient of a one-pole smoother with time constant `ms`.
fn coef(ms: f32) -> f32 {
    let tau = if ms.is_finite() && ms > 0.0 {
        ms
    } else {
        HOP_MS
    };
    1.0 - (-HOP_MS / tau).exp()
}

/// A frame membership (0 to 1) as an integer step (0 to 255), so window sums are exact.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is clamped to 0..=255 and rounded first"
)]
fn quantize(x: f32) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Attack/release smoother with a hold before the reported value may pass 0.5.
#[derive(Debug, Clone, Copy)]
struct Persist {
    attack: f32,
    release: f32,
    hold: u32,
    value: f32,
    run: u32,
}

impl Persist {
    fn new(attack_ms: f32, release_ms: f32, hold_ms: f32) -> Self {
        Self {
            attack: coef(attack_ms),
            release: coef(release_ms),
            hold: frames(hold_ms),
            value: 0.0,
            run: 0,
        }
    }

    fn step(&mut self, raw: f32) -> f32 {
        let raw = if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let k = if raw > self.value {
            self.attack
        } else {
            self.release
        };
        self.value += (raw - self.value) * k;
        if self.value > 0.5 {
            self.run = self.run.saturating_add(1);
        } else {
            self.run = 0;
        }
        if self.run >= self.hold {
            self.value
        } else {
            self.value.min(0.5)
        }
    }
}

/// Slow running mean of a cue over voiced, event-free frames.
#[derive(Debug, Clone, Copy, Default)]
struct RunningMean {
    mean: f32,
    count: u32,
}

impl RunningMean {
    fn push(&mut self, x: f32, k: f32) {
        if !x.is_finite() {
            return;
        }
        if self.count == 0 {
            self.mean = x;
        } else {
            self.mean += (x - self.mean) * k;
        }
        self.count = self.count.saturating_add(1);
    }

    /// `x - mean` once enough frames have been seen.
    fn rise(self, x: f32) -> Option<f32> {
        (self.count >= SPECTRUM_MEAN_READY && x.is_finite()).then_some(x - self.mean)
    }
}

/// 1 between `rise_hi` and `fall_lo`, rising from `rise_lo` and falling to `fall_hi`.
fn band(x: f32, rise_lo: f32, rise_hi: f32, fall_lo: f32, fall_hi: f32) -> f32 {
    ramp_up(x, rise_lo, rise_hi).min(ramp_down(x, fall_lo, fall_hi))
}

/// `part / whole` of two frame counts, as `f32`.
fn share(part: u32, whole: u32) -> f32 {
    crate::narrow(f64::from(part) / f64::from(whole.max(1)))
}

/// Attack/release smoother without a hold.
#[derive(Debug, Clone, Copy)]
struct Smooth {
    attack: f32,
    release: f32,
    value: f32,
}

impl Smooth {
    fn new(attack_ms: f32, release_ms: f32) -> Self {
        Self {
            attack: coef(attack_ms),
            release: coef(release_ms),
            value: 0.0,
        }
    }

    fn step(&mut self, raw: f32) -> f32 {
        let raw = if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let k = if raw > self.value {
            self.attack
        } else {
            self.release
        };
        self.value += (raw - self.value) * k;
        self.value
    }
}

/// Bout and event state of the laughing detector.
#[derive(Debug, Clone, Copy)]
struct LaughState {
    smooth: Smooth,
    /// Frames above 0.5 in the current bout (gaps shorter than `merge` do not reset it).
    bout: u32,
    /// Frames since the smoothed value was last above 0.5.
    gap: u32,
    active: bool,
    min_bout: u32,
    merge: u32,
    exit: u32,
    syllables_ms: f32,
}

impl LaughState {
    fn new(cfg: &EventConfig) -> Self {
        Self {
            smooth: Smooth::new(cfg.laugh_attack_ms, cfg.laugh_release_ms),
            bout: 0,
            gap: 0,
            active: false,
            min_bout: frames(cfg.laugh_min_bout_ms),
            merge: frames(cfg.laugh_merge_ms),
            exit: frames(cfg.laugh_exit_ms),
            syllables_ms: cfg.laugh_min_syllables.max(0.0) * 1000.0,
        }
    }

    /// Steps the bout state with a frame score; `syll_hz` sets the length of the required
    /// syllables. Returns the reported score.
    fn step(&mut self, raw: f32, syll_hz: Option<f32>) -> f32 {
        let v = self.smooth.step(raw);
        if v > 0.5 {
            self.bout = self.bout.saturating_add(1);
            self.gap = 0;
        } else {
            self.gap = self.gap.saturating_add(1);
        }
        if self.active {
            if self.gap >= self.exit {
                self.active = false;
                self.bout = 0;
            }
        } else if self.gap >= self.merge {
            self.bout = 0;
        } else {
            let hz = syll_hz.filter(|h| h.is_finite()).unwrap_or(1.0).max(1.0);
            let need = self.min_bout.max(frames(self.syllables_ms / hz));
            if self.bout >= need {
                self.active = true;
            }
        }
        if self.active {
            (0.5 + 0.5 * v).max(EVENT_FLOOR)
        } else {
            v.min(0.5)
        }
    }
}

/// Window and event state of the crying detector.
#[derive(Debug, Clone)]
struct CryState {
    smooth: Smooth,
    /// Whether each frame of the last 3 s scored above the entry threshold.
    ring: [bool; CRY_WINDOW],
    pos: usize,
    /// Frames of `ring` that are `true`.
    above: u32,
    active: bool,
    /// Frames since the event started.
    length: u32,
    /// Consecutive frames below the exit threshold inside an event.
    low_run: u32,
    enter_level: f32,
    exit_level: f32,
    enter_frames: u32,
    exit_frames: u32,
    min_frames: u32,
}

impl CryState {
    fn new(cfg: &EventConfig) -> Self {
        Self {
            smooth: Smooth::new(cfg.cry_attack_ms, cfg.cry_release_ms),
            ring: [false; CRY_WINDOW],
            pos: 0,
            above: 0,
            active: false,
            length: 0,
            low_run: 0,
            enter_level: cfg.cry_enter,
            exit_level: cfg.cry_exit,
            enter_frames: frames(cfg.cry_enter_ms).min(CRY_WINDOW_U32),
            exit_frames: frames(cfg.cry_exit_ms),
            min_frames: frames(cfg.cry_min_ms),
        }
    }

    /// Steps the window and event state with a frame score. Returns the reported score.
    fn step(&mut self, raw: f32) -> f32 {
        let raw = if raw.is_finite() { raw } else { 0.0 };
        let v = self.smooth.step(raw);
        let high = raw > self.enter_level;
        let old = std::mem::replace(&mut self.ring[self.pos], high);
        self.above = self.above - u32::from(old) + u32::from(high);
        self.pos = (self.pos + 1) % CRY_WINDOW;
        if self.active {
            self.length = self.length.saturating_add(1);
            if raw < self.exit_level {
                self.low_run = self.low_run.saturating_add(1);
            } else {
                self.low_run = 0;
            }
            if self.low_run >= self.exit_frames && self.length >= self.min_frames {
                self.active = false;
                self.length = 0;
                self.low_run = 0;
            }
        } else if self.above >= self.enter_frames {
            self.active = true;
            self.length = 0;
            self.low_run = 0;
        }
        if self.active {
            (0.5 + 0.5 * v).max(EVENT_FLOOR)
        } else {
            (0.5 * self.window()).min(0.5)
        }
    }

    /// Time above the entry threshold in the last 3 s over the time needed to start, 0 to 1.
    fn window(&self) -> f32 {
        share(self.above, self.enter_frames).min(1.0)
    }
}

/// Streaming event detector for ONE speaker. Fixed memory, no allocation per frame.
#[derive(Debug, Clone)]
pub struct EventDetector {
    cfg: EventConfig,
    shout: Persist,
    scream: Persist,
    /// Whether each frame of the last 500 ms scored above the scream entry level.
    scream_ring: [bool; SCREAM_WINDOW],
    scream_pos: usize,
    scream_above: u32,
    scream_enter_frames: u32,
    /// Whisper-like frame memberships of the last 3 s, quantized to 0..=255.
    restricted_ring: [u8; RESTRICTED_WINDOW],
    restricted_pos: usize,
    restricted_sum: u32,
    restricted_hold: u32,
    /// High-pitch evidence carried over frames without f0.
    mean_k: f32,
    hf_mean: RunningMean,
    flat_mean: RunningMean,
    /// Running roughness of voiced, event-free frames (with modulation features only).
    rough_mean: RunningMean,
    /// Running CPPS ([`EventInput::cpps_all`]) of voiced frames: the speaker's usual
    /// periodicity, the reference of the whisper cue.
    cpps_mean: RunningMean,
    /// Running energy ratio ([`EventInput::er`]) of voiced frames.
    er_mean: RunningMean,
    /// f0 rise over the baseline median, running mean over voiced frames.
    f0_rise: RunningMean,
    /// f0 rise over the crying reference ([`EventConfig::cry_prior_st`]), running mean.
    cry_f0_rise: RunningMean,
    /// f0 over the nearer population prior median, running mean over voiced frames.
    cry_f0_abs: RunningMean,
    /// Held sob pattern ([`EventConfig::cry_sob_release_ms`]).
    sob_hold: Smooth,
    f0_k: f32,
    /// Lower-periodicity membership, running mean over voiced frames.
    aperiodic: RunningMean,
    aperiodic_k: f32,
    /// Inhalation-like membership, running mean over every frame.
    inhale: RunningMean,
    inhale_k: f32,
    /// Whether each of the last 300 ms of frames was breathy or unvoiced but not silent.
    breathy_ring: [bool; BREATHY_WINDOW],
    breathy_pos: usize,
    breathy_count: u32,
    laugh: LaughState,
    cry: CryState,
    reasons: [(&'static str, f32); REASONS],
}

impl Default for EventDetector {
    fn default() -> Self {
        Self::new(EventConfig::default())
    }
}

impl EventDetector {
    /// A detector with the given settings.
    #[must_use]
    pub fn new(cfg: EventConfig) -> Self {
        Self {
            cfg,
            shout: Persist::new(cfg.shout_attack_ms, cfg.shout_release_ms, cfg.shout_hold_ms),
            scream: Persist::new(
                cfg.scream_attack_ms,
                cfg.scream_release_ms,
                cfg.scream_hold_ms,
            ),
            scream_ring: [false; SCREAM_WINDOW],
            scream_pos: 0,
            scream_above: 0,
            scream_enter_frames: frames(cfg.scream_enter_ms).min(SCREAM_WINDOW_U32),
            restricted_ring: [0; RESTRICTED_WINDOW],
            restricted_pos: 0,
            restricted_sum: 0,
            restricted_hold: frames(cfg.restricted_hold_ms).min(RESTRICTED_WINDOW_U32 - 1),
            mean_k: coef(SPECTRUM_MEAN_MS),
            hf_mean: RunningMean::default(),
            flat_mean: RunningMean::default(),
            rough_mean: RunningMean::default(),
            cpps_mean: RunningMean::default(),
            er_mean: RunningMean::default(),
            f0_rise: RunningMean::default(),
            cry_f0_rise: RunningMean::default(),
            cry_f0_abs: RunningMean::default(),
            sob_hold: Smooth::new(SOB_ATTACK_MS, cfg.cry_sob_release_ms),
            f0_k: coef(F0_TRACK_MS),
            aperiodic: RunningMean::default(),
            aperiodic_k: coef(APERIODIC_TRACK_MS),
            inhale: RunningMean::default(),
            inhale_k: coef(INHALE_TRACK_MS),
            breathy_ring: [false; BREATHY_WINDOW],
            breathy_pos: 0,
            breathy_count: 0,
            laugh: LaughState::new(&cfg),
            cry: CryState::new(&cfg),
            reasons: REASON_NAMES.map(|name| (name, 0.0)),
        }
    }

    /// Feed one 10 ms frame of this speaker; `baseline` is this speaker's running baseline
    /// (deviations are only meaningful once it is warm). Returns the current scores.
    pub fn push(&mut self, frame: &FrameFeatures, baseline: &SpeakerBaseline) -> EventScores {
        self.push_with(frame, None, baseline)
    }

    /// Like [`EventDetector::push`], with the envelope modulation features of the same hop
    /// (same `index`) when available: roughness for screaming, syllabic rhythm for laughing,
    /// breathing rhythm and bursts for crying. Without them crying and laughing stay at 0 and
    /// the other scores are exactly those of [`EventDetector::push`].
    pub fn push_with(
        &mut self,
        frame: &FrameFeatures,
        modf: Option<&ModFeatures>,
        baseline: &SpeakerBaseline,
    ) -> EventScores {
        let input = EventInput::new(frame, modf, baseline);
        #[cfg(feature = "calib-trace")]
        trace::record(&input);
        self.push_input(&input)
    }

    /// Steps the detectors with a prepared [`EventInput`] (what [`EventDetector::push_with`]
    /// does after building it). Returns the current scores.
    pub fn push_input(&mut self, x: &EventInput) -> EventScores {
        let modf = x.modf.as_ref();
        let hf_rise = self.hf_mean.rise(x.hf_ratio);
        let flat_rise = self.flat_mean.rise(x.flatness);
        let rough_rise = modf.and_then(|m| self.rough_mean.rise(m.roughness));

        let shout_core = self.shout_frame(x, hf_rise);
        let restricted_frame = self.restricted_frame(x);
        let scream_core = self.scream_frame(
            x,
            ScreamCues {
                hf: hf_rise,
                flat: flat_rise,
                rough: rough_rise,
            },
        );

        self.track(x);
        let laugh_core = self.laugh_frame(modf);
        let cry_core = self.cry_frame(x);

        if x.voiced {
            self.cpps_mean.push(x.cpps_all, self.mean_k);
            self.er_mean.push(x.er, self.mean_k);
        }
        if x.voiced && shout_core < QUIET_CORE && scream_core < QUIET_CORE {
            self.hf_mean.push(x.hf_ratio, self.mean_k);
            self.flat_mean.push(x.flatness, self.mean_k);
            if let Some(m) = modf
                && laugh_core < QUIET_CORE
                && cry_core < QUIET_CORE
            {
                self.rough_mean.push(m.roughness, self.mean_k);
            }
        }

        let laugh = self.laugh.step(laugh_core, modf.and_then(|m| m.syll_hz));
        let cry = self.cry.step(cry_core);
        self.reasons[R_CRY + 7].1 = self.cry.window();
        EventScores {
            cry,
            laugh,
            shout: self.shout.step(shout_core),
            scream: self.scream_score(scream_core),
            restricted: self.restricted_score(restricted_frame),
        }
    }

    /// The memberships behind the last frame, for explainability: `(name, 0 to 1)` in the order
    /// of [`REASON_NAMES`] (`*.frame` is the frame score before persistence, `cry.window` the
    /// time above the crying entry level in the last 3 s over the time needed to start). The
    /// laughing, crying and roughness entries are 0 on frames without modulation features.
    pub fn last_reasons(&self) -> &[(&'static str, f32)] {
        &self.reasons
    }

    /// Forget all state (a new call).
    pub fn reset(&mut self) {
        *self = Self::new(self.cfg);
    }

    /// Frame score of shouting (before persistence).
    fn shout_frame(&mut self, f: &EventInput, hf_rise: Option<f32>) -> f32 {
        let cfg = self.cfg;
        let mut pitch = 0.0f32;
        let mut spectral = 0.0f32;
        let mut periodic = 0.0f32;
        let mut loud = 0.0f32;
        let mut raw = 0.0f32;
        if f.warm && f.voiced && !f.pause {
            if let Some(d) = f.f0_dev {
                pitch = ramp_up(d, cfg.shout_f0_lo_st, cfg.shout_f0_hi_st);
            }
            let alpha = f.alpha_dev.map_or(0.0, |d| {
                ramp_up(-d, cfg.shout_alpha_lo_db, cfg.shout_alpha_hi_db)
            });
            let hammarberg = f.hammarberg_dev.map_or(0.0, |d| {
                ramp_up(-d, cfg.shout_hammarberg_lo_db, cfg.shout_hammarberg_hi_db)
            });
            let hf = hf_rise.map_or(0.0, |d| ramp_up(d, cfg.shout_hf_lo, cfg.shout_hf_hi));
            spectral = alpha.max(hammarberg.min(hf));
            // CPPS is not used here: it falls with rising f0 (fewer harmonics per band), so a
            // real shout an octave up would read as a collapsed voice. Voicing suffices.
            periodic = ramp_up(f.voicing_p, 0.6, 0.75);
            loud = f.level.map_or(0.0, |d| ramp_up(d, 0.0, 6.0));
            raw = pitch.min(spectral).min(periodic) * (0.85 + 0.15 * loud);
        }
        self.reasons[0].1 = pitch;
        self.reasons[1].1 = spectral;
        self.reasons[2].1 = periodic;
        self.reasons[3].1 = loud;
        self.reasons[4].1 = raw;
        raw
    }

    /// Whisper-like membership of one frame (before the window).
    fn restricted_frame(&mut self, f: &EventInput) -> f32 {
        let cfg = self.cfg;
        let mut unvoiced = 0.0f32;
        let mut flat = 0.0f32;
        let mut quiet = 0.0f32;
        let mut w = 0.0f32;
        let speech_like = !f.pause && f.db.is_finite() && f.db > cfg.restricted_floor_db;
        if speech_like && !f.voiced && !f.has_cpps {
            unvoiced = ramp_down(f.voicing_p, 0.3, 0.6);
            flat = ramp_up(f.flatness, cfg.restricted_flat_lo, cfg.restricted_flat_hi);
            if f.warm {
                quiet = f
                    .level
                    .map_or(0.0, |d| ramp_down(d, -cfg.restricted_quiet_db, 0.0));
                w = unvoiced.min(flat).min(quiet);
            } else {
                w = unvoiced.min(flat).min(cfg.restricted_cold_cap);
            }
        }
        let whisper = self.whisper_frame(f, speech_like);
        w = w.max(whisper);
        self.reasons[5].1 = unvoiced;
        self.reasons[6].1 = flat;
        self.reasons[7].1 = quiet;
        self.reasons[8].1 = w;
        w
    }

    /// Whisper cue of one frame (Carlin et al. 2006; research/whispering.md), relative to the
    /// speaker's running means over voiced frames, 0 until they hold
    /// [`SPECTRUM_MEAN_READY`] frames: `min(aperiodic, bright)` with aperiodic the drop of the
    /// frame's CPPS under the running CPPS (no glottal periodicity, even where the pitch
    /// tracker reports a weak f0) and bright the rise of the energy ratio (2.5 to 3.4 kHz over
    /// 0.3 to 1 kHz) over the running ratio. Voiced and unvoiced frames both count.
    fn whisper_frame(&mut self, f: &EventInput, speech_like: bool) -> f32 {
        let cfg = self.cfg;
        let mut aperiodic = 0.0f32;
        let mut bright = 0.0f32;
        if speech_like && cfg.whisper_er_rise_lo_db.is_finite() {
            if let Some(d) = self.cpps_mean.rise(f.cpps_all) {
                aperiodic = ramp_up(-d, cfg.whisper_cpps_drop_lo_db, cfg.whisper_cpps_drop_hi_db);
            }
            if let Some(d) = self.er_mean.rise(f.er) {
                bright = ramp_up(d, cfg.whisper_er_rise_lo_db, cfg.whisper_er_rise_hi_db);
            }
        }
        let w = aperiodic.min(bright);
        self.reasons[R_WHISPER].1 = aperiodic;
        self.reasons[R_WHISPER + 1].1 = bright;
        self.reasons[R_WHISPER + 2].1 = w;
        w
    }

    /// Adds a frame membership to the 3 s window and maps the whisper-like time to 0..1:
    /// 0.5 at the hold time, 1 when the whole window is whisper-like.
    fn restricted_score(&mut self, w: f32) -> f32 {
        let q = quantize(w);
        let old = std::mem::replace(&mut self.restricted_ring[self.restricted_pos], q);
        self.restricted_sum = self.restricted_sum - u32::from(old) + u32::from(q);
        self.restricted_pos = (self.restricted_pos + 1) % RESTRICTED_WINDOW;
        let held = f64::from(self.restricted_sum) / 255.0;
        let hold_frames = f64::from(self.restricted_hold);
        let window = f64::from(RESTRICTED_WINDOW_U32);
        let score = if held <= hold_frames {
            0.5 * held / hold_frames
        } else {
            0.5 + 0.5 * (held - hold_frames) / (window - hold_frames)
        };
        crate::narrow(score.clamp(0.0, 1.0))
    }

    /// Scream persistence: the smoothed, held score, which may pass 0.5 only while the frame
    /// score has been above [`EventConfig::scream_enter`] for [`EventConfig::scream_enter_ms`]
    /// of the last 500 ms. The hold alone let one spike through: it counts the smoothed value,
    /// whose release keeps it above 0.5 for about 200 ms after a single frame at 1.
    fn scream_score(&mut self, raw: f32) -> f32 {
        let high = raw.is_finite() && raw > self.cfg.scream_enter;
        let old = std::mem::replace(&mut self.scream_ring[self.scream_pos], high);
        self.scream_above = self.scream_above - u32::from(old) + u32::from(high);
        self.scream_pos = (self.scream_pos + 1) % SCREAM_WINDOW;
        let v = self.scream.step(raw);
        if self.scream_above >= self.scream_enter_frames {
            v
        } else {
            v.min(0.5)
        }
    }

    /// Frame score of screaming (before persistence).
    fn scream_frame(&mut self, f: &EventInput, cues: ScreamCues) -> f32 {
        let cfg = self.cfg;
        // Pitch evidence comes from this frame's own f0 only. Carrying it over frames without
        // f0 (a 100 ms hold, or a median over the last 300 ms) let the high pitch of one word
        // meet the periodicity loss of the next consonant or breath, and doubled the false
        // alarms on ordinary raised speech.
        let mut pitch = 0.0f32;
        if let Some(st) = f.f0_st.filter(|st| st.is_finite() && !f.pause) {
            // Relative to the speaker once the f0 baseline reports (research/screaming.md:
            // more than an octave over the baseline). No paper gives an absolute scream f0,
            // and a raised female voice reaches 400 to 500 Hz, so the absolute path only
            // stands in while there is no baseline yet. `diff` is `None` until then.
            pitch = match f.f0_dev {
                Some(d) => ramp_up(d, cfg.scream_rel_lo_st, cfg.scream_rel_hi_st),
                None => ramp_up(st, cfg.scream_abs_lo_st, cfg.scream_abs_hi_st),
            };
        }

        let barely_periodic = ramp_down(f.voicing_p, 0.65, 0.8);
        let cpps_low = f.cpps_z.map_or(0.0, |z| ramp_down(z, -3.0, -1.5));
        let jump = cues
            .flat
            .map_or(0.0, |d| ramp_up(d, 0.1, 0.25))
            .max(cues.hf.map_or(0.0, |d| ramp_up(d, 0.1, 0.25)));
        // Roughness counts only on frames with some periodic energy: broadband noise is rough
        // too. Without modulation features `rough_rise` is `None` and this is 0.
        let rough = if f.pause {
            0.0
        } else {
            let (lo, hi) = (cfg.scream_rough_lo, cfg.scream_rough_hi);
            cues.rough.map_or(0.0, |d| ramp_up(d, lo, hi))
        };
        // Every form of irregular phonation needs the same frame to still carry some periodic
        // energy (the gate of the roughness cue): an unvoiced consonant or a breath between
        // words is not periodic at all, which is not a loss of periodicity while phonating.
        // Without this gate the high pitch held over the last 100 ms met the flatness jump or
        // the low voicing of the next consonant and fired on ordinary raised speech.
        let phonating = if f.pause {
            0.0
        } else {
            ramp_up(f.voicing_p, 0.3, 0.5)
        };
        let irregular = barely_periodic
            .max(cpps_low)
            .max(jump)
            .max(rough)
            .min(phonating);

        let loud = if f.pause || !f.db.is_finite() || f.db <= cfg.restricted_floor_db {
            0.0
        } else if f.warm {
            f.level.map_or(0.0, |d| ramp_up(d, -10.0, -4.0))
        } else {
            1.0
        };
        let raw = pitch.min(irregular).min(loud);
        self.reasons[9].1 = pitch;
        self.reasons[10].1 = irregular;
        self.reasons[11].1 = loud;
        self.reasons[12].1 = raw;
        self.reasons[R_SCREAM_ROUGH].1 = rough.min(phonating);
        raw
    }

    /// Updates the short trackers used by laughing and crying (every frame, with or without
    /// modulation features; they do not affect the other detectors).
    fn track(&mut self, f: &EventInput) {
        let cfg = self.cfg;
        if let Some(d) = f.f0_dev.filter(|_| f.voiced) {
            self.f0_rise.push(d, self.f0_k);
        }
        if let (Some(st), Some(base), Some(d)) = (f.f0_st.filter(|_| f.voiced), f.f0_base, f.f0_dev)
        {
            // The rise over the lower of the baseline and the prior reference (the baseline's
            // own deviation when that is the lower one, so an infinite offset changes nothing).
            let prior = PitchPrior::nearest(base).median_st;
            let anchor = prior + cfg.cry_prior_st;
            let rise = if anchor < base { st - anchor } else { d };
            self.cry_f0_rise.push(rise, self.f0_k);
            self.cry_f0_abs.push(st - prior, self.f0_k);
        }

        if f.voiced {
            let low_voicing = ramp_down(f.voicing_p, 0.65, 0.85);
            let cpps_low = f.cpps_z.map_or(0.0, |z| ramp_down(z, -3.0, -1.5));
            self.aperiodic
                .push(low_voicing.max(cpps_low), self.aperiodic_k);
        }

        let audible = !f.pause && f.db.is_finite() && f.db > cfg.restricted_floor_db;
        let noisy_gap = audible && !f.voiced && !f.has_cpps;
        let inhale = if noisy_gap {
            let quiet = if f.warm {
                f.level.map_or(0.0, |d| ramp_down(d, -6.0, -2.0))
            } else {
                1.0
            };
            ramp_up(f.flatness, 0.2, 0.35).min(quiet)
        } else {
            0.0
        };
        self.inhale.push(inhale, self.inhale_k);

        let breathy = audible && (!f.voiced || f.voicing_p < 0.5);
        let old = std::mem::replace(&mut self.breathy_ring[self.breathy_pos], breathy);
        self.breathy_count = self.breathy_count - u32::from(old) + u32::from(breathy);
        self.breathy_pos = (self.breathy_pos + 1) % BREATHY_WINDOW;
    }

    /// Frame score of laughing (before the bout rules); 0 without modulation features.
    fn laugh_frame(&mut self, modf: Option<&ModFeatures>) -> f32 {
        let cfg = self.cfg;
        let mut m_rhythm = 0.0f32;
        let mut m_strength = 0.0f32;
        let mut m_regular = 0.0f32;
        let mut m_breathy = 0.0f32;
        let mut m_pitch = 0.0f32;
        let mut raw = 0.0f32;
        if let Some(m) = modf {
            m_rhythm = m.syll_hz.map_or(0.0, |hz| {
                band(
                    hz,
                    cfg.laugh_hz_lo - 0.5,
                    cfg.laugh_hz_lo,
                    cfg.laugh_hz_hi,
                    cfg.laugh_hz_hi + 0.5,
                )
            });
            m_strength = ramp_up(
                m.syll_strength,
                cfg.laugh_strength_lo,
                cfg.laugh_strength_hi,
            );
            m_regular = m
                .syll_regularity
                .map_or(0.0, |cv| ramp_down(cv, cfg.laugh_cv_lo, cfg.laugh_cv_hi));
            m_breathy = ramp_up(
                share(self.breathy_count, BREATHY_WINDOW_U32),
                cfg.laugh_breathy_lo,
                cfg.laugh_breathy_hi,
            );
            if self.f0_rise.count > 0 {
                m_pitch = ramp_up(self.f0_rise.mean, cfg.laugh_f0_lo_st, cfg.laugh_f0_hi_st);
            }
            let voice = m_breathy.max(0.8 * m_pitch);
            raw = m_rhythm.min(m_strength).min(m_regular).min(voice);
        }
        let r = &mut self.reasons[R_LAUGH..R_LAUGH + 6];
        r[0].1 = m_rhythm;
        r[1].1 = m_strength;
        r[2].1 = m_regular;
        r[3].1 = m_breathy;
        r[4].1 = m_pitch;
        r[5].1 = raw;
        raw
    }

    /// Frame score of crying (before the window rules); 0 without modulation features.
    fn cry_frame(&mut self, f: &EventInput) -> f32 {
        let cfg = self.cfg;
        let mut sob = 0.0f32;
        let mut pitch = 0.0f32;
        let mut aperiodic = 0.0f32;
        let mut inhale = 0.0f32;
        let mut laugh_like = 0.0f32;
        let mut shout_like = 0.0f32;
        let mut raw = 0.0f32;
        if let Some(m) = f.modf.as_ref() {
            let paced = m
                .breath_hz
                .map_or(0.0, |hz| band(hz, 0.25, 0.3, 1.5, 1.6))
                .min(ramp_up(
                    m.breath_strength,
                    cfg.cry_breath_strength_lo,
                    cfg.cry_breath_strength_hi,
                ));
            let bursts = ramp_up(
                f32::from(m.bursts_4s),
                cfg.cry_min_bursts - 1.0,
                cfg.cry_min_bursts,
            )
            .min(ramp_up(
                m.burst_mean_ms,
                cfg.cry_burst_lo_ms,
                cfg.cry_burst_hi_ms,
            ));
            sob = paced.min(bursts);
            if cfg.cry_sob_release_ms > HOP_MS {
                sob = self.sob_hold.step(sob);
            }

            if self.cry_f0_rise.count > 0 {
                pitch = ramp_up(self.cry_f0_rise.mean, cfg.cry_f0_lo_st, cfg.cry_f0_hi_st);
                if cfg.cry_abs_hi_st.is_finite() && cfg.cry_abs_lo_st.is_finite() {
                    let abs = ramp_up(self.cry_f0_abs.mean, cfg.cry_abs_lo_st, cfg.cry_abs_hi_st);
                    pitch = pitch.min(abs);
                }
            }
            if self.aperiodic.count > 0 {
                aperiodic = self.aperiodic.mean.clamp(0.0, 1.0);
            }
            inhale = ramp_up(self.inhale.mean, 0.05, 0.15);

            // A syllable train near 5 Hz is laughter's tempo, not breathing's.
            laugh_like = m
                .syll_hz
                .map_or(0.0, |hz| band(hz, 3.5, 4.0, 6.0, 6.5))
                .min(ramp_up(m.syll_strength, 0.3, 0.5));
            // A flattened spectrum at a raised level is shouting (`shout.spectral` of this
            // frame, already computed; 0 on unvoiced frames and before the warm-up).
            if f.voiced {
                let raised = f.level.map_or(0.0, |d| ramp_up(d, 3.0, 8.0));
                shout_like = self.reasons[1].1.min(raised);
            }

            let voice = pitch.min(aperiodic).max(cfg.cry_pitch_weight * pitch);
            let breaths = 0.7 * inhale.min(pitch.max(aperiodic));
            raw = sob
                .min(voice.max(breaths))
                .min(1.0 - laugh_like)
                .min(1.0 - shout_like);
        }
        let r = &mut self.reasons[R_CRY..R_CRY + 7];
        r[0].1 = sob;
        r[1].1 = pitch;
        r[2].1 = aperiodic;
        r[3].1 = inhale;
        r[4].1 = laugh_like;
        r[5].1 = shout_like;
        r[6].1 = raw;
        raw
    }
}

/// Cues shared by the scream frame score, computed once per frame.
#[derive(Debug, Clone, Copy)]
struct ScreamCues {
    /// Rise of the high-band share over its running mean.
    hf: Option<f32>,
    /// Rise of the flatness over its running mean.
    flat: Option<f32>,
    /// Rise of the roughness over the speaker's running level.
    rough: Option<f32>,
}
