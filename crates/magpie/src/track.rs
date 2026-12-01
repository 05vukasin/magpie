//! Bayesian trackers: noisy, gappy model outputs in, smooth functions of time out.
//!
//! Speech models give one reading per analysis window, and many windows have no reading at all
//! (silence, or the other person talking). The trackers here turn those readings into values
//! that move smoothly, never jump across a gap, and say how sure they are.
//!
//! * [`Kalman`]: a random-walk Kalman filter for one number (arousal, pitch, loudness, ...).
//!   [`Kalman::predict`] keeps the value and grows its variance by `q * dt`, so during a gap
//!   the uncertainty band widens until the speaker is heard again. [`Kalman::update`] takes a
//!   measurement with noise `r / w`, where the weight `w` is how much the window is trusted
//!   (its share of speech), so a mostly silent window moves the value less.
//! * [`Dirichlet`]: a mix of `N` categories (for example the nine emotion labels in
//!   [`EMOTION_LABELS`]) as a Dirichlet posterior. Each window adds its probabilities as soft
//!   evidence; old evidence is forgotten with time constant `tau`, keeping the mix but losing
//!   certainty. The mean is a smooth blend of the categories, the per-category standard
//!   deviation says how sure the blend is.
//! * [`Beta`]: the same for a yes/no event such as crying, except that it decays towards its
//!   prior (an event that stopped fades away).
//!
//! # Missing and invalid input
//!
//! A missing reading means "predict only": call `predict(dt)` and no `update`, or pass `None`
//! to the `step` helpers. Nothing here panics. An observation that cannot be used is ignored and
//! leaves the tracker exactly as it was:
//!
//! * a time step `dt` that is NaN, infinite or negative;
//! * a measurement or probability that is NaN or infinite, a negative probability, a Dirichlet
//!   vector that sums to zero, a Beta probability outside `0..=1`;
//! * a weight `w` that is NaN, infinite, zero or negative (weight 0 is therefore a no-op).
//!
//! Configuration values are expected to be finite with `q >= 0`, `r > 0`, priors `> 0`,
//! strengths `> 0` and `tau > 0`; other values never panic but give meaningless numbers.
//!
//! # Numbers
//!
//! Times and durations are `f64` seconds, as everywhere in magpie. Readings are `f32` (what the
//! models produce). [`Kalman`] and [`Beta`] keep `f32` state: a handful of values updated a few
//! times per second need no more. [`Dirichlet`] keeps its evidence in `f64`, because every
//! `predict` rescales all `N` counts and the mean must survive thousands of rescalings over a
//! long call unchanged (in `f32` it drifts by about `1e-7` per step); its outputs are `f64`.
//! Nothing allocates after construction.

/// The nine emotion categories of emotion2vec, in model output order. Index `i` of a
/// [`EmotionTracker`] vector is label `i`.
pub const EMOTION_LABELS: [&str; 9] = [
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "other",
    "sad",
    "surprised",
    "unknown",
];

/// A [`Dirichlet`] tracker over [`EMOTION_LABELS`].
pub type EmotionTracker = Dirichlet<9>;

/// True when `dt` is a usable time step: finite and not negative.
fn valid_dt(dt: f64) -> bool {
    dt.is_finite() && dt >= 0.0
}

/// True when `w` is a usable weight: finite and positive.
fn valid_weight(w: f32) -> bool {
    w.is_finite() && w > 0.0
}

// ------------------------------------------------------------------------------------------
// Kalman
// ------------------------------------------------------------------------------------------

/// Noise settings of a [`Kalman`] filter.
///
/// The presets are the values the reference implementation uses per tracked quantity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalmanConfig {
    /// Process noise: variance added per second while the value is not measured.
    pub q: f32,
    /// Measurement noise: variance of one fully trusted measurement (weight 1).
    pub r: f32,
}

impl KalmanConfig {
    /// Arousal, 0 to 1.
    pub const AROUSAL: KalmanConfig = KalmanConfig {
        q: 0.0015,
        r: 0.012,
    };
    /// Valence, 0 to 1.
    pub const VALENCE: KalmanConfig = KalmanConfig {
        q: 0.0012,
        r: 0.015,
    };
    /// Dominance, 0 to 1.
    pub const DOMINANCE: KalmanConfig = KalmanConfig {
        q: 0.0012,
        r: 0.015,
    };
    /// Pitch in semitones.
    pub const PITCH_ST: KalmanConfig = KalmanConfig { q: 0.25, r: 4.0 };
    /// Loudness in dB.
    pub const LOUDNESS_DB: KalmanConfig = KalmanConfig { q: 0.6, r: 9.0 };
    /// Whisper probability, 0 to 1.
    pub const WHISPER: KalmanConfig = KalmanConfig { q: 0.01, r: 0.05 };
    /// Pause share, 0 to 1.
    pub const PAUSE: KalmanConfig = KalmanConfig { q: 0.01, r: 0.05 };
    /// Slow tracker of the speaker's usual pitch, in semitones (the reference shifts are
    /// measured from).
    pub const REFERENCE_PITCH_ST: KalmanConfig = KalmanConfig { q: 0.01, r: 4.0 };
    /// Slow tracker of the speaker's usual loudness, in dB.
    pub const REFERENCE_LOUDNESS_DB: KalmanConfig = KalmanConfig { q: 0.02, r: 9.0 };
    /// The default, [`KalmanConfig::AROUSAL`], usable in `const` context.
    pub const DEFAULT: KalmanConfig = KalmanConfig::AROUSAL;
}

impl Default for KalmanConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A random-walk Kalman filter for one number.
///
/// Until the first measurement there is no value ([`Kalman::value`] is `None`) and
/// [`Kalman::predict`] does nothing. The first measurement is taken as is, with variance
/// `r / w`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kalman {
    cfg: KalmanConfig,
    x: Option<f32>,
    p: f32,
}

impl Kalman {
    /// A filter with no value yet.
    pub fn new(cfg: KalmanConfig) -> Self {
        Self {
            cfg,
            x: None,
            p: cfg.r,
        }
    }

    /// The settings this filter was built with.
    pub fn config(&self) -> KalmanConfig {
        self.cfg
    }

    /// Advance time by `dt` seconds without a measurement: the value is kept and its variance
    /// grows by `q * dt`. Does nothing before the first measurement, and ignores a `dt` that is
    /// NaN, infinite or negative. The variance saturates at `f32::MAX` instead of overflowing.
    pub fn predict(&mut self, dt: f64) {
        if self.x.is_none() || !valid_dt(dt) {
            return;
        }
        let p = f64::from(self.p) + f64::from(self.cfg.q) * dt;
        if p.is_nan() {
            return;
        }
        self.p = crate::narrow(p.min(f64::from(f32::MAX)));
    }

    /// Fold in measurement `z` with weight `w` (usually in `(0, 1]`, the share of speech in the
    /// window; values above 1 trust it more than one plain measurement). The measurement noise
    /// is `r / w`. A NaN or infinite `z`, or a weight that is not finite and positive, is
    /// ignored; so is a weight so small that `r / w` overflows (the limit is no change).
    // z, w, r, x, k: the textbook Kalman notation
    #[allow(clippy::many_single_char_names)]
    pub fn update(&mut self, z: f32, w: f32) {
        if !z.is_finite() || !valid_weight(w) {
            return;
        }
        let r = self.cfg.r / w;
        if !r.is_finite() {
            return;
        }
        match self.x {
            None => {
                self.x = Some(z);
                self.p = r;
            }
            Some(x) => {
                let den = self.p + r;
                if den.is_nan() || den <= 0.0 || den.is_infinite() {
                    return;
                }
                let k = self.p / den;
                self.x = Some(x + k * (z - x));
                // p * (1 - k) == p * r / (p + r) == k * r; this form cannot overflow.
                self.p = k * r;
            }
        }
    }

    /// [`Kalman::predict`] by `dt`, then [`Kalman::update`] when there is a measurement.
    pub fn step(&mut self, dt: f64, z: Option<f32>, w: f32) {
        self.predict(dt);
        if let Some(z) = z {
            self.update(z, w);
        }
    }

    /// Moves the estimate toward `target`, keeping the share `keep` (clamped to 0..1) of its
    /// distance; the variance is unchanged. Nothing happens before the first measurement or
    /// with a non-finite `target` or `keep`.
    pub fn revert(&mut self, target: f32, keep: f32) {
        if let Some(x) = self.x
            && target.is_finite()
            && keep.is_finite()
        {
            self.x = Some(target + (x - target) * keep.clamp(0.0, 1.0));
        }
    }

    /// The current estimate, `None` before the first measurement.
    pub fn value(&self) -> Option<f32> {
        self.x
    }

    /// The variance of the estimate (before the first measurement: `r`, meaningless).
    pub fn variance(&self) -> f32 {
        self.p
    }

    /// The standard deviation of the estimate, `None` before the first measurement.
    pub fn std(&self) -> Option<f32> {
        self.x.map(|_| self.p.sqrt())
    }
}

impl Default for Kalman {
    fn default() -> Self {
        Self::new(KalmanConfig::DEFAULT)
    }
}

// ------------------------------------------------------------------------------------------
// Dirichlet
// ------------------------------------------------------------------------------------------

/// Pseudo-count per category before any evidence.
pub const DIRICHLET_PRIOR: f64 = 0.03;
/// Evidence one fully trusted window adds (spread over the categories by its probabilities).
pub const DIRICHLET_STRENGTH: f64 = 3.0;
/// Time constant, in seconds, of the exponential forgetting of Dirichlet evidence.
pub const DIRICHLET_TAU: f64 = 4.0;

/// Settings of a [`Dirichlet`] tracker. [`DirichletConfig::default`] holds the module
/// constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirichletConfig {
    /// See [`DIRICHLET_PRIOR`].
    pub prior: f64,
    /// See [`DIRICHLET_STRENGTH`].
    pub strength: f64,
    /// See [`DIRICHLET_TAU`].
    pub tau: f64,
}

impl DirichletConfig {
    /// The module constants, usable in `const` context.
    pub const DEFAULT: DirichletConfig = DirichletConfig {
        prior: DIRICHLET_PRIOR,
        strength: DIRICHLET_STRENGTH,
        tau: DIRICHLET_TAU,
    };
}

impl Default for DirichletConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A mix of `N` categories as a Dirichlet posterior with forgetting.
///
/// Category `i` is index `i` of every vector in and out; the caller keeps the label names (see
/// [`EMOTION_LABELS`] and [`EmotionTracker`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dirichlet<const N: usize> {
    cfg: DirichletConfig,
    alpha: [f64; N],
    seen: bool,
}

impl<const N: usize> Dirichlet<N> {
    /// A tracker holding only the prior.
    pub fn new(cfg: DirichletConfig) -> Self {
        Self {
            cfg,
            alpha: [cfg.prior; N],
            seen: false,
        }
    }

    /// The settings this tracker was built with.
    pub fn config(&self) -> DirichletConfig {
        self.cfg
    }

    /// Advance time by `dt` seconds: forget evidence but keep the blend. The evidence above the
    /// prior total shrinks by `exp(-dt / tau)` and every count is rescaled by the same factor,
    /// so the mean stays and the certainty falls. (Decaying towards the uniform prior would
    /// drift a silent speaker to "a bit of everything".) Does nothing before the first
    /// evidence, and ignores a `dt` that is NaN, infinite or negative.
    pub fn predict(&mut self, dt: f64) {
        if !self.seen || !valid_dt(dt) || dt == 0.0 {
            return;
        }
        let total: f64 = self.alpha.iter().sum();
        if total.is_nan() || total <= 0.0 || total.is_infinite() {
            return;
        }
        #[allow(clippy::cast_precision_loss)] // N is a small category count
        let floor = self.cfg.prior * N as f64;
        let new_total = floor + (total - floor) * (-dt / self.cfg.tau).exp();
        if !new_total.is_finite() {
            return;
        }
        for a in &mut self.alpha {
            *a = *a / total * new_total;
        }
    }

    /// Add window probabilities `probs` with weight `w` as soft evidence: `strength * w` spread
    /// over the categories in proportion to `probs` (which need not sum to 1). Ignored when any
    /// entry is NaN, infinite or negative, when they sum to zero, or when the weight is not
    /// finite and positive.
    pub fn update(&mut self, probs: &[f32; N], w: f32) {
        if !valid_weight(w) {
            return;
        }
        let mut s = 0.0f64;
        for &v in probs {
            if !v.is_finite() || v < 0.0 {
                return;
            }
            s += f64::from(v);
        }
        if s <= 0.0 || s.is_infinite() {
            return;
        }
        let scale = self.cfg.strength * f64::from(w) / s;
        for (a, &v) in self.alpha.iter_mut().zip(probs.iter()) {
            *a += scale * f64::from(v);
        }
        self.seen = true;
    }

    /// [`Dirichlet::predict`] by `dt`, then [`Dirichlet::update`] when there is a reading.
    pub fn step(&mut self, dt: f64, probs: Option<&[f32; N]>, w: f32) {
        self.predict(dt);
        if let Some(p) = probs {
            self.update(p, w);
        }
    }

    /// The pseudo-counts (prior plus remaining evidence) per category.
    pub fn alpha(&self) -> &[f64; N] {
        &self.alpha
    }

    /// The total pseudo-count: how much evidence the blend rests on.
    pub fn total(&self) -> f64 {
        self.alpha.iter().sum()
    }

    /// Whether any evidence has been added yet.
    pub fn seen(&self) -> bool {
        self.seen
    }

    /// The posterior mean per category (sums to 1). With a zero prior and no evidence it is
    /// uniform.
    pub fn mean(&self) -> [f64; N] {
        let total = self.total();
        if total.is_nan() || total <= 0.0 {
            // Only reachable with a zero prior; an empty `N` gives an empty array anyway.
            #[allow(clippy::cast_precision_loss)] // N is a small category count
            let uniform = 1.0 / N as f64;
            return [uniform; N];
        }
        let mut m = [0.0; N];
        for (o, a) in m.iter_mut().zip(self.alpha.iter()) {
            *o = a / total;
        }
        m
    }

    /// The posterior standard deviation per category, `sqrt(m (1 - m) / (a0 + 1))` with `m`
    /// the mean and `a0` the total pseudo-count.
    pub fn std(&self) -> [f64; N] {
        let total = self.total().max(0.0);
        let mut s = self.mean();
        for o in &mut s {
            *o = (*o * (1.0 - *o) / (total + 1.0)).max(0.0).sqrt();
        }
        s
    }
}

impl<const N: usize> Default for Dirichlet<N> {
    fn default() -> Self {
        Self::new(DirichletConfig::DEFAULT)
    }
}

// ------------------------------------------------------------------------------------------
// Beta
// ------------------------------------------------------------------------------------------

/// Prior pseudo-count for "yes" of a [`Beta`] tracker.
pub const BETA_PRIOR_YES: f32 = 0.1;
/// Prior pseudo-count for "no" of a [`Beta`] tracker.
pub const BETA_PRIOR_NO: f32 = 1.9;
/// Evidence one fully trusted window adds.
pub const BETA_STRENGTH: f32 = 2.0;
/// Time constant, in seconds, of the decay of Beta evidence towards the prior.
pub const BETA_TAU: f32 = 6.0;

/// Settings of a [`Beta`] tracker. [`BetaConfig::default`] holds the module constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BetaConfig {
    /// See [`BETA_PRIOR_YES`].
    pub prior_yes: f32,
    /// See [`BETA_PRIOR_NO`].
    pub prior_no: f32,
    /// See [`BETA_STRENGTH`].
    pub strength: f32,
    /// See [`BETA_TAU`].
    pub tau: f32,
}

impl BetaConfig {
    /// The module constants, usable in `const` context.
    pub const DEFAULT: BetaConfig = BetaConfig {
        prior_yes: BETA_PRIOR_YES,
        prior_no: BETA_PRIOR_NO,
        strength: BETA_STRENGTH,
        tau: BETA_TAU,
    };
}

impl Default for BetaConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A yes/no event (crying, laughing, ...) as a Beta posterior that decays towards its prior.
///
/// With the defaults the probability starts at 0.05, three fully trusted "yes" windows lift it
/// above 0.6, and 20 s later it is back under 0.2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beta {
    cfg: BetaConfig,
    ab: [f32; 2],
}

impl Beta {
    /// A tracker holding only the prior.
    pub fn new(cfg: BetaConfig) -> Self {
        Self {
            cfg,
            ab: [cfg.prior_yes, cfg.prior_no],
        }
    }

    /// The settings this tracker was built with.
    pub fn config(&self) -> BetaConfig {
        self.cfg
    }

    /// Advance time by `dt` seconds: the evidence decays towards the prior by
    /// `exp(-dt / tau)`. Ignores a `dt` that is NaN, infinite or negative.
    pub fn predict(&mut self, dt: f64) {
        if !valid_dt(dt) || dt == 0.0 {
            return;
        }
        let d = (-dt / f64::from(self.cfg.tau)).exp();
        if !d.is_finite() {
            return;
        }
        let d = crate::narrow(d);
        let prior = [self.cfg.prior_yes, self.cfg.prior_no];
        for (v, p) in self.ab.iter_mut().zip(prior) {
            *v = p + (*v - p) * d;
        }
    }

    /// Add the window probability `yes` (0 to 1) with weight `w`: `strength * w * yes` to
    /// "yes" and `strength * w * (1 - yes)` to "no". Ignored when `yes` is NaN or outside
    /// `0..=1`, or when the weight is not finite and positive.
    pub fn update(&mut self, yes: f32, w: f32) {
        if !(0.0..=1.0).contains(&yes) || !valid_weight(w) {
            return;
        }
        let e = self.cfg.strength * w;
        let next = [self.ab[0] + e * yes, self.ab[1] + e * (1.0 - yes)];
        if next.iter().all(|v| v.is_finite()) {
            self.ab = next;
        }
    }

    /// [`Beta::predict`] by `dt`, then [`Beta::update`] when there is a reading.
    pub fn step(&mut self, dt: f64, yes: Option<f32>, w: f32) {
        self.predict(dt);
        if let Some(y) = yes {
            self.update(y, w);
        }
    }

    /// The pseudo-counts `[yes, no]`.
    pub fn ab(&self) -> [f32; 2] {
        self.ab
    }

    /// The probability of the event: the posterior mean `a / (a + b)`.
    pub fn p(&self) -> f32 {
        let total = self.ab[0] + self.ab[1];
        if total.is_nan() || total <= 0.0 {
            return 0.0;
        }
        self.ab[0] / total
    }

    /// The posterior standard deviation, `sqrt(p (1 - p) / (a + b + 1))`.
    pub fn std(&self) -> f32 {
        let p = self.p();
        let total = (self.ab[0] + self.ab[1]).max(0.0);
        (p * (1.0 - p) / (total + 1.0)).max(0.0).sqrt()
    }
}

impl Default for Beta {
    fn default() -> Self {
        Self::new(BetaConfig::DEFAULT)
    }
}
