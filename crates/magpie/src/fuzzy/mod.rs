//! Fuzzy (Mamdani) stress model: small, explicit and explainable.
//!
//! Every result lists the rules that fired and how strongly, so a counsellor can see why a
//! window scored high. Inputs are shifts relative to the same speaker's own usual voice wherever
//! possible, because people differ a lot.
//!
//! # Two outputs
//!
//! * **stress**, 0 to 100, with degrees of membership in low / medium / high (the "gradient")
//!   and an uncertainty band;
//! * **constrained**, 0 to 1: possibly restricted speech (whispering, very quiet, many pauses).
//!   A caller whose abuser is present may whisper or go quiet, so this is reported separately
//!   and is never read as calm (see [`RuleBase::constrained_floor`]).
//!
//! # The engine
//!
//! * Memberships are trapezoids and triangles ([`trap`], [`tri`]) with infinite shoulders
//!   written as `-INF` / `INF` ([`INF`] is `1e9`).
//! * A linguistic variable ([`VarDef`]) has three terms, [`LOW`], [`MEDIUM`] and [`HIGH`]
//!   (aliases such as [`NORMAL`], [`YES`] or [`FAST`] name the same slots). A variable with two
//!   terms leaves the middle slot as [`Mf::Zero`].
//! * Rules ([`Rule`]) combine terms with AND = min, OR = max and NOT = 1 - x, are scaled by a
//!   weight and conclude a stress term or "constrained". A rule whose input is missing (`None`
//!   or NaN) is skipped; inside an OR, only the branches with missing inputs are skipped.
//! * Aggregation is max (each output term is clipped at its strongest rule), defuzzification is
//!   the centroid on a fixed grid of [`GRID_N`] = 201 points from 0 to 100 (a step of 0.5),
//!   summed the way numpy sums so the [`legacy`] base gives the reference numbers.
//! * The [`rule!`](crate::rule) macro writes a rule like a sentence:
//!
//! ```
//! use magpie::fuzzy::{Var, HIGH};
//! const PITCH_DEV: Var = Var(0);
//! const TILT_DEV: Var = Var(1);
//! let r = magpie::rule!(
//!     "pitch up and spectrum flatter -> high stress",
//!     and(PITCH_DEV.is(HIGH), TILT_DEV.is(HIGH)) => stress.is(HIGH)
//! );
//! assert_eq!(r.weight, 1.0);
//! ```
//!
//! # Rule bases
//!
//! * [`deviation`]: the default, on signal-processing deviations from the speaker's own
//!   baseline (pitch in semitones, spectral tilt and loudness in dB, rate as a robust z, ...),
//!   plus vocal event probabilities.
//! * [`legacy`]: a faithful port of the research prototype on its original inputs (negative
//!   emotion, arousal and valence from neural models, plus prosodic shifts).
//!
//! # Uncertainty band
//!
//! [`Engine::infer_band`] runs the model three times: on the inputs, and with every input that
//! has a known standard deviation moved by `band_sigma` standard deviations in the direction
//! that raises stress ([`VarDef::direction`]), then the other way. The rules are not monotonic,
//! so the band is the smallest and largest of the three stresses.
//!
//! # Cost
//!
//! Evaluation allocates nothing: inputs are a slice, the activations, the fired list (a fixed
//! array of [`MAX_FIRED`]) and the centroid grid live on the stack, and the output terms are
//! sampled once when the [`Engine`] is built. One evaluation is one pass over the rules plus two
//! passes over the 201-point grid.

mod rules;

pub use rules::{deviation, legacy};

/// Recording of the inputs of every [`Engine::infer_band`] call on this thread, for the
/// calibration tooling (`magpie-cli calib`), which replays the rules offline on the inputs the
/// streaming engine produced. Compiled only with the `calib-trace` feature and off until
/// [`trace::start`] is called, so a normal build carries no trace code at all.
#[cfg(feature = "calib-trace")]
pub mod trace {
    use super::MAX_VARS;
    use std::cell::{Cell, RefCell};

    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static BUF: RefCell<Vec<[Option<f32>; MAX_VARS]>> = const { RefCell::new(Vec::new()) };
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
    pub fn take() -> Vec<[Option<f32>; MAX_VARS]> {
        BUF.with(|b| std::mem::take(&mut *b.borrow_mut()))
    }

    pub(super) fn record(inputs: &[Option<f32>]) {
        if ON.with(Cell::get) {
            let mut row = [None; MAX_VARS];
            for (slot, v) in row.iter_mut().zip(inputs) {
                *slot = *v;
            }
            BUF.with(|b| b.borrow_mut().push(row));
        }
    }
}

use std::fmt::{self, Write as _};

/// Stands for infinity in the shoulders of a membership (as in the reference: `1e9`).
pub const INF: f32 = 1e9;
/// Points of the output grid, from 0 to 100 inclusive (a step of 0.5).
pub const GRID_N: usize = 201;
/// Largest number of input variables of a rule base.
pub const MAX_VARS: usize = 32;
/// Largest number of rules of a rule base.
pub const MAX_RULES: usize = 64;
/// Capacity of the fired list: every rule plus the constrained guard.
pub const MAX_FIRED: usize = MAX_RULES + 1;
/// Deepest nesting of AND / OR / NOT evaluated; deeper parts count as missing.
pub const MAX_DEPTH: u8 = 16;
/// Strength a rule needs to appear in the fired list.
pub const FIRED_MIN: f32 = 0.05;
/// Standard deviations the inputs move for the uncertainty band.
pub const BAND_SIGMA: f32 = 1.0;
/// Memberships of low, medium and high stress on 0 to 100 (the reference's output terms).
pub const STRESS_TERMS: [Mf; 3] = [
    trap(-INF, -INF, 20.0, 40.0),
    tri(25.0, 50.0, 75.0),
    trap(60.0, 80.0, INF, INF),
];
/// Name reported in the fired list when the constrained guard keeps stress out of "low".
pub const GUARD_NAME: &str = "constrained: not calm";
/// Constrained degrees where the guard's medium floor starts and reaches full strength: the
/// event terms of the rule bases (no below 0.3, yes from 0.6). Below the start the guard only
/// caps "low" and never makes a stress by itself (see [`RuleBase::constrained_floor`]).
pub const GUARD_ON: (f64, f64) = (0.3, 0.6);

/// How far `c` is into [`GUARD_ON`], 0 to 1.
fn guard_on(c: f64) -> f64 {
    ((c - GUARD_ON.0) / (GUARD_ON.1 - GUARD_ON.0)).clamp(0.0, 1.0)
}

/// A membership function. Values come in as `f32`; the arithmetic is `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mf {
    /// Trapezoid with corners `a <= b <= c <= d` (see [`trap`]).
    Trap {
        /// Start of the rising edge.
        a: f32,
        /// Start of the plateau.
        b: f32,
        /// End of the plateau.
        c: f32,
        /// End of the falling edge.
        d: f32,
    },
    /// Always 0: the unused middle term of a two-term variable.
    Zero,
}

/// A trapezoid: 0 at or below `a`, rising to 1 at `b`, 1 up to `c`, falling to 0 at `d`.
///
/// A shoulder is written by repeating a corner: when `a == b` the value is 1 at and below `a`
/// (write `trap(-INF, -INF, c, d)` for an open left shoulder), and when `c == d` it is 1 at and
/// above `d` (`trap(a, b, INF, INF)`).
pub const fn trap(a: f32, b: f32, c: f32, d: f32) -> Mf {
    Mf::Trap { a, b, c, d }
}

/// A triangle: 0 at `a`, 1 at `b`, 0 at `c` (a trapezoid with `b == c`).
pub const fn tri(a: f32, b: f32, c: f32) -> Mf {
    trap(a, b, b, c)
}

impl Mf {
    /// Degree of membership of `x`, 0 to 1 (NaN for a NaN `x` on a trapezoid).
    // a, b, c, d are the trapezoid corners of the usual notation; the exact float equality
    // detects a shoulder (a == b or c == d) as written in the rule base, not a computed value.
    #[allow(clippy::many_single_char_names, clippy::float_cmp)]
    pub fn eval(&self, x: f64) -> f64 {
        match *self {
            Mf::Zero => 0.0,
            Mf::Trap { a, b, c, d } => {
                let (a, b, c, d) = (f64::from(a), f64::from(b), f64::from(c), f64::from(d));
                if x <= a || x >= d {
                    return if (x <= a && a == b) || (x >= d && c == d) {
                        1.0
                    } else {
                        0.0
                    };
                }
                if b <= x && x <= c {
                    return 1.0;
                }
                if x < b {
                    (x - a) / (b - a)
                } else {
                    (d - x) / (d - c)
                }
            }
        }
    }
}

/// A linguistic term: one of the three slots of a variable or of the stress output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Term {
    /// Low (also: slow, no).
    Low = 0,
    /// Medium (also: normal, neutral).
    Medium = 1,
    /// High (also: fast, yes).
    High = 2,
}

impl Term {
    /// The three terms in slot order.
    pub const ALL: [Term; 3] = [Term::Low, Term::Medium, Term::High];

    /// Slot index, 0 to 2.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Lower-case name.
    pub const fn name(self) -> &'static str {
        match self {
            Term::Low => "low",
            Term::Medium => "medium",
            Term::High => "high",
        }
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The low slot.
pub const LOW: Term = Term::Low;
/// The middle slot.
pub const MEDIUM: Term = Term::Medium;
/// The high slot.
pub const HIGH: Term = Term::High;
/// Alias of [`MEDIUM`] for shifts around the usual value.
pub const NORMAL: Term = Term::Medium;
/// Alias of [`MEDIUM`] for valence.
pub const NEUTRAL: Term = Term::Medium;
/// Alias of [`LOW`] for probabilities.
pub const NO: Term = Term::Low;
/// Alias of [`HIGH`] for probabilities.
pub const YES: Term = Term::High;
/// Alias of [`LOW`] for rates.
pub const SLOW: Term = Term::Low;
/// Alias of [`HIGH`] for rates.
pub const FAST: Term = Term::High;

/// Handle of an input variable: its index in [`RuleBase::vars`] and in the input slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Var(pub usize);

impl Var {
    /// The condition "this variable is `term`", for building rules without the macro.
    pub const fn is(self, term: Term) -> Expr<'static> {
        Expr::Is(self, term)
    }
}

/// A linguistic input variable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VarDef {
    /// Name, for reports.
    pub name: &'static str,
    /// Memberships of the low, medium and high slots.
    pub terms: [Mf; 3],
    /// Which way raises stress, for the uncertainty band: 1 up, -1 down, 0 not moved.
    pub direction: i8,
}

/// The condition part of a rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Expr<'a> {
    /// The variable is in the term (its degree of membership).
    Is(Var, Term),
    /// 1 minus the inner degree; missing when the inner part is missing.
    Not(&'a Expr<'a>),
    /// AND: the smallest degree; missing as soon as one part is missing (or when empty).
    All(&'a [Expr<'a>]),
    /// OR: the largest degree of the parts that are not missing; missing when all are.
    Any(&'a [Expr<'a>]),
}

/// What a rule concludes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Then {
    /// A stress term.
    Stress(Term),
    /// Possibly restricted speech.
    Constrained,
}

/// One rule: `when` (scaled by `weight`) supports `then`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rule<'a> {
    /// Short name, reported in the fired list.
    pub name: &'static str,
    /// A sentence a counsellor can read.
    pub text: &'static str,
    /// The condition.
    pub when: Expr<'a>,
    /// The conclusion.
    pub then: Then,
    /// Multiplies the strength (1 for a full rule).
    pub weight: f32,
}

/// A complete model: inputs, rules and output terms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuleBase<'a> {
    /// Name, for reports.
    pub name: &'static str,
    /// The input variables; [`Var`] indexes this slice and the input slice.
    pub vars: &'a [VarDef],
    /// The rules, evaluated in order.
    pub rules: &'a [Rule<'a>],
    /// Memberships of low, medium and high stress on 0 to 100.
    pub stress_terms: [Mf; 3],
    /// The constrained guard. With `f > 0` and constrained at `c`, after the rules the low stress
    /// activation is capped at `1 - c`, so restricted speech never reads as calm. Once `c` is
    /// genuinely high the medium activation is also raised to at least `f * c * g`, with `g`
    /// rising from 0 at `c` = 0.3 to 1 from `c` = 0.6 ([`GUARD_ON`]), so clearly restricted speech
    /// has a stress even when no stress rule could run. A weak `c` alone never makes a stress:
    /// without any stress rule the result stays `None` (not a forced 50). 0 turns the guard off,
    /// as in the reference prototype, which only reports it separately.
    pub constrained_floor: f32,
}

/// Why a rule base cannot be used as intended (see [`RuleBase::validate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FuzzyError {
    /// More than [`MAX_VARS`] variables.
    TooManyVars(usize),
    /// More than [`MAX_RULES`] rules.
    TooManyRules(usize),
    /// A rule names a variable that does not exist.
    UnknownVar {
        /// The rule.
        rule: &'static str,
        /// The index it names.
        var: usize,
    },
    /// A rule nests deeper than [`MAX_DEPTH`] or has an empty AND / OR.
    BadExpr {
        /// The rule.
        rule: &'static str,
    },
    /// A rule weight is negative or not finite.
    BadWeight {
        /// The rule.
        rule: &'static str,
    },
}

impl fmt::Display for FuzzyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            FuzzyError::TooManyVars(n) => write!(f, "{n} variables (at most {MAX_VARS})"),
            FuzzyError::TooManyRules(n) => write!(f, "{n} rules (at most {MAX_RULES})"),
            FuzzyError::UnknownVar { rule, var } => {
                write!(f, "rule {rule} names variable {var}, which does not exist")
            }
            FuzzyError::BadExpr { rule } => {
                write!(f, "rule {rule} nests too deep or has an empty and/or")
            }
            FuzzyError::BadWeight { rule } => write!(f, "rule {rule} has a bad weight"),
        }
    }
}

impl std::error::Error for FuzzyError {}

impl RuleBase<'_> {
    /// Checks the limits and that every rule names existing variables. An [`Engine`] never
    /// panics on an invalid base (unknown variables count as missing, rules beyond the limit
    /// still count but are not listed), but its answers are then not what was meant.
    pub fn validate(&self) -> Result<(), FuzzyError> {
        if self.vars.len() > MAX_VARS {
            return Err(FuzzyError::TooManyVars(self.vars.len()));
        }
        if self.rules.len() > MAX_RULES {
            return Err(FuzzyError::TooManyRules(self.rules.len()));
        }
        for r in self.rules {
            if !(r.weight.is_finite() && r.weight >= 0.0) {
                return Err(FuzzyError::BadWeight { rule: r.name });
            }
            check_expr(&r.when, self.vars.len(), r.name, 0)?;
        }
        Ok(())
    }

    /// The text of a rule by name.
    pub fn rule_text(&self, name: &str) -> Option<&'static str> {
        self.rules.iter().find(|r| r.name == name).map(|r| r.text)
    }
}

fn check_expr(
    e: &Expr<'_>,
    n_vars: usize,
    rule: &'static str,
    depth: u8,
) -> Result<(), FuzzyError> {
    if depth > MAX_DEPTH {
        return Err(FuzzyError::BadExpr { rule });
    }
    match *e {
        Expr::Is(v, _) => {
            if v.0 >= n_vars {
                return Err(FuzzyError::UnknownVar { rule, var: v.0 });
            }
        }
        Expr::Not(inner) => check_expr(inner, n_vars, rule, depth + 1)?,
        Expr::All(items) | Expr::Any(items) => {
            if items.is_empty() {
                return Err(FuzzyError::BadExpr { rule });
            }
            for it in items {
                check_expr(it, n_vars, rule, depth + 1)?;
            }
        }
    }
    Ok(())
}

/// Settings of an [`Engine`] that are not part of the model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// See [`FIRED_MIN`].
    pub fired_min: f32,
    /// See [`BAND_SIGMA`].
    pub band_sigma: f32,
}

impl Config {
    /// The module constants, usable in `const` context.
    pub const DEFAULT: Config = Config {
        fired_min: FIRED_MIN,
        band_sigma: BAND_SIGMA,
    };
}

impl Default for Config {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A rule that fired, with its strength (rounded to three decimals).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fired {
    /// The rule name ([`GUARD_NAME`] for the constrained guard).
    pub name: &'static str,
    /// Strength after the weight, 0 to 1.
    pub strength: f32,
}

impl Fired {
    const NONE: Fired = Fired {
        name: "",
        strength: 0.0,
    };
}

/// Degrees of the stress terms: the activation of each output term after the rules (the
/// "gradient" between low, medium and high).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Degrees {
    /// Low stress (calm).
    pub low: f32,
    /// Medium stress.
    pub medium: f32,
    /// High stress.
    pub high: f32,
}

impl Degrees {
    /// The degree of one term.
    pub fn get(&self, t: Term) -> f32 {
        match t {
            Term::Low => self.low,
            Term::Medium => self.medium,
            Term::High => self.high,
        }
    }

    /// The term with the largest degree (the first one on ties, low before high).
    pub fn top(&self) -> Term {
        let mut best = Term::Low;
        for t in Term::ALL {
            if self.get(t) > self.get(best) {
                best = t;
            }
        }
        best
    }
}

/// The result of one evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    /// Stress, 0 to 100; `None` when no stress rule could run or none was active.
    pub stress: Option<f32>,
    /// Lower edge of the uncertainty band (equal to `stress` without a band).
    pub lo: Option<f32>,
    /// Upper edge of the uncertainty band (equal to `stress` without a band).
    pub hi: Option<f32>,
    /// Degrees of low, medium and high stress.
    pub degrees: Degrees,
    /// Possibly restricted speech, 0 to 1.
    pub constrained: f32,
    fired: [Fired; MAX_FIRED],
    n_fired: usize,
}

impl Outcome {
    const EMPTY: Outcome = Outcome {
        stress: None,
        lo: None,
        hi: None,
        degrees: Degrees {
            low: 0.0,
            medium: 0.0,
            high: 0.0,
        },
        constrained: 0.0,
        fired: [Fired::NONE; MAX_FIRED],
        n_fired: 0,
    };

    /// The rules that fired above [`Config::fired_min`]. When there is a stress they are
    /// sorted strongest first (ties keep rule order); otherwise they are in rule order.
    pub fn fired(&self) -> &[Fired] {
        &self.fired[..self.n_fired.min(MAX_FIRED)]
    }

    /// Whether the named rule is in the fired list.
    pub fn has_fired(&self, name: &str) -> bool {
        self.fired().iter().any(|f| f.name == name)
    }

    /// Strength of the named rule in the fired list.
    pub fn strength(&self, name: &str) -> Option<f32> {
        self.fired()
            .iter()
            .find(|f| f.name == name)
            .map(|f| f.strength)
    }

    fn push(&mut self, name: &'static str, strength: f64) {
        if self.n_fired < MAX_FIRED {
            self.fired[self.n_fired] = Fired {
                name,
                strength: crate::narrow(round3(strength)),
            };
            self.n_fired += 1;
        }
    }

    /// Stable insertion sort by strength, strongest first (no allocation).
    fn sort_fired(&mut self) {
        let n = self.n_fired.min(MAX_FIRED);
        for i in 1..n {
            let mut j = i;
            while j > 0 && self.fired[j - 1].strength < self.fired[j].strength {
                self.fired.swap(j - 1, j);
                j -= 1;
            }
        }
    }
}

/// A rule base ready to evaluate: the output terms are sampled once on the grid.
#[derive(Debug, Clone, Copy)]
pub struct Engine<'a> {
    base: RuleBase<'a>,
    config: Config,
    table: [[f64; GRID_N]; 3],
}

/// Grid point `i`, as `numpy.linspace(0, 100, 201)` gives it (exact: the step is 0.5).
#[allow(clippy::cast_precision_loss)] // i < 201, exact in f64
fn grid(i: usize) -> f64 {
    i as f64 * 0.5
}

impl<'a> Engine<'a> {
    /// An engine with the default [`Config`].
    pub fn new(base: RuleBase<'a>) -> Self {
        Self::with_config(base, Config::DEFAULT)
    }

    /// An engine with explicit settings.
    pub fn with_config(base: RuleBase<'a>, config: Config) -> Self {
        let mut table = [[0.0; GRID_N]; 3];
        for (t, row) in table.iter_mut().enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v = base.stress_terms[t].eval(grid(i));
            }
        }
        Self {
            base,
            config,
            table,
        }
    }

    /// The rule base.
    pub fn base(&self) -> &RuleBase<'a> {
        &self.base
    }

    /// The settings.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Evaluates the rules on `inputs` (indexed like [`RuleBase::vars`]; a short slice means
    /// the rest is missing). The band edges equal the stress.
    pub fn infer(&self, inputs: &[Option<f32>]) -> Outcome {
        let mut out = Outcome::EMPTY;
        let mut act = [0.0f64; 3];
        let mut constrained = 0.0f64;
        let mut any_stress = false;
        let fired_min = f64::from(self.config.fired_min);
        for r in self.base.rules {
            let Some(best) = self.eval(&r.when, inputs, 0) else {
                continue;
            };
            let s = best * f64::from(r.weight);
            match r.then {
                Then::Constrained => constrained = constrained.max(s),
                Then::Stress(t) => {
                    any_stress = true;
                    let i = t.index();
                    act[i] = act[i].max(s);
                }
            }
            if s > fired_min {
                out.push(r.name, s);
            }
        }
        let floor = f64::from(self.base.constrained_floor);
        if floor > 0.0 && constrained > 0.0 {
            let c = constrained.min(1.0);
            let raise = floor * c * guard_on(c);
            let low = act[0].min(1.0 - c);
            let medium = act[1].max(raise);
            // exact comparison on purpose: did the guard change a degree at all?
            #[allow(clippy::float_cmp)]
            let changed = low != act[0] || medium != act[1];
            if changed && c > fired_min {
                out.push(GUARD_NAME, c);
            }
            act[0] = low;
            act[1] = medium;
            any_stress |= raise > 0.0;
        }
        out.degrees = Degrees {
            low: crate::narrow(act[0]),
            medium: crate::narrow(act[1]),
            high: crate::narrow(act[2]),
        };
        out.constrained = crate::narrow(constrained);
        let max_act = act[0].max(act[1]).max(act[2]);
        if !any_stress || max_act == 0.0 {
            return out;
        }
        let mut agg = [0.0f64; GRID_N];
        let mut moment = [0.0f64; GRID_N];
        for (i, (a_slot, m_slot)) in agg.iter_mut().zip(moment.iter_mut()).enumerate() {
            let mut a = 0.0f64;
            for (row, act_t) in self.table.iter().zip(act.iter()) {
                a = a.max(row[i].min(*act_t));
            }
            *a_slot = a;
            *m_slot = a * grid(i);
        }
        let den = np_sum(&agg);
        if den > 0.0 {
            let s = crate::narrow(np_sum(&moment) / den);
            out.stress = Some(s);
            out.lo = Some(s);
            out.hi = Some(s);
        }
        out.sort_fired();
        out
    }

    /// Evaluates with an uncertainty band. `sd` holds the standard deviation of each input
    /// (same indexing; `None` means unknown). Each input with a known deviation and a nonzero
    /// [`VarDef::direction`] is moved by `band_sigma * direction * sd`, up for `hi` and down for
    /// `lo`. When there is a stress, the band is the smallest and largest of the three results;
    /// without one, `lo` and `hi` are the shifted results as they are.
    pub fn infer_band(&self, inputs: &[Option<f32>], sd: &[Option<f32>]) -> Outcome {
        #[cfg(feature = "calib-trace")]
        trace::record(inputs);
        let mut out = self.infer(inputs);
        let k = self.config.band_sigma;
        let hi = self.infer(&self.shifted(inputs, sd, k)).stress;
        let lo = self.infer(&self.shifted(inputs, sd, -k)).stress;
        if let Some(s) = out.stress {
            let (a, b) = (lo.unwrap_or(s), hi.unwrap_or(s));
            out.lo = Some(s.min(a).min(b));
            out.hi = Some(s.max(a).max(b));
        } else {
            out.lo = lo;
            out.hi = hi;
        }
        out
    }

    fn shifted(
        &self,
        inputs: &[Option<f32>],
        sd: &[Option<f32>],
        k: f32,
    ) -> [Option<f32>; MAX_VARS] {
        let mut x = [None; MAX_VARS];
        for (slot, v) in x.iter_mut().zip(inputs.iter()) {
            *slot = *v;
        }
        for (i, def) in self.base.vars.iter().enumerate().take(MAX_VARS) {
            if def.direction == 0 {
                continue;
            }
            if let (Some(v), Some(s)) = (x[i], sd.get(i).copied().flatten())
                && !s.is_nan()
            {
                let moved = f64::from(v) + f64::from(k) * f64::from(def.direction) * f64::from(s);
                x[i] = Some(crate::narrow(moved));
            }
        }
        x
    }

    fn eval(&self, e: &Expr<'_>, x: &[Option<f32>], depth: u8) -> Option<f64> {
        if depth > MAX_DEPTH {
            return None;
        }
        match *e {
            Expr::Is(v, t) => {
                let def = self.base.vars.get(v.0)?;
                let value = x.get(v.0).copied().flatten()?;
                if value.is_nan() {
                    return None;
                }
                Some(def.terms[t.index()].eval(f64::from(value)))
            }
            Expr::Not(inner) => self.eval(inner, x, depth + 1).map(|s| 1.0 - s),
            Expr::All(items) => {
                if items.is_empty() {
                    return None;
                }
                let mut m = f64::INFINITY;
                for it in items {
                    m = m.min(self.eval(it, x, depth + 1)?);
                }
                Some(m)
            }
            Expr::Any(items) => {
                let mut best: Option<f64> = None;
                for it in items {
                    if let Some(s) = self.eval(it, x, depth + 1) {
                        best = Some(best.map_or(s, |b| b.max(s)));
                    }
                }
                best
            }
        }
    }
}

/// Sum in numpy's order (`pairwise_sum` for contiguous doubles: blocks of at most 128 with eight
/// accumulators, split in halves rounded to a multiple of 8 above that), so the centroid matches
/// the reference to the last bit.
fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for v in a {
            res += *v;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let full = n - n % 8;
        let mut i = 8;
        while i < full {
            for (rj, v) in r.iter_mut().zip(&a[i..i + 8]) {
                *rj += *v;
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for v in &a[full..] {
            res += *v;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// Rounds to three decimals like Python's `round(x, 3)` (nearest decimal to the exact binary
/// value, ties to even), through a stack buffer.
fn round3(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 1e15 {
        return x;
    }
    let mut buf = StackStr { b: [0; 32], n: 0 };
    if write!(buf, "{x:.3}").is_err() {
        return x;
    }
    std::str::from_utf8(&buf.b[..buf.n])
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(x)
}

struct StackStr {
    b: [u8; 32],
    n: usize,
}

impl fmt::Write for StackStr {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let end = self.n + s.len();
        if end > self.b.len() {
            return Err(fmt::Error);
        }
        self.b[self.n..end].copy_from_slice(s.as_bytes());
        self.n = end;
        Ok(())
    }
}

/// Builds an [`Expr`] from words: `and(...)`, `or(...)`, `not(...)` and `VAR.is(TERM)`, where
/// `VAR` is a [`Var`] constant in scope (a plain identifier) and `TERM` a [`Term`] expression.
/// Built from constants, the result can be used in a `static`.
///
/// ```
/// use magpie::fuzzy::{Expr, Var, HIGH, LOW};
/// const A: Var = Var(0);
/// const B: Var = Var(1);
/// let e: Expr<'static> = magpie::fuzzy_expr!(or(and(A.is(HIGH), B.is(HIGH)), not(A.is(LOW))));
/// assert!(matches!(e, Expr::Any(parts) if parts.len() == 2));
/// ```
#[macro_export]
macro_rules! fuzzy_expr {
    (@list [$($acc:expr),*]) => {
        &[$($acc),*]
    };
    (@list [$($acc:expr),*] $op:ident ( $($inner:tt)* ) $(, $($rest:tt)*)?) => {
        $crate::fuzzy_expr!(@list [$($acc,)* $crate::fuzzy_expr!($op($($inner)*))] $($($rest)*)?)
    };
    (@list [$($acc:expr),*] $v:ident . is ( $t:expr ) $(, $($rest:tt)*)?) => {
        $crate::fuzzy_expr!(@list [$($acc,)* $crate::fuzzy::Expr::Is($v, $t)] $($($rest)*)?)
    };
    (and ( $($inner:tt)* )) => {
        $crate::fuzzy::Expr::All($crate::fuzzy_expr!(@list [] $($inner)*))
    };
    (or ( $($inner:tt)* )) => {
        $crate::fuzzy::Expr::Any($crate::fuzzy_expr!(@list [] $($inner)*))
    };
    (not ( $($inner:tt)* )) => {
        $crate::fuzzy::Expr::Not(&$crate::fuzzy_expr!($($inner)*))
    };
    ($v:ident . is ( $t:expr )) => {
        $crate::fuzzy::Expr::Is($v, $t)
    };
}

/// Builds a [`Rule`] that reads like a sentence:
///
/// * `rule!("name", "text", CONDITION => stress.is(TERM))`
/// * `rule!("text", CONDITION => stress.is(TERM))` (the text is also the name)
/// * `... => constrained` for restricted speech
/// * `... => stress.is(TERM), weight = 0.5` for a weaker rule (the default weight is 1)
///
/// The condition is written as in [`fuzzy_expr!`](crate::fuzzy_expr).
///
/// ```
/// use magpie::fuzzy::{Then, Var, HIGH, LOW, YES};
/// const PITCH: Var = Var(0);
/// const LOUD: Var = Var(1);
/// const CRY: Var = Var(2);
/// let r = magpie::rule!("R2", "crying detected", CRY.is(YES) => stress.is(HIGH));
/// assert_eq!(r.then, Then::Stress(HIGH));
/// let q = magpie::rule!("quieter and lower", and(LOUD.is(LOW), PITCH.is(LOW)) => constrained, weight = 0.5);
/// assert_eq!(q.weight, 0.5);
/// assert_eq!(q.name, "quieter and lower");
/// ```
#[macro_export]
macro_rules! rule {
    (@then stress . is ( $t:expr ) $(, weight = $w:expr)?) => {
        $crate::fuzzy::Then::Stress($t)
    };
    (@then constrained $(, weight = $w:expr)?) => {
        $crate::fuzzy::Then::Constrained
    };
    (@weight stress . is ( $t:expr )) => {
        1.0
    };
    (@weight stress . is ( $t:expr ), weight = $w:expr) => {
        $w
    };
    (@weight constrained) => {
        1.0
    };
    (@weight constrained, weight = $w:expr) => {
        $w
    };
    (@body $name:literal, $text:literal, $op:ident ( $($inner:tt)* ) => $($target:tt)+) => {
        $crate::fuzzy::Rule {
            name: $name,
            text: $text,
            when: $crate::fuzzy_expr!($op($($inner)*)),
            then: $crate::rule!(@then $($target)+),
            weight: $crate::rule!(@weight $($target)+),
        }
    };
    (@body $name:literal, $text:literal, $v:ident . is ( $t:expr ) => $($target:tt)+) => {
        $crate::fuzzy::Rule {
            name: $name,
            text: $text,
            when: $crate::fuzzy::Expr::Is($v, $t),
            then: $crate::rule!(@then $($target)+),
            weight: $crate::rule!(@weight $($target)+),
        }
    };
    ($name:literal, $text:literal, $($rest:tt)+) => {
        $crate::rule!(@body $name, $text, $($rest)+)
    };
    ($text:literal, $($rest:tt)+) => {
        $crate::rule!(@body $text, $text, $($rest)+)
    };
}
