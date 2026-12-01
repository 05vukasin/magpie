//! The library behind `magpie-cli`: a WAV reader ([`wav`]), the code that feeds a call to the
//! engine with known speaker turns ([`run`]), the evaluation harness metrics ([`eval`]) and a
//! simulated telephone channel for it ([`phone`]).
//! The binary is a thin layer over these modules, so all of it can be tested.
#![forbid(unsafe_code)]

#[cfg(feature = "calib")]
pub mod calib;
pub mod eval;
#[cfg(feature = "calib")]
pub mod events_calib;
#[cfg(feature = "calib")]
pub mod peaks;
pub mod phone;
pub mod run;
pub mod wav;

/// A count as `f64` (exact below 2^53, far beyond any sample or frame count here).
#[allow(clippy::cast_precision_loss)] // counts stay far below 2^53
#[inline]
pub(crate) fn count_f64(n: usize) -> f64 {
    n as f64
}

/// Milliseconds as seconds.
#[allow(clippy::cast_precision_loss)] // call times stay far below 2^53 ms
#[inline]
pub(crate) fn ms_to_s(ms: u64) -> f64 {
    ms as f64 / 1000.0
}
