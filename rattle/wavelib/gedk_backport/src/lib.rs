//! Pure-Rust GEDK port of `rafat/wavelib` (commit `7f61bf592f3c470b2a7d8199431fde821d7253ac`).
//!
//! Covers `f64` direct-convolution 1D DWT/IDWT (`haar`, `db4`, `sym4`; `per` and `sym`
//! boundary extensions) and 1D MODWT/IMODWT (`per` boundary extension).

pub mod dsp;
#[cfg(feature = "rattle")]
pub mod rattle_bridge;
pub mod ui;

pub use dsp::{
    Extension, Method, WaveFilter, Wavelet, dwt, dwt_lengths, dwt_outlength, dwt_per_kernel,
    dwt_sym_kernel, idwt, idwt_per_kernel, idwt_sym_kernel, imodwt, imodwt_per_kernel, modwt,
    modwt_lengths, modwt_outlength, modwt_per_kernel, wave_filter, wmaxiter,
};
pub use ui::WavelibView;
