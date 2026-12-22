//! C ABI staticlib wrapper exposing the pure-Rust Bucket-A backport in
//! `wavelib_gedk` (zero Rattle dependency, runtime AVX2 dispatch + scalar fallback).

use std::slice;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn wavelib_backport_dwt_per(
    inp: *const f64,
    inp_len: usize,
    lpd: *const f64,
    lpd_len: usize,
    hpd: *const f64,
    hpd_len: usize,
    ca: *mut f64,
    ca_len: usize,
    cd: *mut f64,
    cd_len: usize,
) {
    let inp_s = unsafe { slice::from_raw_parts(inp, inp_len) };
    let lpd_s = unsafe { slice::from_raw_parts(lpd, lpd_len) };
    let hpd_s = unsafe { slice::from_raw_parts(hpd, hpd_len) };
    let ca_s = unsafe { slice::from_raw_parts_mut(ca, ca_len) };
    let cd_s = unsafe { slice::from_raw_parts_mut(cd, cd_len) };
    wavelib_gedk::dsp::dwt_per_kernel(inp_s, lpd_s, hpd_s, ca_s, cd_s);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn wavelib_backport_dwt_sym(
    inp: *const f64,
    inp_len: usize,
    lpd: *const f64,
    lpd_len: usize,
    hpd: *const f64,
    hpd_len: usize,
    ca: *mut f64,
    ca_len: usize,
    cd: *mut f64,
    cd_len: usize,
) {
    let inp_s = unsafe { slice::from_raw_parts(inp, inp_len) };
    let lpd_s = unsafe { slice::from_raw_parts(lpd, lpd_len) };
    let hpd_s = unsafe { slice::from_raw_parts(hpd, hpd_len) };
    let ca_s = unsafe { slice::from_raw_parts_mut(ca, ca_len) };
    let cd_s = unsafe { slice::from_raw_parts_mut(cd, cd_len) };
    wavelib_gedk::dsp::dwt_sym_kernel(inp_s, lpd_s, hpd_s, ca_s, cd_s);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn wavelib_backport_idwt_per(
    ca: *const f64,
    ca_len: usize,
    cd: *const f64,
    cd_len: usize,
    lpr: *const f64,
    lpr_len: usize,
    hpr: *const f64,
    hpr_len: usize,
    x_lp: *mut f64,
    x_lp_len: usize,
) {
    let ca_s = unsafe { slice::from_raw_parts(ca, ca_len) };
    let cd_s = unsafe { slice::from_raw_parts(cd, cd_len) };
    let lpr_s = unsafe { slice::from_raw_parts(lpr, lpr_len) };
    let hpr_s = unsafe { slice::from_raw_parts(hpr, hpr_len) };
    let x_lp_s = unsafe { slice::from_raw_parts_mut(x_lp, x_lp_len) };
    wavelib_gedk::dsp::idwt_per_kernel(ca_s, cd_s, lpr_s, hpr_s, x_lp_s);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn wavelib_backport_idwt_sym(
    ca: *const f64,
    ca_len: usize,
    cd: *const f64,
    cd_len: usize,
    lpr: *const f64,
    lpr_len: usize,
    hpr: *const f64,
    hpr_len: usize,
    x_lp: *mut f64,
    x_lp_len: usize,
) {
    let ca_s = unsafe { slice::from_raw_parts(ca, ca_len) };
    let cd_s = unsafe { slice::from_raw_parts(cd, cd_len) };
    let lpr_s = unsafe { slice::from_raw_parts(lpr, lpr_len) };
    let hpr_s = unsafe { slice::from_raw_parts(hpr, hpr_len) };
    let x_lp_s = unsafe { slice::from_raw_parts_mut(x_lp, x_lp_len) };
    wavelib_gedk::dsp::idwt_sym_kernel(ca_s, cd_s, lpr_s, hpr_s, x_lp_s);
}
