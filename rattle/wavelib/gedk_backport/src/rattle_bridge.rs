//! Optional FFI bridge to the proved Rattle `wavelib` kernels.
//!
//! Runtime selection via `WAVELIB_RATTLE`:
//! - `rust` (default): pure-Rust implementation
//! - `dwt`: proved scalar Rattle DWT/IDWT (`wavelib_dwt_core`) + pure-Rust MODWT
//! - `modwt`: pure-Rust DWT/IDWT + proved scalar Rattle MODWT/IMODWT (`wavelib_modwt_core`)
//! - `all`: proved scalar Rattle kernels for both DWT/IDWT and MODWT/IMODWT
//! - `opt`: proved AVX2 `f64x4` SIMD Rattle kernels (`wavelib_opt`)

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Dwt,
    Modwt,
    All,
    Opt,
}

#[inline]
pub fn current_mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("WAVELIB_RATTLE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("dwt") => RattleMode::Dwt,
            Some("modwt") => RattleMode::Modwt,
            Some("all") => RattleMode::All,
            Some("opt") => RattleMode::Opt,
            _ => RattleMode::Rust,
        }
    })
}

unsafe extern "C" {
    fn wavelib_rattle_dwt_per_base(
        inp_ptr: *const f64,
        inp_len: usize,
        lpd_ptr: *const f64,
        lpd_len: usize,
        hpd_ptr: *const f64,
        hpd_len: usize,
        ca_ptr: *mut f64,
        ca_len: usize,
        cd_ptr: *mut f64,
        cd_len: usize,
    );
    fn wavelib_rattle_dwt_sym_base(
        inp_ptr: *const f64,
        inp_len: usize,
        lpd_ptr: *const f64,
        lpd_len: usize,
        hpd_ptr: *const f64,
        hpd_len: usize,
        ca_ptr: *mut f64,
        ca_len: usize,
        cd_ptr: *mut f64,
        cd_len: usize,
    );
    fn wavelib_rattle_idwt_per_base(
        ca_ptr: *const f64,
        ca_len: usize,
        cd_ptr: *const f64,
        cd_len: usize,
        lpr_ptr: *const f64,
        lpr_len: usize,
        hpr_ptr: *const f64,
        hpr_len: usize,
        x_lp_ptr: *mut f64,
        x_lp_len: usize,
    );
    fn wavelib_rattle_idwt_sym_base(
        ca_ptr: *const f64,
        ca_len: usize,
        cd_ptr: *const f64,
        cd_len: usize,
        lpr_ptr: *const f64,
        lpr_len: usize,
        hpr_ptr: *const f64,
        hpr_len: usize,
        x_lp_ptr: *mut f64,
        x_lp_len: usize,
    );
    fn wavelib_rattle_modwt_per_base(
        m: usize,
        inp_ptr: *const f64,
        inp_len: usize,
        filt_l_ptr: *const f64,
        filt_l_len: usize,
        filt_h_ptr: *const f64,
        filt_h_len: usize,
        ca_ptr: *mut f64,
        ca_len: usize,
        cd_ptr: *mut f64,
        cd_len: usize,
    );
    fn wavelib_rattle_imodwt_per_base(
        m: usize,
        ca_ptr: *const f64,
        ca_len: usize,
        cd_ptr: *const f64,
        cd_len: usize,
        filt_l_ptr: *const f64,
        filt_l_len: usize,
        filt_h_ptr: *const f64,
        filt_h_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );

    fn wavelib_rattle_dwt_per_opt(
        inp_ptr: *const f64,
        inp_len: usize,
        lpd_ptr: *const f64,
        lpd_len: usize,
        hpd_ptr: *const f64,
        hpd_len: usize,
        ca_ptr: *mut f64,
        ca_len: usize,
        cd_ptr: *mut f64,
        cd_len: usize,
    );
    fn wavelib_rattle_dwt_sym_opt(
        inp_ptr: *const f64,
        inp_len: usize,
        lpd_ptr: *const f64,
        lpd_len: usize,
        hpd_ptr: *const f64,
        hpd_len: usize,
        ca_ptr: *mut f64,
        ca_len: usize,
        cd_ptr: *mut f64,
        cd_len: usize,
    );
    fn wavelib_rattle_idwt_per_opt(
        ca_ptr: *const f64,
        ca_len: usize,
        cd_ptr: *const f64,
        cd_len: usize,
        lpr_ptr: *const f64,
        lpr_len: usize,
        hpr_ptr: *const f64,
        hpr_len: usize,
        x_lp_ptr: *mut f64,
        x_lp_len: usize,
    );
    fn wavelib_rattle_idwt_sym_opt(
        ca_ptr: *const f64,
        ca_len: usize,
        cd_ptr: *const f64,
        cd_len: usize,
        lpr_ptr: *const f64,
        lpr_len: usize,
        hpr_ptr: *const f64,
        hpr_len: usize,
        x_lp_ptr: *mut f64,
        x_lp_len: usize,
    );
    fn wavelib_rattle_modwt_per_opt(
        m: usize,
        inp_ptr: *const f64,
        inp_len: usize,
        filt_l_ptr: *const f64,
        filt_l_len: usize,
        filt_h_ptr: *const f64,
        filt_h_len: usize,
        ca_ptr: *mut f64,
        ca_len: usize,
        cd_ptr: *mut f64,
        cd_len: usize,
    );
    fn wavelib_rattle_imodwt_per_opt(
        m: usize,
        ca_ptr: *const f64,
        ca_len: usize,
        cd_ptr: *const f64,
        cd_len: usize,
        filt_l_ptr: *const f64,
        filt_l_len: usize,
        filt_h_ptr: *const f64,
        filt_h_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );
}

#[inline]
pub fn dwt_per_base(inp: &[f64], lpd: &[f64], hpd: &[f64], ca: &mut [f64], cd: &mut [f64]) {
    unsafe {
        wavelib_rattle_dwt_per_base(
            inp.as_ptr(),
            inp.len(),
            lpd.as_ptr(),
            lpd.len(),
            hpd.as_ptr(),
            hpd.len(),
            ca.as_mut_ptr(),
            ca.len(),
            cd.as_mut_ptr(),
            cd.len(),
        );
    }
}

#[inline]
pub fn dwt_sym_base(inp: &[f64], lpd: &[f64], hpd: &[f64], ca: &mut [f64], cd: &mut [f64]) {
    unsafe {
        wavelib_rattle_dwt_sym_base(
            inp.as_ptr(),
            inp.len(),
            lpd.as_ptr(),
            lpd.len(),
            hpd.as_ptr(),
            hpd.len(),
            ca.as_mut_ptr(),
            ca.len(),
            cd.as_mut_ptr(),
            cd.len(),
        );
    }
}

#[inline]
pub fn idwt_per_base(ca: &[f64], cd: &[f64], lpr: &[f64], hpr: &[f64], x_lp: &mut [f64]) {
    unsafe {
        wavelib_rattle_idwt_per_base(
            ca.as_ptr(),
            ca.len(),
            cd.as_ptr(),
            cd.len(),
            lpr.as_ptr(),
            lpr.len(),
            hpr.as_ptr(),
            hpr.len(),
            x_lp.as_mut_ptr(),
            x_lp.len(),
        );
    }
}

#[inline]
pub fn idwt_sym_base(ca: &[f64], cd: &[f64], lpr: &[f64], hpr: &[f64], x_lp: &mut [f64]) {
    unsafe {
        wavelib_rattle_idwt_sym_base(
            ca.as_ptr(),
            ca.len(),
            cd.as_ptr(),
            cd.len(),
            lpr.as_ptr(),
            lpr.len(),
            hpr.as_ptr(),
            hpr.len(),
            x_lp.as_mut_ptr(),
            x_lp.len(),
        );
    }
}

#[inline]
pub fn modwt_per_base(
    m: usize,
    inp: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
) {
    unsafe {
        wavelib_rattle_modwt_per_base(
            m,
            inp.as_ptr(),
            inp.len(),
            filt_l.as_ptr(),
            filt_l.len(),
            filt_h.as_ptr(),
            filt_h.len(),
            ca.as_mut_ptr(),
            ca.len(),
            cd.as_mut_ptr(),
            cd.len(),
        );
    }
}

#[inline]
pub fn imodwt_per_base(
    m: usize,
    ca: &[f64],
    cd: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    out: &mut [f64],
) {
    unsafe {
        wavelib_rattle_imodwt_per_base(
            m,
            ca.as_ptr(),
            ca.len(),
            cd.as_ptr(),
            cd.len(),
            filt_l.as_ptr(),
            filt_l.len(),
            filt_h.as_ptr(),
            filt_h.len(),
            out.as_mut_ptr(),
            out.len(),
        );
    }
}

#[inline]
pub fn dwt_per_opt(inp: &[f64], lpd: &[f64], hpd: &[f64], ca: &mut [f64], cd: &mut [f64]) {
    unsafe {
        wavelib_rattle_dwt_per_opt(
            inp.as_ptr(),
            inp.len(),
            lpd.as_ptr(),
            lpd.len(),
            hpd.as_ptr(),
            hpd.len(),
            ca.as_mut_ptr(),
            ca.len(),
            cd.as_mut_ptr(),
            cd.len(),
        );
    }
}

#[inline]
pub fn dwt_sym_opt(inp: &[f64], lpd: &[f64], hpd: &[f64], ca: &mut [f64], cd: &mut [f64]) {
    unsafe {
        wavelib_rattle_dwt_sym_opt(
            inp.as_ptr(),
            inp.len(),
            lpd.as_ptr(),
            lpd.len(),
            hpd.as_ptr(),
            hpd.len(),
            ca.as_mut_ptr(),
            ca.len(),
            cd.as_mut_ptr(),
            cd.len(),
        );
    }
}

#[inline]
pub fn idwt_per_opt(ca: &[f64], cd: &[f64], lpr: &[f64], hpr: &[f64], x_lp: &mut [f64]) {
    unsafe {
        wavelib_rattle_idwt_per_opt(
            ca.as_ptr(),
            ca.len(),
            cd.as_ptr(),
            cd.len(),
            lpr.as_ptr(),
            lpr.len(),
            hpr.as_ptr(),
            hpr.len(),
            x_lp.as_mut_ptr(),
            x_lp.len(),
        );
    }
}

#[inline]
pub fn idwt_sym_opt(ca: &[f64], cd: &[f64], lpr: &[f64], hpr: &[f64], x_lp: &mut [f64]) {
    unsafe {
        wavelib_rattle_idwt_sym_opt(
            ca.as_ptr(),
            ca.len(),
            cd.as_ptr(),
            cd.len(),
            lpr.as_ptr(),
            lpr.len(),
            hpr.as_ptr(),
            hpr.len(),
            x_lp.as_mut_ptr(),
            x_lp.len(),
        );
    }
}

#[inline]
pub fn modwt_per_opt(
    m: usize,
    inp: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
) {
    unsafe {
        wavelib_rattle_modwt_per_opt(
            m,
            inp.as_ptr(),
            inp.len(),
            filt_l.as_ptr(),
            filt_l.len(),
            filt_h.as_ptr(),
            filt_h.len(),
            ca.as_mut_ptr(),
            ca.len(),
            cd.as_mut_ptr(),
            cd.len(),
        );
    }
}

#[inline]
pub fn imodwt_per_opt(
    m: usize,
    ca: &[f64],
    cd: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    out: &mut [f64],
) {
    unsafe {
        wavelib_rattle_imodwt_per_opt(
            m,
            ca.as_ptr(),
            ca.len(),
            cd.as_ptr(),
            cd.len(),
            filt_l.as_ptr(),
            filt_l.len(),
            filt_h.as_ptr(),
            filt_h.len(),
            out.as_mut_ptr(),
            out.len(),
        );
    }
}
