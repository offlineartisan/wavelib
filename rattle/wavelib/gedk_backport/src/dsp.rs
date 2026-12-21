//! Pure-Rust `f64` direct-convolution 1D DWT/IDWT and MODWT/IMODWT port of
//! `rafat/wavelib` (commit `7f61bf592f3c470b2a7d8199431fde821d7253ac`, BSD-3-Clause).
//!
//! Embedded filter tables are exact IEEE-754 `f64` bit patterns matching
//! `wave_init("haar" | "db4" | "sym4")` / `oracle/golden/filt_*.bin`.

use std::cell::RefCell;

thread_local! {
    static WORK_SCRATCH: RefCell<(Vec<f64>, Vec<f64>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

#[inline]
fn with_scratch_pair<R, F>(len_a: usize, len_b: usize, f: F) -> R
where
    F: for<'a> FnOnce(&'a mut [f64], &'a mut [f64]) -> R,
{
    WORK_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let (a, b) = &mut *guard;
            if a.len() < len_a {
                a.resize(len_a, 0.0);
            }
            if b.len() < len_b {
                b.resize(len_b, 0.0);
            }
            f(&mut a[..len_a], &mut b[..len_b])
        } else {
            let mut a = vec![0.0; len_a];
            let mut b = vec![0.0; len_b];
            f(&mut a, &mut b)
        }
    })
}

/// Supported orthogonal wavelets from upstream `wavefilt.c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Wavelet {
    Haar,
    Db4,
    Sym4,
}

impl Wavelet {
    pub fn name(self) -> &'static str {
        match self {
            Wavelet::Haar => "haar",
            Wavelet::Db4 => "db4",
            Wavelet::Sym4 => "sym4",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "haar" => Some(Wavelet::Haar),
            "db4" => Some(Wavelet::Db4),
            "sym4" => Some(Wavelet::Sym4),
            _ => None,
        }
    }
}

/// Supported DWT boundary extension modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Extension {
    Per,
    Sym,
}

impl Extension {
    pub fn name(self) -> &'static str {
        match self {
            Extension::Per => "per",
            Extension::Sym => "sym",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "per" => Some(Extension::Per),
            "sym" => Some(Extension::Sym),
            _ => None,
        }
    }
}

/// Supported 1D discrete wavelet transform methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Method {
    Dwt,
    Modwt,
}

/// Decomposition and reconstruction filter bank for a wavelet.
#[derive(Debug, Clone, Copy)]
pub struct WaveFilter {
    pub name: &'static str,
    pub filtlength: usize,
    pub lpd: &'static [f64],
    pub hpd: &'static [f64],
    pub lpr: &'static [f64],
    pub hpr: &'static [f64],
}

// Exact upstream IEEE-754 f64 filter coefficients (`oracle/golden/filt_*.bin`).

const HAAR_LPD: [f64; 2] = [
    f64::from_bits(0x3fe6_a09e_667f_3bcd), //  7.07106781186547573e-01
    f64::from_bits(0x3fe6_a09e_667f_3bcd), //  7.07106781186547573e-01
];

const HAAR_HPD: [f64; 2] = [
    f64::from_bits(0xbfe6_a09e_667f_3bcd), // -7.07106781186547573e-01
    f64::from_bits(0x3fe6_a09e_667f_3bcd), //  7.07106781186547573e-01
];

const HAAR_LPR: [f64; 2] = [
    f64::from_bits(0x3fe6_a09e_667f_3bcd), //  7.07106781186547573e-01
    f64::from_bits(0x3fe6_a09e_667f_3bcd), //  7.07106781186547573e-01
];

const HAAR_HPR: [f64; 2] = [
    f64::from_bits(0x3fe6_a09e_667f_3bcd), //  7.07106781186547573e-01
    f64::from_bits(0xbfe6_a09e_667f_3bcd), // -7.07106781186547573e-01
];

const DB4_LPD: [f64; 8] = [
    f64::from_bits(0xbf85_b417_30b7_2e29), // -1.05974017850690317e-02
    f64::from_bits(0x3fa0_d60a_c768_117b), //  3.28830116668851966e-02
    f64::from_bits(0x3f9f_94e2_1963_83a9), //  3.08413818355607640e-02
    f64::from_bits(0xbfc7_f0c1_b7c6_04d4), // -1.87034811719093086e-01
    f64::from_bits(0xbf9c_a7c6_f9db_5bfb), // -2.79837694168598543e-02
    f64::from_bits(0x3fe4_302c_dd3d_e43a), //  6.30880767929858921e-01
    f64::from_bits(0x3fe6_e005_ea45_d748), //  7.14846570552915672e-01
    f64::from_bits(0x3fcd_7d05_2af1_5ec0), //  2.30377813308896506e-01
];

const DB4_HPD: [f64; 8] = [
    f64::from_bits(0xbfcd_7d05_2af1_5ec0), // -2.30377813308896506e-01
    f64::from_bits(0x3fe6_e005_ea45_d748), //  7.14846570552915672e-01
    f64::from_bits(0xbfe4_302c_dd3d_e43a), // -6.30880767929858921e-01
    f64::from_bits(0xbf9c_a7c6_f9db_5bfb), // -2.79837694168598543e-02
    f64::from_bits(0x3fc7_f0c1_b7c6_04d4), //  1.87034811719093086e-01
    f64::from_bits(0x3f9f_94e2_1963_83a9), //  3.08413818355607640e-02
    f64::from_bits(0xbfa0_d60a_c768_117b), // -3.28830116668851966e-02
    f64::from_bits(0xbf85_b417_30b7_2e29), // -1.05974017850690317e-02
];

const DB4_LPR: [f64; 8] = [
    f64::from_bits(0x3fcd_7d05_2af1_5ec0), //  2.30377813308896506e-01
    f64::from_bits(0x3fe6_e005_ea45_d748), //  7.14846570552915672e-01
    f64::from_bits(0x3fe4_302c_dd3d_e43a), //  6.30880767929858921e-01
    f64::from_bits(0xbf9c_a7c6_f9db_5bfb), // -2.79837694168598543e-02
    f64::from_bits(0xbfc7_f0c1_b7c6_04d4), // -1.87034811719093086e-01
    f64::from_bits(0x3f9f_94e2_1963_83a9), //  3.08413818355607640e-02
    f64::from_bits(0x3fa0_d60a_c768_117b), //  3.28830116668851966e-02
    f64::from_bits(0xbf85_b417_30b7_2e29), // -1.05974017850690317e-02
];

const DB4_HPR: [f64; 8] = [
    f64::from_bits(0xbf85_b417_30b7_2e29), // -1.05974017850690317e-02
    f64::from_bits(0xbfa0_d60a_c768_117b), // -3.28830116668851966e-02
    f64::from_bits(0x3f9f_94e2_1963_83a9), //  3.08413818355607640e-02
    f64::from_bits(0x3fc7_f0c1_b7c6_04d4), //  1.87034811719093086e-01
    f64::from_bits(0xbf9c_a7c6_f9db_5bfb), // -2.79837694168598543e-02
    f64::from_bits(0xbfe4_302c_dd3d_e43a), // -6.30880767929858921e-01
    f64::from_bits(0x3fe6_e005_ea45_d748), //  7.14846570552915672e-01
    f64::from_bits(0xbfcd_7d05_2af1_5ec0), // -2.30377813308896506e-01
];

const SYM4_LPD: [f64; 8] = [
    f64::from_bits(0xbfb3_6561_c32d_90ea), // -7.57657147892733251e-02
    f64::from_bits(0xbf9e_58c6_9828_35bb), // -2.96355276459985099e-02
    f64::from_bits(0x3fdf_d8fb_f7d6_f34e), //  4.97618667632015454e-01
    f64::from_bits(0x3fe9_b83a_54b1_18bf), //  8.03738751805916141e-01
    f64::from_bits(0x3fd3_101a_24be_eeb2), //  2.97857795605277365e-01
    f64::from_bits(0xbfb9_6673_b6c9_5efd), // -9.92195435768472161e-02
    f64::from_bits(0xbf89_d01b_d985_bfc2), // -1.26039672620378330e-02
    f64::from_bits(0x3fa0_7f8b_d68a_4817), //  3.22231006040427023e-02
];

const SYM4_HPD: [f64; 8] = [
    f64::from_bits(0xbfa0_7f8b_d68a_4817), // -3.22231006040427023e-02
    f64::from_bits(0xbf89_d01b_d985_bfc2), // -1.26039672620378330e-02
    f64::from_bits(0x3fb9_6673_b6c9_5efd), //  9.92195435768472161e-02
    f64::from_bits(0x3fd3_101a_24be_eeb2), //  2.97857795605277365e-01
    f64::from_bits(0xbfe9_b83a_54b1_18bf), // -8.03738751805916141e-01
    f64::from_bits(0x3fdf_d8fb_f7d6_f34e), //  4.97618667632015454e-01
    f64::from_bits(0x3f9e_58c6_9828_35bb), //  2.96355276459985099e-02
    f64::from_bits(0xbfb3_6561_c32d_90ea), // -7.57657147892733251e-02
];

const SYM4_LPR: [f64; 8] = [
    f64::from_bits(0x3fa0_7f8b_d68a_4817), //  3.22231006040427023e-02
    f64::from_bits(0xbf89_d01b_d985_bfc2), // -1.26039672620378330e-02
    f64::from_bits(0xbfb9_6673_b6c9_5efd), // -9.92195435768472161e-02
    f64::from_bits(0x3fd3_101a_24be_eeb2), //  2.97857795605277365e-01
    f64::from_bits(0x3fe9_b83a_54b1_18bf), //  8.03738751805916141e-01
    f64::from_bits(0x3fdf_d8fb_f7d6_f34e), //  4.97618667632015454e-01
    f64::from_bits(0xbf9e_58c6_9828_35bb), // -2.96355276459985099e-02
    f64::from_bits(0xbfb3_6561_c32d_90ea), // -7.57657147892733251e-02
];

const SYM4_HPR: [f64; 8] = [
    f64::from_bits(0xbfb3_6561_c32d_90ea), // -7.57657147892733251e-02
    f64::from_bits(0x3f9e_58c6_9828_35bb), //  2.96355276459985099e-02
    f64::from_bits(0x3fdf_d8fb_f7d6_f34e), //  4.97618667632015454e-01
    f64::from_bits(0xbfe9_b83a_54b1_18bf), // -8.03738751805916141e-01
    f64::from_bits(0x3fd3_101a_24be_eeb2), //  2.97857795605277365e-01
    f64::from_bits(0x3fb9_6673_b6c9_5efd), //  9.92195435768472161e-02
    f64::from_bits(0xbf89_d01b_d985_bfc2), // -1.26039672620378330e-02
    f64::from_bits(0xbfa0_7f8b_d68a_4817), // -3.22231006040427023e-02
];

/// Return the exact upstream filter bank for `wavelet`.
pub fn wave_filter(wavelet: Wavelet) -> WaveFilter {
    match wavelet {
        Wavelet::Haar => WaveFilter {
            name: "haar",
            filtlength: HAAR_LPD.len(),
            lpd: &HAAR_LPD,
            hpd: &HAAR_HPD,
            lpr: &HAAR_LPR,
            hpr: &HAAR_HPR,
        },
        Wavelet::Db4 => WaveFilter {
            name: "db4",
            filtlength: DB4_LPD.len(),
            lpd: &DB4_LPD,
            hpd: &DB4_HPD,
            lpr: &DB4_LPR,
            hpr: &DB4_HPR,
        },
        Wavelet::Sym4 => WaveFilter {
            name: "sym4",
            filtlength: SYM4_LPD.len(),
            lpd: &SYM4_LPD,
            hpd: &SYM4_HPD,
            lpr: &SYM4_LPR,
            hpr: &SYM4_HPR,
        },
    }
}

/// Match upstream `wmaxiter(sig_len, filt_len)`.
pub fn wmaxiter(sig_len: usize, filt_len: usize) -> usize {
    if sig_len == 0 || filt_len <= 1 {
        return 0;
    }
    let ratio = sig_len as f64 / (filt_len as f64 - 1.0);
    if ratio < 1.0 {
        return 0;
    }
    let temp = ratio.ln() / 2.0_f64.ln();
    temp as usize
}

/// Compute upstream DWT output `length` vector:
/// `[len_cA_J, len_cD_J, len_cD_{J-1}, ..., len_cD_1, sig_len]`.
pub fn dwt_lengths(sig_len: usize, filt_len: usize, levels: usize, ext: Extension) -> Vec<usize> {
    assert!(levels <= 100, "decomposition levels cannot exceed 100");
    let mut lengths = vec![0usize; levels + 2];
    lengths[levels + 1] = sig_len;
    if levels == 0 {
        lengths[0] = sig_len;
        return lengths;
    }

    let mut n = sig_len;
    match ext {
        Extension::Per => {
            for i in (1..=levels).rev() {
                n = n.div_ceil(2);
                lengths[i] = n;
            }
        }
        Extension::Sym => {
            assert!(filt_len >= 2, "filter length must be >= 2");
            for i in (1..=levels).rev() {
                n = (n + filt_len - 2).div_ceil(2);
                lengths[i] = n;
            }
        }
    }
    lengths[0] = lengths[1];
    lengths
}

/// Total output coefficient length for DWT.
pub fn dwt_outlength(sig_len: usize, filt_len: usize, levels: usize, ext: Extension) -> usize {
    let lengths = dwt_lengths(sig_len, filt_len, levels, ext);
    lengths[..=levels].iter().sum()
}

/// Compute upstream MODWT output `length` vector:
/// `[sig_len, sig_len, ..., sig_len, (levels + 1) * sig_len]` (length `levels + 2`).
pub fn modwt_lengths(sig_len: usize, levels: usize) -> Vec<usize> {
    assert!(levels <= 100, "decomposition levels cannot exceed 100");
    let mut lengths = vec![sig_len; levels + 2];
    lengths[levels + 1] = (levels + 1) * sig_len;
    lengths
}

/// Total output coefficient length for MODWT.
pub fn modwt_outlength(sig_len: usize, levels: usize) -> usize {
    (levels + 1) * sig_len
}

// ---------------------------------------------------------------------------
// Pure-Rust Bucket A helpers (boundary split + 4-wide AVX2 / scalar fallback,
// exact IEEE-754 left-to-right operation order without FMA => 0 ULP).
// ---------------------------------------------------------------------------

#[inline(always)]
fn dwt_per_one_scalar(
    i: usize,
    inp: &[f64],
    lpd: &[f64],
    hpd: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
) {
    let len_avg = lpd.len();
    let n = inp.len() as isize;
    let l2 = (len_avg / 2) as isize;
    let isodd = n % 2;
    let t = (2 * i) as isize + l2;
    let mut sum_a = 0.0;
    let mut sum_d = 0.0;
    for l in 0..len_avg {
        let idx = t - l as isize;
        let sample = if idx >= 0 && idx < n {
            inp[idx as usize]
        } else if idx < 0 && isodd == 0 {
            inp[(idx + n) as usize]
        } else if idx < 0 && isodd == 1 {
            if idx != -1 {
                inp[(idx + n + 1) as usize]
            } else {
                inp[(n - 1) as usize]
            }
        } else if idx >= n && isodd == 0 {
            inp[(idx - n) as usize]
        } else if idx != n {
            inp[(idx - (n + 1)) as usize]
        } else {
            inp[(n - 1) as usize]
        };
        sum_a += lpd[l] * sample;
        sum_d += hpd[l] * sample;
    }
    ca[i] = sum_a;
    cd[i] = sum_d;
}

#[inline(always)]
fn dwt_sym_one_scalar(
    i: usize,
    inp: &[f64],
    lpd: &[f64],
    hpd: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
) {
    let len_avg = lpd.len();
    let n = inp.len() as isize;
    let t = (2 * i + 1) as isize;
    let mut sum_a = 0.0;
    let mut sum_d = 0.0;
    for l in 0..len_avg {
        let idx = t - l as isize;
        let sample = if idx >= 0 && idx < n {
            inp[idx as usize]
        } else if idx < 0 {
            inp[(-idx - 1) as usize]
        } else {
            inp[(2 * n - idx - 1) as usize]
        };
        sum_a += lpd[l] * sample;
        sum_d += hpd[l] * sample;
    }
    ca[i] = sum_a;
    cd[i] = sum_d;
}

#[inline(always)]
fn dwt_interior_body(
    inp: &[f64],
    lpd: &[f64],
    hpd: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
    i_start: usize,
    base_offset_sub: usize,
    t0_add: usize,
) -> usize {
    let len_avg = lpd.len();
    let len_ca = ca.len();
    let n = inp.len();
    let mut i = i_start;

    if len_avg == 8 {
        let lp: [f64; 8] = lpd[..8].try_into().unwrap();
        let hp: [f64; 8] = hpd[..8].try_into().unwrap();
        while i + 4 <= len_ca && 2 * i + t0_add + 7 <= n {
            let base = 2 * i - base_offset_sub;
            let w = &inp[base..base + 14];
            let mut sa = [0.0_f64; 4];
            let mut sd = [0.0_f64; 4];
            for l in 0..8 {
                let s0 = w[7 - l];
                let s1 = w[9 - l];
                let s2 = w[11 - l];
                let s3 = w[13 - l];
                let fl = lp[l];
                let fh = hp[l];
                sa[0] += fl * s0;
                sa[1] += fl * s1;
                sa[2] += fl * s2;
                sa[3] += fl * s3;
                sd[0] += fh * s0;
                sd[1] += fh * s1;
                sd[2] += fh * s2;
                sd[3] += fh * s3;
            }
            ca[i..i + 4].copy_from_slice(&sa);
            cd[i..i + 4].copy_from_slice(&sd);
            i += 4;
        }
    } else {
        let l2 = len_avg / 2;
        while i + 4 <= len_ca && 2 * i + t0_add + 7 <= n {
            let mut sa = [0.0_f64; 4];
            let mut sd = [0.0_f64; 4];
            for q in 0..l2 {
                let l0 = 2 * q;
                let l1 = l0 + 1;
                let p = 2 * i + t0_add - 1 - l0;
                let w = &inp[p..p + 8];
                let fl0 = lpd[l0];
                let fh0 = hpd[l0];
                let fl1 = lpd[l1];
                let fh1 = hpd[l1];
                for k in 0..4 {
                    let s_odd = w[2 * k + 1];
                    sa[k] += fl0 * s_odd;
                    sd[k] += fh0 * s_odd;
                }
                for k in 0..4 {
                    let s_even = w[2 * k];
                    sa[k] += fl1 * s_even;
                    sd[k] += fh1 * s_even;
                }
            }
            ca[i..i + 4].copy_from_slice(&sa);
            cd[i..i + 4].copy_from_slice(&sd);
            i += 4;
        }
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dwt_interior_avx2(
    inp: &[f64],
    lpd: &[f64],
    hpd: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
    i_start: usize,
    base_offset_sub: usize,
    t0_add: usize,
) -> usize {
    dwt_interior_body(inp, lpd, hpd, ca, cd, i_start, base_offset_sub, t0_add)
}

#[inline(always)]
fn idwt_per_one_scalar(
    i: usize,
    ca: &[f64],
    cd: &[f64],
    lpr: &[f64],
    hpr: &[f64],
    x_lp: &mut [f64],
) {
    let len_avg = lpr.len();
    let len_ca = ca.len();
    let l2 = len_avg / 2;
    let len_ca_i = len_ca as isize;
    let len_avg_i = len_avg as isize;
    let l2_i = l2 as isize;
    let m = 2 * i;
    let n = m + 1;
    let mut sum_m = 0.0;
    let mut sum_n = 0.0;
    let i_i = i as isize;
    for l in 0..l2 {
        let t = 2 * l;
        let diff = i_i - l as isize;
        let idx = if diff >= 0 && diff < len_ca_i {
            diff as usize
        } else if diff >= len_ca_i && diff < len_ca_i + len_avg_i - 1 {
            (diff - len_ca_i) as usize
        } else if diff < 0 && diff > -l2_i {
            (len_ca_i + diff) as usize
        } else {
            continue;
        };
        let a = ca[idx];
        let d = cd[idx];
        sum_m += lpr[t] * a + hpr[t] * d;
        sum_n += lpr[t + 1] * a + hpr[t + 1] * d;
    }
    x_lp[m] = sum_m;
    x_lp[n] = sum_n;
}

#[inline(always)]
fn idwt_sym_one_scalar(
    i: usize,
    ca: &[f64],
    cd: &[f64],
    lpr: &[f64],
    hpr: &[f64],
    x_lp: &mut [f64],
) {
    let len_avg = lpr.len();
    let len_ca = ca.len();
    let l2 = len_avg / 2;
    let m = 2 * i;
    let n = m + 1;
    let mut sum_m = 0.0;
    let mut sum_n = 0.0;
    for l in 0..l2 {
        let t = 2 * l;
        if i >= l && (i - l) < len_ca {
            let idx = i - l;
            let a = ca[idx];
            let d = cd[idx];
            sum_m += lpr[t] * a + hpr[t] * d;
            sum_n += lpr[t + 1] * a + hpr[t + 1] * d;
        }
    }
    x_lp[m] = sum_m;
    x_lp[n] = sum_n;
}

#[inline(always)]
fn idwt_interior_body(
    ca: &[f64],
    cd: &[f64],
    lpr: &[f64],
    hpr: &[f64],
    x_lp: &mut [f64],
    i_start: usize,
) -> usize {
    let len_avg = lpr.len();
    let len_ca = ca.len();
    let l2 = len_avg / 2;
    let mut i = i_start;

    if len_avg == 8 {
        let lp: [f64; 8] = lpr[..8].try_into().unwrap();
        let hp: [f64; 8] = hpr[..8].try_into().unwrap();
        while i + 4 <= len_ca {
            let mut sm = [0.0_f64; 4];
            let mut sn = [0.0_f64; 4];
            for l in 0..4 {
                let t = 2 * l;
                let a = &ca[i - l..i - l + 4];
                let d = &cd[i - l..i - l + 4];
                let l0 = lp[t];
                let h0 = hp[t];
                let l1 = lp[t + 1];
                let h1 = hp[t + 1];
                for k in 0..4 {
                    sm[k] += l0 * a[k] + h0 * d[k];
                    sn[k] += l1 * a[k] + h1 * d[k];
                }
            }
            let out = &mut x_lp[2 * i..2 * i + 8];
            out[0] = sm[0];
            out[1] = sn[0];
            out[2] = sm[1];
            out[3] = sn[1];
            out[4] = sm[2];
            out[5] = sn[2];
            out[6] = sm[3];
            out[7] = sn[3];
            i += 4;
        }
    } else {
        while i + 4 <= len_ca {
            let mut sm = [0.0_f64; 4];
            let mut sn = [0.0_f64; 4];
            for l in 0..l2 {
                let t = 2 * l;
                let a = &ca[i - l..i - l + 4];
                let d = &cd[i - l..i - l + 4];
                let l0 = lpr[t];
                let h0 = hpr[t];
                let l1 = lpr[t + 1];
                let h1 = hpr[t + 1];
                for k in 0..4 {
                    sm[k] += l0 * a[k] + h0 * d[k];
                    sn[k] += l1 * a[k] + h1 * d[k];
                }
            }
            let out = &mut x_lp[2 * i..2 * i + 8];
            out[0] = sm[0];
            out[1] = sn[0];
            out[2] = sm[1];
            out[3] = sn[1];
            out[4] = sm[2];
            out[5] = sn[2];
            out[6] = sm[3];
            out[7] = sn[3];
            i += 4;
        }
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn idwt_interior_avx2(
    ca: &[f64],
    cd: &[f64],
    lpr: &[f64],
    hpr: &[f64],
    x_lp: &mut [f64],
    i_start: usize,
) -> usize {
    idwt_interior_body(ca, cd, lpr, hpr, x_lp, i_start)
}

#[inline(always)]
fn modwt_per_one_scalar(
    i: usize,
    step: usize,
    rem: usize,
    inp: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
) {
    let len_avg = filt_l.len();
    let mut t = i;
    let x0 = inp[t];
    let mut sum_a = filt_l[0] * x0;
    let mut sum_d = filt_h[0] * x0;
    for l in 1..len_avg {
        t = if t >= step { t - step } else { t + rem };
        let sample = inp[t];
        sum_a += filt_l[l] * sample;
        sum_d += filt_h[l] * sample;
    }
    ca[i] = sum_a;
    cd[i] = sum_d;
}

#[inline(always)]
fn modwt_interior_body(
    m: usize,
    inp: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
    span: usize,
) -> usize {
    let len_avg = filt_l.len();
    let n = inp.len();
    let mut i = span;
    if len_avg == 8 {
        let fl: [f64; 8] = filt_l[..8].try_into().unwrap();
        let fh: [f64; 8] = filt_h[..8].try_into().unwrap();
        while i + 4 <= n {
            let x0 = &inp[i..i + 4];
            let mut sa = [fl[0] * x0[0], fl[0] * x0[1], fl[0] * x0[2], fl[0] * x0[3]];
            let mut sd = [fh[0] * x0[0], fh[0] * x0[1], fh[0] * x0[2], fh[0] * x0[3]];
            for l in 1..8 {
                let xv = &inp[i - l * m..i - l * m + 4];
                let cl = fl[l];
                let ch = fh[l];
                for k in 0..4 {
                    sa[k] += cl * xv[k];
                    sd[k] += ch * xv[k];
                }
            }
            ca[i..i + 4].copy_from_slice(&sa);
            cd[i..i + 4].copy_from_slice(&sd);
            i += 4;
        }
    } else {
        while i + 4 <= n {
            let x0 = &inp[i..i + 4];
            let mut sa = [
                filt_l[0] * x0[0],
                filt_l[0] * x0[1],
                filt_l[0] * x0[2],
                filt_l[0] * x0[3],
            ];
            let mut sd = [
                filt_h[0] * x0[0],
                filt_h[0] * x0[1],
                filt_h[0] * x0[2],
                filt_h[0] * x0[3],
            ];
            for l in 1..len_avg {
                let xv = &inp[i - l * m..i - l * m + 4];
                let cl = filt_l[l];
                let ch = filt_h[l];
                for k in 0..4 {
                    sa[k] += cl * xv[k];
                    sd[k] += ch * xv[k];
                }
            }
            ca[i..i + 4].copy_from_slice(&sa);
            cd[i..i + 4].copy_from_slice(&sd);
            i += 4;
        }
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn modwt_interior_avx2(
    m: usize,
    inp: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
    span: usize,
) -> usize {
    modwt_interior_body(m, inp, filt_l, filt_h, ca, cd, span)
}

#[inline(always)]
fn imodwt_per_one_scalar(
    i: usize,
    step: usize,
    rem: usize,
    ca: &[f64],
    cd: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    out: &mut [f64],
) {
    let len_avg = filt_l.len();
    let mut t = i;
    let mut sum = (filt_l[0] * ca[t]) + (filt_h[0] * cd[t]);
    for l in 1..len_avg {
        t = if t < rem { t + step } else { t - rem };
        sum += (filt_l[l] * ca[t]) + (filt_h[l] * cd[t]);
    }
    out[i] = sum;
}

#[inline(always)]
fn imodwt_interior_body(
    m: usize,
    ca: &[f64],
    cd: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    out: &mut [f64],
    vec_end: usize,
) -> usize {
    let len_avg = filt_l.len();
    let mut i = 0;
    if len_avg == 8 {
        let fl: [f64; 8] = filt_l[..8].try_into().unwrap();
        let fh: [f64; 8] = filt_h[..8].try_into().unwrap();
        while i + 4 <= vec_end {
            let a0 = &ca[i..i + 4];
            let d0 = &cd[i..i + 4];
            let mut sum = [
                fl[0] * a0[0] + fh[0] * d0[0],
                fl[0] * a0[1] + fh[0] * d0[1],
                fl[0] * a0[2] + fh[0] * d0[2],
                fl[0] * a0[3] + fh[0] * d0[3],
            ];
            for l in 1..8 {
                let off = i + l * m;
                let av = &ca[off..off + 4];
                let dv = &cd[off..off + 4];
                let cl = fl[l];
                let ch = fh[l];
                for k in 0..4 {
                    sum[k] += cl * av[k] + ch * dv[k];
                }
            }
            out[i..i + 4].copy_from_slice(&sum);
            i += 4;
        }
    } else {
        while i + 4 <= vec_end {
            let a0 = &ca[i..i + 4];
            let d0 = &cd[i..i + 4];
            let mut sum = [
                filt_l[0] * a0[0] + filt_h[0] * d0[0],
                filt_l[0] * a0[1] + filt_h[0] * d0[1],
                filt_l[0] * a0[2] + filt_h[0] * d0[2],
                filt_l[0] * a0[3] + filt_h[0] * d0[3],
            ];
            for l in 1..len_avg {
                let off = i + l * m;
                let av = &ca[off..off + 4];
                let dv = &cd[off..off + 4];
                let cl = filt_l[l];
                let ch = filt_h[l];
                for k in 0..4 {
                    sum[k] += cl * av[k] + ch * dv[k];
                }
            }
            out[i..i + 4].copy_from_slice(&sum);
            i += 4;
        }
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn imodwt_interior_avx2(
    m: usize,
    ca: &[f64],
    cd: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    out: &mut [f64],
    vec_end: usize,
) -> usize {
    imodwt_interior_body(m, ca, cd, filt_l, filt_h, out, vec_end)
}

fn modwt_per_scaled_kernel(
    m: usize,
    inp: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
) {
    let len_avg = filt_l.len();
    let n = inp.len();
    if n == 0 || len_avg == 0 {
        return;
    }

    #[cfg(feature = "rattle")]
    {
        use crate::rattle_bridge::{RattleMode, current_mode, modwt_per_base, modwt_per_opt};
        let mode = current_mode();
        if matches!(mode, RattleMode::Modwt | RattleMode::All | RattleMode::Opt) {
            if mode == RattleMode::Opt {
                modwt_per_opt(m, inp, filt_l, filt_h, ca, cd);
            } else {
                modwt_per_base(m, inp, filt_l, filt_h, ca, cd);
            }
            return;
        }
    }

    let step = m % n;
    let rem = n - step;
    let span = if len_avg <= 1 || m == 0 {
        0
    } else if m <= n / (len_avg - 1) {
        (len_avg - 1) * m
    } else {
        n
    };
    let pre_end = span.min(n);

    for i in 0..pre_end {
        modwt_per_one_scalar(i, step, rem, inp, filt_l, filt_h, ca, cd);
    }
    let mut i = pre_end;
    if span < n {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                i = unsafe { modwt_interior_avx2(m, inp, filt_l, filt_h, ca, cd, span) };
            } else {
                i = modwt_interior_body(m, inp, filt_l, filt_h, ca, cd, span);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            i = modwt_interior_body(m, inp, filt_l, filt_h, ca, cd, span);
        }
    }
    while i < n {
        modwt_per_one_scalar(i, step, rem, inp, filt_l, filt_h, ca, cd);
        i += 1;
    }
}

fn imodwt_per_scaled_kernel(
    m: usize,
    ca: &[f64],
    cd: &[f64],
    filt_l: &[f64],
    filt_h: &[f64],
    out: &mut [f64],
) {
    let len_avg = filt_l.len();
    let n = ca.len();
    if n == 0 || len_avg == 0 {
        return;
    }

    #[cfg(feature = "rattle")]
    {
        use crate::rattle_bridge::{RattleMode, current_mode, imodwt_per_base, imodwt_per_opt};
        let mode = current_mode();
        if matches!(mode, RattleMode::Modwt | RattleMode::All | RattleMode::Opt) {
            if mode == RattleMode::Opt {
                imodwt_per_opt(m, ca, cd, filt_l, filt_h, out);
            } else {
                imodwt_per_base(m, ca, cd, filt_l, filt_h, out);
            }
            return;
        }
    }

    let step = m % n;
    let rem = n - step;
    let span = if len_avg <= 1 || m == 0 {
        0
    } else if m <= n / (len_avg - 1) {
        (len_avg - 1) * m
    } else {
        n
    };
    let vec_end = if span < n { n - span } else { 0 };

    let mut i = 0;
    if vec_end >= 4 {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                i = unsafe { imodwt_interior_avx2(m, ca, cd, filt_l, filt_h, out, vec_end) };
            } else {
                i = imodwt_interior_body(m, ca, cd, filt_l, filt_h, out, vec_end);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            i = imodwt_interior_body(m, ca, cd, filt_l, filt_h, out, vec_end);
        }
    }
    while i < n {
        imodwt_per_one_scalar(i, step, rem, ca, cd, filt_l, filt_h, out);
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Public single-level kernels
// ---------------------------------------------------------------------------

/// Single-level periodic direct-convolution DWT kernel (`dwt_per_stride`, stride 1).
pub fn dwt_per_kernel(inp: &[f64], lpd: &[f64], hpd: &[f64], ca: &mut [f64], cd: &mut [f64]) {
    let len_avg = lpd.len();
    assert_eq!(hpd.len(), len_avg, "lpd and hpd length mismatch");
    let len_ca = ca.len();
    assert_eq!(cd.len(), len_ca, "ca and cd length mismatch");
    #[cfg(feature = "rattle")]
    {
        use crate::rattle_bridge::{RattleMode, current_mode, dwt_per_base, dwt_per_opt};
        let mode = current_mode();
        if matches!(mode, RattleMode::Dwt | RattleMode::All | RattleMode::Opt)
            && len_avg >= 2
            && len_avg % 2 == 0
            && inp.len() >= len_avg
            && inp.len() <= 1_073_741_824
            && 2 * len_ca <= inp.len() + 1
        {
            if mode == RattleMode::Opt {
                dwt_per_opt(inp, lpd, hpd, ca, cd);
            } else {
                dwt_per_base(inp, lpd, hpd, ca, cd);
            }
            return;
        }
    }

    if len_avg >= 2 && len_avg % 2 == 0 && inp.len() >= len_avg && 2 * len_ca <= inp.len() + 1 {
        let l2 = len_avg / 2;
        let i_start = l2 / 2;
        let pre_end = i_start.min(len_ca);
        for i in 0..pre_end {
            dwt_per_one_scalar(i, inp, lpd, hpd, ca, cd);
        }
        let mut i = pre_end;
        if pre_end == i_start {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    i = unsafe { dwt_interior_avx2(inp, lpd, hpd, ca, cd, i_start, 3, l2) };
                } else {
                    i = dwt_interior_body(inp, lpd, hpd, ca, cd, i_start, 3, l2);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                i = dwt_interior_body(inp, lpd, hpd, ca, cd, i_start, 3, l2);
            }
        }
        while i < len_ca {
            dwt_per_one_scalar(i, inp, lpd, hpd, ca, cd);
            i += 1;
        }
    } else {
        for i in 0..len_ca {
            dwt_per_one_scalar(i, inp, lpd, hpd, ca, cd);
        }
    }
}

/// Single-level symmetric-extension direct-convolution DWT kernel (`dwt_sym_stride`, stride 1).
pub fn dwt_sym_kernel(inp: &[f64], lpd: &[f64], hpd: &[f64], ca: &mut [f64], cd: &mut [f64]) {
    let len_avg = lpd.len();
    assert_eq!(hpd.len(), len_avg, "lpd and hpd length mismatch");
    let len_ca = ca.len();
    assert_eq!(cd.len(), len_ca, "ca and cd length mismatch");
    #[cfg(feature = "rattle")]
    {
        use crate::rattle_bridge::{RattleMode, current_mode, dwt_sym_base, dwt_sym_opt};
        let mode = current_mode();
        if matches!(mode, RattleMode::Dwt | RattleMode::All | RattleMode::Opt)
            && len_avg >= 2
            && len_avg % 2 == 0
            && inp.len() >= len_avg
            && inp.len() <= 1_073_741_824
            && 2 * len_ca <= inp.len() + len_avg - 1
        {
            if mode == RattleMode::Opt {
                dwt_sym_opt(inp, lpd, hpd, ca, cd);
            } else {
                dwt_sym_base(inp, lpd, hpd, ca, cd);
            }
            return;
        }
    }

    if len_avg >= 2 && len_avg % 2 == 0 && inp.len() >= len_avg {
        let l2 = len_avg / 2;
        let i_start = l2 - 1;
        let pre_end = i_start.min(len_ca);
        for i in 0..pre_end {
            dwt_sym_one_scalar(i, inp, lpd, hpd, ca, cd);
        }
        let mut i = pre_end;
        if pre_end == i_start {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    i = unsafe { dwt_interior_avx2(inp, lpd, hpd, ca, cd, i_start, 6, 1) };
                } else {
                    i = dwt_interior_body(inp, lpd, hpd, ca, cd, i_start, 6, 1);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                i = dwt_interior_body(inp, lpd, hpd, ca, cd, i_start, 6, 1);
            }
        }
        while i < len_ca {
            dwt_sym_one_scalar(i, inp, lpd, hpd, ca, cd);
            i += 1;
        }
    } else {
        for i in 0..len_ca {
            dwt_sym_one_scalar(i, inp, lpd, hpd, ca, cd);
        }
    }
}

/// Single-level periodic direct-convolution IDWT kernel (`idwt_per_stride`, stride 1).
///
/// Writes `2 * (ca.len() + lpr.len() / 2 - 1)` samples into `x_lp`.
pub fn idwt_per_kernel(ca: &[f64], cd: &[f64], lpr: &[f64], hpr: &[f64], x_lp: &mut [f64]) {
    let len_avg = lpr.len();
    assert_eq!(hpr.len(), len_avg, "lpr and hpr length mismatch");
    let len_ca = ca.len();
    assert_eq!(cd.len(), len_ca, "ca and cd length mismatch");
    let l2 = len_avg / 2;
    let iters = len_ca + l2 - 1;
    assert!(x_lp.len() >= 2 * iters, "x_lp buffer too small");
    #[cfg(feature = "rattle")]
    {
        use crate::rattle_bridge::{RattleMode, current_mode, idwt_per_base, idwt_per_opt};
        let mode = current_mode();
        if matches!(mode, RattleMode::Dwt | RattleMode::All | RattleMode::Opt)
            && len_avg >= 2
            && len_avg % 2 == 0
            && len_ca >= l2
            && len_ca <= 1_073_741_824
        {
            if mode == RattleMode::Opt {
                idwt_per_opt(ca, cd, lpr, hpr, x_lp);
            } else {
                idwt_per_base(ca, cd, lpr, hpr, x_lp);
            }
            return;
        }
    }

    if len_avg >= 2 && len_avg % 2 == 0 && len_ca >= l2 {
        let i_start = l2 - 1;
        for i in 0..i_start {
            idwt_per_one_scalar(i, ca, cd, lpr, hpr, x_lp);
        }
        let mut i;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                i = unsafe { idwt_interior_avx2(ca, cd, lpr, hpr, x_lp, i_start) };
            } else {
                i = idwt_interior_body(ca, cd, lpr, hpr, x_lp, i_start);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            i = idwt_interior_body(ca, cd, lpr, hpr, x_lp, i_start);
        }
        while i < iters {
            idwt_per_one_scalar(i, ca, cd, lpr, hpr, x_lp);
            i += 1;
        }
    } else {
        for i in 0..iters {
            idwt_per_one_scalar(i, ca, cd, lpr, hpr, x_lp);
        }
    }
}

/// Single-level symmetric-extension direct-convolution IDWT kernel (`idwt_sym_stride`, stride 1).
///
/// Writes `2 * ca.len()` samples into `x_lp`.
pub fn idwt_sym_kernel(ca: &[f64], cd: &[f64], lpr: &[f64], hpr: &[f64], x_lp: &mut [f64]) {
    let len_avg = lpr.len();
    assert_eq!(hpr.len(), len_avg, "lpr and hpr length mismatch");
    let len_ca = ca.len();
    assert_eq!(cd.len(), len_ca, "ca and cd length mismatch");
    let l2 = len_avg / 2;
    assert!(x_lp.len() >= 2 * len_ca, "x_lp buffer too small");
    #[cfg(feature = "rattle")]
    {
        use crate::rattle_bridge::{RattleMode, current_mode, idwt_sym_base, idwt_sym_opt};
        let mode = current_mode();
        if matches!(mode, RattleMode::Dwt | RattleMode::All | RattleMode::Opt)
            && len_avg >= 2
            && len_avg % 2 == 0
            && len_ca <= 1_073_741_824
        {
            if mode == RattleMode::Opt {
                idwt_sym_opt(ca, cd, lpr, hpr, x_lp);
            } else {
                idwt_sym_base(ca, cd, lpr, hpr, x_lp);
            }
            return;
        }
    }

    if len_avg >= 2 && len_avg % 2 == 0 {
        let i_start = l2 - 1;
        let pre_end = i_start.min(len_ca);
        for i in 0..pre_end {
            idwt_sym_one_scalar(i, ca, cd, lpr, hpr, x_lp);
        }
        let mut i = pre_end;
        if pre_end == i_start {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    i = unsafe { idwt_interior_avx2(ca, cd, lpr, hpr, x_lp, i_start) };
                } else {
                    i = idwt_interior_body(ca, cd, lpr, hpr, x_lp, i_start);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                i = idwt_interior_body(ca, cd, lpr, hpr, x_lp, i_start);
            }
        }
        while i < len_ca {
            idwt_sym_one_scalar(i, ca, cd, lpr, hpr, x_lp);
            i += 1;
        }
    } else {
        for i in 0..len_ca {
            idwt_sym_one_scalar(i, ca, cd, lpr, hpr, x_lp);
        }
    }
}

/// Single-level periodic direct-convolution MODWT kernel (`modwt_per`).
pub fn modwt_per_kernel(
    m: usize,
    inp: &[f64],
    lpd: &[f64],
    hpd: &[f64],
    ca: &mut [f64],
    cd: &mut [f64],
) {
    let len_avg = lpd.len();
    assert_eq!(hpd.len(), len_avg, "lpd and hpd length mismatch");
    let len_ca = inp.len();
    assert_eq!(ca.len(), len_ca, "ca length mismatch");
    assert_eq!(cd.len(), len_ca, "cd length mismatch");
    if len_ca == 0 || len_avg == 0 {
        return;
    }

    let s = 2.0_f64.sqrt();
    if len_avg <= 16 {
        let mut filt_l = [0.0_f64; 16];
        let mut filt_h = [0.0_f64; 16];
        for i in 0..len_avg {
            filt_l[i] = lpd[i] / s;
            filt_h[i] = hpd[i] / s;
        }
        modwt_per_scaled_kernel(m, inp, &filt_l[..len_avg], &filt_h[..len_avg], ca, cd);
    } else {
        let mut filt_l = vec![0.0; len_avg];
        let mut filt_h = vec![0.0; len_avg];
        for i in 0..len_avg {
            filt_l[i] = lpd[i] / s;
            filt_h[i] = hpd[i] / s;
        }
        modwt_per_scaled_kernel(m, inp, &filt_l, &filt_h, ca, cd);
    }
}

/// Single-level periodic direct-convolution IMODWT kernel (`imodwt_per`).
pub fn imodwt_per_kernel(
    m: usize,
    ca: &[f64],
    cd: &[f64],
    lpd: &[f64],
    hpd: &[f64],
    out: &mut [f64],
) {
    let len_avg = lpd.len();
    assert_eq!(hpd.len(), len_avg, "lpd and hpd length mismatch");
    let len_ca = ca.len();
    assert_eq!(cd.len(), len_ca, "cd length mismatch");
    assert_eq!(out.len(), len_ca, "out length mismatch");
    if len_ca == 0 || len_avg == 0 {
        return;
    }

    let s = 2.0_f64.sqrt();
    if len_avg <= 16 {
        let mut filt_l = [0.0_f64; 16];
        let mut filt_h = [0.0_f64; 16];
        for i in 0..len_avg {
            filt_l[i] = lpd[i] / s;
            filt_h[i] = hpd[i] / s;
        }
        imodwt_per_scaled_kernel(m, ca, cd, &filt_l[..len_avg], &filt_h[..len_avg], out);
    } else {
        let mut filt_l = vec![0.0; len_avg];
        let mut filt_h = vec![0.0; len_avg];
        for i in 0..len_avg {
            filt_l[i] = lpd[i] / s;
            filt_h[i] = hpd[i] / s;
        }
        imodwt_per_scaled_kernel(m, ca, cd, &filt_l, &filt_h, out);
    }
}

// ---------------------------------------------------------------------------
// Multi-level drivers (zero redundant memcpy + minimal ping-pong scratch)
// ---------------------------------------------------------------------------

/// Multi-level 1D forward DWT (`cmethod = "direct"`).
///
/// Writes coefficients into `out[..outlength]` laid out as `[cA_J, cD_J, ..., cD_1]`
/// and returns the upstream `length` vector `[len_cA_J, len_cD_J, ..., len_cD_1, sig_len]`.
pub fn dwt(
    wavelet: Wavelet,
    ext: Extension,
    levels: usize,
    inp: &[f64],
    out: &mut [f64],
) -> Vec<usize> {
    let wf = wave_filter(wavelet);
    let sig_len = inp.len();
    assert!(levels <= 100, "decomposition levels cannot exceed 100");
    let max_iter = wmaxiter(sig_len, wf.filtlength);
    assert!(
        levels <= max_iter,
        "signal of length {sig_len} can only be iterated {max_iter} times with {}",
        wf.name
    );

    let lengths = dwt_lengths(sig_len, wf.filtlength, levels, ext);
    let outlength: usize = lengths[..=levels].iter().sum();
    assert!(
        out.len() >= outlength,
        "output buffer too small: got {}, need {outlength}",
        out.len()
    );

    if levels == 0 {
        out[..sig_len].copy_from_slice(inp);
        return lengths;
    }

    if levels == 1 {
        let len_ca = lengths[1];
        let (ca_out, rest) = out.split_at_mut(len_ca);
        let cd_out = &mut rest[..len_ca];
        match ext {
            Extension::Per => dwt_per_kernel(inp, wf.lpd, wf.hpd, ca_out, cd_out),
            Extension::Sym => dwt_sym_kernel(inp, wf.lpd, wf.hpd, ca_out, cd_out),
        }
        return lengths;
    }

    let first_ca_len = lengths[levels];
    let second_ca_len = lengths[levels - 1];
    with_scratch_pair(first_ca_len, second_ca_len, |mut buf_a, mut buf_b| {
        let mut cursor = outlength;

        // Level 0: read directly from `inp` (no full-signal copy).
        {
            let len_ca = lengths[levels];
            cursor -= len_ca;
            let cd_slice = &mut out[cursor..cursor + len_ca];
            let ca_slice = &mut buf_a[..len_ca];
            match ext {
                Extension::Per => dwt_per_kernel(inp, wf.lpd, wf.hpd, ca_slice, cd_slice),
                Extension::Sym => dwt_sym_kernel(inp, wf.lpd, wf.hpd, ca_slice, cd_slice),
            }
        }

        let mut temp_len = first_ca_len;
        for iter in 1..levels {
            let len_ca = lengths[levels - iter];
            cursor -= len_ca;
            if iter + 1 == levels {
                let (ca_out, rest) = out.split_at_mut(cursor);
                let cd_slice = &mut rest[..len_ca];
                let ca_slice = &mut ca_out[..len_ca];
                match ext {
                    Extension::Per => {
                        dwt_per_kernel(&buf_a[..temp_len], wf.lpd, wf.hpd, ca_slice, cd_slice)
                    }
                    Extension::Sym => {
                        dwt_sym_kernel(&buf_a[..temp_len], wf.lpd, wf.hpd, ca_slice, cd_slice)
                    }
                }
            } else {
                let cd_slice = &mut out[cursor..cursor + len_ca];
                let ca_slice = &mut buf_b[..len_ca];
                match ext {
                    Extension::Per => {
                        dwt_per_kernel(&buf_a[..temp_len], wf.lpd, wf.hpd, ca_slice, cd_slice)
                    }
                    Extension::Sym => {
                        dwt_sym_kernel(&buf_a[..temp_len], wf.lpd, wf.hpd, ca_slice, cd_slice)
                    }
                }
                std::mem::swap(&mut buf_a, &mut buf_b);
                temp_len = len_ca;
            }
        }
    });

    lengths
}

/// Multi-level 1D inverse DWT (`cmethod = "direct"`).
pub fn idwt(
    wavelet: Wavelet,
    ext: Extension,
    levels: usize,
    lengths: &[usize],
    coeffs: &[f64],
    recon: &mut [f64],
) {
    let wf = wave_filter(wavelet);
    assert_eq!(lengths.len(), levels + 2, "lengths vector size mismatch");
    let sig_len = lengths[levels + 1];
    assert!(
        recon.len() >= sig_len,
        "recon buffer too small: got {}, need {sig_len}",
        recon.len()
    );
    let outlength: usize = lengths[..=levels].iter().sum();
    assert!(
        coeffs.len() >= outlength,
        "coeffs buffer too small: got {}, need {outlength}",
        coeffs.len()
    );

    if levels == 0 {
        recon[..sig_len].copy_from_slice(&coeffs[..sig_len]);
        return;
    }

    let app_len = lengths[0];
    let lf = wf.filtlength;

    match ext {
        Extension::Per => {
            let n_max = 2 * lengths[levels];
            let x_lp_len = n_max + 2 * lf - 1;
            let out_buf_len = if levels > 1 {
                2 * lengths[levels - 1]
            } else {
                0
            };
            with_scratch_pair(x_lp_len, out_buf_len, |x_lp, out_buf| {
                let mut iter = app_len;
                let mut det_len = lengths[1];
                let start = lf / 2 - 1;
                for i in 0..levels {
                    let ca_in = if i == 0 {
                        &coeffs[..det_len]
                    } else {
                        &out_buf[..det_len]
                    };
                    idwt_per_kernel(ca_in, &coeffs[iter..iter + det_len], wf.lpr, wf.hpr, x_lp);
                    if i + 1 == levels {
                        recon[..sig_len].copy_from_slice(&x_lp[start..start + sig_len]);
                    } else {
                        let count = 2 * det_len;
                        out_buf[..count].copy_from_slice(&x_lp[start..start + count]);
                    }
                    iter += det_len;
                    det_len = lengths[i + 2];
                }
            });
        }
        Extension::Sym => {
            let n_max = 2 * lengths[levels] - 1;
            let x_lp_len = n_max + 2 * lf - 1;
            let out_cap = if levels > 1 {
                (2 * lengths[levels - 1])
                    .saturating_sub(lf - 2)
                    .max(lengths[levels])
            } else {
                0
            };
            with_scratch_pair(x_lp_len, out_cap, |x_lp, out_buf| {
                let mut iter = app_len;
                let mut det_len = lengths[1];
                let start = lf - 2;
                for i in 0..levels {
                    let ca_in = if i == 0 {
                        &coeffs[..det_len]
                    } else {
                        &out_buf[..det_len]
                    };
                    idwt_sym_kernel(ca_in, &coeffs[iter..iter + det_len], wf.lpr, wf.hpr, x_lp);
                    if i + 1 == levels {
                        recon[..sig_len].copy_from_slice(&x_lp[start..start + sig_len]);
                    } else {
                        let end = 2 * det_len;
                        let count = end - start;
                        out_buf[..count].copy_from_slice(&x_lp[start..end]);
                    }
                    iter += det_len;
                    det_len = lengths[i + 2];
                }
            });
        }
    }
}

/// Multi-level 1D forward MODWT (`ext = "per"`, `cmethod = "direct"`).
///
/// Writes `(levels + 1) * inp.len()` coefficients into `out` laid out as
/// `[V_J, W_J, W_{J-1}, ..., W_1]` and returns the upstream `length` vector.
pub fn modwt(wavelet: Wavelet, levels: usize, inp: &[f64], out: &mut [f64]) -> Vec<usize> {
    let wf = wave_filter(wavelet);
    let sig_len = inp.len();
    assert!(levels <= 100, "decomposition levels cannot exceed 100");
    let max_iter = wmaxiter(sig_len, wf.filtlength);
    assert!(
        levels <= max_iter,
        "signal of length {sig_len} can only be iterated {max_iter} times with {}",
        wf.name
    );

    let lengths = modwt_lengths(sig_len, levels);
    let outlength = modwt_outlength(sig_len, levels);
    assert!(
        out.len() >= outlength,
        "output buffer too small: got {}, need {outlength}",
        out.len()
    );

    if levels == 0 {
        out[..sig_len].copy_from_slice(inp);
        return lengths;
    }

    let s = 2.0_f64.sqrt();
    let len_avg = wf.filtlength;
    let mut filt_l = [0.0_f64; 16];
    let mut filt_h = [0.0_f64; 16];
    for i in 0..len_avg {
        filt_l[i] = wf.lpd[i] / s;
        filt_h[i] = wf.hpd[i] / s;
    }
    let fl = &filt_l[..len_avg];
    let fh = &filt_h[..len_avg];

    if levels == 1 {
        let (ca_out, rest) = out.split_at_mut(sig_len);
        modwt_per_scaled_kernel(1, inp, fl, fh, ca_out, &mut rest[..sig_len]);
        return lengths;
    }

    with_scratch_pair(sig_len, 0, |scratch, _| {
        let mut lenacc = outlength;
        let mut m = 1usize;

        // Choose initial target so that iteration `levels - 1` lands directly in `out[..sig_len]`.
        let mut ca_in_out = levels % 2 == 1;
        for iter in 0..levels {
            lenacc -= sig_len;
            if iter > 0 {
                m *= 2;
            }
            let (head, tail) = out.split_at_mut(lenacc);
            let cd_slice = &mut tail[..sig_len];
            if iter == 0 {
                if ca_in_out {
                    modwt_per_scaled_kernel(m, inp, fl, fh, &mut head[..sig_len], cd_slice);
                } else {
                    modwt_per_scaled_kernel(m, inp, fl, fh, scratch, cd_slice);
                }
            } else if ca_in_out {
                // Read from `head[..sig_len]`, write `ca` to `scratch`.
                modwt_per_scaled_kernel(m, &head[..sig_len], fl, fh, scratch, cd_slice);
                ca_in_out = false;
            } else {
                // Read from `scratch`, write `ca` to `head[..sig_len]`.
                modwt_per_scaled_kernel(m, scratch, fl, fh, &mut head[..sig_len], cd_slice);
                ca_in_out = true;
            }
        }
    });

    lengths
}

/// Multi-level 1D inverse MODWT (`ext = "per"`, `cmethod = "direct"`).
pub fn imodwt(wavelet: Wavelet, levels: usize, coeffs: &[f64], recon: &mut [f64]) {
    let wf = wave_filter(wavelet);
    let sig_len = recon.len();
    let outlength = modwt_outlength(sig_len, levels);
    assert!(
        coeffs.len() >= outlength,
        "coeffs buffer too small: got {}, need {outlength}",
        coeffs.len()
    );

    if levels == 0 {
        recon[..sig_len].copy_from_slice(&coeffs[..sig_len]);
        return;
    }

    let s = 2.0_f64.sqrt();
    let len_avg = wf.filtlength;
    let mut filt_l = [0.0_f64; 16];
    let mut filt_h = [0.0_f64; 16];
    for i in 0..len_avg {
        filt_l[i] = wf.lpd[i] / s;
        filt_h[i] = wf.hpd[i] / s;
    }
    let fl = &filt_l[..len_avg];
    let fh = &filt_h[..len_avg];

    if levels == 1 {
        imodwt_per_scaled_kernel(
            1,
            &coeffs[..sig_len],
            &coeffs[sig_len..2 * sig_len],
            fl,
            fh,
            recon,
        );
        return;
    }

    with_scratch_pair(sig_len, 0, |scratch, _| {
        let mut lenacc = sig_len;
        let mut m = 1usize << (levels - 1);

        // Choose initial target so that iteration `levels - 1` lands directly in `recon`.
        let mut cur_in_recon = levels % 2 == 1;
        for iter in 0..levels {
            if iter > 0 {
                m /= 2;
            }
            let cd_slice = &coeffs[lenacc..lenacc + sig_len];
            if iter == 0 {
                if cur_in_recon {
                    imodwt_per_scaled_kernel(m, &coeffs[..sig_len], cd_slice, fl, fh, recon);
                } else {
                    imodwt_per_scaled_kernel(m, &coeffs[..sig_len], cd_slice, fl, fh, scratch);
                }
            } else if cur_in_recon {
                imodwt_per_scaled_kernel(m, recon, cd_slice, fl, fh, scratch);
                cur_in_recon = false;
            } else {
                imodwt_per_scaled_kernel(m, scratch, cd_slice, fl, fh, recon);
                cur_in_recon = true;
            }
            lenacc += sig_len;
        }
    });
}
