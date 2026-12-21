use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use gedk::prelude::Render;
use wavelib_gedk::WavelibView;
use wavelib_gedk::dsp::{
    Extension, Method, Wavelet, dwt, dwt_outlength, idwt, imodwt, modwt, modwt_outlength,
    wave_filter,
};

struct CaseSpec {
    name: &'static str,
    wavelet: Wavelet,
    method: Method,
    ext: Extension,
    siglength: usize,
    levels: usize,
    outlength: usize,
    lengths: &'static [usize],
    input_file: &'static str,
    fwd_file: &'static str,
    inv_file: &'static str,
    parseval_exact: bool,
}

const CASES: &[CaseSpec] = &[
    CaseSpec {
        name: "dwt_haar_1024_j4",
        wavelet: Wavelet::Haar,
        method: Method::Dwt,
        ext: Extension::Per,
        siglength: 1024,
        levels: 4,
        outlength: 1024,
        lengths: &[64, 64, 128, 256, 512, 1024],
        input_file: "inputs/sig_1024.bin",
        fwd_file: "golden/dwt_haar_1024_j4_fwd.bin",
        inv_file: "golden/dwt_haar_1024_j4_inv.bin",
        parseval_exact: true,
    },
    CaseSpec {
        name: "dwt_db4_1024_j4_per",
        wavelet: Wavelet::Db4,
        method: Method::Dwt,
        ext: Extension::Per,
        siglength: 1024,
        levels: 4,
        outlength: 1024,
        lengths: &[64, 64, 128, 256, 512, 1024],
        input_file: "inputs/sig_1024.bin",
        fwd_file: "golden/dwt_db4_1024_j4_per_fwd.bin",
        inv_file: "golden/dwt_db4_1024_j4_per_inv.bin",
        parseval_exact: true,
    },
    CaseSpec {
        name: "dwt_db4_1024_j4_sym",
        wavelet: Wavelet::Db4,
        method: Method::Dwt,
        ext: Extension::Sym,
        siglength: 1024,
        levels: 4,
        outlength: 1050,
        lengths: &[70, 70, 134, 261, 515, 1024],
        input_file: "inputs/sig_1024.bin",
        fwd_file: "golden/dwt_db4_1024_j4_sym_fwd.bin",
        inv_file: "golden/dwt_db4_1024_j4_sym_inv.bin",
        parseval_exact: false,
    },
    CaseSpec {
        name: "dwt_sym4_1024_j4_per",
        wavelet: Wavelet::Sym4,
        method: Method::Dwt,
        ext: Extension::Per,
        siglength: 1024,
        levels: 4,
        outlength: 1024,
        lengths: &[64, 64, 128, 256, 512, 1024],
        input_file: "inputs/sig_1024.bin",
        fwd_file: "golden/dwt_sym4_1024_j4_per_fwd.bin",
        inv_file: "golden/dwt_sym4_1024_j4_per_inv.bin",
        parseval_exact: true,
    },
    CaseSpec {
        name: "dwt_sym4_1024_j4_sym",
        wavelet: Wavelet::Sym4,
        method: Method::Dwt,
        ext: Extension::Sym,
        siglength: 1024,
        levels: 4,
        outlength: 1050,
        lengths: &[70, 70, 134, 261, 515, 1024],
        input_file: "inputs/sig_1024.bin",
        fwd_file: "golden/dwt_sym4_1024_j4_sym_fwd.bin",
        inv_file: "golden/dwt_sym4_1024_j4_sym_inv.bin",
        parseval_exact: false,
    },
    CaseSpec {
        name: "modwt_db4_1024_j3",
        wavelet: Wavelet::Db4,
        method: Method::Modwt,
        ext: Extension::Per,
        siglength: 1024,
        levels: 3,
        outlength: 4096,
        lengths: &[1024, 1024, 1024, 1024, 4096],
        input_file: "inputs/sig_1024.bin",
        fwd_file: "golden/modwt_db4_1024_j3_fwd.bin",
        inv_file: "golden/modwt_db4_1024_j3_inv.bin",
        parseval_exact: true,
    },
    CaseSpec {
        name: "edge_impulse_256_db4_j3_per",
        wavelet: Wavelet::Db4,
        method: Method::Dwt,
        ext: Extension::Per,
        siglength: 256,
        levels: 3,
        outlength: 256,
        lengths: &[32, 32, 64, 128, 256],
        input_file: "inputs/edge_impulse_256.bin",
        fwd_file: "golden/edge_impulse_256_db4_j3_per_fwd.bin",
        inv_file: "golden/edge_impulse_256_db4_j3_per_inv.bin",
        parseval_exact: true,
    },
    CaseSpec {
        name: "edge_impulse_256_db4_j3_sym",
        wavelet: Wavelet::Db4,
        method: Method::Dwt,
        ext: Extension::Sym,
        siglength: 256,
        levels: 3,
        outlength: 276,
        lengths: &[38, 38, 69, 131, 256],
        input_file: "inputs/edge_impulse_256.bin",
        fwd_file: "golden/edge_impulse_256_db4_j3_sym_fwd.bin",
        inv_file: "golden/edge_impulse_256_db4_j3_sym_inv.bin",
        parseval_exact: false,
    },
    CaseSpec {
        name: "edge_silence_256_db4_j3_per",
        wavelet: Wavelet::Db4,
        method: Method::Dwt,
        ext: Extension::Per,
        siglength: 256,
        levels: 3,
        outlength: 256,
        lengths: &[32, 32, 64, 128, 256],
        input_file: "inputs/edge_silence_256.bin",
        fwd_file: "golden/edge_silence_256_db4_j3_per_fwd.bin",
        inv_file: "golden/edge_silence_256_db4_j3_per_inv.bin",
        parseval_exact: true,
    },
    CaseSpec {
        name: "edge_silence_256_db4_j3_sym",
        wavelet: Wavelet::Db4,
        method: Method::Dwt,
        ext: Extension::Sym,
        siglength: 256,
        levels: 3,
        outlength: 276,
        lengths: &[38, 38, 69, 131, 256],
        input_file: "inputs/edge_silence_256.bin",
        fwd_file: "golden/edge_silence_256_db4_j3_sym_fwd.bin",
        inv_file: "golden/edge_silence_256_db4_j3_sym_inv.bin",
        parseval_exact: false,
    },
    CaseSpec {
        name: "dwt_db4_65536_j5",
        wavelet: Wavelet::Db4,
        method: Method::Dwt,
        ext: Extension::Per,
        siglength: 65536,
        levels: 5,
        outlength: 65536,
        lengths: &[2048, 2048, 4096, 8192, 16384, 32768, 65536],
        input_file: "inputs/sig_65536.bin",
        fwd_file: "golden/dwt_db4_65536_j5_fwd.bin",
        inv_file: "golden/dwt_db4_65536_j5_inv.bin",
        parseval_exact: true,
    },
];

fn oracle_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../oracle")
        .join(rel)
}

fn load_f64_le(rel: &str) -> Vec<f64> {
    let path = oracle_path(rel);
    let bytes =
        fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(
        bytes.len() % 8,
        0,
        "file not f64-aligned: {}",
        path.display()
    );
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn f64_to_ordered(x: f64) -> i64 {
    let bits = x.to_bits() as i64;
    if bits < 0 { i64::MIN - bits } else { bits }
}

fn ulp_diff(a: f64, b: f64) -> u64 {
    assert!(
        a.is_finite() && b.is_finite(),
        "non-finite comparison: {a} vs {b}"
    );
    if a == b {
        // Treat -0.0 and +0.0 as 0 ULP apart.
        return 0;
    }
    let oa = f64_to_ordered(a) as i128;
    let ob = f64_to_ordered(b) as i128;
    (oa - ob).unsigned_abs() as u64
}

#[derive(Debug, Clone, Copy)]
struct DiffStats {
    max_abs: f64,
    max_ulp: u64,
    nan_count: usize,
    inf_count: usize,
}

fn compare_arrays(actual: &[f64], expected: &[f64]) -> DiffStats {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    let mut max_abs = 0.0_f64;
    let mut max_ulp = 0_u64;
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    for (&a, &b) in actual.iter().zip(expected.iter()) {
        if a.is_nan() {
            nan_count += 1;
            continue;
        }
        if a.is_infinite() {
            inf_count += 1;
            continue;
        }
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        let u = ulp_diff(a, b);
        if u > max_ulp {
            max_ulp = u;
        }
    }
    DiffStats {
        max_abs,
        max_ulp,
        nan_count,
        inf_count,
    }
}

fn sum_sq_kahan(buf: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut c = 0.0;
    for &x in buf {
        let y = x * x - c;
        let t = s + y;
        c = (t - s) - y;
        s = t;
    }
    s
}

#[test]
fn filter_tables_match_golden_bit_exact() {
    let wavelets = [Wavelet::Haar, Wavelet::Db4, Wavelet::Sym4];
    for w in wavelets {
        let wf = wave_filter(w);
        let tags = [
            ("lpd", wf.lpd),
            ("hpd", wf.hpd),
            ("lpr", wf.lpr),
            ("hpr", wf.hpr),
        ];
        for (tag, actual) in tags {
            let rel = format!("golden/filt_{}_{tag}.bin", wf.name);
            let golden = load_f64_le(&rel);
            let stats = compare_arrays(actual, &golden);
            println!(
                "[filter] {:<5} {:<3} len={} max_abs={:.3e} max_ulp={} nan={} inf={}",
                wf.name,
                tag,
                actual.len(),
                stats.max_abs,
                stats.max_ulp,
                stats.nan_count,
                stats.inf_count
            );
            assert_eq!(stats.nan_count, 0);
            assert_eq!(stats.inf_count, 0);
            assert_eq!(stats.max_ulp, 0, "filter {rel} mismatch");
        }
    }
}

#[test]
fn all_golden_files_are_covered() {
    let mut expected = BTreeSet::new();
    for w in ["haar", "db4", "sym4"] {
        for t in ["lpd", "hpd", "lpr", "hpr"] {
            expected.insert(format!("filt_{w}_{t}.bin"));
        }
    }
    for c in CASES {
        expected.insert(c.fwd_file.strip_prefix("golden/").unwrap().to_string());
        expected.insert(c.inv_file.strip_prefix("golden/").unwrap().to_string());
    }

    let mut on_disk = BTreeSet::new();
    for entry in fs::read_dir(oracle_path("golden")).expect("read oracle/golden") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name().to_string_lossy().to_string();
        if name.ends_with(".bin") {
            on_disk.insert(name);
        }
    }

    assert_eq!(on_disk, expected, "uncovered or extra golden files");
    assert_eq!(on_disk.len(), 34);
}

#[test]
fn oracle_parity_all_cases() {
    for c in CASES {
        let inp = load_f64_le(c.input_file);
        assert_eq!(inp.len(), c.siglength, "{}: input length", c.name);
        let gold_fwd = load_f64_le(c.fwd_file);
        let gold_inv = load_f64_le(c.inv_file);
        assert_eq!(gold_fwd.len(), c.outlength, "{}: fwd golden length", c.name);
        assert_eq!(gold_inv.len(), c.siglength, "{}: inv golden length", c.name);

        let wf = wave_filter(c.wavelet);
        let computed_outlen = match c.method {
            Method::Dwt => dwt_outlength(c.siglength, wf.filtlength, c.levels, c.ext),
            Method::Modwt => modwt_outlength(c.siglength, c.levels),
        };
        assert_eq!(computed_outlen, c.outlength, "{}: outlength", c.name);

        let mut fwd = vec![0.0; c.outlength];
        let mut inv = vec![0.0; c.siglength];
        let mut inv_from_gold = vec![0.0; c.siglength];

        let lengths = match c.method {
            Method::Dwt => {
                let lens = dwt(c.wavelet, c.ext, c.levels, &inp, &mut fwd);
                idwt(c.wavelet, c.ext, c.levels, &lens, &fwd, &mut inv);
                idwt(
                    c.wavelet,
                    c.ext,
                    c.levels,
                    &lens,
                    &gold_fwd,
                    &mut inv_from_gold,
                );
                lens
            }
            Method::Modwt => {
                let lens = modwt(c.wavelet, c.levels, &inp, &mut fwd);
                imodwt(c.wavelet, c.levels, &fwd, &mut inv);
                imodwt(c.wavelet, c.levels, &gold_fwd, &mut inv_from_gold);
                lens
            }
        };

        assert_eq!(lengths.as_slice(), c.lengths, "{}: lengths vector", c.name);

        let fwd_stats = compare_arrays(&fwd, &gold_fwd);
        let inv_stats = compare_arrays(&inv, &gold_inv);
        let inv_gold_stats = compare_arrays(&inv_from_gold, &gold_inv);
        let recon_stats = compare_arrays(&inv, &inp);

        assert_eq!(fwd_stats.nan_count, 0, "{}: fwd NaN", c.name);
        assert_eq!(fwd_stats.inf_count, 0, "{}: fwd Inf", c.name);
        assert_eq!(inv_stats.nan_count, 0, "{}: inv NaN", c.name);
        assert_eq!(inv_stats.inf_count, 0, "{}: inv Inf", c.name);
        assert_eq!(inv_gold_stats.nan_count, 0, "{}: inv_gold NaN", c.name);
        assert_eq!(inv_gold_stats.inf_count, 0, "{}: inv_gold Inf", c.name);

        let parseval_err = if c.parseval_exact {
            let e_in = sum_sq_kahan(&inp);
            let e_out = sum_sq_kahan(&fwd);
            Some((e_out - e_in).abs())
        } else {
            None
        };

        print!(
            "[case] {:<28} fwd_abs={:.3e} fwd_ulp={:<3} inv_abs={:.3e} inv_ulp={:<3} invg_ulp={:<3} recon_abs={:.3e}",
            c.name,
            fwd_stats.max_abs,
            fwd_stats.max_ulp,
            inv_stats.max_abs,
            inv_stats.max_ulp,
            inv_gold_stats.max_ulp,
            recon_stats.max_abs,
        );
        if let Some(pe) = parseval_err {
            print!(" parseval_err={pe:.3e}");
        }
        println!();

        // Exact Regime B 0 ULP parity vs frozen ANSI C oracle (-O2 -fno-fast-math).
        assert_eq!(
            fwd_stats.max_ulp, 0,
            "{}: fwd max_ulp non-zero: {} (max_abs={:.3e})",
            c.name, fwd_stats.max_ulp, fwd_stats.max_abs
        );
        assert_eq!(
            inv_stats.max_ulp, 0,
            "{}: inv max_ulp non-zero: {} (max_abs={:.3e})",
            c.name, inv_stats.max_ulp, inv_stats.max_abs
        );
        assert_eq!(
            inv_gold_stats.max_ulp, 0,
            "{}: inv_from_gold max_ulp non-zero: {} (max_abs={:.3e})",
            c.name, inv_gold_stats.max_ulp, inv_gold_stats.max_abs
        );
        assert!(
            recon_stats.max_abs <= 1e-10,
            "{}: recon max_abs too high: {:.3e}",
            c.name,
            recon_stats.max_abs
        );
    }
}

#[test]
fn odd_length_roundtrip_smoke() {
    let n = 137usize;
    let inp: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
    for w in [Wavelet::Haar, Wavelet::Db4, Wavelet::Sym4] {
        let wf = wave_filter(w);
        for ext in [Extension::Per, Extension::Sym] {
            let j = 3;
            let out_len = dwt_outlength(n, wf.filtlength, j, ext);
            let mut coeffs = vec![0.0; out_len];
            let mut recon = vec![0.0; n];
            let lens = dwt(w, ext, j, &inp, &mut coeffs);
            idwt(w, ext, j, &lens, &coeffs, &mut recon);
            let stats = compare_arrays(&recon, &inp);
            assert_eq!(stats.nan_count, 0);
            assert_eq!(stats.inf_count, 0);
            assert!(
                stats.max_abs < 1e-10,
                "odd roundtrip {} {:?}: {:.3e}",
                wf.name,
                ext,
                stats.max_abs
            );
        }
    }
}

#[test]
fn ui_view_implements_render() {
    fn assert_render<T: Render>() {}
    assert_render::<WavelibView>();
    let v = WavelibView::default();
    assert_eq!(v.backend, "rust");
    assert_eq!(v.wavelet, "db4");
}
