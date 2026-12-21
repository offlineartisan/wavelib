use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use wavelib_gedk::dsp::{
    Extension, Wavelet, dwt, dwt_outlength, idwt, imodwt, modwt, modwt_outlength, wave_filter,
};

const WARMUP_ITERS: usize = 5;
const ROUNDS: usize = 25;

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
        "file size not multiple of 8: {}",
        path.display()
    );
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn summarize(label: &str, samples_per_iter: usize, mut times_ns: Vec<f64>) {
    times_ns.sort_by(|a, b| a.total_cmp(b));
    let med_ns = percentile(&times_ns, 0.50);
    let p99_ns = percentile(&times_ns, 0.99);
    let min_ns = times_ns[0];
    let med_us = med_ns / 1_000.0;
    let p99_us = p99_ns / 1_000.0;
    let min_us = min_ns / 1_000.0;
    let msps = (samples_per_iter as f64) / (med_ns / 1_000.0);
    println!(
        "{label:<28} median={med_us:10.3} us  p99={p99_us:10.3} us  min={min_us:10.3} us  tput={msps:8.3} MS/s"
    );
}

fn bench_op<F>(label: &str, samples_per_iter: usize, inner_iters: usize, mut op: F)
where
    F: FnMut(),
{
    for _ in 0..WARMUP_ITERS {
        for _ in 0..inner_iters {
            op();
        }
    }
    let mut times_ns = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        for _ in 0..inner_iters {
            op();
        }
        let dt = t0.elapsed().as_nanos() as f64 / inner_iters as f64;
        times_ns.push(dt);
    }
    summarize(label, samples_per_iter, times_ns);
}

fn assert_finite(label: &str, data: &[f64]) {
    let bad = data.iter().filter(|x| !x.is_finite()).count();
    assert_eq!(bad, 0, "{label} produced {bad} non-finite values");
}

fn main() {
    let sig_65536 = load_f64_le("inputs/sig_65536.bin");
    let sig_1024 = load_f64_le("inputs/sig_1024.bin");
    let db4_len = wave_filter(Wavelet::Db4).filtlength;

    println!(
        "wavelib_gedk baseline benchmark (backend=rust, warmup={WARMUP_ITERS}, rounds={ROUNDS})"
    );

    // 1. dwt_db4_65536_j5 (per)
    {
        let n = sig_65536.len();
        let j = 5;
        let out_len = dwt_outlength(n, db4_len, j, Extension::Per);
        let mut coeffs = vec![0.0; out_len];
        let mut recon = vec![0.0; n];
        let lengths = dwt(Wavelet::Db4, Extension::Per, j, &sig_65536, &mut coeffs);
        idwt(
            Wavelet::Db4,
            Extension::Per,
            j,
            &lengths,
            &coeffs,
            &mut recon,
        );
        assert_finite("dwt_db4_65536_j5 fwd", &coeffs);
        assert_finite("dwt_db4_65536_j5 inv", &recon);

        bench_op("dwt_db4_65536_j5/fwd", n, 8, || {
            let _ = black_box(dwt(
                Wavelet::Db4,
                Extension::Per,
                j,
                black_box(&sig_65536),
                black_box(&mut coeffs),
            ));
        });
        bench_op("dwt_db4_65536_j5/inv", n, 8, || {
            idwt(
                Wavelet::Db4,
                Extension::Per,
                j,
                &lengths,
                black_box(&coeffs),
                black_box(&mut recon),
            );
            black_box(&recon);
        });
        bench_op("dwt_db4_65536_j5/rt", n, 4, || {
            let lens = dwt(
                Wavelet::Db4,
                Extension::Per,
                j,
                black_box(&sig_65536),
                black_box(&mut coeffs),
            );
            idwt(
                Wavelet::Db4,
                Extension::Per,
                j,
                &lens,
                black_box(&coeffs),
                black_box(&mut recon),
            );
            black_box(&recon);
        });
    }

    // 2. dwt_db4_1024_j4_sym
    {
        let n = sig_1024.len();
        let j = 4;
        let out_len = dwt_outlength(n, db4_len, j, Extension::Sym);
        let mut coeffs = vec![0.0; out_len];
        let mut recon = vec![0.0; n];
        let lengths = dwt(Wavelet::Db4, Extension::Sym, j, &sig_1024, &mut coeffs);
        idwt(
            Wavelet::Db4,
            Extension::Sym,
            j,
            &lengths,
            &coeffs,
            &mut recon,
        );
        assert_finite("dwt_db4_1024_j4_sym fwd", &coeffs);
        assert_finite("dwt_db4_1024_j4_sym inv", &recon);

        bench_op("dwt_db4_1024_j4_sym/fwd", n, 128, || {
            let _ = black_box(dwt(
                Wavelet::Db4,
                Extension::Sym,
                j,
                black_box(&sig_1024),
                black_box(&mut coeffs),
            ));
        });
        bench_op("dwt_db4_1024_j4_sym/inv", n, 128, || {
            idwt(
                Wavelet::Db4,
                Extension::Sym,
                j,
                &lengths,
                black_box(&coeffs),
                black_box(&mut recon),
            );
            black_box(&recon);
        });
        bench_op("dwt_db4_1024_j4_sym/rt", n, 64, || {
            let lens = dwt(
                Wavelet::Db4,
                Extension::Sym,
                j,
                black_box(&sig_1024),
                black_box(&mut coeffs),
            );
            idwt(
                Wavelet::Db4,
                Extension::Sym,
                j,
                &lens,
                black_box(&coeffs),
                black_box(&mut recon),
            );
            black_box(&recon);
        });
    }

    // 3. modwt_db4_1024_j3
    {
        let n = sig_1024.len();
        let j = 3;
        let out_len = modwt_outlength(n, j);
        let mut coeffs = vec![0.0; out_len];
        let mut recon = vec![0.0; n];
        let _lengths = modwt(Wavelet::Db4, j, &sig_1024, &mut coeffs);
        imodwt(Wavelet::Db4, j, &coeffs, &mut recon);
        assert_finite("modwt_db4_1024_j3 fwd", &coeffs);
        assert_finite("modwt_db4_1024_j3 inv", &recon);

        bench_op("modwt_db4_1024_j3/fwd", n, 64, || {
            let _ = black_box(modwt(
                Wavelet::Db4,
                j,
                black_box(&sig_1024),
                black_box(&mut coeffs),
            ));
        });
        bench_op("modwt_db4_1024_j3/inv", n, 64, || {
            imodwt(Wavelet::Db4, j, black_box(&coeffs), black_box(&mut recon));
            black_box(&recon);
        });
        bench_op("modwt_db4_1024_j3/rt", n, 32, || {
            let _ = modwt(
                Wavelet::Db4,
                j,
                black_box(&sig_1024),
                black_box(&mut coeffs),
            );
            imodwt(Wavelet::Db4, j, black_box(&coeffs), black_box(&mut recon));
            black_box(&recon);
        });
    }
}
