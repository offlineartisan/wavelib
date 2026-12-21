# Rattle DSP Flow Ledger — `wavelib`

- **Upstream:** `rafat/wavelib` (commit `7f61bf592f3c470b2a7d8199431fde821d7253ac`), BSD-3-Clause
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:** **Regime B** (`0 ULP` Rattle vs pure-Rust; frozen `f64` direct-convolution DWT/IDWT and MODWT/IMODWT baselines for `haar`, `db4`, `sym4` with `per` and `sym` extensions).

## Stage 1 — Oracle Freeze
- **Status:** `done` (delegated to [stage1-oracle: wavelib](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Aoracle-wavelib-1))
- **Upstream tests:** `ctest` `1/1 wavelibLibTests` Passed.
- **Fixtures:** 4 inputs + 34 goldens (12 filter tables + 22 fwd/inv traces), 40/40 SHA-256 verified under `dsp_flow/wavelib/oracle/`.
- **Sanity:** `0` NaN/Inf; max reconstruction error `<= 1.554e-15` for `haar`/`db4`, `<= 1.217e-12` for `sym4` (upstream table precision).

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage2-gedk: wavelib](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A7d554567-5418-491f-af59-8e159dd7868b))
- **Parity:** `5/5` tests passed; `0 ULP` / `0.000e0` across all 12 filter tables + all 11 DWT/IDWT/MODWT/IMODWT cases (34/34 goldens, `0` NaN/Inf).
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`sha256: 5abb5318...`).
- **Pinned baseline (`taskset -c 0`, 25 rounds):** `dwt_db4_65536_j5/fwd = 555.895 us`, `inv = 634.887 us`, `rt = 1182.038 us`; `modwt_db4_1024_j3/rt = 32.250 us`.

## Stage 3 — Proved Rattle Baseline
- **Status:** `done` (delegated to [rattle-dsp-flow: wavelib (Stages 3-6)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Acaabc96b-85d6-4e67-847d-5c1236ee003d), Lead-audited)
- **Crates:** `prototypes/wavelib/{dwt_core,modwt_core,opt_wavelib,}` (`4` crates: `wavelib_dwt_core`, `wavelib_modwt_core`, `wavelib_opt`, `wavelib_bridge` / `libwavelib_rattle.so`), `#![total]`, `proved = True`, **0 axioms / 0 postulates / 0 sorry / 0 admit / 0 unproved**.
- **Proved algebraic theorems:** 13 mechanized 0-axiom `ℚ` theorems across `WaveletTheorems.antt` (11: Haar perfect reconstruction & Parseval, 8-tap QMF orthogonality & norm preservation, symmetric mirror involution) and `ModwtTheorems.antt` (2: shift-invariant MODWT Haar perfect reconstruction & Parseval).
- **Verification:** `bazel test //wavelib/... --nocache_test_results` (`3/3` passed); `WAVELIB_RATTLE={rust,dwt,modwt,all,opt}` all pass `5/5` tests at exact **`0 ULP`** across all 34/34 goldens.

## Stage 4 — Proved Rattle Optimization
- **Status:** `done` (Lead-audited)
- **Kernels (`wavelib_opt`):** 4-output-wide `f64x4` AVX2 interior kernels (`opt_dwt_{per,sym}_kernel`, `opt_idwt_{per,sym}_kernel`, `opt_modwt_per_kernel`, `opt_imodwt_per_kernel`) with `deinterleave`/`interleave`, unrolled 8-tap (`db4`/`sym4`) + generic even-tap paths, and proved lane-exact `dwt_mac_f64x4` / `idwt_mac_f64x4`.
- **Planted-bug rejections verified & restored:** 4 real semantic/bounds bugs rejected across `wavelib_dwt_core`, `wavelib_modwt_core`, and `wavelib_opt` (`--nocache_test_results`).
- **`objdump -d` audit (`libwavelib_rattle.so`):** `107`–`299` `%ymm` refs per kernel, `0` `ud2`, `0` panic calls across all 6 `opt_*` kernels (vs `73` bounds-check panic stubs in safe Rust `bench_wavelib`).

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done` (Lead-audited)
- **Bucket A pure-Rust backport (`gedk_app/src/dsp.rs`):** boundary vs branch-free interior split + 4-wide `#[target_feature(enable = "avx2")]` (no FMA for exact `0 ULP`), stack-allocated pre-scaled MODWT filters with single-branch wrap, and zero-alloc `thread_local!` ping-pong scratch.
- **Unified seeded-shuffled 3-way pinned benchmark (`taskset -c 0`, 15 rounds, seed `20261221`, `bench/{timings.csv,run.json}`):**
  - `dwt_db4_65536_j5/fwd`: `494.14 → 89.20 us` (`5.54×` Rattle) / `73.01 us` (`6.77×` Backport)
  - `dwt_db4_65536_j5/inv`: `625.67 → 75.13 us` (**`8.33×`** Rattle) / `76.26 us` (`8.20×` Backport, `99.8%` capture)
  - `dwt_db4_65536_j5/rt`: `1158.89 → 167.97 us` (`6.90×` Rattle) / `142.99 us` (`8.10×` Backport)
  - `modwt_db4_1024_j3/inv`: `17.07 → 3.12 us` (**`5.47×`** Rattle) / `3.13 us` (`5.46×` Backport, `100.0%` capture)
- **Gap attribution:** `gedk-rattle-opt` leads on `idwt`/`imodwt` via zero-bounds-check interior loops (`0` panic calls vs `17`–`23` in safe Rust) and `f64x4::interleave`; thin-LTO inlining removes per-level `.so` FFI overhead on `dwt/fwd`.

## Stage 6 — Final Check
- **Status:** `done` (`./dsp_flow/wavelib/check` Lead-audited exit `0`, `orig_snapshot/dsp.rs` intact, external `gedk` untouched).
