# Downstream Demo: `wavelib` → BrainFlow

**Headline:** Swapping only `libDataHandler.so` inside unmodified [BrainFlow](https://github.com/brainflow-dev/brainflow) (`c2f37279`) accelerates end-to-end Python `DataFilter` multi-channel EEG wavelet processing by **`2.44×–3.52×` on forward DWT** (`3.98×` via the zero-Rattle pure-Rust backport at 64k), **`2.52×–2.79×` on inverse DWT** (`2.32×–2.46×` backport), and **`1.29×–1.34×` on VisuShrink wavelet denoising** (`1.27×–1.33×` backport) using our formally proved 0-axiom Rattle AVX2 kernels — with **exact `0 ULP` (`0.00e+00`, `0` diff bytes) IEEE-754 binary64 parity** against stock GCC `-O3` BrainFlow across all 10 workloads (including untouched `perform_bandpass` control at `1.01×` / `1.00×`) and **`11/11` upstream decomposition regression tests (all 45 wavelet families), `wavelet_buffer_size.py`, and `41/41` pytest checks passing**.

## 1. Injection & Isolation

BrainFlow's Python binding loads `libDataHandler.so` via `ctypes.cdll.LoadLibrary` from `brainflow/lib/libDataHandler.so` (`brainflow/data_filter.py:160-182`). Zero Python files in BrainFlow were modified. All arms run in the same Python 3.12 environment against identical CMake Release builds (`-O3 -DNDEBUG -std=gnu++11 -fPIC -fvisibility=hidden`), swapping only `libDataHandler.so` inside per-arm unmodified package overlays (`work/pkg-{stock,rattle,backport,profile}/`):

| Arm | `libDataHandler.so` Implementation | Replaced Symbols | Dispatch & Isolation |
|---|---|---|---|
| **Arm A (Stock)** | Unmodified `brainflow-dev/brainflow@c2f37279` Release build | None | Stock scalar C++ (`wavelib.cpp` → `*_stride`) |
| **Arm B1 (Rattle Opt)** | `wavelib_rattle.cpp` → proved `libwavelib_rattle.so` (`0` axioms, `0` `ud2`) | `dwt_per`, `dwt_sym`, `idwt_per`, `idwt_sym` only | `__builtin_cpu_supports("avx2")` + precondition guard + stock fallback (`$ORIGIN` rpath) |
| **Arm B2 (Backport)** | `wavelib_backport.cpp` → pure-Rust `wavelib_gedk` staticlib (zero Rattle dep) | `dwt_per`, `dwt_sym`, `idwt_per`, `idwt_sym` only | `is_x86_feature_detected!("avx2")` + precondition guard + stock fallback; `-lgcc_s` before staticlib + `--exclude-libs,ALL` |

All untouched `libDataHandler.so` components (`decomposition.cpp`, `signal_processing.cpp`, `DSPFilters`, `kissfft`, `denoise.cpp`, `wtmath.cpp`, `wavefilt.cpp`, `fastica.cpp`) are linked from identical unmodified upstream objects, and `libBoardController.so` (`sha256: 50a1ca94...`) is byte-identical across all arms. Every worker process verifies `/proc/self/maps` and `brainflow_wavelib_demo_variant()` before timing.

## 2. Correctness & Parity

- **Upstream regression tests (all 3 arms):**
  - `python_package/examples/tests/decomposition_regression.py` (all **45 wavelet families**, both `sym` and `per` extensions, even `256` and odd `257` lengths, levels `1..3`, detail reconstruction, metadata/nonfinite checks, CSP, ICA): **`11 passed, 0 failed`** on **Stock**, **Rattle Opt**, and **Backport**.
  - `python_package/examples/tests/wavelet_buffer_size.py` (`DB15` levels `1..5` roundtrip): **Passed** on all 3 arms.
  - `test_wavelet_suite.py` (`HAAR`, `DB4`, `SYM4`, `DB15`; `SYMMETRIC`/`PERIODIC`; `VISUSHRINK`/`SURESHRINK`; detail reconstruction; `perform_bandpass` control; live `BoardIds.SYNTHETIC_BOARD` 16-ch EEG capture): **`41 passed, 0 failed`** on all 3 arms.
- **EEG workload parity (Stock vs Rattle Opt vs Backport):** Across all 10 workloads (`dwt_*`, `idwt_*`, `denoise_*`, and untouched `bandpass_16k` control) over 16-channel `SYNTHETIC_BOARD` EEG recordings:
  - `max_abs = 0.00e+00`, `rmse = 0.00e+00`, **`max_ulp_diff = 0`**, **`diff_bytes = 0`**, `non_finite = 0`.

## 3. Benchmark Results (Gates R, P, and M)

**Host:** AMD Ryzen 9 7900X3D (governor: `performance`), Linux `7.3.6-11-omarchy`, `g++ (GCC) 16.2.1`.  
**Protocol:** 3 persistent process-isolated workers (`PYTHONPATH=work/pkg-<arm>`), seeded-shuffled interleaved order (`seed=20261221`), `OMP_NUM_THREADS=1`, pinned to an idle CCD0 core (`taskset -c 3`; script default `--pin 0`), 15 rounds after 3 warmup passes. Bootstrap 95% CIs (`10,000` resamples). Hardware counters via Linux user-space `perf_event_open`.

### Gate R (Direct C ABI `wavelib` `dwt`/`idwt`) & Gate P (Profiled Kernel Share & Amdahl Prediction)

| Workload (`16 ch`, level 5) | Gate R Stock (ms) | Gate R Rattle | Gate R Backport | Gate P Share `f` | Amdahl Pred (Rattle / Backport) |
|---|---:|---:|---:|---:|---:|
| `dwt_db4_sym_4k` (`16×4096`) | 0.57 | **4.84×** (0.12 ms) | **6.00×** (0.10 ms) | 68.1% | `2.18×` / `2.31×` |
| `dwt_db4_sym_16k` (`16×16384`) | 2.19 | **4.74×** (0.46 ms) | **6.01×** (0.36 ms) | 80.1% | `2.72×` / `3.01×` |
| `dwt_db4_sym_64k` (`16×65536`) | 8.98 | **4.72×** (1.90 ms) | **5.85×** (1.53 ms) | 83.5% | `2.92×` / `3.24×` |
| `dwt_db4_per_16k` (`16×16384`) | 2.09 | **4.73×** (0.44 ms) | **5.93×** (0.35 ms) | 79.0% | `2.65×` / `2.91×` |
| `idwt_db4_sym_16k` (`16×16384`) | 1.48 | **4.06×** (0.36 ms) | **3.85×** (0.38 ms) | 69.3% | `2.09×` / `2.05×` |
| `idwt_db4_per_16k` (`16×16384`) | 1.57 | **4.57×** (0.34 ms) | **3.95×** (0.40 ms) | 71.6% | `2.27×` / `2.15×` |
| `idwt_db4_sym_64k` (`16×65536`) | 6.36 | **4.11×** (1.55 ms) | **3.80×** (1.68 ms) | 75.5% | `2.33×` / `2.25×` |
| `denoise_db4_sym_16k` (`16×16384`) | *(dwt+idwt)* | *(4.74× / 4.06×)* | *(6.01× / 3.85×)* | 31.6% | `1.32×` / `1.34×` |
| `denoise_sym4_per_64k` (`16×65536`) | *(dwt+idwt)* | *(4.72× / 4.17×)* | *(5.80× / 3.74×)* | 27.7% | `1.27×` / `1.28×` |

### Gate M (End-to-End Unmodified BrainFlow Python `DataFilter` API, 16-ch EEG)

| BrainFlow Call | Stock Median (MS/s) | Rattle Opt Median (95% CI) | Backport Median (95% CI) | Instructions (Stock → Rattle) | IPC (Stock → Rattle) |
|---|---:|---:|---:|---:|---:|
| `perform_wavelet_transform` (`DB4`, `sym`, `16×4k`) | 1.19 ms (55.3 MS/s) | **0.49 ms · 2.44×** `[1.53..3.23]` (134.9 MS/s) | **0.46 ms · 2.56×** `[1.61..2.98]` (141.5 MS/s) | 14.3M → **4.9M** (`2.89×` fewer) | 2.51 → 2.28 |
| `perform_wavelet_transform` (`DB4`, `sym`, `16×16k`) | 4.06 ms (64.5 MS/s) | **1.15 ms · 3.52×** `[2.09..3.88]` (227.3 MS/s) | **1.20 ms · 3.40×** `[2.17..4.61]` (219.4 MS/s) | 51.7M → **14.3M** (`3.61×` fewer) | 2.66 → 2.61 |
| `perform_wavelet_transform` (`DB4`, `sym`, `16×64k`) | 15.89 ms (66.0 MS/s) | **4.83 ms · 3.29×** `[2.08..3.85]` (217.1 MS/s) | **3.99 ms · 3.98×** `[2.39..5.14]` (262.8 MS/s) | 201.4M → **51.6M** (`3.90×` fewer) | 2.65 → 2.24 |
| `perform_wavelet_transform` (`DB4`, `per`, `16×16k`) | 3.76 ms (69.8 MS/s) | **1.20 ms · 3.13×** `[1.91..3.62]` (218.2 MS/s) | **1.17 ms · 3.20×** `[2.05..3.83]` (223.5 MS/s) | 49.1M → **14.3M** (`3.44×` fewer) | 2.82 → 2.47 |
| `perform_inverse_wavelet_transform` (`DB4`, `sym`, `16×16k`) | 2.93 ms (89.4 MS/s) | **1.16 ms · 2.52×** `[1.62..2.88]` (225.1 MS/s) | **1.26 ms · 2.32×** `[1.53..2.78]` (207.5 MS/s) | 37.9M → **10.6M** (`3.59×` fewer) | 2.73 → 1.88 |
| `perform_inverse_wavelet_transform` (`DB4`, `per`, `16×16k`) | 2.94 ms (89.1 MS/s) | **1.10 ms · 2.67×** `[2.04..3.14]` (238.0 MS/s) | **1.22 ms · 2.42×** `[1.85..2.83]` (215.2 MS/s) | 39.9M → **10.6M** (`3.77×` fewer) | 2.85 → 2.04 |
| `perform_inverse_wavelet_transform` (`DB4`, `sym`, `16×64k`) | 10.19 ms (102.9 MS/s) | **3.66 ms · 2.79×** `[1.95..3.15]` (286.9 MS/s) | **4.14 ms · 2.46×** `[1.82..2.71]` (253.4 MS/s) | 144.6M → **35.2M** (`4.11×` fewer) | 3.03 → 2.02 |
| `perform_wavelet_denoising` (`DB4`, `sym`, `16×16k`) | 13.40 ms (19.6 MS/s) | **10.42 ms · 1.29×** `[1.06..1.53]` (25.2 MS/s) | **10.58 ms · 1.27×** `[1.08..1.51]` (24.8 MS/s) | 131.6M → **66.8M** (`1.97×` fewer) | 2.07 → 1.37 |
| `perform_wavelet_denoising` (`SYM4`, `per`, `16×64k`) | 62.65 ms (16.7 MS/s) | **46.78 ms · 1.34×** `[1.07..1.51]` (22.4 MS/s) | **47.08 ms · 1.33×** `[1.05..1.41]` (22.3 MS/s) | 545.4M → **288.3M** (`1.89×` fewer) | 1.83 → 1.34 |
| *Control:* `perform_bandpass` (`16×16k`, 4th-order Butt.) | 3.74 ms (70.0 MS/s) | 3.72 ms · **1.01×** `[0.91..1.08]` (70.5 MS/s) | 3.73 ms · **1.00×** `[0.91..1.06]` (70.2 MS/s) | 32.0M → 32.0M (`1.00×`) | 1.79 → 1.81 |

**Prediction vs. measurement:**
- On **denoising**, Gate M tracks Gate P Amdahl within 2–5% (`denoise_db4_sym_16k`: predicted `1.32×` / `1.34×`, measured `1.29×` / `1.27×`; `denoise_sym4_per_64k`: predicted `1.27×` / `1.28×`, measured `1.34×` / `1.33×`). The modest end-to-end denoising gain is honestly explained by `f = 27.7%–31.6%`: BrainFlow's `visushrink()` spends ~68–72% of its time in `qsort()`-based median absolute deviation estimation and thresholding, not in `dwt()`/`idwt()`.
- On **forward/inverse DWT**, Gate M (`2.44×–3.98×`) slightly exceeds the conservative Gate P Amdahl lower bound (`2.05×–3.24×`) because Gate P uses `Gate R` (which includes `wavelib`'s `malloc`/`free` + per-level copy) as `s`, while the actual `dwt_*`/`idwt_*` kernel speedup inside `f` is even higher (`5.5×–8.3×` per the `wavelib` ledger).
- Consistent with `FLOW_LEDGER.md`, **Rattle Opt leads on `idwt`** (`2.52×–2.79×` vs `2.32×–2.46×` backport) via proved zero-bounds-check interior loops and `f64x4::interleave`, while **Backport leads on large forward `dwt`** (`3.98×` vs `3.29×` at 64k) because static linking avoids per-level PLT/DSO call overhead into `libwavelib_rattle.so`.

## 4. Caveats & Scope

- **Scope of replaced code:** Only the 4 direct-convolution 1D DWT/IDWT kernels (`dwt_per`, `dwt_sym`, `idwt_per`, `idwt_sym`) in BrainFlow's vendored `wavelib.cpp` are replaced. `visushrink`/`sureshrink` thresholding (`qsort`), `DSPFilters` (`perform_bandpass`, control `1.01×`/`1.00×`), `kissfft`, `FastICA`, `CSP`, and `BoardController` remain stock upstream code.
- **Overhead floor inside BrainFlow C++:** Every `perform_wavelet_transform` / `perform_inverse_wavelet_transform` call in `decomposition.cpp` allocates fresh `wave_init`/`wt_init` buffers, runs `finite_samples()` validation passes, and copies results out (~17–32% of stock wall time), capping end-to-end DWT/IDWT speedups below the `4.7×–6.0×` raw Gate R ratios.
- **Staticlib link order note (Arm B2):** Linking `-lgcc_s` before `libwavelib_backport_ffi.a` (with `-Wl,--exclude-libs,ALL`) prevents Rust's weak `compiler_builtins` `__muldc3`/`__divdc3` symbols from interposing on `DSPFilters`'s complex-double filter design, preserving exact `0 ULP` parity even on untouched `perform_bandpass`.
- **Baseline:** Built from source with BrainFlow's default Release CMake flags (`-O3 -DNDEBUG`, GCC 16.2), matching PyPI Linux `libDataHandler.so`.

## 5. Reproduce

```bash
./dsp_flow/wavelib/downstream/brainflow/build
./dsp_flow/wavelib/downstream/brainflow/run --rounds 15
```

Full machine-readable measurements: [`results.json`](results.json).
