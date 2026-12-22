#!/usr/bin/env python3
"""
BrainFlow Downstream Benchmark Harness for `wavelib` (Gates R, P, and M).

Runs inside the unmodified BrainFlow Python package, swapping ONLY libDataHandler.so
via per-arm package overlay (verified via /proc/self/maps and exported variant tag):
  - stock:    unmodified BrainFlow CMake Release build (-O3 -DNDEBUG)
  - rattle:   proved 0-axiom Rattle AVX2 kernels (libwavelib_rattle.so)
  - backport: pure-Rust Bucket-A backport staticlib (wavelib_gedk, zero Rattle dep)
  - profile:  stock + nanosecond kernel timer for Gate P Amdahl share f

Uses 3 persistent process-isolated workers (one per arm), warmed once and interleaved
in seeded-shuffled ABAB order on pinned CPU 0 (`taskset -c 0`).
"""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import random
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Linux user-space perf_event_open hardware PMU counters (cycles + instructions)
# ---------------------------------------------------------------------------
class PerfCounters:
    SYS_PERF_EVENT_OPEN = 298
    PERF_TYPE_HARDWARE = 0
    PERF_COUNT_HW_CPU_CYCLES = 0
    PERF_COUNT_HW_INSTRUCTIONS = 1
    PERF_EVENT_IOC_RESET = 0x2403
    PERF_EVENT_IOC_ENABLE = 0x2400
    PERF_EVENT_IOC_DISABLE = 0x2401

    def __init__(self):
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.fds = {}
        for name, cfg in [
            ("cycles", self.PERF_COUNT_HW_CPU_CYCLES),
            ("instructions", self.PERF_COUNT_HW_INSTRUCTIONS),
        ]:
            # disabled=1 (bit 0), exclude_kernel=1 (bit 5), exclude_hv=1 (bit 6)
            flags = (1 << 0) | (1 << 5) | (1 << 6)
            attr = struct.pack("IIQQQQQ", self.PERF_TYPE_HARDWARE, 128, cfg, 0, 0, 0, flags)
            attr += b"\x00" * (128 - len(attr))
            fd = self.libc.syscall(self.SYS_PERF_EVENT_OPEN, attr, 0, -1, -1, 0)
            if fd >= 0:
                self.fds[name] = fd

    def start(self):
        import fcntl
        for fd in self.fds.values():
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_RESET, 0)
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_ENABLE, 0)

    def stop(self):
        import fcntl
        out = {}
        for name, fd in self.fds.items():
            fcntl.ioctl(fd, self.PERF_EVENT_IOC_DISABLE, 0)
            out[name] = struct.unpack("Q", os.read(fd, 8))[0]
        return out

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


# ---------------------------------------------------------------------------
# Workload definitions (16-channel SYNTHETIC_BOARD EEG recordings)
# ---------------------------------------------------------------------------
WORKLOADS = [
    {"id": "dwt_db4_sym_4k",       "op": "dwt",      "wavelet": "DB4",  "wname": "db4",  "ext": "SYMMETRIC", "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 4096,  "reps": 20},
    {"id": "dwt_db4_sym_16k",      "op": "dwt",      "wavelet": "DB4",  "wname": "db4",  "ext": "SYMMETRIC", "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 16384, "reps": 6},
    {"id": "dwt_db4_sym_64k",      "op": "dwt",      "wavelet": "DB4",  "wname": "db4",  "ext": "SYMMETRIC", "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 65536, "reps": 2},
    {"id": "dwt_db4_per_16k",      "op": "dwt",      "wavelet": "DB4",  "wname": "db4",  "ext": "PERIODIC",  "ext_c": "per", "level": 5, "n_ch": 16, "n_samp": 16384, "reps": 6},
    {"id": "idwt_db4_sym_16k",     "op": "idwt",     "wavelet": "DB4",  "wname": "db4",  "ext": "SYMMETRIC", "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 16384, "reps": 8},
    {"id": "idwt_db4_per_16k",     "op": "idwt",     "wavelet": "DB4",  "wname": "db4",  "ext": "PERIODIC",  "ext_c": "per", "level": 5, "n_ch": 16, "n_samp": 16384, "reps": 8},
    {"id": "idwt_db4_sym_64k",     "op": "idwt",     "wavelet": "DB4",  "wname": "db4",  "ext": "SYMMETRIC", "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 65536, "reps": 2},
    {"id": "denoise_db4_sym_16k",  "op": "denoise",  "wavelet": "DB4",  "wname": "db4",  "ext": "SYMMETRIC", "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 16384, "reps": 2},
    {"id": "denoise_sym4_per_64k", "op": "denoise",  "wavelet": "SYM4", "wname": "sym4", "ext": "PERIODIC",  "ext_c": "per", "level": 5, "n_ch": 16, "n_samp": 65536, "reps": 1},
    {"id": "bandpass_16k",         "op": "bandpass", "wavelet": None,   "wname": None,   "ext": None,        "ext_c": None,  "level": 0, "n_ch": 16, "n_samp": 16384, "reps": 4},
]

# Gate-R direct C ABI workloads (also supply s_dwt and s_idwt for Gate P denoise Amdahl)
GATE_R_WORKLOADS = [
    {"id": "dwt_db4_sym_4k",   "op": "dwt",  "wname": "db4",  "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 4096,  "reps": 30},
    {"id": "dwt_db4_sym_16k",  "op": "dwt",  "wname": "db4",  "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 16384, "reps": 8},
    {"id": "dwt_db4_sym_64k",  "op": "dwt",  "wname": "db4",  "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 65536, "reps": 3},
    {"id": "dwt_db4_per_16k",  "op": "dwt",  "wname": "db4",  "ext_c": "per", "level": 5, "n_ch": 16, "n_samp": 16384, "reps": 8},
    {"id": "idwt_db4_sym_16k", "op": "idwt", "wname": "db4",  "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 16384, "reps": 8},
    {"id": "idwt_db4_per_16k", "op": "idwt", "wname": "db4",  "ext_c": "per", "level": 5, "n_ch": 16, "n_samp": 16384, "reps": 8},
    {"id": "idwt_db4_sym_64k", "op": "idwt", "wname": "db4",  "ext_c": "sym", "level": 5, "n_ch": 16, "n_samp": 65536, "reps": 3},
    {"id": "dwt_sym4_per_64k", "op": "dwt",  "wname": "sym4", "ext_c": "per", "level": 5, "n_ch": 16, "n_samp": 65536, "reps": 3},
    {"id": "idwt_sym4_per_64k","op": "idwt", "wname": "sym4", "ext_c": "per", "level": 5, "n_ch": 16, "n_samp": 65536, "reps": 3},
]


def build_inputs(cache_dir: Path):
    """Capture 16-channel EEG from BrainFlow SYNTHETIC_BOARD and build cached recordings."""
    import numpy as np
    from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams
    from brainflow.data_filter import DataFilter, WaveletExtensionTypes, WaveletTypes

    cache_dir.mkdir(parents=True, exist_ok=True)
    needed_lens = sorted({w["n_samp"] for w in WORKLOADS})
    all_exist = all((cache_dir / f"eeg_16x{n}.npy").exists() for n in needed_lens)
    idwt_needed = [w for w in GATE_R_WORKLOADS if w["op"] == "idwt"]
    all_idwt_exist = all(
        (cache_dir / f"coeffs_{w['id']}.npy").exists() and (cache_dir / f"lengths_{w['id']}.npy").exists()
        for w in idwt_needed
    )
    if all_exist and all_idwt_exist:
        return

    # Stream real 16-channel EEG seed segment from BrainFlow's SYNTHETIC_BOARD
    BoardShim.disable_board_logger()
    params = BrainFlowInputParams()
    board = BoardShim(BoardIds.SYNTHETIC_BOARD, params)
    board.prepare_session()
    try:
        board.start_stream(45000)
        time.sleep(0.6)
        raw = board.get_board_data()
    finally:
        board.stop_stream()
        board.release_session()

    eeg_channels = BoardShim.get_eeg_channels(BoardIds.SYNTHETIC_BOARD)
    assert len(eeg_channels) == 16
    seed_clip = np.ascontiguousarray(raw[eeg_channels, :], dtype=np.float64)
    assert seed_clip.shape[1] >= 64

    rng = np.random.default_rng(20261221)
    for n in needed_lens:
        p = cache_dir / f"eeg_16x{n}.npy"
        if not p.exists():
            reps = (n + seed_clip.shape[1] - 1) // seed_clip.shape[1]
            tiled = np.tile(seed_clip, (1, reps))[:, :n]
            # Add gentle deterministic per-channel drift & broadband sensor noise
            t = np.linspace(0.0, n / 250.0, n, dtype=np.float64)
            drift = 2.0 * np.sin(2.0 * np.pi * 0.15 * t + rng.uniform(0, 2 * np.pi, (16, 1)))
            noise = rng.normal(0.0, 0.5, size=(16, n))
            rec = np.ascontiguousarray(tiled + drift + noise, dtype=np.float64)
            np.save(p, rec)

    # Pre-compute stock DWT coefficients for IDWT workloads
    wmap = {"db4": WaveletTypes.DB4, "sym4": WaveletTypes.SYM4}
    emap = {"sym": WaveletExtensionTypes.SYMMETRIC, "per": WaveletExtensionTypes.PERIODIC}
    for w in idwt_needed:
        cp = cache_dir / f"coeffs_{w['id']}.npy"
        lp = cache_dir / f"lengths_{w['id']}.npy"
        if cp.exists() and lp.exists():
            continue
        rec = np.load(cache_dir / f"eeg_16x{w['n_samp']}.npy")
        rows = []
        lengths_ref = None
        for ch in range(w["n_ch"]):
            c, lengths = DataFilter.perform_wavelet_transform(
                rec[ch].copy(), wmap[w["wname"]], w["level"], emap[w["ext_c"]]
            )
            rows.append(c)
            lengths_ref = lengths
        np.save(cp, np.ascontiguousarray(np.vstack(rows), dtype=np.float64))
        np.save(lp, np.ascontiguousarray(lengths_ref, dtype=np.int32))


def load_all_inputs(cache_dir: Path):
    import numpy as np
    eegs = {}
    for n in sorted({w["n_samp"] for w in WORKLOADS}):
        eegs[n] = np.load(cache_dir / f"eeg_16x{n}.npy")
    idwt_inputs = {}
    for w in GATE_R_WORKLOADS:
        if w["op"] == "idwt":
            idwt_inputs[w["id"]] = (
                np.load(cache_dir / f"coeffs_{w['id']}.npy"),
                np.load(cache_dir / f"lengths_{w['id']}.npy"),
            )
    return eegs, idwt_inputs


def verify_loaded_library(expected_arm: str):
    from brainflow.data_filter import DataHandlerDLL

    lib = DataHandlerDLL.get_instance().lib
    variant = "stock"
    if hasattr(lib, "brainflow_wavelib_demo_variant"):
        lib.brainflow_wavelib_demo_variant.restype = ctypes.c_char_p
        variant = lib.brainflow_wavelib_demo_variant().decode("ascii")

    mapped = sorted(
        {
            line.strip().split()[-1]
            for line in open("/proc/self/maps", "r")
            if "libDataHandler.so" in line
            or "libwavelib_rattle.so" in line
            or "libBoardController.so" in line
        }
    )
    expected_variant = {
        "stock": "stock",
        "rattle": "rattle-opt",
        "backport": "rust-backport",
        "profile": "stock-profile",
    }[expected_arm]
    if variant != expected_variant:
        raise RuntimeError(f"Expected variant {expected_variant}, got {variant} (maps={mapped})")
    if not any(f"pkg-{expected_arm}/brainflow/lib/libDataHandler.so" in p for p in mapped):
        raise RuntimeError(f"Wrong libDataHandler.so mapped for {expected_arm}: {mapped}")
    if expected_arm == "rattle":
        if not any("libwavelib_rattle.so" in p for p in mapped):
            raise RuntimeError(f"libwavelib_rattle.so not mapped in rattle arm: {mapped}")
    else:
        if any("libwavelib_rattle.so" in p for p in mapped):
            raise RuntimeError(f"Unexpected libwavelib_rattle.so in {expected_arm} arm: {mapped}")
    return variant, mapped


def run_brainflow_api(w: dict, eegs: dict, idwt_inputs: dict, collect_output: bool = False):
    import numpy as np
    from brainflow.data_filter import (
        DataFilter,
        FilterTypes,
        NoiseEstimationLevelTypes,
        ThresholdTypes,
        WaveletDenoisingTypes,
        WaveletExtensionTypes,
        WaveletTypes,
    )

    op = w["op"]
    n_ch = w["n_ch"]
    n_samp = w["n_samp"]
    if op == "dwt":
        rec = eegs[n_samp]
        wt = getattr(WaveletTypes, w["wavelet"])
        ext = getattr(WaveletExtensionTypes, w["ext"])
        outs = [] if collect_output else None
        for ch in range(n_ch):
            # Pass a copy of the row only if needed? perform_wavelet_transform does not mutate input!
            coeffs, lengths = DataFilter.perform_wavelet_transform(rec[ch], wt, w["level"], ext)
            if collect_output:
                outs.append(coeffs)
        return np.vstack(outs) if collect_output else None
    elif op == "idwt":
        coeffs_2d, lengths = idwt_inputs[w["id"]]
        wt = getattr(WaveletTypes, w["wavelet"])
        ext = getattr(WaveletExtensionTypes, w["ext"])
        outs = [] if collect_output else None
        for ch in range(n_ch):
            recon = DataFilter.perform_inverse_wavelet_transform(
                (coeffs_2d[ch], lengths), n_samp, wt, w["level"], ext
            )
            if collect_output:
                outs.append(recon)
        return np.vstack(outs) if collect_output else None
    elif op == "denoise":
        rec = eegs[n_samp].copy()
        wt = getattr(WaveletTypes, w["wavelet"])
        ext = getattr(WaveletExtensionTypes, w["ext"])
        for ch in range(n_ch):
            DataFilter.perform_wavelet_denoising(
                rec[ch],
                wt,
                w["level"],
                WaveletDenoisingTypes.VISUSHRINK,
                ThresholdTypes.SOFT,
                ext,
                NoiseEstimationLevelTypes.FIRST_LEVEL,
            )
        return rec if collect_output else None
    elif op == "bandpass":
        rec = eegs[n_samp].copy()
        for ch in range(n_ch):
            DataFilter.perform_bandpass(rec[ch], 250, 1.0, 40.0, 4, FilterTypes.BUTTERWORTH, 0.0)
        return rec if collect_output else None
    else:
        raise ValueError(op)


def load_gate_r_lib(demo_dir: Path, arm: str):
    lib_path = demo_dir / "work" / "gate-r" / f"libgate_r_{arm}.so"
    lib = ctypes.CDLL(str(lib_path))
    lib.gate_r_dwt_batch.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.gate_r_dwt_batch.restype = ctypes.c_int
    lib.gate_r_idwt_batch.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.gate_r_idwt_batch.restype = ctypes.c_int
    return lib


def run_gate_r_one(lib, w: dict, eegs: dict, idwt_inputs: dict):
    if w["op"] == "dwt":
        rec = eegs[w["n_samp"]]
        rc = lib.gate_r_dwt_batch(
            rec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w["n_ch"],
            w["n_samp"],
            w["wname"].encode("ascii"),
            w["level"],
            w["ext_c"].encode("ascii"),
            None,
            None,
        )
        assert rc == 0
    elif w["op"] == "idwt":
        coeffs_2d, lengths = idwt_inputs[w["id"]]
        rc = lib.gate_r_idwt_batch(
            coeffs_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            coeffs_2d.shape[1],
            w["n_ch"],
            w["n_samp"],
            w["wname"].encode("ascii"),
            w["level"],
            w["ext_c"].encode("ascii"),
            lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            None,
        )
        assert rc == 0
    else:
        raise ValueError(w["op"])


# ---------------------------------------------------------------------------
# Worker server (JSON-lines over stdin/stdout)
# ---------------------------------------------------------------------------
def worker_server(args):
    import numpy as np

    demo_dir = Path(__file__).resolve().parent
    cache_dir = Path(args.cache_dir)
    if args.mode == "prepare":
        build_inputs(cache_dir)
        print(json.dumps({"ok": True}), flush=True)
        return

    variant, mapped = verify_loaded_library(args.arm)
    eegs, idwt_inputs = load_all_inputs(cache_dir)
    gate_r_lib = load_gate_r_lib(demo_dir, args.arm) if args.arm in ("stock", "rattle", "backport") else None
    pmu = PerfCounters()

    print(json.dumps({"ready": True, "variant": variant, "mapped": mapped}), flush=True)

    for line in sys.stdin:
        req = json.loads(line)
        cmd = req["cmd"]

        if cmd == "parity_dump":
            out_dir = Path(req["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            paths = {}
            for w in WORKLOADS:
                arr = run_brainflow_api(w, eegs, idwt_inputs, collect_output=True)
                p = out_dir / f"{args.arm}_{w['id']}.npy"
                np.save(p, np.ascontiguousarray(arr, dtype=np.float64))
                paths[w["id"]] = str(p)
            print(json.dumps({"paths": paths}), flush=True)

        elif cmd == "warmup_r":
            for _ in range(3):
                for w in GATE_R_WORKLOADS:
                    run_gate_r_one(gate_r_lib, w, eegs, idwt_inputs)
            print(json.dumps({"ok": True}), flush=True)

        elif cmd == "gate_r":
            meas = {}
            for w in GATE_R_WORKLOADS:
                reps = w["reps"]
                c0 = time.process_time()
                t0 = time.perf_counter()
                for _ in range(reps):
                    run_gate_r_one(gate_r_lib, w, eegs, idwt_inputs)
                dt = (time.perf_counter() - t0) / reps
                dc = (time.process_time() - c0) / reps
                meas[w["id"]] = {"wall_s": dt, "cpu_s": dc}
            print(json.dumps({"measurements": meas}), flush=True)

        elif cmd == "warmup_m":
            for _ in range(3):
                for w in WORKLOADS:
                    run_brainflow_api(w, eegs, idwt_inputs, collect_output=False)
            print(json.dumps({"ok": True}), flush=True)

        elif cmd == "gate_m":
            meas = {}
            for w in WORKLOADS:
                reps = w["reps"]
                pmu.start()
                c0 = time.process_time()
                t0 = time.perf_counter()
                for _ in range(reps):
                    run_brainflow_api(w, eegs, idwt_inputs, collect_output=False)
                dt = (time.perf_counter() - t0) / reps
                dc = (time.process_time() - c0) / reps
                cnt = pmu.stop()
                meas[w["id"]] = {"wall_s": dt, "cpu_s": dc, **{k: v / reps for k, v in cnt.items()}}
            print(json.dumps({"measurements": meas}), flush=True)

        elif cmd == "profile":
            from brainflow.data_filter import DataHandlerDLL

            lib = DataHandlerDLL.get_instance().lib
            lib.brainflow_wavelib_prof_reset.restype = None
            for fn in [
                "brainflow_wavelib_prof_dwt_per_ns",
                "brainflow_wavelib_prof_dwt_sym_ns",
                "brainflow_wavelib_prof_idwt_per_ns",
                "brainflow_wavelib_prof_idwt_sym_ns",
                "brainflow_wavelib_prof_dwt_per_calls",
                "brainflow_wavelib_prof_dwt_sym_calls",
                "brainflow_wavelib_prof_idwt_per_calls",
                "brainflow_wavelib_prof_idwt_sym_calls",
            ]:
                getattr(lib, fn).restype = ctypes.c_uint64

            # Warmup once
            for w in WORKLOADS:
                run_brainflow_api(w, eegs, idwt_inputs, collect_output=False)

            profiles = {}
            reps = 5
            for w in WORKLOADS:
                lib.brainflow_wavelib_prof_reset()
                t0 = time.thread_time_ns()
                for _ in range(reps):
                    run_brainflow_api(w, eegs, idwt_inputs, collect_output=False)
                total_ns = time.thread_time_ns() - t0
                dwt_ns = int(lib.brainflow_wavelib_prof_dwt_per_ns()) + int(lib.brainflow_wavelib_prof_dwt_sym_ns())
                idwt_ns = int(lib.brainflow_wavelib_prof_idwt_per_ns()) + int(lib.brainflow_wavelib_prof_idwt_sym_ns())
                k_ns = dwt_ns + idwt_ns
                calls = (
                    int(lib.brainflow_wavelib_prof_dwt_per_calls())
                    + int(lib.brainflow_wavelib_prof_dwt_sym_calls())
                    + int(lib.brainflow_wavelib_prof_idwt_per_calls())
                    + int(lib.brainflow_wavelib_prof_idwt_sym_calls())
                )
                profiles[w["id"]] = {
                    "total_ns": total_ns,
                    "dwt_kernel_ns": dwt_ns,
                    "idwt_kernel_ns": idwt_ns,
                    "kernel_ns": k_ns,
                    "f_dwt": min(1.0, dwt_ns / total_ns) if total_ns > 0 else 0.0,
                    "f_idwt": min(1.0, idwt_ns / total_ns) if total_ns > 0 else 0.0,
                    "kernel_share_f": min(1.0, k_ns / total_ns) if total_ns > 0 else 0.0,
                    "kernel_calls": calls // reps,
                }
            print(json.dumps({"profiles": profiles}), flush=True)

        elif cmd == "quit":
            break

    pmu.close()


# ---------------------------------------------------------------------------
# Orchestrator helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_median_ci(samples, n_boot=10000, seed=42):
    rng = random.Random(seed)
    n = len(samples)
    med = statistics.median(samples)
    boots = sorted(statistics.median(rng.choices(samples, k=n)) for _ in range(n_boot))
    return med, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def bootstrap_ratio_ci(num_samples, den_samples, n_boot=10000, seed=42):
    rng = random.Random(seed)
    na, nb = len(num_samples), len(den_samples)
    ratio = statistics.median(num_samples) / statistics.median(den_samples)
    boots = sorted(
        statistics.median(rng.choices(num_samples, k=na)) / statistics.median(rng.choices(den_samples, k=nb))
        for _ in range(n_boot)
    )
    return ratio, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def pmu_summary(records):
    if not records or "cycles" not in records[0]:
        return {}
    cyc = statistics.median(r["cycles"] for r in records)
    ins = statistics.median(r["instructions"] for r in records)
    return {
        "cycles_median": cyc,
        "instructions_median": ins,
        "ipc": (ins / cyc) if cyc > 0 else 0.0,
    }


def ulp_diff_f64(a, b):
    import numpy as np
    ia = a.view(np.int64)
    ib = b.view(np.int64)
    # Ordered int64 mapping for IEEE-754 float64
    oa = np.where(ia < 0, np.int64(-0x8000000000000000) - ia, ia)
    ob = np.where(ib < 0, np.int64(-0x8000000000000000) - ib, ib)
    diff = np.abs(oa.astype(np.int64) - ob.astype(np.int64))
    return int(np.max(diff))


class WorkerProc:
    def __init__(self, demo_dir: Path, arm: str, cpus: str):
        work = demo_dir / "work"
        py = str(work / "venv" / "bin" / "python")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(work / f"pkg-{arm}")
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        cmd = [
            "taskset", "-c", cpus,
            py, str(demo_dir / "bench_brainflow.py"),
            "--worker", "--arm", arm, "--mode", "server",
            "--cache-dir", str(work / "inputs"),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"Worker {arm} failed to start:\n{err}")
        self.info = json.loads(line)

    def call(self, req: dict) -> dict:
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"Worker died:\n{err}")
        return json.loads(line)

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
        except Exception:
            pass
        self.proc.wait(timeout=10)


def orchestrate(args):
    import numpy as np

    demo_dir = Path(__file__).resolve().parent
    work = demo_dir / "work"
    cache_dir = work / "inputs"
    py = str(work / "venv" / "bin" / "python")

    # 0. Prepare cached SYNTHETIC_BOARD EEG recordings using stock arm
    print("[BrainFlow Demo] Preparing 16-ch SYNTHETIC_BOARD EEG recordings...", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work / "pkg-stock")
    subprocess.run(
        [py, str(demo_dir / "bench_brainflow.py"), "--worker", "--arm", "stock", "--mode", "prepare", "--cache-dir", str(cache_dir)],
        check=True,
        env=env,
    )

    arms = ["stock", "rattle", "backport"]
    rounds = args.rounds
    rng = random.Random(args.seed)

    # Verify byte-identical libBoardController.so across all arms
    bc_hashes = {
        arm: sha256_file(work / f"pkg-{arm}" / "brainflow" / "lib" / "libBoardController.so")
        for arm in arms
    }
    assert len(set(bc_hashes.values())) == 1, f"libBoardController.so mismatch: {bc_hashes}"

    workers = {arm: WorkerProc(demo_dir, arm, args.pin) for arm in arms}
    try:
        arm_meta = {}
        for arm in arms:
            dh_path = work / f"pkg-{arm}" / "brainflow" / "lib" / "libDataHandler.so"
            arm_meta[arm] = {
                "variant": workers[arm].info["variant"],
                "mapped": workers[arm].info["mapped"],
                "libDataHandler_sha256": sha256_file(dh_path),
                "libBoardController_sha256": bc_hashes[arm],
            }
            print(f"  Arm {arm:8s}: variant={arm_meta[arm]['variant']} maps={arm_meta[arm]['mapped']}", flush=True)

        # 1. Exact numerical parity check across all arms
        print("[BrainFlow Demo] Checking exact numerical parity across all 3 arms...", flush=True)
        parity_dir = work / "parity"
        dumps = {arm: workers[arm].call({"cmd": "parity_dump", "out_dir": str(parity_dir)})["paths"] for arm in arms}
        parity = {}
        for w in WORKLOADS:
            wid = w["id"]
            ref = np.load(dumps["stock"][wid])
            p_entry = {}
            for arm in ("rattle", "backport"):
                cand = np.load(dumps[arm][wid])
                assert cand.shape == ref.shape, (wid, arm, cand.shape, ref.shape)
                non_finite = int(np.sum(~np.isfinite(cand)))
                diff = np.abs(cand - ref)
                max_abs = float(np.max(diff))
                rmse = float(np.sqrt(np.mean((cand - ref) ** 2)))
                max_ulp = ulp_diff_f64(cand, ref)
                diff_bytes = int(np.sum(cand.view(np.uint8) != ref.view(np.uint8)))
                p_entry[arm] = {
                    "max_abs": max_abs,
                    "rmse": rmse,
                    "max_ulp_diff": max_ulp,
                    "diff_bytes": diff_bytes,
                    "non_finite": non_finite,
                }
            parity[wid] = p_entry
            print(
                f"  Parity {wid:22s}: rattle max_ulp={p_entry['rattle']['max_ulp_diff']} "
                f"(diff_bytes={p_entry['rattle']['diff_bytes']}) | "
                f"backport max_ulp={p_entry['backport']['max_ulp_diff']} "
                f"(diff_bytes={p_entry['backport']['diff_bytes']})",
                flush=True,
            )

        # 2. Gate R: Direct C ABI dwt()/idwt() in libWaveLib (interleaved on CPU 0)
        print(f"[BrainFlow Demo] Gate R (direct C ABI wavelib dwt/idwt): warming + {rounds} interleaved rounds...", flush=True)
        for arm in arms:
            workers[arm].call({"cmd": "warmup_r"})
        raw_r = {arm: {} for arm in arms}
        for _ in range(rounds):
            order = arms[:]
            rng.shuffle(order)
            for arm in order:
                res = workers[arm].call({"cmd": "gate_r"})
                for wid, dt in res["measurements"].items():
                    raw_r[arm].setdefault(wid, []).append(dt)

        gate_r = {}
        for w in GATE_R_WORKLOADS:
            wid = w["id"]
            s_a = [m["wall_s"] for m in raw_r["stock"][wid]]
            s_b1 = [m["wall_s"] for m in raw_r["rattle"][wid]]
            s_b2 = [m["wall_s"] for m in raw_r["backport"][wid]]
            c_a = [m["cpu_s"] for m in raw_r["stock"][wid]]
            c_b1 = [m["cpu_s"] for m in raw_r["rattle"][wid]]
            c_b2 = [m["cpu_s"] for m in raw_r["backport"][wid]]
            a_med, a_lo, a_hi = bootstrap_median_ci(s_a)
            b1_med, b1_lo, b1_hi = bootstrap_median_ci(s_b1)
            b2_med, b2_lo, b2_hi = bootstrap_median_ci(s_b2)
            sp1, sp1_lo, sp1_hi = bootstrap_ratio_ci(s_a, s_b1)
            sp2, sp2_lo, sp2_hi = bootstrap_ratio_ci(s_a, s_b2)
            ca_med, _, _ = bootstrap_median_ci(c_a)
            cb1_med, _, _ = bootstrap_median_ci(c_b1)
            cb2_med, _, _ = bootstrap_median_ci(c_b2)
            csp1, _, _ = bootstrap_ratio_ci(c_a, c_b1)
            csp2, _, _ = bootstrap_ratio_ci(c_a, c_b2)
            gate_r[wid] = {
                "workload": w,
                "stock_s": {"median": a_med, "ci95": [a_lo, a_hi], "cpu_median": ca_med},
                "rattle_s": {"median": b1_med, "ci95": [b1_lo, b1_hi], "cpu_median": cb1_med},
                "backport_s": {"median": b2_med, "ci95": [b2_lo, b2_hi], "cpu_median": cb2_med},
                "rattle_speedup": {"median": sp1, "ci95": [sp1_lo, sp1_hi], "cpu_median": csp1},
                "backport_speedup": {"median": sp2, "ci95": [sp2_lo, sp2_hi], "cpu_median": csp2},
            }
            print(
                f"  Gate R {wid:20s}: stock={a_med*1e3:6.2f}ms | "
                f"rattle={b1_med*1e3:5.2f}ms ({sp1:.2f}x) | "
                f"backport={b2_med*1e3:5.2f}ms ({sp2:.2f}x)",
                flush=True,
            )

        # 3. Gate P: Profile kernel share f inside unmodified BrainFlow Python API
        print("[BrainFlow Demo] Gate P: profiling stock wavelib kernel share inside BrainFlow API...", flush=True)
        prof_worker = WorkerProc(demo_dir, "profile", args.pin)
        try:
            prof_res = prof_worker.call({"cmd": "profile"})
        finally:
            prof_worker.close()

        # Map each Gate M workload to its Gate R kernel speedups for Amdahl prediction
        denoise_map = {
            "denoise_db4_sym_16k": ("dwt_db4_sym_16k", "idwt_db4_sym_16k"),
            "denoise_sym4_per_64k": ("dwt_sym4_per_64k", "idwt_sym4_per_64k"),
        }
        gate_p = {}
        for w in WORKLOADS:
            wid = w["id"]
            pinfo = prof_res["profiles"][wid]
            f = pinfo["kernel_share_f"]
            if wid in gate_r:
                s1 = gate_r[wid]["rattle_speedup"]["cpu_median"]
                s2 = gate_r[wid]["backport_speedup"]["cpu_median"]
                pred1 = 1.0 / ((1.0 - f) + f / s1)
                pred2 = 1.0 / ((1.0 - f) + f / s2)
            elif wid in denoise_map:
                dwt_id, idwt_id = denoise_map[wid]
                fd, fi = pinfo["f_dwt"], pinfo["f_idwt"]
                s1_d = gate_r[dwt_id]["rattle_speedup"]["cpu_median"]
                s1_i = gate_r[idwt_id]["rattle_speedup"]["cpu_median"]
                s2_d = gate_r[dwt_id]["backport_speedup"]["cpu_median"]
                s2_i = gate_r[idwt_id]["backport_speedup"]["cpu_median"]
                pred1 = 1.0 / ((1.0 - fd - fi) + fd / s1_d + fi / s1_i)
                pred2 = 1.0 / ((1.0 - fd - fi) + fd / s2_d + fi / s2_i)
                s1 = (fd + fi) / (fd / s1_d + fi / s1_i) if (fd + fi) > 0 else 1.0
                s2 = (fd + fi) / (fd / s2_d + fi / s2_i) if (fd + fi) > 0 else 1.0
            else:
                s1 = s2 = pred1 = pred2 = 1.0

            gate_p[wid] = {
                **pinfo,
                "gate_r_s_rattle": s1,
                "gate_r_s_backport": s2,
                "amdahl_pred_rattle": pred1,
                "amdahl_pred_backport": pred2,
            }
            print(
                f"  Gate P {wid:22s}: f={f*100:5.1f}% | "
                f"Amdahl pred rattle={pred1:.2f}x, backport={pred2:.2f}x",
                flush=True,
            )

        # 4. Gate M: End-to-End unmodified BrainFlow Python API (CPU 0, interleaved rounds)
        print(f"[BrainFlow Demo] Gate M (1-core CPU 0): warming + {rounds} interleaved rounds...", flush=True)
        for arm in arms:
            workers[arm].call({"cmd": "warmup_m"})
        raw_m = {arm: {} for arm in arms}
        for r in range(rounds):
            order = arms[:]
            rng.shuffle(order)
            for arm in order:
                res = workers[arm].call({"cmd": "gate_m"})
                for wid, m in res["measurements"].items():
                    raw_m[arm].setdefault(wid, []).append(m)
            if (r + 1) % 5 == 0:
                print(f"  Gate M progress: {r+1}/{rounds}", flush=True)

        gate_m = {}
        for w in WORKLOADS:
            wid = w["id"]
            total_samples = w["n_ch"] * w["n_samp"]
            s_a = [m["wall_s"] for m in raw_m["stock"][wid]]
            s_b1 = [m["wall_s"] for m in raw_m["rattle"][wid]]
            s_b2 = [m["wall_s"] for m in raw_m["backport"][wid]]
            a_med, a_lo, a_hi = bootstrap_median_ci(s_a)
            b1_med, b1_lo, b1_hi = bootstrap_median_ci(s_b1)
            b2_med, b2_lo, b2_hi = bootstrap_median_ci(s_b2)
            sp1, sp1_lo, sp1_hi = bootstrap_ratio_ci(s_a, s_b1)
            sp2, sp2_lo, sp2_hi = bootstrap_ratio_ci(s_a, s_b2)
            gate_m[wid] = {
                "workload": w,
                "total_samples": total_samples,
                "stock": {
                    "wall_s": {"median": a_med, "ci95": [a_lo, a_hi]},
                    "msamples_per_s": (total_samples / a_med) / 1e6,
                    "pmu": pmu_summary(raw_m["stock"][wid]),
                },
                "rattle": {
                    "wall_s": {"median": b1_med, "ci95": [b1_lo, b1_hi]},
                    "msamples_per_s": (total_samples / b1_med) / 1e6,
                    "speedup": {"median": sp1, "ci95": [sp1_lo, sp1_hi]},
                    "pmu": pmu_summary(raw_m["rattle"][wid]),
                },
                "backport": {
                    "wall_s": {"median": b2_med, "ci95": [b2_lo, b2_hi]},
                    "msamples_per_s": (total_samples / b2_med) / 1e6,
                    "speedup": {"median": sp2, "ci95": [sp2_lo, sp2_hi]},
                    "pmu": pmu_summary(raw_m["backport"][wid]),
                },
            }
            print(
                f"  Gate M {wid:22s}: stock={a_med*1e3:6.2f}ms ({(total_samples/a_med)/1e6:6.1f} MS/s) | "
                f"rattle={b1_med*1e3:5.2f}ms ({sp1:.2f}x [{sp1_lo:.2f}..{sp1_hi:.2f}]) | "
                f"backport={b2_med*1e3:5.2f}ms ({sp2:.2f}x [{sp2_lo:.2f}..{sp2_hi:.2f}])",
                flush=True,
            )
    finally:
        for w in workers.values():
            w.close()

    cpu_model = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    governor = ""
    try:
        governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        pass
    gxx_ver = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]

    results = {
        "demo": "wavelib -> brainflow",
        "upstream_repo": "https://github.com/brainflow-dev/brainflow",
        "upstream_sha": "c2f37279248e588b6acfe093e64fbeca1990019e",
        "wavelib_upstream_sha": "7f61bf592f3c470b2a7d8199431fde821d7253ac",
        "host": {
            "kernel": platform.platform(),
            "cpu_model": cpu_model,
            "governor": governor,
            "compiler": gxx_ver,
            "brainflow_cmake_flags": "-O3 -DNDEBUG -std=gnu++11 -fPIC -fvisibility=hidden (Release)",
        },
        "protocol": {
            "rounds": rounds,
            "seed": args.seed,
            "pin": f"taskset -c {args.pin}",
            "interleaved": True,
            "persistent_isolated_workers": True,
        },
        "arms": arm_meta,
        "parity": parity,
        "gate_r": gate_r,
        "gate_p": gate_p,
        "gate_m": gate_m,
    }
    out_path = demo_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[BrainFlow Demo] Wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--arm", choices=["stock", "rattle", "backport", "profile"], default="stock")
    ap.add_argument("--mode", choices=["prepare", "server"], default="server")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--pin", default="0")
    args = ap.parse_args()
    if args.worker:
        worker_server(args)
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()
