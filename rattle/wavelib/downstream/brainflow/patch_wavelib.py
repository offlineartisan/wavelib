#!/usr/bin/env python3
"""
Generate variant wavelib.cpp files inside work/ by replacing ONLY the 4 static
direct-convolution kernels (dwt_per, dwt_sym, idwt_per, idwt_sym) in BrainFlow's
vendored third_party/wavelib/src/wavelib.cpp.

Never modifies dsp_flow/brainflow/upstream/.
"""

import sys
from pathlib import Path

ORIG_DWT_PER = """static void dwt_per (wt_object wt, double *inp, int N, double *cA, int len_cA, double *cD)
{

    dwt_per_stride (inp, N, wt->wave->lpd, wt->wave->hpd, wt->wave->lpd_len, cA, len_cA, cD, 1, 1);
}"""

ORIG_DWT_SYM = """static void dwt_sym (wt_object wt, double *inp, int N, double *cA, int len_cA, double *cD)
{

    dwt_sym_stride (inp, N, wt->wave->lpd, wt->wave->hpd, wt->wave->lpd_len, cA, len_cA, cD, 1, 1);
}"""

ORIG_IDWT_PER = """static void idwt_per (wt_object wt, double *cA, int len_cA, double *cD, double *X)
{
    idwt_per_stride (cA, len_cA, cD, wt->wave->lpr, wt->wave->hpr, wt->wave->lpr_len, X, 1, 1);
}"""

ORIG_IDWT_SYM = """static void idwt_sym (wt_object wt, double *cA, int len_cA, double *cD, double *X)
{
    idwt_sym_stride (cA, len_cA, cD, wt->wave->lpr, wt->wave->hpr, wt->wave->lpr_len, X, 1, 1);
}"""


RATTLE_PREAMBLE = """
#include <stddef.h>
#include <stdint.h>

extern "C" {
void wavelib_rattle_dwt_per_opt(const double *inp, size_t inp_len, const double *lpd,
    size_t lpd_len, const double *hpd, size_t hpd_len, double *ca, size_t ca_len,
    double *cd, size_t cd_len);
void wavelib_rattle_dwt_sym_opt(const double *inp, size_t inp_len, const double *lpd,
    size_t lpd_len, const double *hpd, size_t hpd_len, double *ca, size_t ca_len,
    double *cd, size_t cd_len);
void wavelib_rattle_idwt_per_opt(const double *ca, size_t ca_len, const double *cd,
    size_t cd_len, const double *lpr, size_t lpr_len, const double *hpr, size_t hpr_len,
    double *x_lp, size_t x_lp_len);
void wavelib_rattle_idwt_sym_opt(const double *ca, size_t ca_len, const double *cd,
    size_t cd_len, const double *lpr, size_t lpr_len, const double *hpr, size_t hpr_len,
    double *x_lp, size_t x_lp_len);

__attribute__((visibility("default")))
const char *brainflow_wavelib_demo_variant(void) {
    return "rattle-opt";
}
}

static inline int bf_has_avx2(void) {
#if defined(__x86_64__) || defined(_M_X64)
    static const int cached = __builtin_cpu_supports("avx2") ? 1 : 0;
    return cached;
#else
    return 0;
#endif
}
"""

RATTLE_DWT_PER = """static void dwt_per (wt_object wt, double *inp, int N, double *cA, int len_cA, double *cD)
{
    int lf = wt->wave->lpd_len;
    if (bf_has_avx2 () && lf >= 2 && (lf % 2) == 0 && wt->wave->hpd_len == lf &&
        N >= lf && N <= 1073741824 && len_cA >= 0 && 2 * len_cA <= N + 1)
    {
        wavelib_rattle_dwt_per_opt (inp, (size_t)N, wt->wave->lpd, (size_t)lf,
            wt->wave->hpd, (size_t)lf, cA, (size_t)len_cA, cD, (size_t)len_cA);
        return;
    }
    dwt_per_stride (inp, N, wt->wave->lpd, wt->wave->hpd, lf, cA, len_cA, cD, 1, 1);
}"""

RATTLE_DWT_SYM = """static void dwt_sym (wt_object wt, double *inp, int N, double *cA, int len_cA, double *cD)
{
    int lf = wt->wave->lpd_len;
    if (bf_has_avx2 () && lf >= 2 && (lf % 2) == 0 && wt->wave->hpd_len == lf &&
        N >= lf && N <= 1073741824 && len_cA >= 0 && 2 * len_cA <= N + lf - 1)
    {
        wavelib_rattle_dwt_sym_opt (inp, (size_t)N, wt->wave->lpd, (size_t)lf,
            wt->wave->hpd, (size_t)lf, cA, (size_t)len_cA, cD, (size_t)len_cA);
        return;
    }
    dwt_sym_stride (inp, N, wt->wave->lpd, wt->wave->hpd, lf, cA, len_cA, cD, 1, 1);
}"""

RATTLE_IDWT_PER = """static void idwt_per (wt_object wt, double *cA, int len_cA, double *cD, double *X)
{
    int lf = wt->wave->lpr_len;
    if (bf_has_avx2 () && lf >= 2 && (lf % 2) == 0 && wt->wave->hpr_len == lf &&
        len_cA >= lf / 2 && len_cA <= 1073741824)
    {
        size_t x_len = (size_t)(2 * (len_cA + lf / 2 - 1));
        wavelib_rattle_idwt_per_opt (cA, (size_t)len_cA, cD, (size_t)len_cA,
            wt->wave->lpr, (size_t)lf, wt->wave->hpr, (size_t)lf, X, x_len);
        return;
    }
    idwt_per_stride (cA, len_cA, cD, wt->wave->lpr, wt->wave->hpr, lf, X, 1, 1);
}"""

RATTLE_IDWT_SYM = """static void idwt_sym (wt_object wt, double *cA, int len_cA, double *cD, double *X)
{
    int lf = wt->wave->lpr_len;
    if (bf_has_avx2 () && lf >= 2 && (lf % 2) == 0 && wt->wave->hpr_len == lf &&
        len_cA >= 0 && len_cA <= 1073741824)
    {
        size_t x_len = (size_t)(2 * len_cA);
        wavelib_rattle_idwt_sym_opt (cA, (size_t)len_cA, cD, (size_t)len_cA,
            wt->wave->lpr, (size_t)lf, wt->wave->hpr, (size_t)lf, X, x_len);
        return;
    }
    idwt_sym_stride (cA, len_cA, cD, wt->wave->lpr, wt->wave->hpr, lf, X, 1, 1);
}"""


BACKPORT_PREAMBLE = """
#include <stddef.h>
#include <stdint.h>

extern "C" {
void wavelib_backport_dwt_per(const double *inp, size_t inp_len, const double *lpd,
    size_t lpd_len, const double *hpd, size_t hpd_len, double *ca, size_t ca_len,
    double *cd, size_t cd_len);
void wavelib_backport_dwt_sym(const double *inp, size_t inp_len, const double *lpd,
    size_t lpd_len, const double *hpd, size_t hpd_len, double *ca, size_t ca_len,
    double *cd, size_t cd_len);
void wavelib_backport_idwt_per(const double *ca, size_t ca_len, const double *cd,
    size_t cd_len, const double *lpr, size_t lpr_len, const double *hpr, size_t hpr_len,
    double *x_lp, size_t x_lp_len);
void wavelib_backport_idwt_sym(const double *ca, size_t ca_len, const double *cd,
    size_t cd_len, const double *lpr, size_t lpr_len, const double *hpr, size_t hpr_len,
    double *x_lp, size_t x_lp_len);

__attribute__((visibility("default")))
const char *brainflow_wavelib_demo_variant(void) {
    return "rust-backport";
}
}
"""

BACKPORT_DWT_PER = """static void dwt_per (wt_object wt, double *inp, int N, double *cA, int len_cA, double *cD)
{
    int lf = wt->wave->lpd_len;
    if (lf >= 2 && (lf % 2) == 0 && wt->wave->hpd_len == lf &&
        N >= lf && N <= 1073741824 && len_cA >= 0 && 2 * len_cA <= N + 1)
    {
        wavelib_backport_dwt_per (inp, (size_t)N, wt->wave->lpd, (size_t)lf,
            wt->wave->hpd, (size_t)lf, cA, (size_t)len_cA, cD, (size_t)len_cA);
        return;
    }
    dwt_per_stride (inp, N, wt->wave->lpd, wt->wave->hpd, lf, cA, len_cA, cD, 1, 1);
}"""

BACKPORT_DWT_SYM = """static void dwt_sym (wt_object wt, double *inp, int N, double *cA, int len_cA, double *cD)
{
    int lf = wt->wave->lpd_len;
    if (lf >= 2 && (lf % 2) == 0 && wt->wave->hpd_len == lf &&
        N >= lf && N <= 1073741824 && len_cA >= 0 && 2 * len_cA <= N + lf - 1)
    {
        wavelib_backport_dwt_sym (inp, (size_t)N, wt->wave->lpd, (size_t)lf,
            wt->wave->hpd, (size_t)lf, cA, (size_t)len_cA, cD, (size_t)len_cA);
        return;
    }
    dwt_sym_stride (inp, N, wt->wave->lpd, wt->wave->hpd, lf, cA, len_cA, cD, 1, 1);
}"""

BACKPORT_IDWT_PER = """static void idwt_per (wt_object wt, double *cA, int len_cA, double *cD, double *X)
{
    int lf = wt->wave->lpr_len;
    if (lf >= 2 && (lf % 2) == 0 && wt->wave->hpr_len == lf &&
        len_cA >= lf / 2 && len_cA <= 1073741824)
    {
        size_t x_len = (size_t)(2 * (len_cA + lf / 2 - 1));
        wavelib_backport_idwt_per (cA, (size_t)len_cA, cD, (size_t)len_cA,
            wt->wave->lpr, (size_t)lf, wt->wave->hpr, (size_t)lf, X, x_len);
        return;
    }
    idwt_per_stride (cA, len_cA, cD, wt->wave->lpr, wt->wave->hpr, lf, X, 1, 1);
}"""

BACKPORT_IDWT_SYM = """static void idwt_sym (wt_object wt, double *cA, int len_cA, double *cD, double *X)
{
    int lf = wt->wave->lpr_len;
    if (lf >= 2 && (lf % 2) == 0 && wt->wave->hpr_len == lf &&
        len_cA >= 0 && len_cA <= 1073741824)
    {
        size_t x_len = (size_t)(2 * len_cA);
        wavelib_backport_idwt_sym (cA, (size_t)len_cA, cD, (size_t)len_cA,
            wt->wave->lpr, (size_t)lf, wt->wave->hpr, (size_t)lf, X, x_len);
        return;
    }
    idwt_sym_stride (cA, len_cA, cD, wt->wave->lpr, wt->wave->hpr, lf, X, 1, 1);
}"""


PROFILE_PREAMBLE = """
#include <atomic>
#include <stdint.h>
#include <time.h>

static std::atomic<uint64_t> g_dwt_per_ns{0};
static std::atomic<uint64_t> g_dwt_sym_ns{0};
static std::atomic<uint64_t> g_idwt_per_ns{0};
static std::atomic<uint64_t> g_idwt_sym_ns{0};
static std::atomic<uint64_t> g_dwt_per_calls{0};
static std::atomic<uint64_t> g_dwt_sym_calls{0};
static std::atomic<uint64_t> g_idwt_per_calls{0};
static std::atomic<uint64_t> g_idwt_sym_calls{0};

static inline uint64_t bf_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

extern "C" {
__attribute__((visibility("default")))
const char *brainflow_wavelib_demo_variant(void) {
    return "stock-profile";
}
__attribute__((visibility("default")))
void brainflow_wavelib_prof_reset(void) {
    g_dwt_per_ns.store(0);
    g_dwt_sym_ns.store(0);
    g_idwt_per_ns.store(0);
    g_idwt_sym_ns.store(0);
    g_dwt_per_calls.store(0);
    g_dwt_sym_calls.store(0);
    g_idwt_per_calls.store(0);
    g_idwt_sym_calls.store(0);
}
__attribute__((visibility("default")))
uint64_t brainflow_wavelib_prof_dwt_per_ns(void) { return g_dwt_per_ns.load(); }
__attribute__((visibility("default")))
uint64_t brainflow_wavelib_prof_dwt_sym_ns(void) { return g_dwt_sym_ns.load(); }
__attribute__((visibility("default")))
uint64_t brainflow_wavelib_prof_idwt_per_ns(void) { return g_idwt_per_ns.load(); }
__attribute__((visibility("default")))
uint64_t brainflow_wavelib_prof_idwt_sym_ns(void) { return g_idwt_sym_ns.load(); }
__attribute__((visibility("default")))
uint64_t brainflow_wavelib_prof_dwt_per_calls(void) { return g_dwt_per_calls.load(); }
__attribute__((visibility("default")))
uint64_t brainflow_wavelib_prof_dwt_sym_calls(void) { return g_dwt_sym_calls.load(); }
__attribute__((visibility("default")))
uint64_t brainflow_wavelib_prof_idwt_per_calls(void) { return g_idwt_per_calls.load(); }
__attribute__((visibility("default")))
uint64_t brainflow_wavelib_prof_idwt_sym_calls(void) { return g_idwt_sym_calls.load(); }
}
"""

PROFILE_DWT_PER = """static void dwt_per (wt_object wt, double *inp, int N, double *cA, int len_cA, double *cD)
{
    uint64_t t0 = bf_now_ns ();
    dwt_per_stride (inp, N, wt->wave->lpd, wt->wave->hpd, wt->wave->lpd_len, cA, len_cA, cD, 1, 1);
    g_dwt_per_ns.fetch_add (bf_now_ns () - t0);
    g_dwt_per_calls.fetch_add (1);
}"""

PROFILE_DWT_SYM = """static void dwt_sym (wt_object wt, double *inp, int N, double *cA, int len_cA, double *cD)
{
    uint64_t t0 = bf_now_ns ();
    dwt_sym_stride (inp, N, wt->wave->lpd, wt->wave->hpd, wt->wave->lpd_len, cA, len_cA, cD, 1, 1);
    g_dwt_sym_ns.fetch_add (bf_now_ns () - t0);
    g_dwt_sym_calls.fetch_add (1);
}"""

PROFILE_IDWT_PER = """static void idwt_per (wt_object wt, double *cA, int len_cA, double *cD, double *X)
{
    uint64_t t0 = bf_now_ns ();
    idwt_per_stride (cA, len_cA, cD, wt->wave->lpr, wt->wave->hpr, wt->wave->lpr_len, X, 1, 1);
    g_idwt_per_ns.fetch_add (bf_now_ns () - t0);
    g_idwt_per_calls.fetch_add (1);
}"""

PROFILE_IDWT_SYM = """static void idwt_sym (wt_object wt, double *cA, int len_cA, double *cD, double *X)
{
    uint64_t t0 = bf_now_ns ();
    idwt_sym_stride (cA, len_cA, cD, wt->wave->lpr, wt->wave->hpr, wt->wave->lpr_len, X, 1, 1);
    g_idwt_sym_ns.fetch_add (bf_now_ns () - t0);
    g_idwt_sym_calls.fetch_add (1);
}"""


VARIANTS = {
    "rattle": (RATTLE_PREAMBLE, RATTLE_DWT_PER, RATTLE_DWT_SYM, RATTLE_IDWT_PER, RATTLE_IDWT_SYM),
    "backport": (BACKPORT_PREAMBLE, BACKPORT_DWT_PER, BACKPORT_DWT_SYM, BACKPORT_IDWT_PER, BACKPORT_IDWT_SYM),
    "profile": (PROFILE_PREAMBLE, PROFILE_DWT_PER, PROFILE_DWT_SYM, PROFILE_IDWT_PER, PROFILE_IDWT_SYM),
}


def main():
    if len(sys.argv) != 4:
        print(f"usage: {sys.argv[0]} <src_wavelib.cpp> <variant> <dst_wavelib.cpp>", file=sys.stderr)
        sys.exit(2)
    src = Path(sys.argv[1]).read_text()
    variant = sys.argv[2]
    dst = Path(sys.argv[3])
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")

    preamble, rep_dwt_per, rep_dwt_sym, rep_idwt_per, rep_idwt_sym = VARIANTS[variant]
    out = src
    for name, old, new in [
        ("dwt_per", ORIG_DWT_PER, rep_dwt_per),
        ("dwt_sym", ORIG_DWT_SYM, rep_dwt_sym),
        ("idwt_per", ORIG_IDWT_PER, rep_idwt_per),
        ("idwt_sym", ORIG_IDWT_SYM, rep_idwt_sym),
    ]:
        count = out.count(old)
        if count != 1:
            raise RuntimeError(f"Expected 1 occurrence of {name}, found {count}")
        out = out.replace(old, new, 1)

    anchor = '#include "../header/wavelib.h"'
    if out.count(anchor) != 1:
        raise RuntimeError(f"Expected 1 occurrence of {anchor}")
    out = out.replace(anchor, anchor + "\n" + preamble, 1)
    dst.write_text(out)


if __name__ == "__main__":
    main()
