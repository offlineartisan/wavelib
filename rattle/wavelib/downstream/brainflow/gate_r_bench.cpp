/*
 * Gate-R direct C ABI harness linked against each arm's compiled WaveLib
 * objects (the exact wavelib.cpp.o + wtmath.cpp.o + wavefilt.cpp.o linked into
 * libDataHandler.so). Measures raw wavelib dwt()/idwt() wall time with zero
 * Python or BrainFlow C++ wrapper overhead.
 */

#include <cstring>
#include <vector>

#include "wavelib.h"

extern "C" {

__attribute__((visibility("default")))
int gate_r_dwt_batch(const double *signals, int n_channels, int sig_len,
                     const char *wname, int level, const char *ext,
                     double *out_coeffs, int *out_len) {
    wave_object wave = wave_init(wname);
    wt_object wt = wt_init(wave, "dwt", sig_len, level);
    setDWTExtension(wt, ext);
    setWTConv(wt, "direct");
    int last_outlen = 0;
    for (int ch = 0; ch < n_channels; ++ch) {
        dwt(wt, signals + (size_t)ch * (size_t)sig_len);
        last_outlen = wt->outlength;
        if (out_coeffs && ch == 0) {
            std::memcpy(out_coeffs, wt->output, (size_t)last_outlen * sizeof(double));
        }
    }
    if (out_len) {
        *out_len = last_outlen;
    }
    wt_free(wt);
    wave_free(wave);
    return 0;
}

__attribute__((visibility("default")))
int gate_r_idwt_batch(const double *coeffs_batch, int coeff_stride, int n_channels,
                      int sig_len, const char *wname, int level, const char *ext,
                      const int *lengths, double *out_recon) {
    wave_object wave = wave_init(wname);
    wt_object wt = wt_init(wave, "dwt", sig_len, level);
    setDWTExtension(wt, ext);
    setWTConv(wt, "direct");
    int total = 0;
    for (int i = 0; i <= level; ++i) {
        wt->length[i] = lengths[i];
        total += lengths[i];
    }
    wt->length[level + 1] = sig_len;
    wt->outlength = total;
    wt->zpad = 0;
    std::vector<double> tmp((size_t)sig_len);
    for (int ch = 0; ch < n_channels; ++ch) {
        std::memcpy(wt->output, coeffs_batch + (size_t)ch * (size_t)coeff_stride,
                    (size_t)total * sizeof(double));
        idwt(wt, tmp.data());
        if (out_recon && ch == 0) {
            std::memcpy(out_recon, tmp.data(), (size_t)sig_len * sizeof(double));
        }
    }
    wt_free(wt);
    wave_free(wave);
    return 0;
}

}
