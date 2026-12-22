"""
Pytest verification suite for BrainFlow's wavelet transforms, denoising,
detail reconstruction, SYNTHETIC_BOARD streaming, and untouched bandpass control.
"""

import time
import numpy as np
import pytest

from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams
from brainflow.data_filter import (
    DataFilter,
    FilterTypes,
    NoiseEstimationLevelTypes,
    ThresholdTypes,
    WaveletDenoisingTypes,
    WaveletExtensionTypes,
    WaveletTypes,
)


@pytest.mark.parametrize("wavelet", [WaveletTypes.HAAR, WaveletTypes.DB4, WaveletTypes.SYM4, WaveletTypes.DB15])
@pytest.mark.parametrize("ext", [WaveletExtensionTypes.SYMMETRIC, WaveletExtensionTypes.PERIODIC])
@pytest.mark.parametrize("n", [256, 257, 4096])
def test_wavelet_roundtrip(wavelet, ext, n):
    rng = np.random.default_rng(12345)
    sig = rng.standard_normal(n).astype(np.float64)
    level = 3 if n < 1024 else 5
    coeffs, lengths = DataFilter.perform_wavelet_transform(sig.copy(), wavelet, level, ext)
    assert coeffs.ndim == 1 and coeffs.size == int(np.sum(lengths))
    assert np.all(np.isfinite(coeffs))
    recon = DataFilter.perform_inverse_wavelet_transform((coeffs, lengths), n, wavelet, level, ext)
    assert recon.shape == (n,)
    assert np.all(np.isfinite(recon))
    np.testing.assert_allclose(recon, sig, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("wavelet", [WaveletTypes.HAAR, WaveletTypes.DB4, WaveletTypes.SYM4])
@pytest.mark.parametrize("ext", [WaveletExtensionTypes.SYMMETRIC, WaveletExtensionTypes.PERIODIC])
@pytest.mark.parametrize("method", [WaveletDenoisingTypes.VISUSHRINK, WaveletDenoisingTypes.SURESHRINK])
def test_wavelet_denoising(wavelet, ext, method):
    rng = np.random.default_rng(54321)
    t = np.linspace(0.0, 4.0, 4096, dtype=np.float64)
    clean = np.sin(2.0 * np.pi * 1.0 * t) + 0.5 * np.cos(2.0 * np.pi * 2.5 * t)
    noisy = clean + 0.35 * rng.standard_normal(clean.size)
    buf = noisy.copy()
    DataFilter.perform_wavelet_denoising(
        buf,
        wavelet,
        4,
        method,
        ThresholdTypes.SOFT,
        ext,
        NoiseEstimationLevelTypes.FIRST_LEVEL,
    )
    assert np.all(np.isfinite(buf))
    assert np.linalg.norm(buf - clean) < np.linalg.norm(noisy - clean)


@pytest.mark.parametrize("wavelet", [WaveletTypes.HAAR, WaveletTypes.DB4, WaveletTypes.SYM4])
def test_detail_reconstruction(wavelet):
    rng = np.random.default_rng(777)
    sig = rng.standard_normal(1024).astype(np.float64)
    restored = DataFilter.restore_data_from_wavelet_detailed_coeffs(sig.copy(), wavelet, 4, 2)
    assert restored.shape == sig.shape
    assert np.all(np.isfinite(restored))
    assert np.linalg.norm(restored) > 0.0


def test_untouched_bandpass_control():
    rng = np.random.default_rng(999)
    sig = rng.standard_normal(4096).astype(np.float64)
    before = sig.copy()
    DataFilter.perform_bandpass(sig, 250, 1.0, 40.0, 4, FilterTypes.BUTTERWORTH, 0.0)
    assert np.all(np.isfinite(sig))
    assert not np.allclose(sig, before)


def test_synthetic_board_wavelet_pipeline():
    BoardShim.disable_board_logger()
    params = BrainFlowInputParams()
    board = BoardShim(BoardIds.SYNTHETIC_BOARD, params)
    board.prepare_session()
    try:
        board.start_stream(45000)
        time.sleep(0.35)
        data = board.get_board_data()
    finally:
        board.stop_stream()
        board.release_session()

    eeg_channels = BoardShim.get_eeg_channels(BoardIds.SYNTHETIC_BOARD)
    assert len(eeg_channels) == 16
    assert data.shape[1] >= 32
    ch0 = np.ascontiguousarray(data[eeg_channels[0]], dtype=np.float64)
    coeffs, lengths = DataFilter.perform_wavelet_transform(
        ch0.copy(), WaveletTypes.DB4, 2, WaveletExtensionTypes.SYMMETRIC
    )
    recon = DataFilter.perform_inverse_wavelet_transform(
        (coeffs, lengths), ch0.size, WaveletTypes.DB4, 2, WaveletExtensionTypes.SYMMETRIC
    )
    np.testing.assert_allclose(recon, ch0, atol=1e-9, rtol=1e-9)
