"""Spectral and bandwidth analysis derived from the shared STFT."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from wavemark.inspect_dsp.models import Measurement
from wavemark.inspect_dsp.stft_core import STFTResult

MAX_PSD_BINS = 512


def _parabolic_peak(freqs: np.ndarray, psd_db: np.ndarray) -> tuple[float, float]:
    """Interpolate FFT peak frequency and magnitude using 3-point parabolic fit."""
    idx = int(np.argmax(psd_db))
    peak_db = float(psd_db[idx])
    if 0 < idx < (len(psd_db) - 1):
        alpha = float(psd_db[idx - 1])
        beta = float(psd_db[idx])
        gamma = float(psd_db[idx + 1])
        denom = alpha - 2.0 * beta + gamma
        if abs(denom) > 1e-12:
            delta = 0.5 * (alpha - gamma) / denom
            delta = max(-0.5, min(0.5, delta))
            df = float(freqs[1] - freqs[0])
            interp_freq = float(freqs[idx]) + delta * df
            interp_db = beta - 0.25 * (alpha - gamma) * delta
            return interp_freq, interp_db
    return float(freqs[idx]), peak_db


def _threshold_bandwidth(
    freqs: np.ndarray, psd_db: np.ndarray, peak_db: float, drop_db: float
) -> float:
    """Span between lowest and highest bins within ``drop_db`` of the peak."""
    mask = psd_db >= (peak_db - drop_db)
    if not np.any(mask):
        return 0.0
    indices = np.flatnonzero(mask)
    if indices.size == 1:
        return float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0
    return float(freqs[indices[-1]] - freqs[indices[0]])


def _occupied_bandwidth(
    freqs: np.ndarray, psd_linear: np.ndarray, fraction: float = 0.99
) -> float:
    """Compute occupied bandwidth containing ``fraction`` of total PSD power."""
    total = float(np.sum(psd_linear))
    if total <= 0.0 or len(freqs) < 2:
        return 0.0
    cdf = np.cumsum(psd_linear) / total
    tail = (1.0 - fraction) / 2.0
    low_idx = int(np.searchsorted(cdf, tail, side="left"))
    high_idx = int(np.searchsorted(cdf, 1.0 - tail, side="right")) - 1
    low_idx = max(0, min(len(freqs) - 1, low_idx))
    high_idx = max(low_idx, min(len(freqs) - 1, high_idx))
    return float(freqs[high_idx] - freqs[low_idx])


def compute_spectral_and_bandwidth(
    stft: STFTResult | None,
) -> tuple[dict[str, Any], dict[str, Any], float | None]:
    """Compute spectral metrics and bandwidths from shared STFT."""
    if stft is None:
        empty_spec = {"available": False, "reason": "Insufficient samples for STFT."}
        empty_bw = {"available": False, "reason": "Insufficient samples for STFT."}
        return empty_spec, empty_bw, None

    eps = 1e-18
    psd_lin = np.maximum(stft.psd_linear, eps)
    psd_db = 10.0 * np.log10(psd_lin)

    peak_freq, peak_db = _parabolic_peak(stft.freqs, psd_db)
    noise_floor_db = float(np.median(psd_db))

    # Spectral flatness: geometric mean / arithmetic mean
    geom_mean = float(np.exp(np.mean(np.log(psd_lin))))
    arith_mean = float(np.mean(psd_lin))
    flatness = (geom_mean / arith_mean) if arith_mean > 0.0 else 0.0

    # Normalized spectral entropy in [0, 1]
    prob = psd_lin / float(np.sum(psd_lin))
    entropy = float(-np.sum(prob * np.log2(np.maximum(prob, eps))))
    norm_entropy = entropy / math.log2(len(prob)) if len(prob) > 1 else 0.0

    obw_99 = _occupied_bandwidth(stft.freqs, psd_lin, fraction=0.99)
    bw_3db = _threshold_bandwidth(stft.freqs, psd_db, peak_db, drop_db=3.0)
    bw_10db = _threshold_bandwidth(stft.freqs, psd_db, peak_db, drop_db=10.0)

    # Downsample PSD curve for compact JSON if needed
    if len(stft.freqs) > MAX_PSD_BINS:
        step = max(1, len(stft.freqs) // MAX_PSD_BINS)
        out_freqs = stft.freqs[::step]
        out_psd_db = psd_db[::step]
    else:
        out_freqs = stft.freqs
        out_psd_db = psd_db

    params = {
        "nfft": stft.nfft_used,
        "window": stft.window,
        "analysis_samples": stft.analysis_samples,
        "scope": "analysis_window",
    }

    spectral_analysis = {
        "available": True,
        "peak_frequency": Measurement(
            round(peak_freq, 6),
            stft.freq_unit,
            stft.calibrated,
            "stft_averaged_psd_parabolic_peak",
            params,
        ).to_dict(),
        "peak_power_db": Measurement(
            round(peak_db, 4),
            "dBFS",
            True,
            "stft_averaged_psd_parabolic_peak",
            params,
        ).to_dict(),
        "noise_floor_db": Measurement(
            round(noise_floor_db, 4),
            "dBFS",
            True,
            "median_psd_db",
            params,
        ).to_dict(),
        "spectral_flatness": Measurement(
            round(flatness, 6),
            "ratio",
            True,
            "geometric_mean_over_arithmetic_mean",
            params,
        ).to_dict(),
        "spectral_entropy": Measurement(
            round(norm_entropy, 6),
            "normalized_bits",
            True,
            "normalized_shannon_entropy",
            params,
        ).to_dict(),
        "psd": {
            "freq_unit": stft.freq_unit,
            "power_unit": "dBFS",
            "calibrated": stft.calibrated,
            "freqs": [round(float(f), 6) for f in out_freqs],
            "power_db": [round(float(p), 4) for p in out_psd_db],
        },
    }

    bandwidth_analysis = {
        "available": True,
        "occupied_bandwidth_99": Measurement(
            round(obw_99, 6),
            stft.freq_unit,
            stft.calibrated,
            "cumulative_psd_99_percent",
            params,
        ).to_dict(),
        "bandwidth_3db": Measurement(
            round(bw_3db, 6),
            stft.freq_unit,
            stft.calibrated,
            "peak_minus_3db_span",
            params,
        ).to_dict(),
        "bandwidth_10db": Measurement(
            round(bw_10db, 6),
            stft.freq_unit,
            stft.calibrated,
            "peak_minus_10db_span",
            params,
        ).to_dict(),
    }

    return spectral_analysis, bandwidth_analysis, peak_freq
