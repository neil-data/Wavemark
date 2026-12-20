"""Spectrogram downsampling for compact JSON representation."""

from __future__ import annotations

from typing import Any

import numpy as np

from wavemark.inspect_dsp.stft_core import STFTResult

DEFAULT_MAX_FREQ_BINS = 128
DEFAULT_MAX_TIME_BINS = 128


def _downsample_2d_max(
    mat: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    max_f: int,
    max_t: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_f, n_t = mat.shape
    f_step = max(1, int(np.ceil(n_f / max_f)))
    t_step = max(1, int(np.ceil(n_t / max_t)))

    if f_step == 1 and t_step == 1:
        return mat, freqs, times

    f_trim = (n_f // f_step) * f_step
    t_trim = (n_t // t_step) * t_step
    cropped = mat[:f_trim, :t_trim]
    pooled = cropped.reshape(
        f_trim // f_step, f_step, t_trim // t_step, t_step
    ).max(axis=(1, 3))

    out_freqs = freqs[:f_trim].reshape(-1, f_step).mean(axis=1)
    out_times = times[:t_trim].reshape(-1, t_step).mean(axis=1)
    return pooled, out_freqs, out_times


def build_spectrogram_summary(
    stft: STFTResult | None,
    *,
    max_freq_bins: int = DEFAULT_MAX_FREQ_BINS,
    max_time_bins: int = DEFAULT_MAX_TIME_BINS,
) -> dict[str, Any]:
    """Build a downsampled dBFS spectrogram matrix from the shared STFT."""
    if stft is None:
        return {"available": False, "reason": "Insufficient samples for spectrogram."}

    eps = 1e-18
    power_db = 10.0 * np.log10(np.maximum(stft.power_linear, eps))
    mat, freqs, times = _downsample_2d_max(
        power_db, stft.freqs, stft.times, max_freq_bins, max_time_bins
    )

    return {
        "available": True,
        "calibrated": stft.calibrated,
        "is_complex": stft.is_complex,
        "freq_unit": stft.freq_unit,
        "time_unit": stft.time_unit,
        "power_unit": "dBFS",
        "shape": [int(mat.shape[0]), int(mat.shape[1])],
        "freqs": [round(float(f), 6) for f in freqs],
        "times": [round(float(t), 6) for t in times],
        "power_db": [[round(float(v), 2) for v in row] for row in mat],
    }
