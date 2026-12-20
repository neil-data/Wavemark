"""Frequency analysis separating peak offset, spectral centroid, and coarse CFO."""

from __future__ import annotations

from typing import Any

import numpy as np

from wavemark.inspect_dsp.models import Measurement
from wavemark.inspect_dsp.stft_core import STFTResult


def compute_frequency_analysis(
    stft: STFTResult | None,
    peak_interp_freq: float | None,
) -> dict[str, Any]:
    """Distinguish spectral peak offset, spectral centroid, and coarse CFO."""
    if stft is None or peak_interp_freq is None:
        return {"available": False, "reason": "Insufficient samples for frequency analysis."}

    eps = 1e-18
    psd_lin = np.maximum(stft.psd_linear, eps)
    psd_db = 10.0 * np.log10(psd_lin)
    noise_floor_db = float(np.median(psd_db))

    # Spectral centroid over bins >= noise_floor + 3 dB (falls back to full PSD if flat)
    active_mask = psd_db >= (noise_floor_db + 3.0)
    weights = psd_lin[active_mask] if np.any(active_mask) else psd_lin
    active_freqs = stft.freqs[active_mask] if np.any(active_mask) else stft.freqs
    total_w = float(np.sum(weights))
    centroid = float(np.sum(active_freqs * weights) / total_w) if total_w > 0 else 0.0

    # Coarse CFO: dominant-lobe power-weighted centroid around the peak (-10 dB neighborhood)
    peak_db = float(np.max(psd_db))
    peak_idx = int(np.argmax(psd_db))
    lobe_thresh = peak_db - 10.0
    left = peak_idx
    while left > 0 and psd_db[left - 1] >= lobe_thresh:
        left -= 1
    right = peak_idx
    while right < len(psd_db) - 1 and psd_db[right + 1] >= lobe_thresh:
        right += 1

    lobe_w = psd_lin[left : right + 1]
    lobe_f = stft.freqs[left : right + 1]
    lobe_sum = float(np.sum(lobe_w))
    coarse_cfo = float(np.sum(lobe_f * lobe_w) / lobe_sum) if lobe_sum > 0 else peak_interp_freq

    base_params = {
        "nfft": stft.nfft_used,
        "analysis_samples": stft.analysis_samples,
        "scope": "analysis_window",
    }

    return {
        "available": True,
        "spectral_peak_offset": Measurement(
            round(peak_interp_freq, 6),
            stft.freq_unit,
            stft.calibrated,
            "parabolic_fft_peak",
            base_params,
        ).to_dict(),
        "spectral_centroid": Measurement(
            round(centroid, 6),
            stft.freq_unit,
            stft.calibrated,
            "power_weighted_centroid_above_noise_floor",
            {**base_params, "threshold_above_noise_db": 3.0},
        ).to_dict(),
        "coarse_cfo_estimate": Measurement(
            round(coarse_cfo, 6),
            stft.freq_unit,
            stft.calibrated,
            "dominant_lobe_centroid",
            {
                **base_params,
                "lobe_drop_db": 10.0,
                "assumption": "Single dominant narrowband/symmetric carrier; not blind carrier recovery.",
            },
        ).to_dict(),
    }
