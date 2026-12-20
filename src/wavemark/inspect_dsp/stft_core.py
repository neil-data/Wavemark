"""Shared STFT infrastructure so PSD, spectrogram, and spectral metrics share one FFT pass."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

DEFAULT_NFFT = 1024


@dataclass(slots=True)
class STFTResult:
    """Shared time-frequency power representation."""

    freqs: np.ndarray
    times: np.ndarray
    power_linear: np.ndarray  # shape: (n_freqs, n_times)
    psd_linear: np.ndarray  # shape: (n_freqs,)
    is_complex: bool
    nfft_used: int
    noverlap_used: int
    window: str
    calibrated: bool
    freq_unit: str
    time_unit: str
    analysis_samples: int


def compute_shared_stft(
    samples: np.ndarray,
    *,
    is_complex: bool,
    sample_rate_hz: float | None,
    nfft: int = DEFAULT_NFFT,
    overlap_ratio: float = 0.5,
    window: str = "hann",
) -> STFTResult | None:
    """Compute STFT once and derive averaged PSD without recalculating FFTs."""
    n = int(samples.size)
    if n < 8:
        return None

    calibrated = sample_rate_hz is not None and sample_rate_hz > 0
    fs = float(sample_rate_hz) if calibrated and sample_rate_hz is not None else 1.0
    freq_unit = "Hz" if calibrated else "cycles/sample"
    time_unit = "s" if calibrated else "samples"

    nperseg = min(max(8, nfft), n)
    noverlap = int(round(nperseg * max(0.0, min(0.95, overlap_ratio))))
    if noverlap >= nperseg:
        noverlap = nperseg - 1

    freqs, times, zxx = signal.stft(
        samples,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nperseg,
        return_onesided=not is_complex,
        boundary=None,
        padded=False,
    )

    if zxx.size == 0:
        return None

    power = (np.abs(zxx) ** 2).astype(np.float64)
    if is_complex:
        freqs = np.fft.fftshift(freqs)
        power = np.fft.fftshift(power, axes=0)

    psd_linear = np.mean(power, axis=1)
    return STFTResult(
        freqs=freqs.astype(np.float64),
        times=times.astype(np.float64),
        power_linear=power,
        psd_linear=psd_linear,
        is_complex=is_complex,
        nfft_used=nperseg,
        noverlap_used=noverlap,
        window=window,
        calibrated=calibrated,
        freq_unit=freq_unit,
        time_unit=time_unit,
        analysis_samples=n,
    )
