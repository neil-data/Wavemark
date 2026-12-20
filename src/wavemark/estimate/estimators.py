"""Classical DSP parameter estimators with error bars and abstention."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from wavemark.estimate.models import EstimationReport, ParameterEstimate
from wavemark.ingest import IQDatatype, open_recording
from wavemark.ingest.base import DEFAULT_CHUNK_SAMPLES
from wavemark.inspect_dsp.preprocess import (
    load_analysis_window,
    stream_preprocess_and_temporal,
)
from wavemark.inspect_dsp.spectral import _occupied_bandwidth
from wavemark.inspect_dsp.stft_core import DEFAULT_NFFT, STFTResult, compute_shared_stft
from wavemark.inspect_dsp.temporal import analyze_bursts

DEFAULT_ESTIMATE_MAX_SAMPLES = 2_097_152


def _std_err(values: list[float], min_floor: float = 0.0) -> float:
    if len(values) <= 1:
        return min_floor
    arr = np.asarray(values, dtype=np.float64)
    se = float(np.std(arr, ddof=1) / math.sqrt(arr.size))
    return max(min_floor, se)


def _abstain(
    unit: str,
    calibrated: bool,
    method: str,
    operating_conditions: dict[str, Any],
    assumptions: list[str],
    reason: str,
) -> ParameterEstimate:
    return ParameterEstimate(
        value=None,
        uncertainty=None,
        unit=unit,
        calibrated=calibrated,
        method=method,
        operating_conditions=operating_conditions,
        assumptions=assumptions,
        valid=False,
        abstention_reason=reason,
    )


def estimate_bandwidth(
    stft: STFTResult | None,
    operating_conditions: dict[str, Any],
) -> ParameterEstimate:
    """Estimate 99% occupied bandwidth with frame-variance + bin-resolution error bar."""
    method = "stft_occupied_bandwidth_99"
    assumptions = ["Signal energy is contained within the Nyquist band."]
    if stft is None or len(stft.freqs) < 2:
        return _abstain(
            "Hz",
            bool(operating_conditions.get("calibrated", False)),
            method,
            operating_conditions,
            assumptions,
            "Insufficient samples for spectral bandwidth estimation.",
        )

    df = float(stft.freqs[1] - stft.freqs[0])
    psd_lin = np.maximum(stft.psd_linear, 1e-18)
    obw_full = _occupied_bandwidth(stft.freqs, psd_lin, fraction=0.99)

    # Frame-to-frame OBW on active time frames
    frame_obws: list[float] = []
    if stft.power_linear.shape[1] > 1:
        for col in stft.power_linear.T:
            frame_obws.append(_occupied_bandwidth(stft.freqs, np.maximum(col, 1e-18), 0.99))

    uncertainty = math.hypot(df, _std_err(frame_obws))
    return ParameterEstimate(
        value=round(obw_full, 6),
        uncertainty=round(uncertainty, 6),
        unit=stft.freq_unit,
        calibrated=stft.calibrated,
        method=method,
        operating_conditions=operating_conditions,
        assumptions=assumptions,
    )


def estimate_frequency_offset(
    stft: STFTResult | None,
    operating_conditions: dict[str, Any],
) -> ParameterEstimate:
    """Estimate dominant-lobe frequency offset with frame-to-frame standard error."""
    method = "dominant_lobe_centroid"
    assumptions = [
        "Single dominant narrowband or symmetric carrier.",
        "Not a blind carrier-recovery estimator for multi-carrier or suppressed-carrier signals.",
    ]
    if stft is None or len(stft.freqs) < 2:
        return _abstain(
            "Hz",
            bool(operating_conditions.get("calibrated", False)),
            method,
            operating_conditions,
            assumptions,
            "Insufficient samples for frequency offset estimation.",
        )

    df = float(stft.freqs[1] - stft.freqs[0])
    psd_lin = np.maximum(stft.psd_linear, 1e-18)
    psd_db = 10.0 * np.log10(psd_lin)
    noise_db = float(np.median(psd_db))
    peak_db = float(np.max(psd_db))
    geom = float(np.exp(np.mean(np.log(psd_lin))))
    arith = float(np.mean(psd_lin))
    flatness = geom / arith if arith > 0 else 1.0

    if flatness > 0.7 or (peak_db - noise_db) < 5.0:
        return _abstain(
            stft.freq_unit,
            stft.calibrated,
            method,
            operating_conditions,
            assumptions,
            "Spectrum is flat or noise-like; no dominant carrier peak.",
        )

    peak_idx = int(np.argmax(psd_db))
    thresh = peak_db - 10.0
    left, right = peak_idx, peak_idx
    while left > 0 and psd_db[left - 1] >= thresh:
        left -= 1
    while right < len(psd_db) - 1 and psd_db[right + 1] >= thresh:
        right += 1

    w = psd_lin[left : right + 1]
    cfo = float(np.sum(stft.freqs[left : right + 1] * w) / np.sum(w))

    frame_peaks: list[float] = []
    for col in stft.power_linear.T:
        col_db = 10.0 * np.log10(np.maximum(col, 1e-18))
        if float(np.max(col_db) - np.median(col_db)) >= 3.0:
            frame_peaks.append(float(stft.freqs[int(np.argmax(col_db))]))

    uncertainty = math.hypot(0.5 * df, _std_err(frame_peaks))
    return ParameterEstimate(
        value=round(cfo, 6),
        uncertainty=round(uncertainty, 6),
        unit=stft.freq_unit,
        calibrated=stft.calibrated,
        method=method,
        operating_conditions=operating_conditions,
        assumptions=assumptions,
    )


def estimate_snr(
    stft: STFTResult | None,
    burst_analysis: dict[str, Any],
    operating_conditions: dict[str, Any],
) -> ParameterEstimate:
    """Estimate SNR (dB) from bursts when bursty, or in-band vs noise floor when continuous."""
    assumptions = ["Additive noise floor estimated from quiet periods or median PSD."]
    calibrated = bool(operating_conditions.get("calibrated", False))

    if stft is None:
        return _abstain(
            "dB",
            calibrated,
            "burst_or_spectral_snr",
            operating_conditions,
            assumptions,
            "Insufficient samples for SNR estimation.",
        )

    bursts = burst_analysis.get("bursts", [])
    if not burst_analysis.get("is_continuous", True) and bursts:
        snrs = [float(b["snr_est_db"]) for b in bursts]
        mean_snr = float(np.mean(snrs))
        return ParameterEstimate(
            value=round(mean_snr, 3),
            uncertainty=round(_std_err(snrs, min_floor=0.5), 3),
            unit="dB",
            calibrated=True,
            method="burst_active_vs_noise_floor",
            operating_conditions=operating_conditions,
            assumptions=assumptions,
        )

    # Continuous signal: compare peak-lobe / signal bins vs median noise floor
    psd_lin = np.maximum(stft.psd_linear, 1e-18)
    geom = float(np.exp(np.mean(np.log(psd_lin))))
    arith = float(np.mean(psd_lin))
    flatness = geom / arith if arith > 0 else 1.0
    if flatness > 0.7:
        return _abstain(
            "dB",
            True,
            "spectral_inband_vs_noise_floor",
            operating_conditions,
            assumptions,
            "Flat noise-like spectrum (flatness > 0.7); cannot separate signal from noise.",
        )

    noise_bin = float(np.median(psd_lin))
    sig_mask = psd_lin > (noise_bin * 2.0)
    if not np.any(sig_mask):
        return _abstain(
            "dB",
            True,
            "spectral_inband_vs_noise_floor",
            operating_conditions,
            assumptions,
            "No spectral bins exceed 3 dB above median noise floor.",
        )

    sig_power = float(np.sum(np.maximum(psd_lin[sig_mask] - noise_bin, 0.0)))
    total_noise = noise_bin * float(len(psd_lin))
    snr_db = 10.0 * math.log10(max(sig_power, 1e-18) / max(total_noise, 1e-18))

    # Frame-to-frame variance
    frame_snrs: list[float] = []
    for col in stft.power_linear.T:
        c = np.maximum(col, 1e-18)
        nb = float(np.median(c))
        sp = float(np.sum(np.maximum(c[sig_mask] - nb, 0.0)))
        frame_snrs.append(10.0 * math.log10(max(sp, 1e-18) / max(nb * len(c), 1e-18)))

    return ParameterEstimate(
        value=round(snr_db, 3),
        uncertainty=round(_std_err(frame_snrs, min_floor=0.5), 3),
        unit="dB",
        calibrated=True,
        method="spectral_inband_vs_noise_floor",
        operating_conditions=operating_conditions,
        assumptions=assumptions,
    )


def estimate_chirp_rate(
    samples: np.ndarray,
    *,
    is_complex: bool,
    sample_rate_hz: float | None,
    bw_estimate: ParameterEstimate,
    operating_conditions: dict[str, Any],
) -> ParameterEstimate:
    """Estimate linear chirp slope (df/dt) over unwrapped instantaneous frequency."""
    calibrated = sample_rate_hz is not None and sample_rate_hz > 0
    fs = float(sample_rate_hz) if calibrated and sample_rate_hz is not None else 1.0
    unit = "Hz/s" if calibrated else "cycles/sample^2"
    method = "piecewise_inst_freq_linear_fit"
    assumptions = ["Complex analytic signal containing linear frequency chirps (e.g. LoRa)."]

    if not is_complex:
        return _abstain(
            unit,
            calibrated,
            method,
            operating_conditions,
            assumptions,
            "Chirp rate estimator requires complex I/Q samples.",
        )
    if samples.size < 128:
        return _abstain(
            unit,
            calibrated,
            method,
            operating_conditions,
            assumptions,
            "Fewer than 128 samples available for chirp fitting.",
        )

    phase = np.unwrap(np.angle(samples.astype(np.complex128)))
    inst_freq_raw = np.diff(phase) / (2.0 * math.pi) * fs
    smooth_k = min(9, max(3, inst_freq_raw.size // 32))
    inst_freq = np.convolve(
        inst_freq_raw, np.ones(smooth_k, dtype=np.float64) / smooth_k, mode="valid"
    )

    win = min(128, max(32, inst_freq.size // 8))
    step = max(16, win // 2)
    good_slopes: list[float] = []
    good_r2: list[float] = []

    t_axis = np.arange(win, dtype=np.float64) / fs
    t_mean = float(np.mean(t_axis))
    t_var = float(np.sum((t_axis - t_mean) ** 2))

    for start in range(0, inst_freq.size - win + 1, step):
        seg = inst_freq[start : start + win]
        # Skip windows containing a LoRa symbol wrap / phase jump
        if float(np.max(np.abs(np.diff(seg)))) > 0.25 * fs:
            continue
        seg_mean = float(np.mean(seg))
        ss_tot = float(np.sum((seg - seg_mean) ** 2))
        if ss_tot <= 1e-18:
            continue
        slope = float(np.sum((t_axis - t_mean) * (seg - seg_mean)) / t_var)
        intercept = seg_mean - slope * t_mean
        resid = seg - (slope * t_axis + intercept)
        ss_res = float(np.sum(resid**2))
        r2 = 1.0 - (ss_res / ss_tot)
        if r2 >= 0.80 and abs(slope) > 0.0:
            good_slopes.append(slope)
            good_r2.append(r2)

    if not good_slopes:
        return _abstain(
            unit,
            calibrated,
            method,
            operating_conditions,
            assumptions,
            "No coherent linear chirp segments found (R^2 >= 0.80).",
        )

    median_slope = float(np.median(good_slopes))
    uncertainty = _std_err(good_slopes, min_floor=abs(median_slope) * 0.05)

    extra: dict[str, Any] = {
        "coherent_windows": len(good_slopes),
        "median_r2": round(float(np.median(good_r2)), 4),
    }
    if calibrated and bw_estimate.valid and bw_estimate.value and abs(median_slope) > 0:
        # LoRa relation: chirp_rate = BW^2 / 2^SF  =>  SF = log2(BW^2 / |chirp_rate|)
        sf_est = math.log2((bw_estimate.value**2) / abs(median_slope))
        if 5.0 <= sf_est <= 13.0:
            sf_round = round(sf_est)
            extra["lora_sf_candidate"] = sf_round
            extra["lora_symbol_rate_hz"] = round(bw_estimate.value / (2**sf_round), 4)

    return ParameterEstimate(
        value=round(median_slope, 4),
        uncertainty=round(uncertainty, 4),
        unit=unit,
        calibrated=calibrated,
        method=method,
        operating_conditions=operating_conditions,
        assumptions=assumptions,
        extra=extra,
    )


def estimate_symbol_rate(
    samples: np.ndarray,
    *,
    sample_rate_hz: float | None,
    operating_conditions: dict[str, Any],
) -> ParameterEstimate:
    """Estimate periodic envelope/baud rate from magnitude-envelope spectrum."""
    calibrated = sample_rate_hz is not None and sample_rate_hz > 0
    fs = float(sample_rate_hz) if calibrated and sample_rate_hz is not None else 1.0
    unit = "Hz" if calibrated else "cycles/sample"
    method = "magnitude_envelope_fft_peak"
    assumptions = ["Signal exhibits periodic amplitude/envelope transitions at symbol rate."]

    if samples.size < 256:
        return _abstain(
            unit,
            calibrated,
            method,
            operating_conditions,
            assumptions,
            "Fewer than 256 samples available for symbol-rate estimation.",
        )

    env = np.abs(samples).astype(np.float64)
    env_mean = float(np.mean(env))
    env = env - env_mean
    if float(np.std(env)) < 1e-6 or (env_mean > 0 and float(np.std(env)) / env_mean < 0.08):
        return _abstain(
            unit,
            calibrated,
            method,
            operating_conditions,
            assumptions,
            "Constant-envelope signal; no amplitude-modulated symbol rate.",
        )

    n = int(min(samples.size, 65536))
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(env[:n] * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # Ignore DC / very low frequency bins
    if spec.size <= 4:
        return _abstain(
            unit,
            calibrated,
            method,
            operating_conditions,
            assumptions,
            "Spectrum too short for symbol-rate peak detection.",
        )
    spec_ac = spec[3:]
    freqs_ac = freqs[3:]
    med = float(np.median(spec_ac))
    peak_idx = int(np.argmax(spec_ac))
    peak_val = float(spec_ac[peak_idx])

    if med <= 0.0 or (peak_val / med) < 20.0:
        return _abstain(
            unit,
            calibrated,
            method,
            operating_conditions,
            assumptions,
            "No dominant periodic envelope peak (>= 20x median) detected.",
        )

    df = float(freqs[1] - freqs[0])
    return ParameterEstimate(
        value=round(float(freqs_ac[peak_idx]), 6),
        uncertainty=round(df, 6),
        unit=unit,
        calibrated=calibrated,
        method=method,
        operating_conditions=operating_conditions,
        assumptions=assumptions,
    )


def run_estimation(
    path: str | Path,
    *,
    datatype: IQDatatype | str | None = None,
    sample_rate_hz: float | None = None,
    center_freq_hz: float | None = None,
    nfft: int = DEFAULT_NFFT,
    max_samples: int = DEFAULT_ESTIMATE_MAX_SAMPLES,
    remove_dc: bool = False,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
) -> EstimationReport:
    """Run all Stage 1 parameter estimators with error bars and operating conditions."""
    reader = open_recording(
        path,
        datatype=datatype,
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
    )
    info = reader.info
    sr_hz = info.metadata.sample_rate_hz.value if info.metadata.sample_rate_hz else None
    calibrated = sr_hz is not None and sr_hz > 0

    prep = stream_preprocess_and_temporal(
        reader, sample_rate_hz=sr_hz, chunk_samples=chunk_samples
    )
    burst_analysis = analyze_bursts(
        prep.block_powers,
        block_size=prep.block_size,
        total_samples=prep.total_samples,
        sample_rate_hz=sr_hz,
    )
    analysis_samples = load_analysis_window(
        reader,
        max_samples=max_samples,
        dc_offset=prep.dc_offset,
        remove_dc=remove_dc,
    )
    stft = compute_shared_stft(
        analysis_samples,
        is_complex=info.is_complex,
        sample_rate_hz=sr_hz,
        nfft=nfft,
    )

    operating_conditions: dict[str, Any] = {
        "calibrated": calibrated,
        "sample_rate_hz": sr_hz,
        "analysis_samples": int(analysis_samples.size),
        "full_recording_samples": prep.total_samples,
        "is_continuous": bool(burst_analysis.get("is_continuous", True)),
        "warnings": list(info.warnings),
    }

    bw = estimate_bandwidth(stft, operating_conditions)
    cfo = estimate_frequency_offset(stft, operating_conditions)
    snr = estimate_snr(stft, burst_analysis, operating_conditions)
    if snr.valid and snr.value is not None:
        operating_conditions["snr_est_db"] = snr.value

    chirp = estimate_chirp_rate(
        analysis_samples,
        is_complex=info.is_complex,
        sample_rate_hz=sr_hz,
        bw_estimate=bw,
        operating_conditions=operating_conditions,
    )
    sym = estimate_symbol_rate(
        analysis_samples,
        sample_rate_hz=sr_hz,
        operating_conditions=operating_conditions,
    )

    return EstimationReport(
        file_ref=info.file_ref,
        bandwidth=bw,
        frequency_offset=cfo,
        snr=snr,
        chirp_rate=chirp,
        symbol_rate=sym,
        operating_conditions=operating_conditions,
    )
