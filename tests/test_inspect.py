"""Tests for Signal Inspection DSP (Phase 4)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from wavemark.inspect_dsp import run_inspection


def _write_cf32(path: Path, sig: np.ndarray) -> None:
    interleaved = np.empty(sig.size * 2, dtype=np.float32)
    interleaved[0::2] = sig.real
    interleaved[1::2] = sig.imag
    path.write_bytes(interleaved.tobytes())


def _write_real_wav_16(path: Path, sample_rate: int, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1.0, 0.9999) * 32767.0).astype("<i2").tobytes()
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
    data_hdr = struct.pack("<4sI", b"data", len(pcm))
    riff_hdr = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data_hdr) + len(pcm), b"WAVE")
    path.write_bytes(riff_hdr + fmt + data_hdr + pcm)


def test_single_tone_and_known_vs_unknown_sample_rate(tmp_path: Path) -> None:
    fs = 1_000_000.0
    f0 = 150_000.0
    t = np.arange(8192, dtype=np.float64) / fs
    sig = (0.5 * np.exp(1j * 2.0 * np.pi * f0 * t)).astype(np.complex64)

    path = tmp_path / "tone.cf32.iq"
    _write_cf32(path, sig)

    rep_cal = run_inspection(path, datatype="cf32", sample_rate_hz=fs, nfft=1024)
    assert rep_cal.dsp_parameters["calibrated"] is True
    peak = rep_cal.spectral_analysis["peak_frequency"]
    assert peak["calibrated"] is True
    assert peak["unit"] == "Hz"
    assert abs(peak["value"] - f0) < 1000.0
    assert rep_cal.spectral_analysis["spectral_flatness"]["value"] < 0.05
    assert rep_cal.burst_analysis["is_continuous"] is True
    assert rep_cal.burst_analysis["burst_count"]["value"] == 0

    rep_uncal = run_inspection(path, datatype="cf32", sample_rate_hz=None, nfft=1024)
    assert rep_uncal.dsp_parameters["calibrated"] is False
    peak_uncal = rep_uncal.spectral_analysis["peak_frequency"]
    assert peak_uncal["calibrated"] is False
    assert peak_uncal["unit"] == "cycles/sample"
    assert abs(peak_uncal["value"] - 0.15) < 0.002


def test_multitone_distinguishes_peak_centroid_and_cfo(tmp_path: Path) -> None:
    fs = 1_000_000.0
    t = np.arange(8192, dtype=np.float64) / fs
    # Strong tone at +100 kHz, weaker tone at -200 kHz
    sig = (
        0.6 * np.exp(1j * 2.0 * np.pi * 100_000.0 * t)
        + 0.25 * np.exp(1j * 2.0 * np.pi * (-200_000.0) * t)
    ).astype(np.complex64)

    path = tmp_path / "multitone.cf32.iq"
    _write_cf32(path, sig)

    rep = run_inspection(path, datatype="cf32", sample_rate_hz=fs, nfft=1024)
    peak_off = rep.frequency_analysis["spectral_peak_offset"]["value"]
    centroid = rep.frequency_analysis["spectral_centroid"]["value"]
    cfo = rep.frequency_analysis["coarse_cfo_estimate"]["value"]

    assert abs(peak_off - 100_000.0) < 1000.0
    # Centroid is pulled negative by the -200 kHz tone, while dominant-lobe CFO stays near +100 kHz
    assert centroid < peak_off - 10_000.0
    assert abs(cfo - 100_000.0) < 2000.0
    assert rep.bandwidth_analysis["occupied_bandwidth_99"]["value"] > 250_000.0


def test_noisy_signal_snr_and_flatness(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    noise = (0.05 * (rng.standard_normal(8192) + 1j * rng.standard_normal(8192))).astype(
        np.complex64
    )
    path = tmp_path / "noise.cf32.iq"
    _write_cf32(path, noise)

    rep = run_inspection(path, datatype="cf32", sample_rate_hz=1_000_000.0)
    assert rep.spectral_analysis["spectral_flatness"]["value"] > 0.5
    assert rep.spectral_analysis["spectral_entropy"]["value"] > 0.85


def test_burst_transmission_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    fs = 1_000_000.0
    n = 16384
    sig = (0.005 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)
    # Two clear bursts
    t1 = np.arange(2048, dtype=np.float64) / fs
    sig[2048:4096] += (0.5 * np.exp(1j * 2.0 * np.pi * 50_000.0 * t1)).astype(np.complex64)
    sig[10240:12288] += (0.5 * np.exp(1j * 2.0 * np.pi * 50_000.0 * t1)).astype(np.complex64)

    path = tmp_path / "bursts.cf32.iq"
    _write_cf32(path, sig)

    rep = run_inspection(
        path,
        datatype="cf32",
        sample_rate_hz=fs,
        burst_threshold_db=10.0,
        min_burst_samples=256,
        min_gap_samples=256,
    )
    assert rep.burst_analysis["burst_count"]["value"] == 2
    duty = rep.burst_analysis["duty_cycle"]["value"]
    assert 0.20 <= duty <= 0.35


def test_real_one_channel_wav_and_dc_removal(tmp_path: Path) -> None:
    fs = 48_000
    t = np.arange(4096, dtype=np.float64) / fs
    real_sig = 0.2 + 0.4 * np.cos(2.0 * np.pi * 6000.0 * t)
    wav_path = tmp_path / "real_mono.wav"
    _write_real_wav_16(wav_path, fs, real_sig)

    rep = run_inspection(wav_path, remove_dc=True, nfft=1024)
    assert rep.signal_integrity["is_complex"] is False
    assert abs(rep.signal_integrity["dc_offset"] - 0.2) < 0.01
    assert abs(rep.spectral_analysis["peak_frequency"]["value"] - 6000.0) < 100.0


def test_empty_and_corrupted_nan_recording_and_max_samples_cap(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.cf32.iq"
    empty_path.write_bytes(b"")
    rep_empty = run_inspection(empty_path, datatype="cf32")
    assert rep_empty.signal_integrity["total_samples"] == 0
    assert rep_empty.spectral_analysis["available"] is False

    # Corrupted NaN + max_samples cap
    arr = np.ones(2048, dtype=np.complex64) * (0.2 + 0.1j)
    arr[100:110] = complex(float("nan"), 0.0)
    corrupt_path = tmp_path / "nan.cf32.iq"
    _write_cf32(corrupt_path, arr)

    rep_cap = run_inspection(
        corrupt_path, datatype="cf32", sample_rate_hz=1_000_000.0, max_samples=512, nfft=256
    )
    assert rep_cap.signal_integrity["nan_inf_count"] == 10
    assert rep_cap.dsp_parameters["full_recording_samples"] == 2048
    assert rep_cap.dsp_parameters["analysis_samples_used"] == 512
