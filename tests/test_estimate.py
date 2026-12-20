"""Tests for Phase 5 Parameter Estimation and LoRaIQ annotation evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wavemark.cli import main
from wavemark.estimate import evaluate_against_loraiq_annotations, run_estimation


def _write_cf32(path: Path, sig: np.ndarray) -> None:
    interleaved = np.empty(sig.size * 2, dtype=np.float32)
    interleaved[0::2] = sig.real
    interleaved[1::2] = sig.imag
    path.write_bytes(interleaved.tobytes())


def test_lora_like_chirp_estimation_and_sigmf_eval(tmp_path: Path) -> None:
    fs = 1_000_000.0
    bw = 125_000.0
    sf = 7
    n_sym = 2**sf  # 128 chips per symbol
    osr = int(fs / bw)  # 8 samples per chip -> 1024 samples per symbol
    sym_samples = n_sym * osr
    t_sym = sym_samples / fs
    chirp_rate_true = bw / t_sym  # BW^2 / 2^SF = 125e3^2 / 128 = 122,070,312.5 Hz/s
    cfo_true = 40_000.0

    # Build 6 consecutive LoRa-like up-chirps with small noise and +40 kHz CFO
    t_one = np.arange(sym_samples, dtype=np.float64) / fs
    f_inst = -bw / 2.0 + chirp_rate_true * t_one
    phase_one = 2.0 * np.pi * np.cumsum(f_inst) / fs
    one_chirp = 0.5 * np.exp(1j * phase_one)
    sig = np.tile(one_chirp, 6)
    t_all = np.arange(sig.size, dtype=np.float64) / fs
    sig = sig * np.exp(1j * 2.0 * np.pi * cfo_true * t_all)

    rng = np.random.default_rng(123)
    sig += 0.02 * (rng.standard_normal(sig.size) + 1j * rng.standard_normal(sig.size))
    sig = sig.astype(np.complex64)

    stem = tmp_path / "loraiq_mock"
    data_path = Path(f"{stem}.sigmf-data")
    meta_path = Path(f"{stem}.sigmf-meta")
    _write_cf32(data_path, sig)
    meta_path.write_text(
        json.dumps(
            {
                "global": {
                    "core:datatype": "cf32_le",
                    "core:sample_rate": fs,
                    "lora:bandwidth": bw,
                    "lora:sf": sf,
                    "lora:cfo": cfo_true,
                    "lora:snr": 20.0,
                },
                "captures": [{"core:sample_start": 0, "core:frequency": 868_100_000}],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )

    rep = run_estimation(meta_path, nfft=1024)
    assert rep.bandwidth.valid is True
    assert abs(rep.bandwidth.value - bw) < 15_000.0
    assert rep.bandwidth.uncertainty is not None and rep.bandwidth.uncertainty > 0

    assert rep.frequency_offset.valid is True
    assert abs(rep.frequency_offset.value - cfo_true) < 5_000.0

    assert rep.snr.valid is True
    assert rep.snr.value > 10.0

    assert rep.chirp_rate.valid is True
    assert abs(rep.chirp_rate.value - chirp_rate_true) / chirp_rate_true < 0.05
    assert rep.chirp_rate.extra.get("lora_sf_candidate") == sf

    eval_res = evaluate_against_loraiq_annotations(rep, meta_path)
    sf_cmp = next(c for c in eval_res["comparisons"] if c["parameter"] == "lora_sf")
    assert sf_cmp["exact_match"] is True


def test_pure_noise_abstains_gracefully(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    noise = (0.05 * (rng.standard_normal(4096) + 1j * rng.standard_normal(4096))).astype(
        np.complex64
    )
    path = tmp_path / "noise.cf32.iq"
    _write_cf32(path, noise)

    rep = run_estimation(path, datatype="cf32", sample_rate_hz=1_000_000.0)
    assert rep.frequency_offset.valid is False
    assert rep.snr.valid is False
    assert rep.chirp_rate.valid is False
    assert rep.symbol_rate.valid is False
    assert rep.chirp_rate.abstention_reason is not None


def test_uncalibrated_estimation_uses_normalized_units(tmp_path: Path) -> None:
    t = np.arange(4096, dtype=np.float64)
    sig = (0.4 * np.exp(1j * 2.0 * np.pi * 0.1 * t)).astype(np.complex64)
    path = tmp_path / "uncal.cf32.iq"
    _write_cf32(path, sig)

    rep = run_estimation(path, datatype="cf32", sample_rate_hz=None)
    assert rep.frequency_offset.calibrated is False
    assert rep.frequency_offset.unit == "cycles/sample"
    assert abs(rep.frequency_offset.value - 0.1) < 0.005


def test_cli_inspect_with_estimate_flag(
    tmp_path: Path, capsys
) -> None:
    t = np.arange(2048, dtype=np.float64) / 1_000_000.0
    sig = (0.5 * np.exp(1j * 2.0 * np.pi * 100_000.0 * t)).astype(np.complex64)
    path = tmp_path / "tone.cf32.iq"
    _write_cf32(path, sig)

    code = main(
        [
            "inspect",
            str(path),
            "--datatype",
            "cf32",
            "--sample-rate",
            "1000000",
            "--estimate",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert "parameter_estimates" in payload
    assert payload["parameter_estimates"]["frequency_offset"]["valid"] is True
