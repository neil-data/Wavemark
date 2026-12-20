"""Tests for RF Metadata Doctor (Gate A) checks and datatype plausibility."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from wavemark.doctor import CheckStatus, GateADecision, run_doctor


def _clean_cf32_iq(n_samples: int = 1024, amp: float = 0.4) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32)
    i_sig = amp * np.cos(0.2 * t)
    q_sig = amp * np.sin(0.2 * t)
    out = np.empty(n_samples * 2, dtype=np.float32)
    out[0::2] = i_sig
    out[1::2] = q_sig
    return out


def test_doctor_clean_cf32_proceeds(tmp_path: Path) -> None:
    path = tmp_path / "clean.iq"
    path.write_bytes(_clean_cf32_iq().tobytes())

    report = run_doctor(path, datatype="cf32", sample_rate_hz=2_000_000.0)
    assert report.gate_a == GateADecision.PROCEED
    assert report.frequency_axis_calibrated is True
    assert report.datatype_candidates[0].datatype == "cf32"
    assert all(c.status == CheckStatus.PASS for c in report.checks)


def test_doctor_missing_sample_rate_marks_uncalibrated(tmp_path: Path) -> None:
    path = tmp_path / "no_sr.iq"
    path.write_bytes(_clean_cf32_iq().tobytes())

    report = run_doctor(path, datatype="cf32", sample_rate_hz=None)
    assert report.frequency_axis_calibrated is False
    assert report.gate_a == GateADecision.WARN
    sr_check = next(c for c in report.checks if c.name == "sample_rate_sanity")
    assert sr_check.status == CheckStatus.WARN
    assert sr_check.metrics["calibrated"] is False


def test_doctor_unknown_raw_datatype_stops_with_ranked_candidates(tmp_path: Path) -> None:
    path = tmp_path / "unknown.iq"
    path.write_bytes(_clean_cf32_iq().tobytes())

    report = run_doctor(path)
    assert report.gate_a == GateADecision.STOP
    assert report.datatype_candidates[0].datatype == "cf32"


def test_doctor_detects_clipping_dc_and_dead_sections(tmp_path: Path) -> None:
    iq = _clean_cf32_iq(n_samples=1000, amp=0.3)
    # Inject DC offset on I
    iq[0::2] += 0.25
    # Inject clipping burst (samples 10..29)
    iq[20:60:2] = 1.0
    # Inject dead zero section (samples 200..399 -> 200 samples >= 64)
    iq[400:800] = 0.0

    path = tmp_path / "corrupted.iq"
    path.write_bytes(iq.tobytes())

    report = run_doctor(path, datatype="cf32", sample_rate_hz=1_000_000.0, chunk_samples=256)
    checks = {c.name: c for c in report.checks}

    assert checks["clipping_saturation"].status == CheckStatus.FAIL
    assert checks["clipping_saturation"].metrics["clipped_samples"] >= 20

    assert checks["dc_offset_iq_imbalance"].status in (CheckStatus.WARN, CheckStatus.FAIL)
    assert checks["dc_offset_iq_imbalance"].metrics["dc_offset_i"] > 0.15

    assert checks["dead_sections"].status == CheckStatus.FAIL
    assert checks["dead_sections"].metrics["dead_samples"] >= 200
    assert len(checks["dead_sections"].metrics["ranges"]) >= 1


def test_doctor_detects_wav_truncation(tmp_path: Path) -> None:
    t = np.arange(256, dtype=np.float32)
    iq = np.empty(512, dtype="<i2")
    iq[0::2] = (8000 * np.cos(0.2 * t)).astype("<i2")
    iq[1::2] = (8000 * np.sin(0.2 * t)).astype("<i2")
    payload = iq.tobytes()
    block_align = 4
    sample_rate = 1_000_000
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, sample_rate, sample_rate * block_align, block_align, 16)
    data_hdr = struct.pack("<4sI", b"data", len(payload) + 4096)
    riff_hdr = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data_hdr) + len(payload), b"WAVE")

    wav_path = tmp_path / "truncated.wav"
    wav_path.write_bytes(riff_hdr + fmt + data_hdr + payload)

    report = run_doctor(wav_path)
    checks = {c.name: c for c in report.checks}
    assert checks["truncation"].status == CheckStatus.WARN
    assert report.gate_a == GateADecision.WARN


def test_doctor_plausibility_ranks_all_four_datatypes(tmp_path: Path) -> None:
    t = np.arange(2048, dtype=np.float64)
    c = (0.4 * np.exp(1j * 0.2 * t)).astype(np.complex64)
    payloads = {
        "cf32": np.column_stack((c.real, c.imag)).astype("<f4").tobytes(),
        "cs16": np.column_stack(((c.real * 32767).astype("<i2"), (c.imag * 32767).astype("<i2"))).tobytes(),
        "cs8": np.column_stack(((c.real * 127).astype("i1"), (c.imag * 127).astype("i1"))).tobytes(),
        "cu8": np.column_stack(((c.real * 127 + 127.5).astype("u1"), (c.imag * 127 + 127.5).astype("u1"))).tobytes(),
    }
    for dt, raw in payloads.items():
        p = tmp_path / f"rank_{dt}.iq"
        p.write_bytes(raw)
        rep = run_doctor(p, datatype=dt, sample_rate_hz=1_000_000.0)
        assert rep.datatype_candidates[0].datatype == dt


def test_doctor_flags_broken_sigmf_json_and_cli_conflict(tmp_path: Path) -> None:
    import json

    broken_meta = tmp_path / "broken.sigmf-meta"
    broken_data = tmp_path / "broken.sigmf-data"
    broken_data.write_bytes(b"\x00" * 16)
    broken_meta.write_text("{bad json", encoding="utf-8")
    assert run_doctor(broken_meta).gate_a == GateADecision.STOP

    good_meta = tmp_path / "good.sigmf-meta"
    good_data = tmp_path / "good.sigmf-data"
    good_data.write_bytes(_clean_cf32_iq().tobytes())
    good_meta.write_text(
        json.dumps({"global": {"core:datatype": "cf32_le", "core:sample_rate": 2_000_000}, "captures": []}),
        encoding="utf-8",
    )
    rep = run_doctor(good_meta, sample_rate_hz=500_000.0)
    sr_chk = next(c for c in rep.checks if c.name == "sample_rate_sanity")
    assert sr_chk.status == CheckStatus.WARN
    assert "conflict" in sr_chk.summary.lower()
