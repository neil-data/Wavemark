"""Tests for Phase 7 Planner, Gate B Validator, Storage, HTML Report, and Rerun."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wavemark.investigate import (
    GateBStatus,
    RunHistoryStore,
    rerun_investigation,
    run_investigation,
)


def _write_tone_cf32(path: Path, fs: float = 1_000_000.0, f0: float = 80_000.0) -> None:
    t = np.arange(4096, dtype=np.float64) / fs
    sig = (0.5 * np.exp(1j * 2.0 * np.pi * f0 * t)).astype(np.complex64)
    interleaved = np.empty(sig.size * 2, dtype=np.float32)
    interleaved[0::2] = sig.real
    interleaved[1::2] = sig.imag
    path.write_bytes(interleaved.tobytes())


def test_full_investigation_html_manifest_and_sqlite(tmp_path: Path) -> None:
    rec = tmp_path / "tone.cf32.iq"
    _write_tone_cf32(rec)
    db_path = tmp_path / "runs.db"

    artifacts = run_investigation(
        rec,
        output_dir=tmp_path / "reports",
        db_path=db_path,
        datatype="cf32",
        sample_rate_hz=1_000_000.0,
    )

    assert artifacts.manifest.gate_a == "proceed"
    assert artifacts.manifest.gate_b.status == GateBStatus.ACCEPTED
    assert artifacts.manifest_path.is_file()
    assert artifacts.html_path.is_file()

    html_text = artifacts.html_path.read_text(encoding="utf-8")
    assert "Wavemark Investigation Report" in html_text
    assert "1. Doctor Summary (Gate A)" in html_text
    assert "Datatype Plausibility Candidates" in html_text
    assert "2. Signal Inspection Plots" in html_text
    assert "3. Measurements &amp; Parameter Estimates" in html_text
    assert "4. Candidate Hypotheses &amp; Confidence" in html_text
    assert "5. Limitations &amp; Unresolved Questions" in html_text
    assert "6. Failed &amp; Abstained Attempts" in html_text
    assert "7. Reproducibility Details" in html_text
    assert f"wavemark rerun {artifacts.manifest_path}" in html_text
    assert "<svg" in html_text
    assert "http://" not in html_text and "https://" not in html_text  # strictly offline

    runs = RunHistoryStore(db_path).list_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == artifacts.manifest.run_id
    assert runs[0]["file_sha256"] == artifacts.manifest.file_ref.sha256


def test_gate_a_stop_rejects_gate_b_and_skips_dsp(tmp_path: Path) -> None:
    rec = tmp_path / "unknown.iq"
    _write_tone_cf32(rec)
    db_path = tmp_path / "runs.db"

    artifacts = run_investigation(rec, output_dir=tmp_path, db_path=db_path)
    assert artifacts.manifest.gate_a == "stop"
    assert artifacts.manifest.gate_b.status == GateBStatus.REJECTED
    assert artifacts.manifest.inspect is None
    assert any(a.step == "inspect_dsp" and a.status == "skipped" for a in artifacts.manifest.attempt_log)


def test_uncalibrated_recording_marks_gate_b_unresolved(tmp_path: Path) -> None:
    rec = tmp_path / "uncal.iq"
    _write_tone_cf32(rec)
    db_path = tmp_path / "runs.db"

    artifacts = run_investigation(
        rec,
        output_dir=tmp_path,
        db_path=db_path,
        datatype="cf32",
        sample_rate_hz=None,
    )
    assert artifacts.manifest.gate_a == "warn"
    assert artifacts.manifest.gate_b.status == GateBStatus.UNRESOLVED
    assert any("uncalibrated" in q.lower() for q in artifacts.manifest.unresolved_questions)


def test_rerun_detects_hash_change(tmp_path: Path) -> None:
    rec = tmp_path / "mutable_copy.iq"
    _write_tone_cf32(rec)
    db_path = tmp_path / "runs.db"

    artifacts = run_investigation(
        rec,
        output_dir=tmp_path,
        db_path=db_path,
        datatype="cf32",
        sample_rate_hz=1_000_000.0,
    )

    ok_res = rerun_investigation(artifacts.manifest_path, db_path=db_path)
    assert ok_res["hash_match"] is True
    assert ok_res["version_match"] is True
    assert ok_res["reproducible"] is True

    # Mutate file and verify rerun flags hash mismatch
    rec.write_bytes(b"\x00" * 64)
    bad_res = rerun_investigation(artifacts.manifest_path, db_path=db_path)
    assert bad_res["hash_match"] is False
    assert bad_res["reproducible"] is False
