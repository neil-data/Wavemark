"""Tests for the wavemark CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wavemark.cli import main


def _write_tone_cf32(path: Path, fs: float = 1_000_000.0, f0: float = 125_000.0) -> None:
    t = np.arange(4096, dtype=np.float32) / fs
    sig = 0.5 * np.exp(1j * 2.0 * np.pi * f0 * t).astype(np.complex64)
    interleaved = np.empty(sig.size * 2, dtype=np.float32)
    interleaved[0::2] = sig.real
    interleaved[1::2] = sig.imag
    path.write_bytes(interleaved.tobytes())


def test_cli_doctor_json_output(
    tmp_path: Path,
    capsys,
) -> None:
    target = tmp_path / "clean.cf32.iq"
    _write_tone_cf32(target)

    exit_code = main(
        ["doctor", str(target), "--datatype", "cf32", "--sample-rate", "1000000", "--json"]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["gate_a"] == "proceed"
    assert payload["frequency_axis_calibrated"] is True
    assert len(payload["checks"]) == 6


def test_cli_inspect_json_output(
    tmp_path: Path,
    capsys,
) -> None:
    target = tmp_path / "tone.cf32.iq"
    _write_tone_cf32(target)

    exit_code = main(
        ["inspect", str(target), "--datatype", "cf32", "--sample-rate", "1000000", "--json"]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    for section in (
        "metadata",
        "signal_integrity",
        "temporal_analysis",
        "spectral_analysis",
        "spectrogram",
        "bandwidth_analysis",
        "frequency_analysis",
        "burst_analysis",
        "dsp_parameters",
    ):
        assert section in payload
    assert abs(payload["spectral_analysis"]["peak_frequency"]["value"] - 125_000.0) < 1500.0


def test_cli_report_and_rerun_end_to_end(
    tmp_path: Path,
    capsys,
) -> None:
    target = tmp_path / "tone.cf32.iq"
    _write_tone_cf32(target)
    db_path = tmp_path / "history.db"
    out_dir = tmp_path / "out"

    code_rep = main(
        [
            "report",
            str(target),
            "--datatype",
            "cf32",
            "--sample-rate",
            "1000000",
            "--output-dir",
            str(out_dir),
            "--db",
            str(db_path),
            "--json",
        ]
    )
    assert code_rep == 0
    rep_out = json.loads(capsys.readouterr().out)
    assert rep_out["gate_a"] == "proceed"
    assert rep_out["gate_b"]["status"] == "accepted"
    assert Path(rep_out["manifest_path"]).is_file()
    assert Path(rep_out["html_path"]).is_file()

    code_rerun = main(
        [
            "rerun",
            rep_out["manifest_path"],
            "--db",
            str(db_path),
            "--json",
        ]
    )
    assert code_rerun == 0
    rerun_out = json.loads(capsys.readouterr().out)
    assert rerun_out["hash_match"] is True
    assert rerun_out["reproducible"] is True


def test_cli_missing_file_returns_nonzero(
    tmp_path: Path,
    capsys,
) -> None:
    missing = tmp_path / "missing.iq"
    exit_code = main(["doctor", str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "error:" in captured.err
