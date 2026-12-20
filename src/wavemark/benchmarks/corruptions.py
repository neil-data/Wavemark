"""Deliberately corrupted copies of real recordings for Doctor regression testing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from wavemark.doctor import GateADecision, run_doctor
from wavemark.ingest import IQDatatype

CORRUPTION_KINDS: tuple[str, ...] = (
    "truncate",
    "clip",
    "dc_offset",
    "dead_section",
    "wrong_datatype_tag",
)


def create_corrupted_copy(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    kind: str,
    datatype: IQDatatype | str = IQDatatype.CF32,
) -> tuple[Path, str]:
    """Create a corrupted copy at ``dst_path`` without ever modifying ``src_path``.

    Returns ``(dst_path, effective_datatype_to_pass_to_doctor)``.
    """
    src = Path(src_path).expanduser().resolve()
    dst = Path(dst_path).expanduser().resolve()
    if src == dst:
        raise ValueError("dst_path must differ from src_path; originals are never modified.")
    dst.parent.mkdir(parents=True, exist_ok=True)

    dt = IQDatatype(datatype.lower()) if isinstance(datatype, str) else datatype
    raw = src.read_bytes()

    if kind == "truncate":
        # Drop last 25% + 1 byte to trigger odd-byte / truncation detection
        cut = max(4, (len(raw) * 3) // 4 - 1)
        dst.write_bytes(raw[:cut])
        return dst, dt.value

    if kind == "wrong_datatype_tag":
        dst.write_bytes(raw)
        wrong = "cs8" if dt == IQDatatype.CF32 else "cf32"
        return dst, wrong

    if dt != IQDatatype.CF32:
        # Generic byte-level fallback for integer formats
        if kind == "dead_section":
            buf = bytearray(raw)
            mid = len(buf) // 2
            span = min(len(buf) - mid, 512)
            buf[mid : mid + span] = b"\x00" * span
            dst.write_bytes(bytes(buf))
            return dst, dt.value
        raise ValueError(f"Corruption '{kind}' currently requires cf32 or dead_section.")

    arr = np.frombuffer(raw, dtype=np.dtype("<f4")).copy()
    if kind == "clip":
        n_clip = min(arr.size, 64)
        arr[:n_clip] = 1.0
    elif kind == "dc_offset":
        arr[0::2] += 0.5
    elif kind == "dead_section":
        mid = (arr.size // 4) * 2
        span = min(arr.size - mid, 256)
        arr[mid : mid + span] = 0.0
    else:
        raise ValueError(f"Unknown corruption kind: {kind!r}")

    dst.write_bytes(arr.tobytes())
    return dst, dt.value


def evaluate_doctor_on_corruptions(
    clean_files: list[Path],
    work_dir: str | Path,
    *,
    datatype: IQDatatype | str = IQDatatype.CF32,
    sample_rate_hz: float | None = 1_000_000.0,
) -> dict[str, Any]:
    """Measure Doctor detection rate on corrupted copies and false-alarm rate on clean files."""
    work = Path(work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)

    clean_total = 0
    false_alarms = 0
    corrupt_total = 0
    detected = 0
    details: list[dict[str, Any]] = []

    for idx, src in enumerate(clean_files):
        clean_total += 1
        clean_rep = run_doctor(
            src,
            datatype=datatype,
            sample_rate_hz=sample_rate_hz,
        )
        if clean_rep.gate_a != GateADecision.PROCEED:
            false_alarms += 1

        for kind in CORRUPTION_KINDS:
            corrupt_total += 1
            base_name = f"{src.stem}.iq" if src.name.endswith(".sigmf-data") else src.name
            dst = work / f"{idx}_{kind}_{base_name}"
            corrupt_path, eff_dt = create_corrupted_copy(
                src, dst, kind=kind, datatype=datatype
            )
            rep = run_doctor(
                corrupt_path,
                datatype=eff_dt,
                sample_rate_hz=sample_rate_hz,
            )
            is_detected = rep.gate_a in (GateADecision.WARN, GateADecision.STOP)
            if is_detected:
                detected += 1
            details.append(
                {
                    "source": src.name,
                    "kind": kind,
                    "gate_a": rep.gate_a.value,
                    "detected": is_detected,
                }
            )

    return {
        "clean_files": clean_total,
        "false_alarm_rate": round(false_alarms / clean_total, 4) if clean_total else 0.0,
        "corrupted_cases": corrupt_total,
        "detection_rate": round(detected / corrupt_total, 4) if corrupt_total else 0.0,
        "details": details,
    }
