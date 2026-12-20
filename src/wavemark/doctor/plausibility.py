"""Ranked datatype plausibility scoring for IQ recordings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wavemark.doctor.models import DatatypeCandidate
from wavemark.ingest.base import DTYPE_SPECS, IQDatatype

DEFAULT_PLAUSIBILITY_BYTES = 262_144  # 256 KiB bounded sample window


def _score_cf32(raw_bytes: bytes, file_size: int) -> DatatypeCandidate:
    evidence: list[str] = []
    usable = (len(raw_bytes) // 8) * 8
    if usable < 16:
        return DatatypeCandidate("cf32", 0.0, ["Too few bytes for cf32 evaluation."])

    arr = np.frombuffer(raw_bytes[:usable], dtype=np.dtype("<f4"))
    if not np.all(np.isfinite(arr)):
        return DatatypeCandidate(
            "cf32", 0.0, ["Contains NaN or Inf when decoded as little-endian float32."]
        )

    max_abs = float(np.max(np.abs(arr)))
    if max_abs > 1e6:
        return DatatypeCandidate(
            "cf32", 0.05, [f"Extreme float32 magnitude (max |x|={max_abs:.3e}); likely integer data."]
        )

    nonzero = arr[arr != 0.0]
    if nonzero.size > 0 and float(np.median(np.abs(nonzero))) < 1e-12:
        return DatatypeCandidate(
            "cf32", 0.05, ["Subnormal-scale float32 values; likely integer data."]
        )

    score = 0.75
    if max_abs <= 1.5:
        score += 0.20
        evidence.append(f"Finite float32 values within normalized range (max |x|={max_abs:.4f}).")
    else:
        evidence.append(f"Finite float32 values with max |x|={max_abs:.4f}.")

    if file_size % 8 != 0:
        score -= 0.15
        evidence.append("File size is not a multiple of 8 bytes.")
    return DatatypeCandidate("cf32", round(max(0.0, min(1.0, score)), 3), evidence)


def _score_cu8(raw_bytes: bytes, file_size: int) -> DatatypeCandidate:
    evidence: list[str] = []
    usable = (len(raw_bytes) // 2) * 2
    if usable < 4:
        return DatatypeCandidate("cu8", 0.0, ["Too few bytes for cu8 evaluation."])

    arr = np.frombuffer(raw_bytes[:usable], dtype=np.uint8).astype(np.float32)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))

    dist_from_mid = abs(mean_val - 127.5)
    center_frac = float(np.mean((arr >= 96) & (arr <= 160)))
    score = 0.40
    if dist_from_mid <= 16.0 and center_frac >= 0.40:
        score += 0.40
        evidence.append(f"uint8 mean={mean_val:.2f}, {center_frac:.1%} samples near 127.5.")
    elif dist_from_mid <= 32.0:
        score += 0.10
        evidence.append(f"uint8 mean ({mean_val:.2f}) is moderately near 127.5 (center_frac={center_frac:.1%}).")
    else:
        score -= 0.20
        evidence.append(f"uint8 mean ({mean_val:.2f}) is far from 127.5.")

    # Check if bytes have smooth sample-to-sample continuity (typical of 8-bit IQ, unlike float32/int16 LSBs)
    if arr.size >= 4:
        step_std = float(np.std(arr[2:] - arr[:-2]))
        if std_val > 0.5 and step_std < std_val * 1.45:
            score += 0.10
            evidence.append("Smooth 8-bit sample-to-sample continuity.")
        elif std_val > 0.5:
            score += 0.05
            evidence.append(f"uint8 std={std_val:.2f} shows active signal spread.")

    if file_size % 2 != 0:
        score -= 0.15
        evidence.append("File size is not even.")
    return DatatypeCandidate("cu8", round(max(0.0, min(1.0, score)), 3), evidence)


def _score_cs8(raw_bytes: bytes, file_size: int) -> DatatypeCandidate:
    evidence: list[str] = []
    usable = (len(raw_bytes) // 2) * 2
    if usable < 4:
        return DatatypeCandidate("cs8", 0.0, ["Too few bytes for cs8 evaluation."])

    arr = np.frombuffer(raw_bytes[:usable], dtype=np.int8).astype(np.float32)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    rail_frac = float(np.mean((arr == -128) | (arr == 127)))
    center_frac = float(np.mean(np.abs(arr) <= 64))

    score = 0.45
    if abs(mean_val) <= 16.0 and center_frac >= 0.50:
        score += 0.40
        evidence.append(f"int8 mean={mean_val:.2f}, {center_frac:.1%} samples in [-64, 64].")
    elif abs(mean_val) <= 16.0:
        score += 0.20
        evidence.append(f"int8 mean ({mean_val:.2f}) is centered near 0.")
    else:
        score -= 0.20
        evidence.append(f"int8 mean ({mean_val:.2f}) is biased away from 0.")

    if rail_frac < 0.05 and std_val > 0.5:
        score += 0.15
        evidence.append(f"int8 std={std_val:.2f}, rail fraction={rail_frac:.3f}.")
    elif rail_frac >= 0.2:
        score -= 0.20
        evidence.append(f"High int8 rail fraction ({rail_frac:.2%}); may be unsigned or 16-bit.")

    # Penalize when even/odd byte lanes have asymmetric variance (classic 16-bit LSB/MSB split)
    if usable >= 8:
        u8_pairs = np.frombuffer(raw_bytes[:usable], dtype=np.uint8).reshape(-1, 2)
        even_std = float(np.std(u8_pairs[:, 0]))
        odd_std = float(np.std(u8_pairs[:, 1]))
        if even_std > 60.0 and abs(even_std - odd_std) >= 10.0:
            score -= 0.20
            evidence.append(
                f"Asymmetric even/odd byte variance ({even_std:.1f} vs {odd_std:.1f}); likely 16-bit."
            )

    if file_size % 2 != 0:
        score -= 0.15
        evidence.append("File size is not even.")
    return DatatypeCandidate("cs8", round(max(0.0, min(1.0, score)), 3), evidence)


def _score_cs16(raw_bytes: bytes, file_size: int) -> DatatypeCandidate:
    evidence: list[str] = []
    usable = (len(raw_bytes) // 4) * 4
    if usable < 8:
        return DatatypeCandidate("cs16", 0.0, ["Too few bytes for cs16 evaluation."])

    arr = np.frombuffer(raw_bytes[:usable], dtype=np.dtype("<i2")).astype(np.float32)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    # Compare MSB/LSB byte entropy: real 16-bit IQ usually has higher LSB activity or smooth MSB
    as_bytes = np.frombuffer(raw_bytes[:usable], dtype=np.uint8).reshape(-1, 2)
    lsb_std = float(np.std(as_bytes[:, 0]))
    msb_std = float(np.std(as_bytes[:, 1]))

    score = 0.45
    if std_val > 10.0 and abs(mean_val) <= std_val * 2.0 + 100.0:
        score += 0.20
        evidence.append(f"int16 mean={mean_val:.1f}, std={std_val:.1f}.")
    else:
        evidence.append(f"Low or offset int16 activity (mean={mean_val:.1f}, std={std_val:.1f}).")

    # Penalize if 8-bit unsigned-biased data or float32 bytes are misinterpreted as int16
    u8_mean = float(np.mean(as_bytes))
    if abs(u8_mean - 127.5) <= 16.0 and lsb_std < 60.0 and msb_std < 60.0:
        score -= 0.20
        evidence.append("Byte distribution resembles 8-bit unsigned offset data.")
    elif abs(lsb_std - msb_std) < 5.0 and lsb_std > 65.0:
        score -= 0.20
        evidence.append("Uniform LSB/MSB variance resembles float32 or packed 8-bit data.")
    elif lsb_std > 1.0 and msb_std > 0.0:
        score += 0.20
        if lsb_std > 60.0 and abs(lsb_std - msb_std) >= 10.0:
            score += 0.10
        evidence.append(f"Active 16-bit byte lanes (LSB std={lsb_std:.1f}, MSB std={msb_std:.1f}).")

    if file_size % 4 != 0:
        score -= 0.15
        evidence.append("File size is not a multiple of 4 bytes.")
    return DatatypeCandidate("cs16", round(max(0.0, min(1.0, score)), 3), evidence)


def score_datatype_plausibility(
    path: Path,
    *,
    data_offset_bytes: int = 0,
    max_bytes: int = DEFAULT_PLAUSIBILITY_BYTES,
) -> list[DatatypeCandidate]:
    """Score and rank IQ datatypes against amplitude statistics on a bounded window."""
    file_size = path.stat().st_size
    available = max(0, file_size - data_offset_bytes)
    read_len = min(available, max_bytes)

    with path.open("rb") as handle:
        if data_offset_bytes > 0:
            handle.seek(data_offset_bytes)
        raw_bytes = handle.read(read_len)

    candidates = [
        _score_cf32(raw_bytes, available),
        _score_cs16(raw_bytes, available),
        _score_cu8(raw_bytes, available),
        _score_cs8(raw_bytes, available),
    ]
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


def check_datatype_alignment(
    declared_datatype: IQDatatype | None,
    candidates: list[DatatypeCandidate],
) -> tuple[str, list[str]]:
    """Compare declared/supplied datatype against top plausibility candidate."""
    if not candidates:
        return "warn", ["No datatype candidates could be scored."]
    top = candidates[0]
    if declared_datatype is None:
        return "fail", [f"No datatype declared or supplied; top candidate is {top.datatype} (score={top.score})."]

    declared_score = next((c.score for c in candidates if c.datatype == declared_datatype.value), 0.0)
    if declared_datatype.value != top.datatype and (top.score - declared_score) >= 0.15:
        return (
            "warn",
            [
                f"Declared/supplied datatype '{declared_datatype.value}' (score={declared_score}) "
                f"scores below '{top.datatype}' (score={top.score})."
            ],
        )
    return "pass", [f"Datatype '{declared_datatype.value}' is plausible (score={declared_score})."]
