"""Temporal burst detection and activity metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

from wavemark.inspect_dsp.models import Measurement


def analyze_bursts(
    block_powers: np.ndarray,
    *,
    block_size: int,
    total_samples: int,
    sample_rate_hz: float | None,
    threshold_db: float = 6.0,
    min_burst_samples: int = 64,
    min_gap_samples: int = 64,
) -> dict[str, Any]:
    """Detect signal bursts over block power with hysteresis and gap merging."""
    calibrated = sample_rate_hz is not None and sample_rate_hz > 0
    time_unit = "s" if calibrated else "samples"

    if block_powers.size == 0 or total_samples == 0:
        return {
            "noise_floor_db": Measurement(
                None, "dBFS", True, "percentile_20", {"scope": "full_recording"}
            ).to_dict(),
            "burst_count": Measurement(
                0, "count", True, "hysteresis_threshold", {"threshold_db": threshold_db}
            ).to_dict(),
            "duty_cycle": Measurement(
                0.0, "ratio", True, "active_samples/total_samples", {}
            ).to_dict(),
            "active_duration": Measurement(
                0.0, time_unit, calibrated, "sum_burst_durations", {}
            ).to_dict(),
            "bursts": [],
        }

    eps = 1e-15
    powers_db = 10.0 * np.log10(np.maximum(block_powers, eps))
    noise_floor_db = float(np.percentile(powers_db, 20))
    p95_db = float(np.percentile(powers_db, 95))
    is_continuous = (p95_db - noise_floor_db) < 3.0
    enter_thresh_db = noise_floor_db + threshold_db
    exit_thresh_db = noise_floor_db + max(1.0, threshold_db * 0.5)

    # Hysteresis state machine across power blocks
    raw_segments: list[tuple[int, int]] = []
    in_burst = False
    start_blk = 0
    for idx, p_db in enumerate(powers_db):
        if not in_burst and p_db >= enter_thresh_db:
            in_burst = True
            start_blk = idx
        elif in_burst and p_db < exit_thresh_db:
            in_burst = False
            raw_segments.append((start_blk, idx))
    if in_burst:
        raw_segments.append((start_blk, len(powers_db)))

    # Merge short gaps and filter short bursts
    min_gap_blocks = max(1, min_gap_samples // block_size)
    merged: list[tuple[int, int]] = []
    for s_blk, e_blk in raw_segments:
        if merged and (s_blk - merged[-1][1]) <= min_gap_blocks:
            merged[-1] = (merged[-1][0], e_blk)
        else:
            merged.append((s_blk, e_blk))

    bursts: list[dict[str, Any]] = []
    active_samples = 0
    for s_blk, e_blk in merged:
        s_samp = s_blk * block_size
        e_samp = min(total_samples, e_blk * block_size)
        dur_samp = e_samp - s_samp
        if dur_samp < min_burst_samples:
            continue
        active_samples += dur_samp
        seg_powers = powers_db[s_blk:e_blk]
        peak_db = float(np.max(seg_powers))
        mean_db = float(np.mean(seg_powers))
        entry: dict[str, Any] = {
            "start_sample": s_samp,
            "end_sample": e_samp,
            "duration_samples": dur_samp,
            "peak_power_db": round(peak_db, 3),
            "mean_power_db": round(mean_db, 3),
            "snr_est_db": round(mean_db - noise_floor_db, 3),
        }
        if calibrated and sample_rate_hz is not None:
            entry["start_sec"] = round(s_samp / sample_rate_hz, 6)
            entry["end_sec"] = round(e_samp / sample_rate_hz, 6)
            entry["duration_sec"] = round(dur_samp / sample_rate_hz, 6)
        bursts.append(entry)

    duty_cycle = active_samples / total_samples if total_samples > 0 else 0.0
    active_dur = (
        (active_samples / sample_rate_hz)
        if calibrated and sample_rate_hz is not None
        else float(active_samples)
    )

    return {
        "is_continuous": is_continuous,
        "noise_floor_db": Measurement(
            round(noise_floor_db, 4),
            "dBFS",
            True,
            "percentile_20_block_power",
            {"block_size_samples": block_size, "scope": "full_recording"},
        ).to_dict(),
        "burst_count": Measurement(
            len(bursts),
            "count",
            True,
            "hysteresis_energy_detector",
            {
                "threshold_db": threshold_db,
                "min_burst_samples": min_burst_samples,
                "min_gap_samples": min_gap_samples,
                "scope": "full_recording",
            },
        ).to_dict(),
        "duty_cycle": Measurement(
            round(duty_cycle, 6),
            "ratio",
            True,
            "active_samples/total_samples",
            {"scope": "full_recording"},
        ).to_dict(),
        "active_duration": Measurement(
            round(active_dur, 6),
            time_unit,
            calibrated,
            "sum_burst_durations",
            {"scope": "full_recording"},
        ).to_dict(),
        "bursts": bursts[:100],
    }
