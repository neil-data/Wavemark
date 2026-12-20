"""Streaming integrity checks for RF Metadata Doctor (Gate A)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from wavemark.doctor.models import CheckResult, CheckStatus
from wavemark.ingest.base import DEFAULT_CHUNK_SAMPLES, DTYPE_SPECS, IQDatatype, RecordingInfo, RecordingReader
from wavemark.provenance import RecordingMetadata

CLIP_THRESHOLD = 0.999
DEAD_RUN_MIN_SAMPLES = 64
MAX_REPORTED_RANGES = 20


def _sample_to_time(sample_idx: int, sample_rate_hz: float | None) -> float | None:
    if sample_rate_hz is None or sample_rate_hz <= 0:
        return None
    return round(sample_idx / sample_rate_hz, 6)


def _format_range(start: int, end: int, sample_rate_hz: float | None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "start_sample": int(start),
        "end_sample": int(end),
        "length_samples": int(end - start),
    }
    t0 = _sample_to_time(start, sample_rate_hz)
    t1 = _sample_to_time(end, sample_rate_hz)
    if t0 is not None and t1 is not None:
        entry["start_sec"] = t0
        entry["end_sec"] = t1
    return entry


def check_truncation(info: RecordingInfo) -> CheckResult:
    """Verify sample alignment, WAV header payload length, and 4 GiB RIFF ceiling."""
    evidence: list[str] = list(info.warnings)
    if info.total_samples is None or info.total_samples == 0:
        return CheckResult(
            name="truncation",
            status=CheckStatus.FAIL,
            summary="Recording contains zero usable samples.",
            metrics={
                "actual_data_bytes": info.actual_data_bytes,
                "declared_data_bytes": info.declared_data_bytes,
                "total_samples": info.total_samples or 0,
            },
            evidence=evidence or ["No samples found in payload."],
        )

    dt_str = info.metadata.datatype.value if info.metadata.datatype else None
    bytes_per_sample = DTYPE_SPECS[IQDatatype(dt_str)].bytes_per_sample if dt_str else 1
    trailing_bytes = info.actual_data_bytes % bytes_per_sample

    has_mismatch = (
        info.declared_data_bytes is not None
        and info.actual_data_bytes != info.declared_data_bytes
    )
    has_riff_warn = any("4 gib" in w.lower() for w in info.warnings)

    if trailing_bytes != 0 or has_mismatch or has_riff_warn:
        status = CheckStatus.WARN
        summary = "Truncation, trailing-byte, or 4 GiB RIFF limit warning detected."
    else:
        status = CheckStatus.PASS
        summary = "File size and payload length are consistent with sample format."

    return CheckResult(
        name="truncation",
        status=status,
        summary=summary,
        metrics={
            "actual_data_bytes": info.actual_data_bytes,
            "declared_data_bytes": info.declared_data_bytes,
            "trailing_bytes": trailing_bytes,
            "total_samples": info.total_samples,
        },
        evidence=evidence,
    )


def check_sample_rate(
    metadata: RecordingMetadata,
    *,
    reader: RecordingReader | None = None,
    warnings: list[str] | None = None,
) -> tuple[CheckResult, bool]:
    """Validate sample rate provenance and cross-check against observed OBW."""
    sr = metadata.sample_rate_hz
    if sr is None:
        return (
            CheckResult(
                name="sample_rate_sanity",
                status=CheckStatus.WARN,
                summary="Sample rate is unknown; frequency axis marked uncalibrated.",
                metrics={"sample_rate_hz": None, "calibrated": False},
                evidence=["Missing sample rate cannot be reliably recovered from IQ alone."],
            ),
            False,
        )

    if sr.value <= 0 or not math.isfinite(sr.value):
        return (
            CheckResult(
                name="sample_rate_sanity",
                status=CheckStatus.FAIL,
                summary=f"Invalid sample rate: {sr.value} Hz.",
                metrics={"sample_rate_hz": sr.value, "calibrated": False},
                evidence=[f"Provenance: {sr.provenance.value}"],
            ),
            False,
        )

    evidence = [f"Source: {sr.source or 'unspecified'}"]
    conflicts = [w for w in (warnings or []) if "metadata conflict" in w.lower()]
    evidence.extend(conflicts)

    obw_ratio: float | None = None
    obw_hz: float | None = None
    if reader is not None and (reader.info.total_samples or 0) >= 1024:
        from wavemark.inspect_dsp.spectral import _occupied_bandwidth
        from wavemark.inspect_dsp.stft_core import compute_shared_stft

        win_samples = reader.read_slice(0, min(65_536, reader.info.total_samples or 0))
        stft = compute_shared_stft(
            win_samples,
            is_complex=reader.info.is_complex,
            sample_rate_hz=sr.value,
            nfft=1024,
        )
        if stft is not None:
            psd_lin = np.maximum(stft.psd_linear, 1e-18)
            obw_hz = _occupied_bandwidth(stft.freqs, psd_lin, fraction=0.99)
            obw_ratio = obw_hz / sr.value
            geom = float(np.exp(np.mean(np.log(psd_lin))))
            arith = float(np.mean(psd_lin))
            flatness = geom / arith if arith > 0 else 1.0
            evidence.append(f"Observed 99% OBW={obw_hz:g} Hz ({obw_ratio:.2%} of sample rate).")
            if obw_ratio >= 0.98 and flatness < 0.5:
                return (
                    CheckResult(
                        name="sample_rate_sanity",
                        status=CheckStatus.WARN,
                        summary=(
                            f"Sample rate ({sr.value:g} Hz) may be too low: signal OBW "
                            f"({obw_hz:g} Hz) spans {obw_ratio:.1%} of Nyquist band."
                        ),
                        metrics={
                            "sample_rate_hz": sr.value,
                            "provenance": sr.provenance.value,
                            "calibrated": True,
                            "observed_obw_hz": round(obw_hz, 3),
                            "obw_to_sr_ratio": round(obw_ratio, 4),
                        },
                        evidence=evidence,
                    ),
                    True,
                )

    if conflicts:
        return (
            CheckResult(
                name="sample_rate_sanity",
                status=CheckStatus.WARN,
                summary=conflicts[0],
                metrics={
                    "sample_rate_hz": sr.value,
                    "provenance": sr.provenance.value,
                    "calibrated": True,
                    "observed_obw_hz": round(obw_hz, 3) if obw_hz is not None else None,
                },
                evidence=evidence,
            ),
            True,
        )

    return (
        CheckResult(
            name="sample_rate_sanity",
            status=CheckStatus.PASS,
            summary=f"Sample rate is {sr.value:g} Hz ({sr.provenance.value}).",
            metrics={
                "sample_rate_hz": sr.value,
                "provenance": sr.provenance.value,
                "calibrated": True,
                "observed_obw_hz": round(obw_hz, 3) if obw_hz is not None else None,
            },
            evidence=evidence,
        ),
        True,
    )


def _extract_runs(mask: np.ndarray, offset: int, min_len: int) -> list[tuple[int, int]]:
    """Find [start, end) runs of True in a boolean 1D array."""
    if mask.size == 0 or not np.any(mask):
        return []
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return [
        (offset + int(s), offset + int(e))
        for s, e in zip(starts, ends)
        if (e - s) >= min_len
    ]


def _merge_or_append_run(
    runs: list[tuple[int, int]],
    new_runs: list[tuple[int, int]],
) -> None:
    for s, e in new_runs:
        if runs and runs[-1][1] == s:
            runs[-1] = (runs[-1][0], e)
        elif len(runs) < MAX_REPORTED_RANGES:
            runs.append((s, e))


def run_streaming_signal_checks(
    reader: RecordingReader,
    sample_rate_hz: float | None,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
) -> list[CheckResult]:
    """Run clipping, DC/IQ imbalance, and dead-section checks in one streaming pass."""
    total_samples = 0
    nonfinite_count = 0
    clipped_count = 0
    clipped_runs: list[tuple[int, int]] = []

    sum_i = 0.0
    sum_q = 0.0
    sum_i2 = 0.0
    sum_q2 = 0.0
    sum_iq = 0.0

    dead_samples = 0
    dead_runs: list[tuple[int, int]] = []
    # Track constant-value run across chunk boundaries
    const_val: complex | None = None
    const_start = 0

    for chunk in reader.iter_chunks(chunk_samples=chunk_samples):
        n = int(chunk.size)
        if n == 0:
            continue

        finite_mask = np.isfinite(chunk.real) & np.isfinite(chunk.imag)
        nonfinite_count += int(n - np.count_nonzero(finite_mask))
        valid = chunk if nonfinite_count == 0 else chunk[finite_mask]

        if valid.size > 0:
            i_vals = valid.real.astype(np.float64)
            q_vals = valid.imag.astype(np.float64)
            sum_i += float(np.sum(i_vals))
            sum_q += float(np.sum(q_vals))
            sum_i2 += float(np.sum(i_vals * i_vals))
            sum_q2 += float(np.sum(q_vals * q_vals))
            sum_iq += float(np.sum(i_vals * q_vals))

        # Clipping check
        clip_mask = (np.abs(chunk.real) >= CLIP_THRESHOLD) | (
            np.abs(chunk.imag) >= CLIP_THRESHOLD
        )
        clipped_count += int(np.count_nonzero(clip_mask))
        _merge_or_append_run(clipped_runs, _extract_runs(clip_mask, total_samples, min_len=1))

        # Dead / constant-section check (contiguous identical values >= DEAD_RUN_MIN_SAMPLES)
        if n > 0:
            diff_mask = np.empty(n, dtype=bool)
            diff_mask[0] = True if const_val is None or chunk[0] != const_val else False
            if n > 1:
                diff_mask[1:] = chunk[1:] != chunk[:-1]
            change_indices = np.flatnonzero(diff_mask)

            for idx_pos, chg in enumerate(change_indices):
                abs_pos = total_samples + int(chg)
                if const_val is not None:
                    run_len = abs_pos - const_start
                    if run_len >= DEAD_RUN_MIN_SAMPLES:
                        dead_samples += run_len
                        if len(dead_runs) < MAX_REPORTED_RANGES:
                            dead_runs.append((const_start, abs_pos))
                const_val = complex(chunk[chg])
                const_start = abs_pos

        total_samples += n

    # Flush trailing constant run at EOF
    if const_val is not None and total_samples - const_start >= DEAD_RUN_MIN_SAMPLES:
        run_len = total_samples - const_start
        dead_samples += run_len
        if len(dead_runs) < MAX_REPORTED_RANGES:
            dead_runs.append((const_start, total_samples))

    if total_samples == 0:
        return []

    # 1. Clipping & Saturation
    pct_clipped = 100.0 * clipped_count / total_samples
    if pct_clipped >= 1.0:
        clip_status = CheckStatus.FAIL
    elif clipped_count > 0:
        clip_status = CheckStatus.WARN
    else:
        clip_status = CheckStatus.PASS

    clip_check = CheckResult(
        name="clipping_saturation",
        status=clip_status,
        summary=f"{pct_clipped:.4f}% samples clipped ({clipped_count}/{total_samples}).",
        metrics={
            "clipped_samples": clipped_count,
            "total_samples": total_samples,
            "percent_clipped": round(pct_clipped, 6),
            "locations": [
                _format_range(s, e, sample_rate_hz) for s, e in clipped_runs
            ],
        },
        evidence=[f"Threshold |I| or |Q| >= {CLIP_THRESHOLD}"],
    )

    # 2. DC Offset & I/Q Imbalance
    valid_n = total_samples - nonfinite_count
    if valid_n <= 0:
        dc_iq_check = CheckResult(
            name="dc_offset_iq_imbalance",
            status=CheckStatus.FAIL,
            summary="No finite samples available for DC/IQ imbalance measurement.",
            metrics={"nonfinite_samples": nonfinite_count},
            evidence=["All samples are NaN or Inf."],
        )
    else:
        mean_i = sum_i / valid_n
        mean_q = sum_q / valid_n
        var_i = max(0.0, (sum_i2 / valid_n) - mean_i * mean_i)
        var_q = max(0.0, (sum_q2 / valid_n) - mean_q * mean_q)
        rms_i = math.sqrt(var_i)
        rms_q = math.sqrt(var_q)
        ac_rms = math.sqrt(var_i + var_q)
        dc_mag = math.hypot(mean_i, mean_q)
        dc_ratio = (dc_mag / ac_rms) if ac_rms > 1e-12 else (1.0 if dc_mag > 1e-12 else 0.0)

        if rms_i > 1e-12 and rms_q > 1e-12:
            gain_imb_db = 20.0 * math.log10(rms_i / rms_q)
            cov_iq = (sum_iq / valid_n) - (mean_i * mean_q)
            rho = max(-1.0, min(1.0, cov_iq / (rms_i * rms_q)))
            phase_imb_deg = math.degrees(math.asin(rho))
        else:
            gain_imb_db = 0.0
            phase_imb_deg = 0.0

        if dc_ratio >= 0.25 or abs(gain_imb_db) >= 3.0 or abs(phase_imb_deg) >= 10.0:
            dc_status = CheckStatus.FAIL
        elif dc_ratio >= 0.05 or abs(gain_imb_db) >= 1.0 or abs(phase_imb_deg) >= 3.0:
            dc_status = CheckStatus.WARN
        else:
            dc_status = CheckStatus.PASS

        dc_iq_check = CheckResult(
            name="dc_offset_iq_imbalance",
            status=dc_status,
            summary=(
                f"DC ratio={dc_ratio:.4f}, gain imbalance={gain_imb_db:+.3f} dB, "
                f"phase imbalance={phase_imb_deg:+.2f} deg."
            ),
            metrics={
                "dc_offset_i": round(mean_i, 6),
                "dc_offset_q": round(mean_q, 6),
                "dc_to_ac_rms_ratio": round(dc_ratio, 6),
                "gain_imbalance_db": round(gain_imb_db, 4),
                "phase_imbalance_deg": round(phase_imb_deg, 4),
            },
            evidence=[],
        )

    # 3. Dead Sections & Dropped-Sample Signs
    pct_dead = 100.0 * dead_samples / total_samples
    if nonfinite_count > 0 or pct_dead >= 5.0:
        dead_status = CheckStatus.FAIL
    elif dead_samples > 0:
        dead_status = CheckStatus.WARN
    else:
        dead_status = CheckStatus.PASS

    dead_check = CheckResult(
        name="dead_sections",
        status=dead_status,
        summary=(
            f"{dead_samples} dead/constant samples ({pct_dead:.4f}%), "
            f"{nonfinite_count} non-finite samples."
        ),
        metrics={
            "dead_samples": dead_samples,
            "percent_dead": round(pct_dead, 6),
            "nonfinite_samples": nonfinite_count,
            "ranges": [_format_range(s, e, sample_rate_hz) for s, e in dead_runs],
        },
        evidence=[f"Contiguous constant runs >= {DEAD_RUN_MIN_SAMPLES} samples"],
    )

    return [clip_check, dc_iq_check, dead_check]
