"""Full-recording streaming preprocessing, integrity, and temporal accumulation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from wavemark.ingest.base import DEFAULT_CHUNK_SAMPLES, RecordingReader
from wavemark.inspect_dsp.models import Measurement

CLIP_THRESHOLD = 0.999
MAX_ENVELOPE_BUCKETS = 256


@dataclass(slots=True)
class PreprocessResult:
    """Outputs from the full-recording streaming pass."""

    signal_integrity: dict[str, Any]
    temporal_analysis: dict[str, Any]
    block_powers: np.ndarray
    block_size: int
    total_samples: int
    dc_offset: complex | float


def stream_preprocess_and_temporal(
    reader: RecordingReader,
    *,
    sample_rate_hz: float | None,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
    envelope_buckets: int = MAX_ENVELOPE_BUCKETS,
) -> PreprocessResult:
    """Stream the full recording once for integrity, DC, RMS/peak, and envelope."""
    info = reader.info
    is_complex = info.is_complex
    total_expected = info.total_samples or 0

    block_size = max(64, total_expected // 4096) if total_expected > 4096 else 64
    env_bucket_size = max(1, total_expected // max(1, envelope_buckets))

    total_samples = 0
    nan_inf_count = 0
    clipped_count = 0

    sum_real = 0.0
    sum_imag = 0.0
    sum_sq = 0.0
    peak_amp = 0.0

    block_powers_list: list[np.ndarray] = []
    carry = np.empty(0, dtype=np.complex64 if is_complex else np.float32)

    env_rms: list[float] = []
    env_peak: list[float] = []
    env_carry = np.empty(0, dtype=np.float32)

    for chunk in reader.iter_chunks(chunk_samples=chunk_samples):
        n = int(chunk.size)
        if n == 0:
            continue
        total_samples += n

        if is_complex:
            finite_mask = np.isfinite(chunk.real) & np.isfinite(chunk.imag)
            bad = int(n - np.count_nonzero(finite_mask))
            nan_inf_count += bad
            valid = chunk if bad == 0 else chunk[finite_mask]
            if valid.size > 0:
                sum_real += float(np.sum(valid.real, dtype=np.float64))
                sum_imag += float(np.sum(valid.imag, dtype=np.float64))
                mags_sq = (
                    valid.real.astype(np.float64) ** 2
                    + valid.imag.astype(np.float64) ** 2
                )
                sum_sq += float(np.sum(mags_sq))
                peak_amp = max(peak_amp, float(np.sqrt(np.max(mags_sq))))
            clip_mask = (np.abs(chunk.real) >= CLIP_THRESHOLD) | (
                np.abs(chunk.imag) >= CLIP_THRESHOLD
            )
            clipped_count += int(np.count_nonzero(clip_mask))
            clean_chunk = (
                chunk
                if bad == 0
                else np.where(finite_mask, chunk, np.complex64(0.0))
            )
            mags = np.abs(clean_chunk).astype(np.float32, copy=False)
        else:
            finite_mask = np.isfinite(chunk)
            bad = int(n - np.count_nonzero(finite_mask))
            nan_inf_count += bad
            valid = chunk if bad == 0 else chunk[finite_mask]
            if valid.size > 0:
                sum_real += float(np.sum(valid, dtype=np.float64))
                sq = valid.astype(np.float64) ** 2
                sum_sq += float(np.sum(sq))
                peak_amp = max(peak_amp, float(np.max(np.abs(valid))))
            clipped_count += int(np.count_nonzero(np.abs(chunk) >= CLIP_THRESHOLD))
            clean_chunk = chunk if bad == 0 else np.where(finite_mask, chunk, np.float32(0.0))
            mags = np.abs(clean_chunk).astype(np.float32, copy=False)

        # Accumulate power blocks for burst detection
        combined = np.concatenate((carry, clean_chunk)) if carry.size > 0 else clean_chunk
        full_blocks = combined.size // block_size
        if full_blocks > 0:
            used = full_blocks * block_size
            reshaped = combined[:used].reshape(full_blocks, block_size)
            powers = np.mean(np.abs(reshaped) ** 2, axis=1).astype(np.float64)
            block_powers_list.append(powers)
            carry = combined[used:]
        else:
            carry = combined

        # Accumulate downsampled envelope
        env_comb = np.concatenate((env_carry, mags)) if env_carry.size > 0 else mags
        full_env = env_comb.size // env_bucket_size
        if full_env > 0:
            used_env = full_env * env_bucket_size
            blk = env_comb[:used_env].reshape(full_env, env_bucket_size)
            env_rms.extend(np.sqrt(np.mean(blk**2, axis=1)).tolist())
            env_peak.extend(np.max(blk, axis=1).tolist())
            env_carry = env_comb[used_env:]
        else:
            env_carry = env_comb

    if carry.size > 0:
        block_powers_list.append(
            np.array([float(np.mean(np.abs(carry) ** 2))], dtype=np.float64)
        )
    if env_carry.size > 0:
        env_rms.append(float(np.sqrt(np.mean(env_carry**2))))
        env_peak.append(float(np.max(env_carry)))

    block_powers = (
        np.concatenate(block_powers_list)
        if block_powers_list
        else np.empty(0, dtype=np.float64)
    )

    valid_n = max(0, total_samples - nan_inf_count)
    rms_amp = math.sqrt(sum_sq / valid_n) if valid_n > 0 else 0.0
    crest_db = (
        20.0 * math.log10(peak_amp / rms_amp)
        if rms_amp > 1e-12 and peak_amp > 0.0
        else 0.0
    )
    pct_clipped = (100.0 * clipped_count / total_samples) if total_samples > 0 else 0.0

    if valid_n > 0:
        dc_i = sum_real / valid_n
        dc_q = sum_imag / valid_n
    else:
        dc_i = 0.0
        dc_q = 0.0
    dc_offset: complex | float = complex(dc_i, dc_q) if is_complex else float(dc_i)

    calibrated = sample_rate_hz is not None and sample_rate_hz > 0
    duration_val = (total_samples / sample_rate_hz) if calibrated else float(total_samples)
    duration_unit = "s" if calibrated else "samples"

    signal_integrity = {
        "is_complex": is_complex,
        "total_samples": total_samples,
        "nan_inf_count": nan_inf_count,
        "clipped_samples": clipped_count,
        "percent_clipped": round(pct_clipped, 6),
        "dc_offset": (
            {"i": round(dc_i, 6), "q": round(dc_q, 6)}
            if is_complex
            else round(dc_i, 6)
        ),
        "warnings": list(info.warnings),
    }

    temporal_analysis = {
        "rms_amplitude": Measurement(
            round(rms_amp, 6),
            "normalized_amplitude",
            True,
            "streaming_rms",
            {"scope": "full_recording"},
        ).to_dict(),
        "peak_amplitude": Measurement(
            round(peak_amp, 6),
            "normalized_amplitude",
            True,
            "streaming_max_abs",
            {"scope": "full_recording"},
        ).to_dict(),
        "crest_factor": Measurement(
            round(crest_db, 4),
            "dB",
            True,
            "20*log10(peak/rms)",
            {"scope": "full_recording"},
        ).to_dict(),
        "duration": Measurement(
            round(duration_val, 6),
            duration_unit,
            calibrated,
            "sample_count",
            {"scope": "full_recording"},
        ).to_dict(),
        "envelope": {
            "bucket_size_samples": env_bucket_size,
            "rms": [round(x, 6) for x in env_rms[:envelope_buckets]],
            "peak": [round(x, 6) for x in env_peak[:envelope_buckets]],
        },
    }

    return PreprocessResult(
        signal_integrity=signal_integrity,
        temporal_analysis=temporal_analysis,
        block_powers=block_powers,
        block_size=block_size,
        total_samples=total_samples,
        dc_offset=dc_offset,
    )


def load_analysis_window(
    reader: RecordingReader,
    *,
    max_samples: int,
    dc_offset: complex | float,
    remove_dc: bool,
) -> np.ndarray:
    """Load a bounded analysis window and optionally remove DC offset."""
    total = reader.info.total_samples or 0
    n = min(total, max_samples)
    if n <= 0:
        return np.empty(
            0, dtype=np.complex64 if reader.info.is_complex else np.float32
        )

    samples = reader.read_slice(0, n)
    if reader.info.is_complex:
        finite = np.isfinite(samples.real) & np.isfinite(samples.imag)
        if not np.all(finite):
            samples = np.where(finite, samples, np.complex64(0.0))
        if remove_dc:
            samples = (samples - np.complex64(dc_offset)).astype(
                np.complex64, copy=False
            )
    else:
        finite = np.isfinite(samples)
        if not np.all(finite):
            samples = np.where(finite, samples, np.float32(0.0))
        if remove_dc:
            samples = (samples - np.float32(dc_offset)).astype(
                np.float32, copy=False
            )
    return samples
