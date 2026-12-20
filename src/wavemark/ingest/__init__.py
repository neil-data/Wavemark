"""Ingestion readers for raw IQ, WAV, and SigMF recordings."""

from __future__ import annotations

from pathlib import Path

from wavemark.ingest.base import (
    DEFAULT_CHUNK_SAMPLES,
    IQDatatype,
    RecordingInfo,
    RecordingReader,
)
from wavemark.ingest.iq_raw import RawIQReader
from wavemark.ingest.sigmf_reader import SigMFReader
from wavemark.ingest.wav_reader import WavIQReader


def open_recording(
    path: str | Path,
    *,
    datatype: IQDatatype | str | None = None,
    sample_rate_hz: float | None = None,
    center_freq_hz: float | None = None,
) -> RecordingReader:
    """Open an IQ, WAV, or SigMF recording in read-only streaming mode."""
    target = Path(path)
    name_lower = target.name.lower()

    if name_lower.endswith((".sigmf-meta", ".sigmf-data")):
        return SigMFReader(
            target,
            sample_rate_hz=sample_rate_hz,
            center_freq_hz=center_freq_hz,
        )
    if name_lower.endswith(".wav"):
        return WavIQReader(
            target,
            sample_rate_hz=sample_rate_hz,
            center_freq_hz=center_freq_hz,
        )

    if datatype is None:
        raise ValueError(
            f"Cannot infer IQ datatype for raw file {target.name!r}; pass datatype explicitly."
        )
    return RawIQReader(
        target,
        datatype=datatype,
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
    )


__all__ = [
    "DEFAULT_CHUNK_SAMPLES",
    "IQDatatype",
    "RawIQReader",
    "RecordingInfo",
    "RecordingReader",
    "SigMFReader",
    "WavIQReader",
    "open_recording",
]
