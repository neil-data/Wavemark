"""Streaming reader for headerless raw IQ files (cu8, cs8, cs16, cf32)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from wavemark.files import create_file_ref
from wavemark.ingest.base import (
    DEFAULT_CHUNK_SAMPLES,
    DTYPE_SPECS,
    IQDatatype,
    RecordingInfo,
    RecordingReader,
    mmap_iq_chunks,
    mmap_iq_slice,
    parse_iq_datatype,
)
from wavemark.provenance import Provenance, RecordingMetadata, TaggedValue


class RawIQReader(RecordingReader):
    """Read-only memory-mapped reader for headerless raw IQ recordings."""

    def __init__(
        self,
        path: str | Path,
        *,
        datatype: IQDatatype | str,
        sample_rate_hz: float | None = None,
        center_freq_hz: float | None = None,
    ) -> None:
        if datatype is None:
            raise ValueError(
                "datatype is required for headerless raw IQ files (cu8, cs8, cs16, cf32)"
            )

        self._datatype = parse_iq_datatype(datatype)
        file_ref = create_file_ref(path)
        spec = DTYPE_SPECS[self._datatype]

        total_samples = file_ref.size_bytes // spec.bytes_per_sample
        warnings: list[str] = []
        remainder = file_ref.size_bytes % spec.bytes_per_sample
        if remainder != 0:
            warnings.append(
                f"File size ({file_ref.size_bytes} bytes) is not a multiple of "
                f"{spec.bytes_per_sample} bytes/sample ({remainder} trailing bytes ignored)."
            )

        metadata = RecordingMetadata(
            format=TaggedValue("raw-iq", Provenance.USER_SUPPLIED, source="cli/api"),
            datatype=TaggedValue(
                self._datatype.value, Provenance.USER_SUPPLIED, source="cli/api"
            ),
            sample_rate_hz=(
                TaggedValue(float(sample_rate_hz), Provenance.USER_SUPPLIED, source="cli/api")
                if sample_rate_hz is not None
                else None
            ),
            center_freq_hz=(
                TaggedValue(float(center_freq_hz), Provenance.USER_SUPPLIED, source="cli/api")
                if center_freq_hz is not None
                else None
            ),
            channels=TaggedValue(2, Provenance.USER_SUPPLIED, source="complex-iq"),
            endianness=TaggedValue(
                "little" if self._datatype in (IQDatatype.CS16, IQDatatype.CF32) else "n/a",
                Provenance.USER_SUPPLIED,
                source="cli/api",
            ),
        )

        self._info = RecordingInfo(
            file_ref=file_ref,
            metadata=metadata,
            data_offset_bytes=0,
            declared_data_bytes=None,
            actual_data_bytes=file_ref.size_bytes,
            total_samples=total_samples,
            warnings=warnings,
        )

    @property
    def info(self) -> RecordingInfo:
        return self._info

    def iter_chunks(
        self, chunk_samples: int = DEFAULT_CHUNK_SAMPLES
    ) -> Iterator[np.ndarray]:
        return mmap_iq_chunks(
            self._info.file_ref.path,
            datatype=self._datatype,
            data_offset_bytes=0,
            available_bytes=self._info.actual_data_bytes,
            chunk_samples=chunk_samples,
        )

    def read_slice(self, start_sample: int, num_samples: int) -> np.ndarray:
        return mmap_iq_slice(
            self._info.file_ref.path,
            datatype=self._datatype,
            data_offset_bytes=0,
            available_bytes=self._info.actual_data_bytes,
            start_sample=start_sample,
            num_samples=num_samples,
        )
