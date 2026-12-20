"""Base types and streaming interface for RF recording readers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from wavemark.files import ImmutableFileRef
from wavemark.provenance import RecordingMetadata

DEFAULT_CHUNK_SAMPLES = 1_048_576  # 1 Mi samples per chunk


class IQDatatype(str, Enum):
    """Supported interleaved complex IQ sample formats."""

    CU8 = "cu8"
    CS8 = "cs8"
    CS16 = "cs16"
    CF32 = "cf32"


@dataclass(frozen=True, slots=True)
class DtypeSpec:
    """Binary layout and normalization parameters for an IQ datatype."""

    scalar_dtype: np.dtype[Any]
    components_per_sample: int
    bytes_per_sample: int
    offset: float
    scale: float


DTYPE_SPECS: dict[IQDatatype, DtypeSpec] = {
    IQDatatype.CU8: DtypeSpec(np.dtype("uint8"), 2, 2, 127.5, 128.0),
    IQDatatype.CS8: DtypeSpec(np.dtype("int8"), 2, 2, 0.0, 128.0),
    IQDatatype.CS16: DtypeSpec(np.dtype("<i2"), 2, 4, 0.0, 32768.0),
    IQDatatype.CF32: DtypeSpec(np.dtype("<f4"), 2, 8, 0.0, 1.0),
}


def parse_iq_datatype(value: IQDatatype | str) -> IQDatatype:
    """Normalize a string or enum into an ``IQDatatype``."""
    if isinstance(value, IQDatatype):
        return value
    try:
        return IQDatatype(value.strip().lower())
    except ValueError as exc:
        supported = ", ".join(dt.value for dt in IQDatatype)
        raise ValueError(
            f"Unsupported IQ datatype {value!r}; expected one of: {supported}"
        ) from exc


def raw_to_signal(
    raw: np.ndarray, datatype: IQDatatype, *, is_complex: bool = True
) -> np.ndarray:
    """Convert raw scalar samples into normalized ``complex64`` or ``float32``."""
    spec = DTYPE_SPECS[datatype]
    if raw.size == 0:
        return np.empty(0, dtype=np.complex64 if is_complex else np.float32)

    if not is_complex:
        vals = raw.astype(np.float32, copy=False)
        if spec.offset != 0.0:
            vals = vals - np.float32(spec.offset)
        if spec.scale != 1.0:
            vals = vals / np.float32(spec.scale)
        return vals

    pairs = raw.reshape(-1, spec.components_per_sample).astype(
        np.float32, copy=False
    )
    if spec.offset != 0.0:
        pairs = pairs - np.float32(spec.offset)
    if spec.scale != 1.0:
        pairs = pairs / np.float32(spec.scale)
    return (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64, copy=False)


def raw_to_complex64(interleaved: np.ndarray, datatype: IQDatatype) -> np.ndarray:
    """Convert interleaved I/Q scalar samples into normalized ``complex64``."""
    return raw_to_signal(interleaved, datatype, is_complex=True)


@dataclass(slots=True)
class RecordingInfo:
    """Immutable file identity, provenance-tagged metadata, and layout details."""

    file_ref: ImmutableFileRef
    metadata: RecordingMetadata
    data_offset_bytes: int = 0
    declared_data_bytes: int | None = None
    actual_data_bytes: int = 0
    total_samples: int | None = None
    is_complex: bool = True
    warnings: list[str] = field(default_factory=list)


class RecordingReader(ABC):
    """Read-only streaming interface for IQ, WAV, and SigMF recordings."""

    @property
    @abstractmethod
    def info(self) -> RecordingInfo:
        """Return recording identity, metadata, and layout information."""

    @abstractmethod
    def iter_chunks(
        self, chunk_samples: int = DEFAULT_CHUNK_SAMPLES
    ) -> Iterator[np.ndarray]:
        """Yield ``complex64`` IQ sample chunks without loading the full file."""

    @abstractmethod
    def read_slice(self, start_sample: int, num_samples: int) -> np.ndarray:
        """Read a bounded slice of ``complex64`` IQ samples."""


def mmap_iq_chunks(
    data_path: Path,
    *,
    datatype: IQDatatype,
    data_offset_bytes: int,
    available_bytes: int,
    chunk_samples: int,
    is_complex: bool = True,
) -> Iterator[np.ndarray]:
    """Stream IQ or real samples from a file using read-only ``np.memmap``."""
    if chunk_samples <= 0:
        raise ValueError("chunk_samples must be positive")

    spec = DTYPE_SPECS[datatype]
    components = spec.components_per_sample if is_complex else 1
    bytes_per_sample = spec.bytes_per_sample if is_complex else spec.bytes_per_sample // 2
    total_samples = max(0, available_bytes // bytes_per_sample)
    if total_samples == 0:
        return

    scalar_count = total_samples * components
    mm = np.memmap(
        data_path,
        dtype=spec.scalar_dtype,
        mode="r",
        offset=data_offset_bytes,
        shape=(scalar_count,),
    )
    try:
        step = chunk_samples * components
        for start in range(0, scalar_count, step):
            yield raw_to_signal(mm[start : start + step], datatype, is_complex=is_complex)
    finally:
        del mm


def mmap_iq_slice(
    data_path: Path,
    *,
    datatype: IQDatatype,
    data_offset_bytes: int,
    available_bytes: int,
    start_sample: int,
    num_samples: int,
    is_complex: bool = True,
) -> np.ndarray:
    """Read a bounded slice of IQ or real samples using read-only ``np.memmap``."""
    if start_sample < 0 or num_samples < 0:
        raise ValueError("start_sample and num_samples must be non-negative")

    spec = DTYPE_SPECS[datatype]
    components = spec.components_per_sample if is_complex else 1
    bytes_per_sample = spec.bytes_per_sample if is_complex else spec.bytes_per_sample // 2
    total_samples = max(0, available_bytes // bytes_per_sample)
    if num_samples == 0 or start_sample >= total_samples:
        return np.empty(0, dtype=np.complex64 if is_complex else np.float32)

    end_sample = min(total_samples, start_sample + num_samples)
    scalar_count = total_samples * components
    mm = np.memmap(
        data_path,
        dtype=spec.scalar_dtype,
        mode="r",
        offset=data_offset_bytes,
        shape=(scalar_count,),
    )
    try:
        s0 = start_sample * components
        s1 = end_sample * components
        return raw_to_signal(mm[s0:s1], datatype, is_complex=is_complex)
    finally:
        del mm
