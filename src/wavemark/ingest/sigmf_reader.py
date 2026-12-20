"""Streaming reader for SigMF (.sigmf-meta + .sigmf-data) recordings."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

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
)
from wavemark.provenance import Provenance, RecordingMetadata, TaggedValue

_SIGMF_DATATYPE_MAP: dict[str, tuple[IQDatatype, str]] = {
    "cu8": (IQDatatype.CU8, "n/a"),
    "ci8": (IQDatatype.CS8, "n/a"),
    "cs8": (IQDatatype.CS8, "n/a"),
    "ci16_le": (IQDatatype.CS16, "little"),
    "ci16": (IQDatatype.CS16, "little"),
    "cf32_le": (IQDatatype.CF32, "little"),
    "cf32": (IQDatatype.CF32, "little"),
}


def _resolve_sigmf_pair(path: Path) -> tuple[Path, Path]:
    name = path.name
    if name.endswith(".sigmf-meta"):
        stem = str(path)[: -len(".sigmf-meta")]
        return path, Path(f"{stem}.sigmf-data")
    if name.endswith(".sigmf-data"):
        stem = str(path)[: -len(".sigmf-data")]
        return Path(f"{stem}.sigmf-meta"), path
    return Path(f"{path}.sigmf-meta"), Path(f"{path}.sigmf-data")


class SigMFReader(RecordingReader):
    """Read-only memory-mapped reader for SigMF recordings."""

    def __init__(
        self,
        path: str | Path,
        *,
        sample_rate_hz: float | None = None,
        center_freq_hz: float | None = None,
    ) -> None:
        meta_path, data_path = _resolve_sigmf_pair(Path(path).expanduser().resolve())
        if not meta_path.is_file():
            raise FileNotFoundError(f"SigMF metadata file not found: {meta_path}")
        if not data_path.is_file():
            raise FileNotFoundError(f"SigMF data file not found: {data_path}")

        try:
            raw_meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in SigMF metadata {meta_path}: {exc}") from exc
        global_meta: dict[str, Any] = raw_meta.get("global", {})
        captures: list[dict[str, Any]] = raw_meta.get("captures", [])

        sigmf_dtype = str(global_meta.get("core:datatype", "")).lower()
        if sigmf_dtype not in _SIGMF_DATATYPE_MAP:
            raise ValueError(f"Unsupported SigMF core:datatype: {sigmf_dtype!r}")

        self._datatype, endianness = _SIGMF_DATATYPE_MAP[sigmf_dtype]
        file_ref = create_file_ref(data_path)
        spec = DTYPE_SPECS[self._datatype]

        total_samples = file_ref.size_bytes // spec.bytes_per_sample
        warnings: list[str] = []
        remainder = file_ref.size_bytes % spec.bytes_per_sample
        if remainder != 0:
            warnings.append(
                f"SigMF data size ({file_ref.size_bytes} bytes) is not a multiple of "
                f"{spec.bytes_per_sample} bytes/sample ({remainder} trailing bytes)."
            )

        declared_sr = global_meta.get("core:sample_rate")
        declared_cf = captures[0].get("core:frequency") if captures else None

        if declared_sr is not None and sample_rate_hz is not None:
            if abs(float(declared_sr) - float(sample_rate_hz)) / max(abs(float(declared_sr)), 1.0) > 0.01:
                warnings.append(
                    f"Metadata conflict on sample_rate_hz: SigMF header declares {float(declared_sr):g} Hz, "
                    f"CLI supplied {float(sample_rate_hz):g} Hz (keeping declared)."
                )
        if declared_cf is not None and center_freq_hz is not None:
            if abs(float(declared_cf) - float(center_freq_hz)) / max(abs(float(declared_cf)), 1.0) > 0.01:
                warnings.append(
                    f"Metadata conflict on center_freq_hz: SigMF header declares {float(declared_cf):g} Hz, "
                    f"CLI supplied {float(center_freq_hz):g} Hz (keeping declared)."
                )

        eff_sr = (
            TaggedValue(float(declared_sr), Provenance.DECLARED, source="sigmf-meta")
            if declared_sr is not None
            else (
                TaggedValue(float(sample_rate_hz), Provenance.USER_SUPPLIED, source="cli/api")
                if sample_rate_hz is not None
                else None
            )
        )
        eff_cf = (
            TaggedValue(float(declared_cf), Provenance.DECLARED, source="sigmf-capture")
            if declared_cf is not None
            else (
                TaggedValue(float(center_freq_hz), Provenance.USER_SUPPLIED, source="cli/api")
                if center_freq_hz is not None
                else None
            )
        )

        extra: dict[str, TaggedValue[Any]] = {
            "sigmf_meta_path": TaggedValue(
                str(meta_path), Provenance.DECLARED, source="sigmf-meta"
            )
        }
        if "core:hw" in global_meta:
            extra["hardware"] = TaggedValue(
                str(global_meta["core:hw"]), Provenance.DECLARED, source="sigmf-meta"
            )
        if "core:license" in global_meta:
            extra["license"] = TaggedValue(
                str(global_meta["core:license"]), Provenance.DECLARED, source="sigmf-meta"
            )

        metadata = RecordingMetadata(
            format=TaggedValue("sigmf", Provenance.DECLARED, source="sigmf-meta"),
            datatype=TaggedValue(
                self._datatype.value, Provenance.DECLARED, source="sigmf-meta"
            ),
            sample_rate_hz=eff_sr,
            center_freq_hz=eff_cf,
            channels=TaggedValue(2, Provenance.DECLARED, source="sigmf-meta"),
            endianness=TaggedValue(endianness, Provenance.DECLARED, source="sigmf-meta"),
            extra=extra,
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
