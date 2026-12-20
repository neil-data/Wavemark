"""Streaming RIFF/WAV reader for 2-channel IQ recordings."""

from __future__ import annotations

import struct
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
)
from wavemark.provenance import Provenance, RecordingMetadata, TaggedValue

RIFF_4GIB_THRESHOLD = 0xFFFF_FFFF  # 4,294,967,295 bytes


def _map_wav_format_to_iq(
    audio_format: int, channels: int, bits_per_sample: int
) -> tuple[IQDatatype, bool]:
    if channels not in (1, 2):
        raise ValueError(
            f"Expected 1-channel real or 2-channel I/Q WAV, got {channels} channel(s)."
        )
    is_complex = channels == 2
    # PCM: 1, IEEE float: 3, WAVE_FORMAT_EXTENSIBLE: 0xFFFE
    if audio_format in (1, 0xFFFE):
        if bits_per_sample == 8:
            return IQDatatype.CU8, is_complex
        if bits_per_sample == 16:
            return IQDatatype.CS16, is_complex
    if audio_format in (3, 0xFFFE) and bits_per_sample == 32:
        return IQDatatype.CF32, is_complex
    raise ValueError(
        f"Unsupported WAV format: audio_format={audio_format}, "
        f"bits_per_sample={bits_per_sample}"
    )


class WavIQReader(RecordingReader):
    """Read-only memory-mapped reader for RIFF/WAV 2-channel IQ files."""

    def __init__(
        self,
        path: str | Path,
        *,
        sample_rate_hz: float | None = None,
        center_freq_hz: float | None = None,
    ) -> None:
        file_ref = create_file_ref(path)
        warnings: list[str] = []

        with file_ref.path.open("rb") as handle:
            riff_header = handle.read(12)
            if len(riff_header) < 12 or riff_header[:4] != b"RIFF" or riff_header[8:12] != b"WAVE":
                raise ValueError(f"Not a valid RIFF/WAVE file: {file_ref.path}")

            riff_declared_size = struct.unpack("<I", riff_header[4:8])[0]
            if riff_declared_size == RIFF_4GIB_THRESHOLD or file_ref.size_bytes >= RIFF_4GIB_THRESHOLD:
                warnings.append(
                    "WAV file reaches or exceeds 4 GiB RIFF ceiling; header sizes may wrap."
                )

            fmt_parsed: tuple[int, int, int, int] | None = None
            data_offset: int | None = None
            declared_data_bytes: int | None = None

            while True:
                chunk_hdr = handle.read(8)
                if len(chunk_hdr) < 8:
                    break
                chunk_id = chunk_hdr[:4]
                chunk_size = struct.unpack("<I", chunk_hdr[4:8])[0]

                if chunk_id == b"fmt ":
                    fmt_body = handle.read(chunk_size)
                    if len(fmt_body) < 16:
                        raise ValueError("Truncated WAV fmt chunk")
                    audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack(
                        "<HHIIHH", fmt_body[:16]
                    )
                    fmt_parsed = (audio_format, channels, sample_rate, bits_per_sample)
                    if chunk_size % 2 == 1:
                        handle.seek(1, 1)
                elif chunk_id == b"data":
                    data_offset = handle.tell()
                    declared_data_bytes = chunk_size
                    break
                else:
                    handle.seek(chunk_size + (chunk_size % 2), 1)

        if fmt_parsed is None:
            raise ValueError(f"Missing 'fmt ' chunk in WAV file: {file_ref.path}")
        if data_offset is None or declared_data_bytes is None:
            raise ValueError(f"Missing 'data' chunk in WAV file: {file_ref.path}")

        audio_format, channels, sample_rate, bits_per_sample = fmt_parsed
        self._datatype, self._is_complex = _map_wav_format_to_iq(
            audio_format, channels, bits_per_sample
        )
        spec = DTYPE_SPECS[self._datatype]
        bytes_per_sample = spec.bytes_per_sample if self._is_complex else spec.bytes_per_sample // 2

        actual_data_bytes = max(0, file_ref.size_bytes - data_offset)
        if sample_rate_hz is not None and abs(float(sample_rate) - float(sample_rate_hz)) / max(float(sample_rate), 1.0) > 0.01:
            warnings.append(
                f"Metadata conflict on sample_rate_hz: WAV header declares {float(sample_rate):g} Hz, "
                f"CLI supplied {float(sample_rate_hz):g} Hz (keeping declared)."
            )
        if actual_data_bytes < declared_data_bytes:
            warnings.append(
                f"WAV data truncated: header declares {declared_data_bytes} bytes, "
                f"actual payload is {actual_data_bytes} bytes."
            )
        elif actual_data_bytes > declared_data_bytes:
            warnings.append(
                f"WAV payload ({actual_data_bytes} bytes) exceeds declared data chunk "
                f"({declared_data_bytes} bytes)."
            )

        usable_bytes = min(actual_data_bytes, declared_data_bytes) if actual_data_bytes >= declared_data_bytes else actual_data_bytes
        total_samples = usable_bytes // bytes_per_sample

        metadata = RecordingMetadata(
            format=TaggedValue("wav", Provenance.DECLARED, source="riff-header"),
            datatype=TaggedValue(
                self._datatype.value, Provenance.DECLARED, source="wav-fmt"
            ),
            sample_rate_hz=TaggedValue(
                float(sample_rate), Provenance.DECLARED, source="wav-fmt"
            ),
            center_freq_hz=(
                TaggedValue(float(center_freq_hz), Provenance.USER_SUPPLIED, source="cli/api")
                if center_freq_hz is not None
                else None
            ),
            channels=TaggedValue(channels, Provenance.DECLARED, source="wav-fmt"),
            endianness=TaggedValue("little", Provenance.DECLARED, source="riff-wav"),
        )

        self._usable_bytes = usable_bytes
        self._info = RecordingInfo(
            file_ref=file_ref,
            metadata=metadata,
            data_offset_bytes=data_offset,
            declared_data_bytes=declared_data_bytes,
            actual_data_bytes=actual_data_bytes,
            total_samples=total_samples,
            is_complex=self._is_complex,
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
            data_offset_bytes=self._info.data_offset_bytes,
            available_bytes=self._usable_bytes,
            chunk_samples=chunk_samples,
            is_complex=self._is_complex,
        )

    def read_slice(self, start_sample: int, num_samples: int) -> np.ndarray:
        return mmap_iq_slice(
            self._info.file_ref.path,
            datatype=self._datatype,
            data_offset_bytes=self._info.data_offset_bytes,
            available_bytes=self._usable_bytes,
            start_sample=start_sample,
            num_samples=num_samples,
            is_complex=self._is_complex,
        )
