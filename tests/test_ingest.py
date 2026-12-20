"""Tests for streaming/mmap IQ, WAV, and SigMF ingestion readers."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from wavemark.ingest import IQDatatype, open_recording


def _write_wav_iq(
    path: Path,
    sample_rate: int,
    payload: bytes,
    *,
    audio_format: int = 1,
    bits_per_sample: int = 16,
    channels: int = 2,
    declared_data_size: int | None = None,
) -> None:
    block_align = channels * (bits_per_sample // 8)
    byte_rate = sample_rate * block_align
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        audio_format,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
    )
    data_size = len(payload) if declared_data_size is None else declared_data_size
    data_header = struct.pack("<4sI", b"data", data_size)
    riff_size = 4 + len(fmt_chunk) + len(data_header) + len(payload)
    riff_header = struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE")
    path.write_bytes(riff_header + fmt_chunk + data_header + payload)


@pytest.mark.parametrize(
    ("datatype", "raw_bytes", "expected"),
    [
        (
            IQDatatype.CU8,
            bytes([128, 128, 255, 0]),
            np.array([(128 - 127.5) / 128 + 1j * (128 - 127.5) / 128, (255 - 127.5) / 128 + 1j * (0 - 127.5) / 128], dtype=np.complex64),
        ),
        (
            IQDatatype.CS8,
            np.array([64, -64, 0, 127], dtype=np.int8).tobytes(),
            np.array([0.5 - 0.5j, 0.0 + 1j * (127 / 128)], dtype=np.complex64),
        ),
        (
            IQDatatype.CS16,
            np.array([16384, -16384, 0, 8192], dtype="<i2").tobytes(),
            np.array([0.5 - 0.5j, 0.0 + 0.25j], dtype=np.complex64),
        ),
        (
            IQDatatype.CF32,
            np.array([0.25, -0.75, 1.0, 0.0], dtype="<f4").tobytes(),
            np.array([0.25 - 0.75j, 1.0 + 0.0j], dtype=np.complex64),
        ),
    ],
)
def test_raw_iq_streaming_and_slicing(
    tmp_path: Path,
    datatype: IQDatatype,
    raw_bytes: bytes,
    expected: np.ndarray,
) -> None:
    iq_path = tmp_path / f"sample.{datatype.value}.iq"
    iq_path.write_bytes(raw_bytes)
    stat_before = iq_path.stat()

    reader = open_recording(iq_path, datatype=datatype)
    assert reader.info.total_samples == 2
    assert reader.info.metadata.sample_rate_hz is None
    assert reader.info.metadata.datatype is not None
    assert reader.info.metadata.datatype.provenance.value == "user-supplied"

    chunks = list(reader.iter_chunks(chunk_samples=1))
    assert len(chunks) == 2
    got = np.concatenate(chunks)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(reader.read_slice(1, 1), expected[1:2], rtol=1e-6, atol=1e-6)
    assert iq_path.stat().st_mtime_ns == stat_before.st_mtime_ns


def test_raw_iq_requires_datatype(tmp_path: Path) -> None:
    iq_path = tmp_path / "unknown.iq"
    iq_path.write_bytes(b"\x00\x01\x02\x03")
    with pytest.raises(ValueError, match="datatype"):
        open_recording(iq_path)


def test_wav_iq_reader_declared_metadata_and_truncation_warning(tmp_path: Path) -> None:
    samples = np.array([16384, 0, 0, -16384, 8192, 8192], dtype="<i2").tobytes()
    wav_path = tmp_path / "capture.wav"
    _write_wav_iq(wav_path, sample_rate=2_400_000, payload=samples, declared_data_size=100)

    reader = open_recording(wav_path)
    assert reader.info.total_samples == 3
    assert reader.info.metadata.format.provenance.value == "declared"
    assert reader.info.metadata.sample_rate_hz is not None
    assert reader.info.metadata.sample_rate_hz.value == 2_400_000.0
    assert reader.info.metadata.sample_rate_hz.provenance.value == "declared"
    assert any("truncated" in w.lower() for w in reader.info.warnings)

    got = np.concatenate(list(reader.iter_chunks(chunk_samples=2)))
    expected = np.array([0.5 + 0.0j, 0.0 - 0.5j, 0.25 + 0.25j], dtype=np.complex64)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


def test_sigmf_reader_metadata_and_chunks(tmp_path: Path) -> None:
    stem = tmp_path / "lora_test"
    data_path = Path(f"{stem}.sigmf-data")
    meta_path = Path(f"{stem}.sigmf-meta")

    iq = np.array([0.5, -0.25, -0.5, 0.75], dtype="<f4")
    data_path.write_bytes(iq.tobytes())
    meta_path.write_text(
        json.dumps(
            {
                "global": {
                    "core:datatype": "cf32_le",
                    "core:sample_rate": 1_000_000,
                    "core:hw": "USRP B210",
                },
                "captures": [{"core:sample_start": 0, "core:frequency": 868_100_000}],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )

    reader = open_recording(meta_path)
    assert reader.info.total_samples == 2
    assert reader.info.metadata.sample_rate_hz is not None
    assert reader.info.metadata.sample_rate_hz.value == 1_000_000.0
    assert reader.info.metadata.center_freq_hz is not None
    assert reader.info.metadata.center_freq_hz.value == 868_100_000.0
    assert reader.info.metadata.extra["hardware"].value == "USRP B210"

    got = reader.read_slice(0, 2)
    np.testing.assert_allclose(got, np.array([0.5 - 0.25j, -0.5 + 0.75j], dtype=np.complex64))
