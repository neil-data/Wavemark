"""Tests for immutable file references and chunked SHA-256 hashing."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from wavemark.files import create_file_ref, hash_file


def test_create_file_ref_accuracy_and_immutability(tmp_path: Path) -> None:
    payload = b"IQ-SAMPLE-DATA" * 1024
    sample_file = tmp_path / "capture.iq"
    sample_file.write_bytes(payload)

    stat_before = sample_file.stat()
    ref = create_file_ref(sample_file, chunk_size=128)
    stat_after = sample_file.stat()

    expected_sha256 = hashlib.sha256(payload).hexdigest()
    assert ref.path == sample_file.resolve()
    assert ref.size_bytes == len(payload)
    assert ref.sha256 == expected_sha256
    assert sample_file.read_bytes() == payload
    assert stat_after.st_mtime_ns == stat_before.st_mtime_ns


def test_create_file_ref_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.iq"
    with pytest.raises(FileNotFoundError):
        create_file_ref(missing)


def test_create_file_ref_directory_rejected(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        create_file_ref(tmp_path)


def test_hash_file_invalid_chunk_size(tmp_path: Path) -> None:
    sample_file = tmp_path / "empty.iq"
    sample_file.write_bytes(b"")
    with pytest.raises(ValueError, match="chunk_size"):
        hash_file(sample_file, chunk_size=0)
