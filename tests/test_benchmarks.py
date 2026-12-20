"""Tests for Phase 9 Dataset Catalogue, Corruption Harness, and Benchmark Runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wavemark.benchmarks import (
    create_corrupted_copy,
    evaluate_doctor_on_corruptions,
    run_catalogue_benchmark,
)
from wavemark.catalogue import CatalogueEntry, DatasetCatalogue


def _write_clean_cf32(path: Path, f0: float = 100_000.0) -> None:
    fs = 1_000_000.0
    t = np.arange(2048, dtype=np.float64) / fs
    sig = (0.4 * np.exp(1j * 2.0 * np.pi * f0 * t)).astype(np.complex64)
    interleaved = np.empty(sig.size * 2, dtype=np.float32)
    interleaved[0::2] = sig.real
    interleaved[1::2] = sig.imag
    path.write_bytes(interleaved.tobytes())


def test_catalogue_blocks_excluded_sources_and_roundtrips(tmp_path: Path) -> None:
    rec = tmp_path / "lora_real.iq"
    _write_clean_cf32(rec)

    cat = DatasetCatalogue()
    with pytest.raises(ValueError, match="excluded"):
        cat.add_entry(
            CatalogueEntry(
                entry_id="bad1",
                source="RadioML 2018",
                licence="unknown",
                dataset_version="1.0",
                file_path=str(rec),
                file_sha256="",
                sample_format="cf32",
            ),
            verify_file_hash=False,
        )

    cat.add_entry(
        CatalogueEntry(
            entry_id="loraiq_01",
            source="LoRaIQ EPFL Zenodo",
            licence="CC-BY-4.0",
            dataset_version="1.0",
            file_path=str(rec),
            file_sha256="",
            sample_format="cf32",
            sample_rate_hz=1_000_000.0,
            family="lora",
            verification_status="verified",
            session_id="sess_1",
            receiver_id="rx_1",
        )
    )
    saved = cat.save(tmp_path / "catalogue.json")
    loaded = DatasetCatalogue.load(saved)
    assert len(loaded.filter(family="lora", verified_only=True)) == 1
    assert len(loaded.entries[0].file_sha256) == 64


def test_corruption_harness_and_original_protection(tmp_path: Path) -> None:
    rec = tmp_path / "clean.cf32.iq"
    _write_clean_cf32(rec)
    stat_before = rec.stat()

    with pytest.raises(ValueError, match="differ"):
        create_corrupted_copy(rec, rec, kind="truncate", datatype="cf32")

    res = evaluate_doctor_on_corruptions(
        [rec], tmp_path / "corrupted", datatype="cf32", sample_rate_hz=1_000_000.0
    )
    assert res["false_alarm_rate"] == 0.0
    assert res["detection_rate"] == 1.0
    assert rec.stat().st_mtime_ns == stat_before.st_mtime_ns


def test_catalogue_benchmark_runner(tmp_path: Path) -> None:
    cat = DatasetCatalogue()
    for i in range(4):
        p_lora = tmp_path / f"lora_{i}.iq"
        _write_clean_cf32(p_lora, f0=80_000.0 + i * 1000.0)
        cat.add_entry(
            CatalogueEntry(
                entry_id=f"lora_{i}",
                source="LoRaIQ",
                licence="CC-BY-4.0",
                dataset_version="1.0",
                file_path=str(p_lora),
                file_sha256="",
                sample_format="cf32",
                sample_rate_hz=1_000_000.0,
                family="lora",
                verification_status="verified",
                session_id=f"lora_s{i}",
            )
        )

        p_wifi = tmp_path / f"wifi_{i}.iq"
        _write_clean_cf32(p_wifi, f0=250_000.0 + i * 1000.0)
        cat.add_entry(
            CatalogueEntry(
                entry_id=f"wifi_{i}",
                source="ORACLE_Dataset_1",
                licence="public",
                dataset_version="1.0",
                file_path=str(p_wifi),
                file_sha256="",
                sample_format="cf32",
                sample_rate_hz=1_000_000.0,
                family="wifi",
                verification_status="verified",
                session_id=f"wifi_s{i}",
            )
        )

    bench = run_catalogue_benchmark(cat, tmp_path / "bench")
    assert bench["status"] == "completed"
    assert bench["verified_entries"] == 8
    assert bench["corruption_eval"]["detection_rate"] == 1.0
    assert bench["classification_eval"] is not None
