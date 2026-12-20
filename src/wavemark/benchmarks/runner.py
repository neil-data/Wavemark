"""Benchmark and operating-envelope runner over a real-data catalogue."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from wavemark.benchmarks.corruptions import evaluate_doctor_on_corruptions
from wavemark.catalogue import DatasetCatalogue
from wavemark.classify import DatasetSample, evaluate_baseline, extract_features
from wavemark.doctor import GateADecision, run_doctor


def run_catalogue_benchmark(
    catalogue: DatasetCatalogue,
    work_dir: str | Path,
    *,
    run_corruption_eval: bool = True,
) -> dict[str, Any]:
    """Benchmark Doctor, feature extraction, and conditional classification on a catalogue."""
    verified = catalogue.filter(verified_only=True)
    if not verified:
        return {
            "status": "no_verified_entries",
            "total_entries": len(catalogue.entries),
            "verified_entries": 0,
            "operating_envelope": {"supported": False, "reason": "No verified entries in catalogue."},
        }

    doctor_results: list[dict[str, Any]] = []
    failure_cases: list[dict[str, Any]] = []
    samples: list[DatasetSample] = []
    runtimes_ms: list[float] = []

    for entry in verified:
        t0 = time.perf_counter()
        try:
            doc = run_doctor(
                entry.file_path,
                datatype=entry.sample_format if entry.sample_format in ("cu8", "cs8", "cs16", "cf32") else None,
                sample_rate_hz=entry.sample_rate_hz,
                center_freq_hz=entry.center_freq_hz,
            )
            doctor_results.append(
                {
                    "entry_id": entry.entry_id,
                    "gate_a": doc.gate_a.value,
                    "calibrated": doc.frequency_axis_calibrated,
                }
            )
            if doc.gate_a == GateADecision.STOP:
                failure_cases.append(
                    {
                        "entry_id": entry.entry_id,
                        "stage": "doctor_gate_a",
                        "reason": doc.warnings or ["Gate A returned STOP"],
                    }
                )
                continue

            if entry.family is not None:
                vec, _ = extract_features(
                    entry.file_path,
                    datatype=entry.sample_format if entry.sample_format in ("cu8", "cs8", "cs16", "cf32") else None,
                    sample_rate_hz=entry.sample_rate_hz,
                    center_freq_hz=entry.center_freq_hz,
                )
                samples.append(
                    DatasetSample(
                        features=vec,
                        label=entry.family,
                        group_id=entry.session_id,
                        sensor_id=entry.receiver_id,
                        dataset_id=entry.source,
                    )
                )
        except Exception as exc:
            failure_cases.append(
                {
                    "entry_id": entry.entry_id,
                    "stage": "pipeline",
                    "reason": str(exc),
                }
            )
        finally:
            runtimes_ms.append((time.perf_counter() - t0) * 1000.0)

    corruption_eval: dict[str, Any] | None = None
    if run_corruption_eval:
        cf32_paths = [
            Path(e.file_path)
            for e in verified
            if e.sample_format == "cf32" and Path(e.file_path).is_file()
        ]
        if cf32_paths:
            corruption_eval = evaluate_doctor_on_corruptions(
                cf32_paths[:2], Path(work_dir) / "corruptions", datatype="cf32"
            )

    classification_eval: dict[str, Any] | None = None
    unique_families = {s.label for s in samples}
    unique_groups = {s.group_id for s in samples}
    if len(unique_families) >= 2 and len(unique_groups) >= 3:
        try:
            classification_eval = evaluate_baseline(samples)
        except ValueError as exc:
            failure_cases.append(
                {"entry_id": "classification", "stage": "classify", "reason": str(exc)}
            )

    mean_ms = round(sum(runtimes_ms) / len(runtimes_ms), 2) if runtimes_ms else 0.0
    return {
        "status": "completed",
        "verified_entries": len(verified),
        "mean_runtime_ms": mean_ms,
        "doctor_summary": doctor_results,
        "corruption_eval": corruption_eval,
        "classification_eval": classification_eval,
        "failure_cases": failure_cases,
    }
