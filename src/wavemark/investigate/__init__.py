"""Deterministic investigation pipeline, storage, HTML reports, and rerun."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wavemark.files import create_file_ref
from wavemark.ingest import IQDatatype
from wavemark.inspect_dsp import DEFAULT_MAX_ANALYSIS_SAMPLES
from wavemark.investigate.html_report import render_html_report, write_html_report
from wavemark.investigate.planner import (
    AttemptRecord,
    InvestigationManifest,
    run_investigation_pipeline,
)
from wavemark.investigate.store import (
    DEFAULT_HISTORY_DB,
    RunHistoryStore,
    load_manifest,
    save_manifest,
)
from wavemark.investigate.validator import GateBResult, GateBStatus, validate_evidence


@dataclass(frozen=True, slots=True)
class InvestigationArtifacts:
    """Paths and manifest produced by ``run_investigation``."""

    manifest: InvestigationManifest
    manifest_path: Path
    html_path: Path


def run_investigation(
    path: str | Path,
    *,
    output_dir: str | Path | None = None,
    db_path: str | Path = DEFAULT_HISTORY_DB,
    datatype: IQDatatype | str | None = None,
    sample_rate_hz: float | None = None,
    center_freq_hz: float | None = None,
    nfft: int = 1024,
    max_samples: int = DEFAULT_MAX_ANALYSIS_SAMPLES,
    remove_dc: bool = False,
    burst_threshold_db: float = 6.0,
    model_path: str | Path | None = None,
) -> InvestigationArtifacts:
    """Run full investigation, write JSON manifest + offline HTML report, and log to SQLite."""
    manifest = run_investigation_pipeline(
        path,
        datatype=datatype,
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
        nfft=nfft,
        max_samples=max_samples,
        remove_dc=remove_dc,
        burst_threshold_db=burst_threshold_db,
        model_path=model_path,
    )

    recording_path = manifest.file_ref.path
    out_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else recording_path.parent
    )
    stem = recording_path.name
    manifest_path = save_manifest(manifest, out_dir / f"{stem}.wavemark.manifest.json")
    html_path = write_html_report(
        manifest,
        out_dir / f"{stem}.wavemark.report.html",
        manifest_path=manifest_path,
    )

    RunHistoryStore(db_path).record_run(manifest, manifest_path)
    return InvestigationArtifacts(
        manifest=manifest,
        manifest_path=manifest_path,
        html_path=html_path,
    )


def rerun_investigation(
    manifest_path: str | Path,
    *,
    db_path: str | Path = DEFAULT_HISTORY_DB,
) -> dict[str, Any]:
    """Replay an investigation from a JSON manifest and verify reproducibility."""
    orig = load_manifest(manifest_path)
    inputs = orig["inputs"]
    orig_file = orig["file"]

    current_ref = create_file_ref(orig_file["path"])
    hash_match = current_ref.sha256 == orig_file["sha256"]

    replayed = run_investigation_pipeline(
        inputs["path"],
        datatype=inputs.get("datatype"),
        sample_rate_hz=inputs.get("sample_rate_hz"),
        center_freq_hz=inputs.get("center_freq_hz"),
        nfft=int(inputs.get("nfft", 1024)),
        max_samples=int(inputs.get("max_samples", DEFAULT_MAX_ANALYSIS_SAMPLES)),
        remove_dc=bool(inputs.get("remove_dc", False)),
        burst_threshold_db=float(inputs.get("burst_threshold_db", 6.0)),
        model_path=inputs.get("model_path"),
    )

    orig_ver = str(orig.get("software_version", ""))
    version_match = orig_ver == replayed.software_version

    reproducible = (
        hash_match
        and replayed.gate_a == orig["gate_a"]
        and replayed.gate_b.status.value == orig["gate_b"]["status"]
    )
    RunHistoryStore(db_path).record_run(replayed, Path(manifest_path).expanduser().resolve())

    return {
        "original_run_id": orig["run_id"],
        "replayed_run_id": replayed.run_id,
        "hash_match": hash_match,
        "version_match": version_match,
        "original_version": orig_ver,
        "replayed_version": replayed.software_version,
        "reproducible": reproducible,
        "original_gate_a": orig["gate_a"],
        "replayed_gate_a": replayed.gate_a,
        "original_gate_b": orig["gate_b"]["status"],
        "replayed_gate_b": replayed.gate_b.status.value,
        "replayed_manifest": replayed.to_dict(),
    }


__all__ = [
    "AttemptRecord",
    "DEFAULT_HISTORY_DB",
    "GateBResult",
    "GateBStatus",
    "InvestigationArtifacts",
    "InvestigationManifest",
    "RunHistoryStore",
    "load_manifest",
    "render_html_report",
    "rerun_investigation",
    "run_investigation",
    "run_investigation_pipeline",
    "save_manifest",
    "validate_evidence",
    "write_html_report",
]
