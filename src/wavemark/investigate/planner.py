"""Deterministic investigation state-machine planner."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from wavemark._version import __version__
from wavemark.classify import (
    ClassificationResult,
    SignalFamilyBaseline,
    classify_recording,
)
from wavemark.doctor import DoctorReport, GateADecision, run_doctor
from wavemark.estimate import EstimationReport, run_estimation
from wavemark.files import ImmutableFileRef
from wavemark.ingest import IQDatatype
from wavemark.inspect_dsp import DEFAULT_MAX_ANALYSIS_SAMPLES, InspectReport, run_inspection
from wavemark.investigate.validator import GateBResult, validate_evidence

MANIFEST_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """Single deterministic planner step log entry."""

    step: str
    status: str
    detail: str
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "status": self.status,
            "detail": self.detail,
            "duration_ms": round(self.duration_ms, 3),
        }


@dataclass(slots=True)
class InvestigationManifest:
    """Complete reproducible investigation record."""

    manifest_version: str
    run_id: str
    created_at_utc: str
    software_version: str
    file_ref: ImmutableFileRef
    inputs: dict[str, Any]
    gate_a: str
    gate_b: GateBResult
    doctor: DoctorReport
    inspect: InspectReport | None = None
    estimates: EstimationReport | None = None
    classification: ClassificationResult | None = None
    attempt_log: list[AttemptRecord] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest to JSON-compatible dictionary."""
        return {
            "manifest_version": self.manifest_version,
            "run_id": self.run_id,
            "created_at_utc": self.created_at_utc,
            "software_version": self.software_version,
            "file": self.file_ref.to_dict(),
            "inputs": self.inputs,
            "gate_a": self.gate_a,
            "gate_b": self.gate_b.to_dict(),
            "doctor": self.doctor.to_dict(),
            "inspect": self.inspect.to_dict() if self.inspect else None,
            "estimates": self.estimates.to_dict()["estimates"] if self.estimates else None,
            "classification": self.classification.to_dict() if self.classification else None,
            "attempt_log": [a.to_dict() for a in self.attempt_log],
            "unresolved_questions": list(self.unresolved_questions),
        }


def run_investigation_pipeline(
    path: str | Path,
    *,
    datatype: IQDatatype | str | None = None,
    sample_rate_hz: float | None = None,
    center_freq_hz: float | None = None,
    nfft: int = 1024,
    max_samples: int = DEFAULT_MAX_ANALYSIS_SAMPLES,
    remove_dc: bool = False,
    burst_threshold_db: float = 6.0,
    model_path: str | Path | None = None,
) -> InvestigationManifest:
    """Execute the deterministic Gate A -> Inspect -> Estimate -> Classify -> Gate B pipeline."""
    run_id = uuid.uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).isoformat()
    attempts: list[AttemptRecord] = []

    inputs: dict[str, Any] = {
        "path": str(Path(path).expanduser().resolve()),
        "datatype": datatype.value if isinstance(datatype, IQDatatype) else datatype,
        "sample_rate_hz": sample_rate_hz,
        "center_freq_hz": center_freq_hz,
        "nfft": nfft,
        "max_samples": max_samples,
        "remove_dc": remove_dc,
        "burst_threshold_db": burst_threshold_db,
        "model_path": str(Path(model_path).expanduser().resolve()) if model_path else None,
    }

    # Step 1: Gate A (Metadata Doctor)
    t0 = time.perf_counter()
    doctor_report = run_doctor(
        path,
        datatype=datatype,
        sample_rate_hz=sample_rate_hz,
        center_freq_hz=center_freq_hz,
    )
    attempts.append(
        AttemptRecord(
            step="doctor_gate_a",
            status=doctor_report.gate_a.value,
            detail=f"Completed {len(doctor_report.checks)} integrity check(s).",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
    )

    inspect_report: InspectReport | None = None
    est_report: EstimationReport | None = None
    class_result: ClassificationResult | None = None

    if doctor_report.gate_a == GateADecision.STOP:
        attempts.append(
            AttemptRecord(
                step="inspect_dsp",
                status="skipped",
                detail="Skipped because Gate A returned STOP.",
                duration_ms=0.0,
            )
        )
    else:
        # Step 2: Signal Inspection DSP
        t1 = time.perf_counter()
        inspect_report = run_inspection(
            path,
            datatype=datatype,
            sample_rate_hz=sample_rate_hz,
            center_freq_hz=center_freq_hz,
            nfft=nfft,
            max_samples=max_samples,
            remove_dc=remove_dc,
            burst_threshold_db=burst_threshold_db,
        )
        attempts.append(
            AttemptRecord(
                step="inspect_dsp",
                status="ok",
                detail=f"Analysed {inspect_report.dsp_parameters['analysis_samples_used']} samples.",
                duration_ms=(time.perf_counter() - t1) * 1000.0,
            )
        )

        # Step 3: Parameter Estimation
        t2 = time.perf_counter()
        est_report = run_estimation(
            path,
            datatype=datatype,
            sample_rate_hz=sample_rate_hz,
            center_freq_hz=center_freq_hz,
            nfft=nfft,
            max_samples=max_samples,
            remove_dc=remove_dc,
        )
        valid_count = sum(
            1
            for e in (
                est_report.bandwidth,
                est_report.frequency_offset,
                est_report.snr,
                est_report.chirp_rate,
                est_report.symbol_rate,
            )
            if e.valid
        )
        attempts.append(
            AttemptRecord(
                step="parameter_estimation",
                status="ok" if valid_count > 0 else "abstained",
                detail=f"{valid_count}/5 parameter estimators returned valid values.",
                duration_ms=(time.perf_counter() - t2) * 1000.0,
            )
        )

        # Step 4: Conditional Signal-Family Identification
        t3 = time.perf_counter()
        model = SignalFamilyBaseline.load(model_path) if model_path else None
        class_result = classify_recording(
            path,
            model=model,
            datatype=datatype,
            sample_rate_hz=sample_rate_hz,
            center_freq_hz=center_freq_hz,
        )
        attempts.append(
            AttemptRecord(
                step="signal_family_classification",
                status="abstained" if class_result.abstained else "ok",
                detail=(
                    class_result.abstention_reason
                    if class_result.abstained
                    else f"Predicted {class_result.predicted_family} ({class_result.confidence})."
                ),
                duration_ms=(time.perf_counter() - t3) * 1000.0,
            )
        )

    # Step 5: Gate B Evidence Validation
    t4 = time.perf_counter()
    gate_b = validate_evidence(doctor_report, inspect_report, est_report, class_result)
    attempts.append(
        AttemptRecord(
            step="evidence_validator_gate_b",
            status=gate_b.status.value,
            detail="; ".join(gate_b.reasons),
            duration_ms=(time.perf_counter() - t4) * 1000.0,
        )
    )

    return InvestigationManifest(
        manifest_version=MANIFEST_VERSION,
        run_id=run_id,
        created_at_utc=created_at,
        software_version=__version__,
        file_ref=doctor_report.file_ref,
        inputs=inputs,
        gate_a=doctor_report.gate_a.value,
        gate_b=gate_b,
        doctor=doctor_report,
        inspect=inspect_report,
        estimates=est_report,
        classification=class_result,
        attempt_log=attempts,
        unresolved_questions=list(gate_b.unresolved_questions),
    )
