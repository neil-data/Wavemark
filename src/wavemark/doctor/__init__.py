"""RF Metadata Doctor (Gate A) integrity assessment."""

from __future__ import annotations

from pathlib import Path

from wavemark.doctor.checks import (
    check_sample_rate,
    check_truncation,
    run_streaming_signal_checks,
)
from wavemark.doctor.models import (
    CheckResult,
    CheckStatus,
    DatatypeCandidate,
    DoctorReport,
    GateADecision,
)
from wavemark.doctor.plausibility import (
    check_datatype_alignment,
    score_datatype_plausibility,
)
from wavemark.files import create_file_ref
from wavemark.ingest import IQDatatype, open_recording
from wavemark.ingest.base import DEFAULT_CHUNK_SAMPLES
from wavemark.provenance import Provenance, RecordingMetadata, TaggedValue


def _decide_gate_a(checks: list[CheckResult]) -> GateADecision:
    if any(c.status == CheckStatus.FAIL for c in checks):
        return GateADecision.STOP
    if any(c.status == CheckStatus.WARN for c in checks):
        return GateADecision.WARN
    return GateADecision.PROCEED


def run_doctor(
    path: str | Path,
    *,
    datatype: IQDatatype | str | None = None,
    sample_rate_hz: float | None = None,
    center_freq_hz: float | None = None,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
) -> DoctorReport:
    """Run all Gate A Metadata Doctor checks on an IQ, WAV, or SigMF recording."""
    try:
        reader = open_recording(
            path,
            datatype=datatype,
            sample_rate_hz=sample_rate_hz,
            center_freq_hz=center_freq_hz,
        )
    except ValueError as exc:
        # Raw IQ without explicit datatype: still score datatype plausibility & report Gate A STOP
        file_ref = create_file_ref(path)
        candidates = score_datatype_plausibility(file_ref.path)
        align_status, align_evidence = check_datatype_alignment(None, candidates)
        meta = RecordingMetadata(
            format=TaggedValue("raw-iq", Provenance.INFERRED, source="file-extension"),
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
        )
        sr_check, calibrated = check_sample_rate(meta)
        checks = [
            CheckResult(
                name="format_datatype_plausibility",
                status=CheckStatus(align_status),
                summary=str(exc),
                metrics={"top_candidate": candidates[0].datatype if candidates else None},
                evidence=align_evidence,
            ),
            sr_check,
        ]
        return DoctorReport(
            file_ref=file_ref,
            metadata=meta,
            gate_a=_decide_gate_a(checks),
            frequency_axis_calibrated=calibrated,
            datatype_candidates=candidates,
            checks=checks,
            warnings=[str(exc)],
        )

    info = reader.info
    candidates = score_datatype_plausibility(
        info.file_ref.path,
        data_offset_bytes=info.data_offset_bytes,
    )
    declared_dt = IQDatatype(info.metadata.datatype.value) if info.metadata.datatype else None
    align_status_str, align_evidence = check_datatype_alignment(declared_dt, candidates)
    plausibility_check = CheckResult(
        name="format_datatype_plausibility",
        status=CheckStatus(align_status_str),
        summary=align_evidence[0] if align_evidence else "Datatype plausibility checked.",
        metrics={
            "declared_datatype": declared_dt.value if declared_dt else None,
            "top_candidate": candidates[0].datatype if candidates else None,
        },
        evidence=align_evidence,
    )

    truncation_check = check_truncation(info)
    sr_check, calibrated = check_sample_rate(
        info.metadata, reader=reader, warnings=info.warnings
    )
    sr_hz = info.metadata.sample_rate_hz.value if info.metadata.sample_rate_hz else None
    signal_checks = run_streaming_signal_checks(
        reader,
        sample_rate_hz=sr_hz,
        chunk_samples=chunk_samples,
    )

    checks = [plausibility_check, truncation_check, sr_check, *signal_checks]
    return DoctorReport(
        file_ref=info.file_ref,
        metadata=info.metadata,
        gate_a=_decide_gate_a(checks),
        frequency_axis_calibrated=calibrated,
        datatype_candidates=candidates,
        checks=checks,
        warnings=list(info.warnings),
    )


__all__ = [
    "CheckResult",
    "CheckStatus",
    "DatatypeCandidate",
    "DoctorReport",
    "GateADecision",
    "run_doctor",
]
