"""Gate B evidence validator and abstention logic."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from wavemark.classify import ClassificationResult
from wavemark.doctor import DoctorReport, GateADecision
from wavemark.estimate import EstimationReport
from wavemark.inspect_dsp import InspectReport


class GateBStatus(str, Enum):
    """Gate B decision: is the investigation claim supported by evidence?"""

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class GateBResult:
    """Structured Gate B validation outcome."""

    status: GateBStatus
    supported_claims: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize Gate B result to JSON-compatible dictionary."""
        data = asdict(self)
        data["status"] = self.status.value
        return data


def validate_evidence(
    doctor_report: DoctorReport,
    inspect_report: InspectReport | None,
    est_report: EstimationReport | None,
    class_result: ClassificationResult | None,
) -> GateBResult:
    """Evaluate Gate A, DSP, estimation, and classification evidence."""
    supported: list[str] = []
    unresolved: list[str] = []
    reasons: list[str] = []

    if doctor_report.gate_a == GateADecision.STOP:
        reasons.append("Gate A stopped: file failed integrity or format checks.")
        unresolved.append("Resolve Gate A failures before downstream DSP claims.")
        return GateBResult(
            status=GateBStatus.REJECTED,
            supported_claims=supported,
            unresolved_questions=unresolved,
            reasons=reasons,
        )

    if not doctor_report.frequency_axis_calibrated:
        unresolved.append("Sample rate is unknown; frequency and rate axes are uncalibrated.")

    if inspect_report is not None and inspect_report.spectral_analysis.get("available"):
        peak = inspect_report.spectral_analysis["peak_frequency"]
        supported.append(
            f"Spectral peak at {peak['value']} {peak['unit']} (calibrated={peak['calibrated']})."
        )

    if est_report is not None:
        for name, est in (
            ("bandwidth", est_report.bandwidth),
            ("frequency_offset", est_report.frequency_offset),
            ("snr", est_report.snr),
            ("chirp_rate", est_report.chirp_rate),
            ("symbol_rate", est_report.symbol_rate),
        ):
            if est.valid and est.value is not None:
                supported.append(
                    f"{name}: {est.value} +/- {est.uncertainty} {est.unit} ({est.method})."
                )
            elif est.abstention_reason:
                unresolved.append(f"{name} abstained: {est.abstention_reason}")

    if class_result is not None:
        if not class_result.abstained and class_result.predicted_family is not None:
            supported.append(
                f"Signal family '{class_result.predicted_family}' "
                f"(confidence={class_result.confidence})."
            )
        elif class_result.abstention_reason:
            unresolved.append(f"Classification abstained: {class_result.abstention_reason}")

    if not supported:
        reasons.append("No quantitative claims met acceptance criteria.")
        return GateBResult(
            status=GateBStatus.UNRESOLVED,
            supported_claims=supported,
            unresolved_questions=unresolved,
            reasons=reasons,
        )

    if not doctor_report.frequency_axis_calibrated:
        reasons.append("Partial evidence: signal metrics computed on uncalibrated axis.")
        return GateBResult(
            status=GateBStatus.UNRESOLVED,
            supported_claims=supported,
            unresolved_questions=unresolved,
            reasons=reasons,
        )

    reasons.append("Gate A passed/warned and calibrated DSP/estimation evidence is consistent.")
    return GateBResult(
        status=GateBStatus.ACCEPTED,
        supported_claims=supported,
        unresolved_questions=unresolved,
        reasons=reasons,
    )
