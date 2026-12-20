"""Data models for RF Metadata Doctor checks and Gate A decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from wavemark.files import ImmutableFileRef
from wavemark.provenance import RecordingMetadata


class CheckStatus(str, Enum):
    """Outcome status for an individual Doctor check."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class GateADecision(str, Enum):
    """Gate A decision: is the recording trustworthy enough to analyse?"""

    PROCEED = "proceed"
    WARN = "warn"
    STOP = "stop"


@dataclass(frozen=True, slots=True)
class DatatypeCandidate:
    """Ranked IQ datatype plausibility candidate with supporting evidence."""

    datatype: str
    score: float
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate to JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Result of a single Metadata Doctor integrity check."""

    name: str
    status: CheckStatus
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize check result to JSON-compatible dictionary."""
        return {
            "name": self.name,
            "status": self.status.value,
            "summary": self.summary,
            "metrics": self.metrics,
            "evidence": self.evidence,
        }


@dataclass(slots=True)
class DoctorReport:
    """Complete Gate A integrity report for a recording."""

    file_ref: ImmutableFileRef
    metadata: RecordingMetadata
    gate_a: GateADecision
    frequency_axis_calibrated: bool
    datatype_candidates: list[DatatypeCandidate] = field(default_factory=list)
    checks: list[CheckResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full Doctor report to JSON-compatible form."""
        return {
            "file": self.file_ref.to_dict(),
            "metadata": self.metadata.to_dict(),
            "gate_a": self.gate_a.value,
            "frequency_axis_calibrated": self.frequency_axis_calibrated,
            "datatype_candidates": [c.to_dict() for c in self.datatype_candidates],
            "checks": [c.to_dict() for c in self.checks],
            "warnings": list(self.warnings),
        }
