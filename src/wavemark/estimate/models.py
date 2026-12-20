"""Data models for parameter estimation with uncertainty and operating conditions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from wavemark.files import ImmutableFileRef


@dataclass(frozen=True, slots=True)
class ParameterEstimate:
    """Estimated signal parameter with error bar, operating conditions, and validity."""

    value: float | None
    uncertainty: float | None
    unit: str
    calibrated: bool
    method: str
    operating_conditions: dict[str, Any] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    valid: bool = True
    abstention_reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameter estimate to JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class EstimationReport:
    """Collection of parameter estimates and shared operating conditions."""

    file_ref: ImmutableFileRef
    bandwidth: ParameterEstimate
    frequency_offset: ParameterEstimate
    snr: ParameterEstimate
    chirp_rate: ParameterEstimate
    symbol_rate: ParameterEstimate
    operating_conditions: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize estimation report to JSON-compatible dictionary."""
        return {
            "file": self.file_ref.to_dict(),
            "operating_conditions": self.operating_conditions,
            "estimates": {
                "bandwidth": self.bandwidth.to_dict(),
                "frequency_offset": self.frequency_offset.to_dict(),
                "snr": self.snr.to_dict(),
                "chirp_rate": self.chirp_rate.to_dict(),
                "symbol_rate": self.symbol_rate.to_dict(),
            },
        }
