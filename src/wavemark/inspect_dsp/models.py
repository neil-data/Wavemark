"""Data models for standardized DSP inspection reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from wavemark.files import ImmutableFileRef
from wavemark.provenance import RecordingMetadata


@dataclass(frozen=True, slots=True)
class Measurement:
    """A single DSP measurement with unit, calibration status, and method."""

    value: Any
    unit: str
    calibrated: bool
    method: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize measurement to JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class InspectReport:
    """Standardized signal inspection report across all DSP stages."""

    file_ref: ImmutableFileRef
    metadata: RecordingMetadata
    signal_integrity: dict[str, Any]
    temporal_analysis: dict[str, Any]
    spectral_analysis: dict[str, Any]
    spectrogram: dict[str, Any]
    bandwidth_analysis: dict[str, Any]
    frequency_analysis: dict[str, Any]
    burst_analysis: dict[str, Any]
    dsp_parameters: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full inspection report to the 9-section schema."""
        return {
            "metadata": {
                "file": self.file_ref.to_dict(),
                "recording": self.metadata.to_dict(),
            },
            "signal_integrity": self.signal_integrity,
            "temporal_analysis": self.temporal_analysis,
            "spectral_analysis": self.spectral_analysis,
            "spectrogram": self.spectrogram,
            "bandwidth_analysis": self.bandwidth_analysis,
            "frequency_analysis": self.frequency_analysis,
            "burst_analysis": self.burst_analysis,
            "dsp_parameters": self.dsp_parameters,
        }
