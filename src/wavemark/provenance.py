"""Provenance tracking for declared, user-supplied, and inferred metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Provenance(str, Enum):
    """Origin of a metadata value."""

    DECLARED = "declared"
    USER_SUPPLIED = "user-supplied"
    INFERRED = "inferred"


@dataclass(frozen=True, slots=True)
class TaggedValue(Generic[T]):
    """A metadata value paired with its provenance and optional source/note."""

    value: T
    provenance: Provenance
    source: str | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize tagged value to JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "value": self.value,
            "provenance": self.provenance.value,
        }
        if self.source is not None:
            out["source"] = self.source
        if self.note is not None:
            out["note"] = self.note
        return out


@dataclass(slots=True)
class RecordingMetadata:
    """Structured recording metadata with per-field provenance.

    Fields that are not declared or supplied remain ``None`` rather than
    being silently guessed.
    """

    format: TaggedValue[str]
    datatype: TaggedValue[str] | None = None
    sample_rate_hz: TaggedValue[float] | None = None
    center_freq_hz: TaggedValue[float] | None = None
    channels: TaggedValue[int] | None = None
    endianness: TaggedValue[str] | None = None
    extra: dict[str, TaggedValue[Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata and all tagged fields to JSON-compatible form."""
        return {
            "format": self.format.to_dict(),
            "datatype": self.datatype.to_dict() if self.datatype else None,
            "sample_rate_hz": (
                self.sample_rate_hz.to_dict() if self.sample_rate_hz else None
            ),
            "center_freq_hz": (
                self.center_freq_hz.to_dict() if self.center_freq_hz else None
            ),
            "channels": self.channels.to_dict() if self.channels else None,
            "endianness": self.endianness.to_dict() if self.endianness else None,
            "extra": {k: v.to_dict() for k, v in self.extra.items()},
        }
