"""Dataset catalogue schema and persistence for real public RF recordings."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from wavemark.files import create_file_ref

EXCLUDED_SOURCES: tuple[str, ...] = (
    "radioml",
    "torchsig",
    "oracle_dataset_2",
    "synthetic",
    "simulated",
)


@dataclass(slots=True)
class CatalogueEntry:
    """Metadata and provenance record for one real public recording."""

    entry_id: str
    source: str
    licence: str
    dataset_version: str
    file_path: str
    file_sha256: str
    sample_format: str
    sample_rate_hz: float | None = None
    center_freq_hz: float | None = None
    hardware: str | None = None
    family: str | None = None
    labels: dict[str, Any] = field(default_factory=dict)
    verification_status: str = "pending"  # verified | pending | excluded
    known_issues: list[str] = field(default_factory=list)
    session_id: str = "default"
    receiver_id: str = "default"
    benchmark_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CatalogueEntry:
        return cls(**data)


class DatasetCatalogue:
    """JSON-backed catalogue of verified real public RF recordings."""

    def __init__(self, entries: list[CatalogueEntry] | None = None) -> None:
        self.entries: list[CatalogueEntry] = list(entries or [])

    def add_entry(
        self,
        entry: CatalogueEntry,
        *,
        verify_file_hash: bool = True,
    ) -> CatalogueEntry:
        """Validate source rules, optionally compute SHA-256, and add entry."""
        src_lower = f"{entry.source} {entry.dataset_version}".lower()
        for blocked in EXCLUDED_SOURCES:
            if blocked in src_lower:
                raise ValueError(
                    f"Source '{entry.source}' matches permanently excluded source '{blocked}'."
                )

        if verify_file_hash:
            ref = create_file_ref(entry.file_path)
            entry.file_path = str(ref.path)
            entry.file_sha256 = ref.sha256

        self.entries.append(entry)
        return entry

    def filter(
        self,
        *,
        family: str | None = None,
        verified_only: bool = True,
    ) -> list[CatalogueEntry]:
        """Return matching entries filtered by verification status and family."""
        out: list[CatalogueEntry] = []
        for e in self.entries:
            if verified_only and e.verification_status != "verified":
                continue
            if family is not None and e.family != family:
                continue
            out.append(e)
        return out

    def save(self, path: str | Path) -> Path:
        """Save catalogue to JSON."""
        out = Path(path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"entries": [e.to_dict() for e in self.entries]}
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> DatasetCatalogue:
        """Load catalogue from JSON."""
        data = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
        return cls([CatalogueEntry.from_dict(item) for item in data.get("entries", [])])
