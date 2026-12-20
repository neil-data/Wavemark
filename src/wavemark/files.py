"""Immutable file reference and chunked SHA-256 hashing utilities."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MiB


@dataclass(frozen=True, slots=True)
class ImmutableFileRef:
    """Read-only reference to a raw recording or manifest file."""

    path: Path
    size_bytes: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the reference to JSON-compatible dictionary form."""
        data = asdict(self)
        data["path"] = str(self.path)
        return data


def hash_file(path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Compute SHA-256 hex digest using read-only chunked streaming."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def create_file_ref(
    file_path: str | Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> ImmutableFileRef:
    """Validate an existing file and return an immutable path + SHA-256 reference."""
    resolved = Path(file_path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"File not found: {resolved}")
    if not resolved.is_file():
        raise IsADirectoryError(f"Expected a regular file, got: {resolved}")

    return ImmutableFileRef(
        path=resolved,
        size_bytes=resolved.stat().st_size,
        sha256=hash_file(resolved, chunk_size=chunk_size),
    )
