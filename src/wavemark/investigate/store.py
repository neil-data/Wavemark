"""JSON manifest persistence and SQLite run-history storage."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from wavemark.investigate.planner import InvestigationManifest

DEFAULT_HISTORY_DB = Path.home() / ".wavemark" / "history.db"


def save_manifest(
    manifest: InvestigationManifest | dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Write an investigation manifest to JSON."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.to_dict() if isinstance(manifest, InvestigationManifest) else manifest
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load an investigation manifest from JSON."""
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class RunHistoryStore:
    """Local SQLite store recording investigation runs and manifest paths."""

    def __init__(self, db_path: str | Path = DEFAULT_HISTORY_DB) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        created_at_utc TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        file_sha256 TEXT NOT NULL,
                        gate_a TEXT NOT NULL,
                        gate_b TEXT NOT NULL,
                        manifest_path TEXT NOT NULL,
                        software_version TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()

    def record_run(
        self,
        manifest: InvestigationManifest,
        manifest_path: str | Path,
    ) -> None:
        """Insert or replace a run entry in SQLite history."""
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO runs (
                        run_id, created_at_utc, file_path, file_sha256,
                        gate_a, gate_b, manifest_path, software_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        manifest.run_id,
                        manifest.created_at_utc,
                        str(manifest.file_ref.path),
                        manifest.file_ref.sha256,
                        manifest.gate_a,
                        manifest.gate_b.status.value,
                        str(Path(manifest_path).expanduser().resolve()),
                        manifest.software_version,
                    ),
                )
        finally:
            conn.close()

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent investigation runs ordered newest first."""
        conn = self._connect()
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
