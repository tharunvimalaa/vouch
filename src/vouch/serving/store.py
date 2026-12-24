"""SQLite persistence for processed documents and human corrections."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT UNIQUE NOT NULL,
  name TEXT NOT NULL,
  created_at TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('posted', 'review', 'reviewed')),
  score REAL NOT NULL,
  result TEXT NOT NULL,
  statistics TEXT NOT NULL,
  corrected TEXT
);
"""


class Store:
    def __init__(self, directory: Path) -> None:
        self.images = directory / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.path = directory / "vouch.db"
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def add(
        self,
        doc_id: str,
        name: str,
        status: str,
        result: dict[str, Any],
        statistics: dict[str, float],
    ) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO documents (id, name, created_at, status, score, result, statistics)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    doc_id,
                    name,
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    status,
                    result["score"],
                    json.dumps(result),
                    json.dumps(statistics),
                ),
            )

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            **json.loads(row["result"]),
            "id": row["id"],
            "name": row["name"],
            "created_at": row["created_at"],
            "status": row["status"],
            "corrected": json.loads(row["corrected"]) if row["corrected"] else None,
        }

    def get(self, doc_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return self._row(row) if row else None

    def latest(self, limit: int) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM documents ORDER BY seq DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row(r) for r in rows]

    def correct(self, doc_id: str, record: dict[str, list[float]]) -> bool:
        """Store a reviewer's values. Only documents waiting for review can be corrected."""
        with closing(self._connect()) as db, db:
            changed = db.execute(
                "UPDATE documents SET corrected = ?, status = 'reviewed'"
                " WHERE id = ? AND status = 'review'",
                (json.dumps(record), doc_id),
            ).rowcount
        return bool(changed)

    def recent_statistics(self, limit: int) -> dict[str, list[float]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT statistics FROM documents ORDER BY seq DESC LIMIT ?", (limit,)
            ).fetchall()
        out: dict[str, list[float]] = {}
        for row in reversed(rows):
            for key, value in json.loads(row["statistics"]).items():
                out.setdefault(key, []).append(value)
        return out
