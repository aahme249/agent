from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class MemoryModule:
    def __init__(
        self,
        db_path: str = ":memory:",
        vector_store: Any = None,
    ) -> None:
        self._short_term: dict[str, Any] = {}
        self._vector_store = vector_store
        self._db = sqlite3.connect(db_path)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL,
                role TEXT,
                summary TEXT,
                metadata TEXT
            )"""
        )
        self._db.commit()

    # --- short-term ---

    def set(self, key: str, value: Any) -> None:
        self._short_term[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._short_term.get(key, default)

    def compact(self, max_keys: int = 50) -> None:
        if len(self._short_term) <= max_keys:
            return
        keys = list(self._short_term.keys())
        for k in keys[: len(keys) - max_keys]:
            del self._short_term[k]

    # --- episodic ---

    def store_episode(self, role: str, summary: str, metadata: dict | None = None) -> None:
        self._db.execute(
            "INSERT INTO episodes (ts, role, summary, metadata) VALUES (?,?,?,?)",
            (time.time(), role, summary, json.dumps(metadata or {})),
        )
        self._db.commit()

    def recall_episodes(self, role: str | None = None, limit: int = 10) -> list[dict]:
        if role:
            rows = self._db.execute(
                "SELECT ts,role,summary,metadata FROM episodes WHERE role=? ORDER BY ts DESC LIMIT ?",
                (role, limit),
            ).fetchall()
        else:
            rows = self._db.execute(
                "SELECT ts,role,summary,metadata FROM episodes ORDER BY ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"ts": r[0], "role": r[1], "summary": r[2], "metadata": json.loads(r[3])}
            for r in rows
        ]

    # --- semantic ---

    def flush_to_vector_store(self) -> None:
        if self._vector_store is None:
            return
        episodes = self.recall_episodes(limit=100)
        for ep in episodes:
            doc_id = f"ep_{ep['role']}_{int(ep['ts'])}"
            self._vector_store.upsert(doc_id, ep["summary"], {"role": ep["role"]})
