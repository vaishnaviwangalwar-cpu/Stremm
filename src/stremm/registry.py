"""Registry and provenance store (REG-1 to REG-3).

An append-only SQLite log of events plus a content-hashed artefact store for model
snapshots. Database triggers reject UPDATE and DELETE, so history cannot be rewritten
through this interface or by accident through SQL.

Artefacts are pickled. Only load artefacts from a registry directory you trust.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

EVENT_TYPES = frozenset(
    {
        "run_started",
        "model_registered",
        "window_scored",
        "trigger",
        "job_started",
        "job_aborted",
        "candidate_discarded",
        "validation",
        "promotion",
        "rejection",
        "rollback",
        "control_action",
    }
)

_SAFE_VERSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_version(version: str) -> str:
    if not version or version in (".", "..") or not _SAFE_VERSION_RE.match(version):
        raise ValueError(f"invalid artefact version: {version!r}")
    return version


_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    type TEXT NOT NULL,
    champion_version TEXT,
    candidate_version TEXT,
    config_hash TEXT,
    seed INTEGER,
    payload TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'registry is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'registry is append-only'); END;
"""


class Registry:
    def __init__(
        self,
        path: str | Path = ":memory:",
        config_hash: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.path = str(path)
        self.config_hash = config_hash
        self.seed = seed
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.executescript(_SCHEMA)
            self._db.commit()

    def record(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        champion_version: str | None = None,
        candidate_version: str | None = None,
    ) -> int:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {event_type!r}")
        body = json.dumps(payload or {}, sort_keys=True, default=_jsonable)
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO events (ts, type, champion_version, candidate_version,"
                " config_hash, seed, payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    time.time(),
                    event_type,
                    champion_version,
                    candidate_version,
                    self.config_hash,
                    self.seed,
                    body,
                ),
            )
            self._db.commit()
            return int(cur.lastrowid or 0)

    def count(self, event_type: str | None = None) -> int:
        sql, args = "SELECT COUNT(*) FROM events", ()
        if event_type is not None:
            sql, args = sql + " WHERE type = ?", (event_type,)
        with self._lock:
            return int(self._db.execute(sql, args).fetchone()[0])

    def events(self, event_type: str | None = None) -> Iterator[dict[str, Any]]:
        sql, args = "SELECT * FROM events", ()
        if event_type is not None:
            sql, args = sql + " WHERE type = ?", (event_type,)
        with self._lock:
            rows = self._db.execute(sql + " ORDER BY id", args).fetchall()
        for row in rows:
            rec = dict(row)
            rec["payload"] = json.loads(rec["payload"])
            yield rec

    def export_jsonl(self, fp: TextIO) -> int:
        n = 0
        for rec in self.events():
            fp.write(json.dumps(rec, sort_keys=True) + "\n")
            n += 1
        return n

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> Registry:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class ArtifactStore:
    """Content-hashed model snapshots, recorded in the registry as ``model_registered``."""

    def __init__(self, directory: str | Path, registry: Registry) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.registry = registry

    def _safe_path(self, filename: str) -> Path:
        root = self.directory.resolve()
        path = (root / filename).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"artefact path escapes store directory: {filename!r}")
        return path

    def save(self, version: str, model: Any, extra: dict[str, Any] | None = None) -> str:
        _validate_version(version)
        blob = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
        digest = hashlib.sha256(blob).hexdigest()
        path = self._safe_path(f"{version}-{digest[:12]}.pkl")
        path.write_bytes(blob)
        payload = {"sha256": digest, "path": str(path), **(extra or {})}
        self.registry.record("model_registered", payload, champion_version=version)
        return digest

    def load(self, version: str) -> Any:
        _validate_version(version)
        events = [
            e
            for e in self.registry.events("model_registered")
            if e["champion_version"] == version and "sha256" in e["payload"]
        ]
        if not events:
            raise FileNotFoundError(f"no registered artefact for version {version!r}")
        latest = events[-1]["payload"]
        recorded = str(latest["sha256"])
        expected_name = f"{version}-{recorded[:12]}.pkl"
        path = self._safe_path(expected_name)
        if not path.exists() and "path" in latest:
            fallback = self._safe_path(Path(str(latest["path"])).name)
            if fallback.exists():
                path = fallback
        if not path.exists():
            raise FileNotFoundError(f"no artefact file for version {version!r}")
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != recorded:
            raise ValueError(f"artefact for {version!r} fails its recorded hash")
        return pickle.loads(blob)  # noqa: S301 - trusted registry directory only


def _jsonable(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return str(value)
