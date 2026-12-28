"""Where feedback rows go: a local SQLite file, or a list (tests).

One row per chat: `session_hash` is unique and the database decides, so a second rating is refused
after a restart too (`DuplicateFeedback`). The raw session id is never stored: only an HMAC of it."""

import hashlib
import hmac
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol


class DuplicateFeedback(Exception):
    """The chat already has its feedback row."""


@dataclass(frozen=True)
class FeedbackEntry:
    session_hash: str
    outcome: str  # "rated" | "skipped"
    stars: int | None
    comment: str | None  # already scrubbed
    trigger: str  # "thanks" | "close"
    app_version: str


def hash_session(session_id: str, secret: str) -> str:
    return hmac.new(secret.encode(), session_id.encode(), hashlib.sha256).hexdigest()


class FeedbackStore(Protocol):
    def add(self, entry: FeedbackEntry) -> None:
        """Store the row. Raises DuplicateFeedback when the session hash already has one."""
        ...

    def has(self, session_hash: str) -> bool: ...

    def rows(self) -> list[dict]:
        """Every row as a dict (the entry's fields plus created_at), oldest first."""
        ...


def _row(entry: FeedbackEntry, created_at: str) -> dict:
    return {
        "session_hash": entry.session_hash,
        "outcome": entry.outcome,
        "stars": entry.stars,
        "comment": entry.comment,
        "trigger": entry.trigger,
        "app_version": entry.app_version,
        "created_at": created_at,
    }


_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_hash TEXT NOT NULL,
    outcome      TEXT NOT NULL CHECK (outcome IN ('rated', 'skipped')),
    stars        INTEGER CHECK (stars BETWEEN 1 AND 5),
    comment      TEXT,
    trigger      TEXT NOT NULL,
    app_version  TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_feedback_session_hash ON feedback (session_hash);
"""


class SqliteFeedbackStore:
    """A SQLite file, created the first time it is used (so importing the app writes nothing)."""

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._ready = False
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        with self._lock:
            if not self._ready:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with sqlite3.connect(self._path, timeout=5) as conn:
                    conn.executescript(_SCHEMA)
                self._ready = True
        conn = sqlite3.connect(self._path, timeout=5)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, entry: FeedbackEntry) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    "INSERT INTO feedback (session_hash, outcome, stars, comment, trigger,"
                    " app_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        entry.session_hash,
                        entry.outcome,
                        entry.stars,
                        entry.comment,
                        entry.trigger,
                        entry.app_version,
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ),
                )
        except sqlite3.IntegrityError:
            raise DuplicateFeedback from None
        finally:
            conn.close()

    def has(self, session_hash: str) -> bool:
        if not self._path.exists() and not self._ready:
            return False
        conn = self._connect()
        try:
            found = conn.execute(
                "SELECT 1 FROM feedback WHERE session_hash = ? LIMIT 1", (session_hash,)
            ).fetchone()
            return found is not None
        finally:
            conn.close()

    def rows(self) -> list[dict]:
        if not self._path.exists():
            return []
        conn = self._connect()
        try:
            cursor = conn.execute(
                "SELECT session_hash, outcome, stars, comment, trigger, app_version, created_at"
                " FROM feedback ORDER BY id"
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()


class MemoryFeedbackStore:
    """Keeps the rows in a list (tests), with the same one-row-per-chat rule."""

    def __init__(self) -> None:
        self._rows: list[dict] = []

    def add(self, entry: FeedbackEntry) -> None:
        if self.has(entry.session_hash):
            raise DuplicateFeedback
        self._rows.append(_row(entry, datetime.now(timezone.utc).isoformat(timespec="seconds")))

    def has(self, session_hash: str) -> bool:
        return any(row["session_hash"] == session_hash for row in self._rows)

    def rows(self) -> list[dict]:
        return list(self._rows)
