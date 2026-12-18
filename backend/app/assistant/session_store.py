"""Temporary per-session SQLite lifecycle registry, LangGraph SqliteSaver, and TTL cleanup.

SQLite is used ONLY for temporary persistence while a chat session is active:
- Explicit termination (Close / Reset / pagehide) immediately marks the session terminated
  and deletes its LangGraph checkpoint data via ``SqliteSaver.delete_thread()``.
- Abandoned sessions expire after ``SESSION_TTL_MINUTES`` and are automatically purged by
  the periodic cleanup loop.
- Expired or terminated ``session_id`` values are rejected and can never be restored or
  silently recreated.

Concurrency note:
- In-process per-session ``RLock`` serializes concurrent chat requests, terminations, and
  TTL cleanups within a single Uvicorn worker. Multi-worker deployments require an external
  distributed lock or shared store.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Literal

from langgraph.checkpoint.sqlite import SqliteSaver

from app import config

logger = logging.getLogger(__name__)

SessionStatus = Literal["active", "terminated", "expired"]


class SessionLifecycleError(RuntimeError):
    """Base error raised when a session cannot be accessed."""


class SessionTerminatedError(SessionLifecycleError):
    """Raised when a request attempts to use an explicitly terminated session."""


class SessionExpiredError(SessionLifecycleError):
    """Raised when a request attempts to use an expired session."""


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    created_at: float
    last_activity: float
    expires_at: float
    status: SessionStatus


class SessionStore:
    """Manages temporary SQLite session checkpoints, active-session registry, and TTL cleanup."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        ttl_minutes: float | None = None,
        cleanup_interval_minutes: float | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        raw_path = db_path if db_path is not None else config.SESSION_MEMORY_DB_PATH
        self.db_path = Path(raw_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.ttl_seconds: float = max(
            1.0,
            float(config.SESSION_TTL_MINUTES if ttl_minutes is None else ttl_minutes) * 60.0,
        )
        self.cleanup_interval_seconds: float = max(
            1.0,
            float(
                config.SESSION_CLEANUP_INTERVAL_MINUTES
                if cleanup_interval_minutes is None
                else cleanup_interval_minutes
            )
            * 60.0,
        )
        self._clock = clock

        # Single shared connection serialized by _db_lock + per-session locks for thread safety.
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")

        self._db_lock = threading.RLock()
        self._locks_guard = threading.Lock()
        self._session_locks: dict[str, threading.RLock] = {}

        raw_saver = SqliteSaver(self._conn)
        if hasattr(raw_saver, "with_allowlist"):
            self.checkpointer = raw_saver.with_allowlist(
                [
                    ("app.contract", "ChatResponse"),
                    ("app.contract", "Citation"),
                    ("app.contract", "ProgramCard"),
                    ("app.contract", "ClarificationOption"),
                ]
            )
        else:
            self.checkpointer = raw_saver
        self.checkpointer.setup()
        self._setup_registry_table()

        self._cleanup_stop = threading.Event()
        self._cleanup_thread: threading.Thread | None = None
        self._closed = False

    def _setup_registry_table(self) -> None:
        with self._db_lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS active_sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    last_activity REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_active_sessions_status_exp "
                "ON active_sessions (status, expires_at)"
            )
            self._conn.commit()

    def _get_session_lock(self, session_id: str) -> threading.RLock:
        with self._locks_guard:
            lock = self._session_locks.get(session_id)
            if lock is None:
                lock = threading.RLock()
                self._session_locks[session_id] = lock
            return lock

    @contextmanager
    def session_lock(self, session_id: str):
        """Serialize all operations (chat, termination, cleanup) for a single session_id."""
        lock = self._get_session_lock(session_id)
        with lock:
            yield

    @staticmethod
    def thread_id_for(session_id: str) -> str:
        """Stable 1-to-1 deterministic mapping from session_id to LangGraph thread_id."""
        return session_id

    def get_record(self, session_id: str) -> SessionRecord | None:
        with self._db_lock:
            row = self._conn.execute(
                "SELECT session_id, created_at, last_activity, expires_at, status "
                "FROM active_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return SessionRecord(
            session_id=row[0],
            created_at=float(row[1]),
            last_activity=float(row[2]),
            expires_at=float(row[3]),
            status=row[4],
        )

    def ensure_active_session(self, session_id: str) -> SessionRecord:
        """Validate an active session or register a brand-new session_id.

        Raises ``SessionTerminatedError`` or ``SessionExpiredError`` if the session was
        previously terminated or has passed its TTL expiration. Never recreates an ended session.
        """
        now = self._clock()
        with self.session_lock(session_id):
            rec = self.get_record(session_id)
            if rec is None:
                expires = now + self.ttl_seconds
                with self._db_lock:
                    self._conn.execute(
                        "INSERT INTO active_sessions (session_id, created_at, last_activity, expires_at, status) "
                        "VALUES (?, ?, ?, ?, 'active')",
                        (session_id, now, now, expires),
                    )
                    self._conn.commit()
                return SessionRecord(session_id, now, now, expires, "active")

            if rec.status == "terminated":
                raise SessionTerminatedError(
                    "This chat session has been terminated. Please start a new session."
                )

            if rec.status == "expired" or rec.expires_at <= now:
                self._purge_thread_locked(session_id, new_status="expired")
                raise SessionExpiredError(
                    "This chat session has expired. Please start a new session."
                )

            return rec

    def refresh_activity(self, session_id: str) -> bool:
        """Refresh last_activity and expires_at ONLY if the session is still active.

        Returns False (and purges any late checkpoint) if the session was terminated/expired
        concurrently so a late request can never resurrect an ended session.
        """
        now = self._clock()
        with self.session_lock(session_id):
            rec = self.get_record(session_id)
            if rec is None or rec.status != "active":
                self._delete_checkpoint_locked(session_id)
                return False
            expires = now + self.ttl_seconds
            with self._db_lock:
                self._conn.execute(
                    "UPDATE active_sessions SET last_activity = ?, expires_at = ? "
                    "WHERE session_id = ? AND status = 'active'",
                    (now, expires, session_id),
                )
                self._conn.commit()
            return True

    def terminate_session(self, session_id: str) -> dict[str, object]:
        """Idempotently terminate one session and delete its LangGraph checkpoint data."""
        now = self._clock()
        with self.session_lock(session_id):
            rec = self.get_record(session_id)
            existed = rec is not None
            self._purge_thread_locked(session_id, new_status="terminated", now=now)
        logger.info("Terminated session (existed=%s)", existed)
        return {
            "session_id": session_id,
            "status": "terminated",
            "existed": existed,
        }

    def _delete_checkpoint_locked(self, session_id: str) -> None:
        thread_id = self.thread_id_for(session_id)
        with self._db_lock:
            self.checkpointer.delete_thread(thread_id)
            self._conn.commit()

    def _purge_thread_locked(
        self,
        session_id: str,
        *,
        new_status: Literal["terminated", "expired"],
        now: float | None = None,
    ) -> None:
        ts = self._clock() if now is None else now
        with self._db_lock:
            self.checkpointer.delete_thread(self.thread_id_for(session_id))
            rec = self.get_record(session_id)
            if rec is None:
                # Insert tombstone so a late request with this session_id cannot recreate it.
                self._conn.execute(
                    "INSERT INTO active_sessions (session_id, created_at, last_activity, expires_at, status) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (session_id, ts, ts, ts, new_status),
                )
            else:
                self._conn.execute(
                    "UPDATE active_sessions SET status = ?, expires_at = ? WHERE session_id = ?",
                    (new_status, min(rec.expires_at, ts), session_id),
                )
            self._conn.commit()

    def cleanup_expired_sessions(self) -> int:
        """Find all expired sessions, mark them expired, and delete their checkpoints."""
        if self._closed:
            return 0
        now = self._clock()
        with self._db_lock:
            rows = self._conn.execute(
                "SELECT session_id FROM active_sessions WHERE status = 'active' AND expires_at <= ?",
                (now,),
            ).fetchall()

        cleaned = 0
        for (sid,) in rows:
            with self.session_lock(sid):
                rec = self.get_record(sid)
                if rec is not None and rec.status == "active" and rec.expires_at <= self._clock():
                    self._purge_thread_locked(sid, new_status="expired")
                    cleaned += 1

        if cleaned:
            logger.info("Session TTL cleanup purged %d expired session(s).", cleaned)
        return cleaned

    def has_checkpoint(self, session_id: str) -> bool:
        """Return True if any LangGraph checkpoint rows currently exist for session_id."""
        thread_id = self.thread_id_for(session_id)
        with self._db_lock:
            row = self._conn.execute(
                "SELECT 1 FROM checkpoints WHERE thread_id = ? LIMIT 1",
                (thread_id,),
            ).fetchone()
        return row is not None

    def start_cleanup_loop(self) -> None:
        """Start the single background TTL cleanup thread if not already running."""
        if self._cleanup_thread is not None and self._cleanup_thread.is_alive():
            return
        self._cleanup_stop.clear()

        def _loop() -> None:
            while not self._cleanup_stop.wait(self.cleanup_interval_seconds):
                try:
                    self.cleanup_expired_sessions()
                except Exception:
                    logger.exception("Error during periodic session TTL cleanup.")

        self._cleanup_thread = threading.Thread(
            target=_loop,
            name="nti-session-ttl-cleanup",
            daemon=True,
        )
        self._cleanup_thread.start()

    def stop_cleanup_loop(self) -> None:
        """Stop the background TTL cleanup thread cleanly."""
        self._cleanup_stop.set()
        if self._cleanup_thread is not None and self._cleanup_thread.is_alive():
            self._cleanup_thread.join(timeout=2.0)
        self._cleanup_thread = None

    def close(self) -> None:
        """Stop cleanup loop and close SQLite connection."""
        self.stop_cleanup_loop()
        if not self._closed:
            self._closed = True
            with self._db_lock:
                self._conn.close()
