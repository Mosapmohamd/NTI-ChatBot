"""SQLite Question Bank for NTI interview practice questions.

Design guarantees:
- Primary catalog foundation: Initiatives and Tracks/Specializations extracted directly
  from ``data/chunked/chunks.jsonl`` via ``catalog_extractor.py``, with explicit
  ``entry_type`` classification and ``interview_eligible`` flags.
- Stable initiative IDs and track IDs with enforced ``FOREIGN KEY`` constraints and indexes.
- Dynamic runtime queries: every read opens a fresh short-lived SQLite connection with zero
  in-memory caching of initiatives, tracks, or questions — rows inserted/edited/deleted via
  DB Browser for SQLite or SQL take effect immediately without modifying Python code.
- Idempotent deduplication enforced at the database level via
  ``UNIQUE(track_id, normalized_question)`` combined with ``INSERT OR IGNORE``.
- Parameterized SQL queries only; returns ``status = 'approved'`` by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Literal, Sequence

from app.interview_bank.catalog_extractor import (
    DEFAULT_CHUNKS_PATH,
    EntryType,
    extract_catalog_from_chunks,
)
from app.retrieval.normalize import normalize as _base_normalize

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH: Path = Path(
    os.environ.get("INTERVIEW_BANK_DB_PATH", str(_REPO_ROOT / "data" / "interview_questions.sqlite"))
)

QuestionCategory = Literal[
    "Fundamentals",
    "Technical",
    "Practical",
    "Problem Solving",
    "HR & Behavioral",
]
QuestionDifficulty = Literal["Beginner", "Intermediate", "Advanced"]
QuestionStatus = Literal["pending", "approved", "rejected"]
QuestionLanguage = Literal["en", "ar", "mixed"]

VALID_CATEGORIES: tuple[str, ...] = (
    "Fundamentals",
    "Technical",
    "Practical",
    "Problem Solving",
    "HR & Behavioral",
)
VALID_DIFFICULTIES: tuple[str, ...] = ("Beginner", "Intermediate", "Advanced")
VALID_STATUSES: tuple[str, ...] = ("pending", "approved", "rejected")
VALID_LANGUAGES: tuple[str, ...] = ("en", "ar", "mixed")
VALID_ENTRY_TYPES: tuple[str, ...] = (
    "training_track",
    "diploma_specialization",
    "academy_program",
    "exam_specialization",
)


@dataclass(frozen=True)
class InitiativeRecord:
    """One initiative row read dynamically from SQLite."""

    id: str
    name_en: str
    name_ar: str
    kind: str
    source_url: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrackRecord:
    """One track/specialization row read dynamically from SQLite."""

    id: str
    initiative_id: str
    name: str
    entry_type: str
    interview_eligible: bool
    code: str | None = None
    categories: tuple[str, ...] = ()
    url: str = ""
    aliases: tuple[str, ...] = ()
    source_chunk_id: str = ""


@dataclass(frozen=True)
class QuestionRecord:
    """One interview practice question row read dynamically from SQLite."""

    id: int
    initiative_id: str
    track_id: str
    question: str
    expected_answer: str
    category: str
    difficulty: str
    topic: str
    language: str
    status: str
    source_type: str
    created_at: str
    updated_at: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_question_key(question: str) -> str:
    """Produce a stable normalized deduplication key for a question text."""
    norm = _base_normalize(question or "")
    return re.sub(r"\s+", " ", norm).strip()


def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


_TRACKS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS tracks (
    id TEXT PRIMARY KEY,
    initiative_id TEXT NOT NULL,
    name TEXT NOT NULL,
    entry_type TEXT NOT NULL DEFAULT 'training_track'
        CHECK (entry_type IN ('training_track', 'diploma_specialization', 'academy_program', 'exam_specialization')),
    interview_eligible INTEGER NOT NULL DEFAULT 1 CHECK (interview_eligible IN (0, 1)),
    code TEXT,
    categories TEXT NOT NULL DEFAULT '[]',
    url TEXT NOT NULL DEFAULT '',
    aliases TEXT NOT NULL DEFAULT '[]',
    source_chunk_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(id, initiative_id),
    FOREIGN KEY (initiative_id) REFERENCES initiatives(id) ON DELETE CASCADE
);
"""

_QUESTIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    initiative_id TEXT NOT NULL,
    track_id TEXT NOT NULL,
    question TEXT NOT NULL,
    normalized_question TEXT NOT NULL,
    expected_answer TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('Fundamentals', 'Technical', 'Practical', 'Problem Solving', 'HR & Behavioral')),
    difficulty TEXT NOT NULL CHECK (difficulty IN ('Beginner', 'Intermediate', 'Advanced')),
    topic TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT 'en' CHECK (language IN ('en', 'ar', 'mixed')),
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
    source_type TEXT NOT NULL DEFAULT 'ai_generated_sample',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(track_id, normalized_question),
    FOREIGN KEY (initiative_id) REFERENCES initiatives(id) ON DELETE CASCADE,
    FOREIGN KEY (track_id, initiative_id) REFERENCES tracks(id, initiative_id) ON DELETE CASCADE
);
"""

_INDEXES_AND_TRIGGERS_SQL = """
CREATE INDEX IF NOT EXISTS idx_tracks_initiative ON tracks(initiative_id);
CREATE INDEX IF NOT EXISTS idx_tracks_eligible ON tracks(initiative_id, interview_eligible);
CREATE INDEX IF NOT EXISTS idx_questions_track_status ON questions(track_id, status);
CREATE INDEX IF NOT EXISTS idx_questions_init_status ON questions(initiative_id, status);
CREATE INDEX IF NOT EXISTS idx_questions_cat_diff ON questions(category, difficulty);

CREATE TRIGGER IF NOT EXISTS trg_questions_eligible_insert
BEFORE INSERT ON questions
FOR EACH ROW
WHEN EXISTS (SELECT 1 FROM tracks WHERE id = NEW.track_id AND interview_eligible = 0)
BEGIN
    SELECT RAISE(ABORT, 'Cannot insert interview question for an ineligible track (interview_eligible = 0)');
END;

CREATE TRIGGER IF NOT EXISTS trg_questions_eligible_update
BEFORE UPDATE OF track_id, initiative_id ON questions
FOR EACH ROW
WHEN EXISTS (SELECT 1 FROM tracks WHERE id = NEW.track_id AND interview_eligible = 0)
BEGIN
    SELECT RAISE(ABORT, 'Cannot assign interview question to an ineligible track (interview_eligible = 0)');
END;
"""

_SCHEMA_SQL = (
    """
CREATE TABLE IF NOT EXISTS initiatives (
    id TEXT PRIMARY KEY,
    name_en TEXT NOT NULL,
    name_ar TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'program',
    source_url TEXT NOT NULL DEFAULT '',
    aliases TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""
    + _TRACKS_TABLE_SQL
    + _QUESTIONS_TABLE_SQL
    + _INDEXES_AND_TRIGGERS_SQL
)


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """Safely add additive columns if upgrading an older SQLite file."""
    init_cols = {r["name"] for r in conn.execute("PRAGMA table_info(initiatives)").fetchall()}
    if "aliases" not in init_cols:
        conn.execute("ALTER TABLE initiatives ADD COLUMN aliases TEXT NOT NULL DEFAULT '[]'")

    track_cols = {r["name"] for r in conn.execute("PRAGMA table_info(tracks)").fetchall()}
    if "entry_type" not in track_cols:
        conn.execute("ALTER TABLE tracks ADD COLUMN entry_type TEXT NOT NULL DEFAULT 'training_track'")
    if "interview_eligible" not in track_cols:
        conn.execute("ALTER TABLE tracks ADD COLUMN interview_eligible INTEGER NOT NULL DEFAULT 1")
    if "aliases" not in track_cols:
        conn.execute("ALTER TABLE tracks ADD COLUMN aliases TEXT NOT NULL DEFAULT '[]'")
    if "source_chunk_id" not in track_cols:
        conn.execute("ALTER TABLE tracks ADD COLUMN source_chunk_id TEXT NOT NULL DEFAULT ''")


def _schema_needs_integrity_migration(conn: sqlite3.Connection) -> bool:
    """Return True if ``tracks`` lacks ``UNIQUE(id, initiative_id)`` or ``questions`` lacks the composite FK."""
    tracks_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'tracks'"
    ).fetchone()
    questions_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'questions'"
    ).fetchone()
    tracks_sql = re.sub(r"\s+", " ", str(tracks_row["sql"] if tracks_row else "")).upper()
    questions_sql = re.sub(r"\s+", " ", str(questions_row["sql"] if questions_row else "")).upper()
    has_track_unique = "UNIQUE(ID, INITIATIVE_ID)" in tracks_sql or "UNIQUE (ID, INITIATIVE_ID)" in tracks_sql
    has_composite_fk = "FOREIGN KEY (TRACK_ID, INITIATIVE_ID) REFERENCES TRACKS(ID, INITIATIVE_ID)" in questions_sql
    return not (has_track_unique and has_composite_fk)


def backup_db(db_path: Path | str | None = None, backup_path: Path | str | None = None) -> Path:
    """Create a transactionally consistent SQLite backup copy."""
    src_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not src_path.is_file():
        raise FileNotFoundError(f"Database file not found for backup: {src_path}")
    if backup_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dst_path = src_path.parent / "backups" / f"{src_path.stem}_backup_{stamp}{src_path.suffix}"
    else:
        dst_path = Path(backup_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(src_path)) as src, sqlite3.connect(str(dst_path)) as dst:
        src.backup(dst)
    return dst_path


def migrate_integrity_constraints(db_path: Path | str | None = None) -> bool:
    """Idempotently migrate ``tracks`` and ``questions`` to enforce composite FK & eligibility triggers.

    Preserves all existing rows and IDs. Returns ``True`` if a table rebuild was performed,
    or ``False`` if the database already had the required constraints.
    """
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(_SCHEMA_SQL)
        _ensure_columns(conn)

        if not _schema_needs_integrity_migration(conn):
            conn.executescript(_INDEXES_AND_TRIGGERS_SQL)
            violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
            if violations:
                raise RuntimeError(f"Foreign key check failed: {[tuple(v) for v in violations]}")
            return False

        # Safe SQLite table rebuild preserving all valid records and primary-key IDs.
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(_TRACKS_TABLE_SQL.replace("CREATE TABLE IF NOT EXISTS tracks", "CREATE TABLE tracks_new"))
            conn.execute(
                """
                INSERT INTO tracks_new (
                    id, initiative_id, name, entry_type, interview_eligible,
                    code, categories, url, aliases, source_chunk_id, created_at, updated_at
                )
                SELECT
                    id, initiative_id, name, entry_type, interview_eligible,
                    code, categories, url, aliases, source_chunk_id, created_at, updated_at
                FROM tracks
                """
            )
            conn.execute(_QUESTIONS_TABLE_SQL.replace("CREATE TABLE IF NOT EXISTS questions", "CREATE TABLE questions_new"))
            conn.execute(
                """
                INSERT INTO questions_new (
                    id, initiative_id, track_id, question, normalized_question, expected_answer,
                    category, difficulty, topic, language, status, source_type, created_at, updated_at
                )
                SELECT
                    id, initiative_id, track_id, question, normalized_question, expected_answer,
                    category, difficulty, topic, language, status, source_type, created_at, updated_at
                FROM questions
                """
            )
            conn.execute("DROP TABLE questions")
            conn.execute("DROP TABLE tracks")
            conn.execute("ALTER TABLE tracks_new RENAME TO tracks")
            conn.execute("ALTER TABLE questions_new RENAME TO questions")
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON;")

        conn.executescript(_INDEXES_AND_TRIGGERS_SQL)
        violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if violations:
            raise RuntimeError(f"Foreign key check failed after migration: {[tuple(v) for v in violations]}")
        return True
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> Path:
    """Create (or safely migrate) the SQLite schema, indexes, composite FKs, and triggers."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    migrate_integrity_constraints(path)
    return path


def sync_catalog_to_db(
    db_path: Path | str | None = None,
    *,
    chunks_path: Path | str | None = None,
) -> tuple[int, int]:
    """Upsert all Initiatives & classified Tracks extracted directly from ``chunks.jsonl``.

    Never deletes or overwrites existing questions or manual alias edits.
    Returns ``(initiatives_count, tracks_count)``.
    """
    path = init_db(db_path)
    initiatives, tracks = extract_catalog_from_chunks(chunks_path or DEFAULT_CHUNKS_PATH)
    now = _utc_now_iso()

    with _connect(path) as conn:
        for init in initiatives:
            conn.execute(
                """
                INSERT INTO initiatives (id, name_en, name_ar, kind, source_url, aliases, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name_en = excluded.name_en,
                    name_ar = excluded.name_ar,
                    kind = excluded.kind,
                    source_url = excluded.source_url,
                    updated_at = excluded.updated_at
                """,
                (
                    init.id,
                    init.name_en,
                    init.name_ar,
                    init.kind,
                    init.source_url,
                    json.dumps(list(init.aliases), ensure_ascii=False),
                    now,
                    now,
                ),
            )
        for tr in tracks:
            conn.execute(
                """
                INSERT INTO tracks (
                    id, initiative_id, name, entry_type, interview_eligible,
                    code, categories, url, aliases, source_chunk_id, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    initiative_id = excluded.initiative_id,
                    name = excluded.name,
                    entry_type = excluded.entry_type,
                    interview_eligible = excluded.interview_eligible,
                    code = excluded.code,
                    categories = excluded.categories,
                    url = excluded.url,
                    source_chunk_id = excluded.source_chunk_id,
                    updated_at = excluded.updated_at
                """,
                (
                    tr.id,
                    tr.initiative_id,
                    tr.name,
                    tr.entry_type,
                    1 if tr.interview_eligible else 0,
                    tr.code,
                    json.dumps(list(tr.categories), ensure_ascii=False),
                    tr.url,
                    "[]",
                    tr.source_chunk_id,
                    now,
                    now,
                ),
            )
        conn.commit()
    return len(initiatives), len(tracks)


def _parse_json_list(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return tuple(str(x).strip() for x in parsed if str(x).strip())
    except Exception:
        pass
    return ()


def list_initiatives_from_db(db_path: Path | str | None = None) -> list[InitiativeRecord]:
    """Dynamically read all initiatives from SQLite (zero caching)."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        return []
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT id, name_en, name_ar, kind, source_url, aliases FROM initiatives ORDER BY id ASC"
        ).fetchall()
    return [
        InitiativeRecord(
            id=str(r["id"]),
            name_en=str(r["name_en"]),
            name_ar=str(r["name_ar"]),
            kind=str(r["kind"]),
            source_url=str(r["source_url"] or ""),
            aliases=_parse_json_list(r["aliases"]),
        )
        for r in rows
    ]


def list_tracks_from_db(
    db_path: Path | str | None = None,
    *,
    eligible_only: bool = True,
    initiative_id: str | None = None,
) -> list[TrackRecord]:
    """Dynamically read tracks/specializations from SQLite (zero caching)."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        return []
    clauses: list[str] = []
    params: list[object] = []
    if eligible_only:
        clauses.append("interview_eligible = 1")
    if initiative_id:
        clauses.append("initiative_id = ?")
        params.append(initiative_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT id, initiative_id, name, entry_type, interview_eligible,
               code, categories, url, aliases, source_chunk_id
        FROM tracks
        {where}
        ORDER BY initiative_id ASC, name ASC
    """
    with _connect(path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [
        TrackRecord(
            id=str(r["id"]),
            initiative_id=str(r["initiative_id"]),
            name=str(r["name"]),
            entry_type=str(r["entry_type"]),
            interview_eligible=bool(r["interview_eligible"]),
            code=str(r["code"]) if r["code"] else None,
            categories=_parse_json_list(r["categories"]),
            url=str(r["url"] or ""),
            aliases=_parse_json_list(r["aliases"]),
            source_chunk_id=str(r["source_chunk_id"] or ""),
        )
        for r in rows
    ]


def insert_question(
    *,
    initiative_id: str,
    track_id: str,
    question: str,
    expected_answer: str,
    category: str,
    difficulty: str,
    topic: str = "",
    language: str = "en",
    status: str = "pending",
    source_type: str = "ai_generated_sample",
    db_path: Path | str | None = None,
) -> bool:
    """Idempotently insert one question using ``INSERT OR IGNORE`` on ``(track_id, normalized_question)``."""
    if category not in VALID_CATEGORIES:
        raise ValueError(f"Invalid category {category!r}; expected one of {VALID_CATEGORIES}")
    if difficulty not in VALID_DIFFICULTIES:
        raise ValueError(f"Invalid difficulty {difficulty!r}; expected one of {VALID_DIFFICULTIES}")
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status {status!r}; expected one of {VALID_STATUSES}")
    if language not in VALID_LANGUAGES:
        raise ValueError(f"Invalid language {language!r}; expected one of {VALID_LANGUAGES}")

    q_clean = (question or "").strip()
    a_clean = (expected_answer or "").strip()
    if not q_clean or not a_clean:
        raise ValueError("question and expected_answer must be non-empty")

    norm_q = normalize_question_key(q_clean)
    now = _utc_now_iso()

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO questions (
                initiative_id, track_id, question, normalized_question, expected_answer,
                category, difficulty, topic, language, status, source_type, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                initiative_id,
                track_id,
                q_clean,
                norm_q,
                a_clean,
                category,
                difficulty,
                (topic or "").strip(),
                language,
                status,
                (source_type or "ai_generated_sample").strip(),
                now,
                now,
            ),
        )
        conn.commit()
        return cur.rowcount == 1


def query_approved_questions(
    *,
    track_id: str,
    initiative_id: str | None = None,
    category: str | None = None,
    difficulty: str | None = None,
    language: str | None = None,
    statuses: Sequence[str] = ("approved",),
    exclude_ids: Sequence[int] | None = None,
    limit: int | None = None,
    db_path: Path | str | None = None,
) -> list[QuestionRecord]:
    """Dynamically fetch questions directly from SQLite using parameterized SQL (no caching)."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        return []

    clauses = ["track_id = ?"]
    params: list[object] = [track_id]

    if initiative_id:
        clauses.append("initiative_id = ?")
        params.append(initiative_id)

    valid_statuses = [s for s in statuses if s in VALID_STATUSES] or ["approved"]
    placeholders = ", ".join("?" for _ in valid_statuses)
    clauses.append(f"status IN ({placeholders})")
    params.extend(valid_statuses)

    if category and category in VALID_CATEGORIES:
        clauses.append("category = ?")
        params.append(category)

    if difficulty and difficulty in VALID_DIFFICULTIES:
        clauses.append("difficulty = ?")
        params.append(difficulty)

    if language and language in VALID_LANGUAGES:
        clauses.append("language = ?")
        params.append(language)

    clean_excluded = [int(qid) for qid in (exclude_ids or ()) if qid is not None]
    if clean_excluded:
        ex_placeholders = ", ".join("?" for _ in clean_excluded)
        clauses.append(f"id NOT IN ({ex_placeholders})")
        params.extend(clean_excluded)

    sql = f"""
        SELECT
            id, initiative_id, track_id, question, expected_answer,
            category, difficulty, topic, language, status, source_type,
            created_at, updated_at
        FROM questions
        WHERE {' AND '.join(clauses)}
        ORDER BY
            CASE difficulty WHEN 'Beginner' THEN 1 WHEN 'Intermediate' THEN 2 ELSE 3 END,
            id ASC
    """
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params.append(int(limit))

    with _connect(path) as conn:
        rows = conn.execute(sql, params).fetchall()

    return [
        QuestionRecord(
            id=int(r["id"]),
            initiative_id=str(r["initiative_id"]),
            track_id=str(r["track_id"]),
            question=str(r["question"]),
            expected_answer=str(r["expected_answer"]),
            category=str(r["category"]),
            difficulty=str(r["difficulty"]),
            topic=str(r["topic"] or ""),
            language=str(r["language"]),
            status=str(r["status"]),
            source_type=str(r["source_type"]),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )
        for r in rows
    ]
