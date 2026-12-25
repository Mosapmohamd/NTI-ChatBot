"""Dedicated SQLite historical store for verified interview experiences and source metadata.

Reuses the repository's existing stdlib ``sqlite3`` WAL pattern (matching ``session_store.py``)
but uses a completely separate database file so ephemeral session memory and Qdrant are untouched.

Design guarantees:
- Normalizes source metadata into a shared ``sources`` table so multiple questions from one
  post share a single source record without duplicating metadata.
- Preserves multiple independent sources per question via ``experience_sources``.
- Never overwrites a stronger verified record with a weaker snippet-only record.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
import threading

from app.interview_search.models import (
    EvidenceLevel,
    InterviewType,
    SourceAttribution,
    StoredExperienceRecord,
    VerificationStatus,
)
from app.interview_search.url_utils import normalize_url

_EVIDENCE_RANK: dict[str, int] = {
    "exact_program_evidence": 4,
    "program_related_evidence": 3,
    "nti_related_evidence": 2,
    "general_practice_question": 1,
}

_VERIFICATION_RANK: dict[str, int] = {
    "verified": 4,
    "partially_verified": 3,
    "snippet_only": 2,
    "unverified": 1,
    "rejected": 0,
}


class InterviewExperienceStore:
    """Thread-safe SQLite store for historical interview experiences and source attributions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    source_id TEXT PRIMARY KEY,
                    source_url TEXT NOT NULL,
                    normalized_url TEXT NOT NULL UNIQUE,
                    source_title TEXT,
                    source_platform TEXT NOT NULL,
                    source_domain TEXT NOT NULL,
                    published_at TEXT,
                    page_verified INTEGER NOT NULL DEFAULT 0,
                    verification_status TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_verified_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiences (
                    record_id TEXT PRIMARY KEY,
                    program_name TEXT NOT NULL,
                    track_name TEXT,
                    track_match_status TEXT NOT NULL DEFAULT 'track_not_specified',
                    interview_type TEXT NOT NULL,
                    question_text TEXT NOT NULL,
                    original_question_text TEXT,
                    normalized_question TEXT NOT NULL,
                    supporting_sentence TEXT,
                    extraction_type TEXT NOT NULL DEFAULT 'verbatim_question',
                    question_type TEXT NOT NULL DEFAULT 'actual_interview',
                    primary_source_id TEXT NOT NULL,
                    published_at TEXT,
                    first_seen_at TEXT NOT NULL,
                    last_verified_at TEXT NOT NULL,
                    evidence_excerpt TEXT NOT NULL,
                    evidence_level TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    page_verified INTEGER NOT NULL DEFAULT 0,
                    content_hash TEXT NOT NULL,
                    FOREIGN KEY (primary_source_id) REFERENCES sources (source_id)
                );

                CREATE TABLE IF NOT EXISTS experience_sources (
                    record_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    evidence_excerpt TEXT NOT NULL,
                    page_verified INTEGER NOT NULL DEFAULT 0,
                    verification_status TEXT NOT NULL,
                    PRIMARY KEY (record_id, source_id),
                    FOREIGN KEY (record_id) REFERENCES experiences (record_id) ON DELETE CASCADE,
                    FOREIGN KEY (source_id) REFERENCES sources (source_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_experiences_program
                    ON experiences (program_name, track_name, interview_type);
                CREATE INDEX IF NOT EXISTS idx_experiences_norm_q
                    ON experiences (normalized_question);
                CREATE INDEX IF NOT EXISTS idx_experiences_evidence
                    ON experiences (evidence_level, verification_status);
                """
            )
            # Lightweight idempotent column additions for pre-Phase 1.1 databases.
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(experiences)").fetchall()}
            for col_name, col_def in (
                ("track_match_status", "TEXT NOT NULL DEFAULT 'track_not_specified'"),
                ("original_question_text", "TEXT"),
                ("supporting_sentence", "TEXT"),
                ("extraction_type", "TEXT NOT NULL DEFAULT 'verbatim_question'"),
                ("question_type", "TEXT NOT NULL DEFAULT 'actual_interview'"),
            ):
                if col_name not in cols:
                    self._conn.execute(f"ALTER TABLE experiences ADD COLUMN {col_name} {col_def}")
            self._conn.commit()

    def _upsert_source_locked(
        self,
        source_id: str,
        source: SourceAttribution,
        *,
        first_seen_at: str,
        last_verified_at: str,
    ) -> None:
        norm_url = normalize_url(source.url)
        existing = self._conn.execute(
            "SELECT * FROM sources WHERE source_id = ? OR normalized_url = ?",
            (source_id, norm_url),
        ).fetchone()

        if existing is None:
            self._conn.execute(
                """
                INSERT INTO sources (
                    source_id, source_url, normalized_url, source_title, source_platform,
                    source_domain, published_at, page_verified, verification_status,
                    first_seen_at, last_verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    source.url,
                    norm_url,
                    source.title,
                    source.platform,
                    source.domain,
                    source.published_at,
                    int(source.page_verified),
                    source.verification_status,
                    first_seen_at,
                    last_verified_at,
                ),
            )
            return

        # Never downgrade a page-verified source with a weaker snippet-only check.
        existing_strength = (
            int(existing["page_verified"]),
            _VERIFICATION_RANK.get(existing["verification_status"], 0),
        )
        new_strength = (
            int(source.page_verified),
            _VERIFICATION_RANK.get(source.verification_status, 0),
        )
        if new_strength >= existing_strength:
            self._conn.execute(
                """
                UPDATE sources
                SET source_title = COALESCE(?, source_title),
                    published_at = COALESCE(?, published_at),
                    page_verified = ?,
                    verification_status = ?,
                    last_verified_at = ?
                WHERE source_id = ?
                """,
                (
                    source.title,
                    source.published_at,
                    int(source.page_verified),
                    source.verification_status,
                    last_verified_at,
                    existing["source_id"],
                ),
            )
        else:
            # Still preserve the earliest seen timestamp and keep any newly discovered published_at.
            self._conn.execute(
                """
                UPDATE sources
                SET published_at = COALESCE(published_at, ?)
                WHERE source_id = ?
                """,
                (source.published_at, existing["source_id"]),
            )

    def upsert_experience(
        self,
        record: StoredExperienceRecord,
        source: SourceAttribution,
        additional_sources: list[SourceAttribution] | None = None,
    ) -> tuple[bool, bool]:
        """Insert or safely update a historical record.

        Returns ``(inserted_new, updated_existing)``.
        Never overwrites a verified record with a weaker snippet-only observation.
        """
        with self._lock:
            self._upsert_source_locked(
                record.source_id,
                source,
                first_seen_at=record.first_seen_at,
                last_verified_at=record.last_verified_at,
            )

            existing = self._conn.execute(
                "SELECT * FROM experiences WHERE record_id = ?",
                (record.record_id,),
            ).fetchone()

            inserted = False
            updated = False

            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO experiences (
                        record_id, program_name, track_name, track_match_status, interview_type,
                        question_text, original_question_text, normalized_question,
                        supporting_sentence, extraction_type, question_type, primary_source_id,
                        published_at, first_seen_at, last_verified_at,
                        evidence_excerpt, evidence_level, verification_status,
                        page_verified, content_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.record_id,
                        record.program_name,
                        record.track_name,
                        record.track_match_status,
                        record.interview_type,
                        record.question_text,
                        record.original_question_text or record.question_text,
                        record.normalized_question,
                        record.supporting_sentence,
                        record.extraction_type,
                        record.question_type,
                        record.source_id,
                        record.published_at,
                        record.first_seen_at,
                        record.last_verified_at,
                        record.evidence_excerpt,
                        record.evidence_level,
                        record.verification_status,
                        int(record.page_verified),
                        record.content_hash,
                    ),
                )
                inserted = True
            else:
                existing_strength = (
                    _EVIDENCE_RANK.get(existing["evidence_level"], 0),
                    int(existing["page_verified"]),
                    _VERIFICATION_RANK.get(existing["verification_status"], 0),
                )
                new_strength = (
                    _EVIDENCE_RANK.get(record.evidence_level, 0),
                    int(record.page_verified),
                    _VERIFICATION_RANK.get(record.verification_status, 0),
                )
                if new_strength >= existing_strength:
                    self._conn.execute(
                        """
                        UPDATE experiences
                        SET track_name = COALESCE(?, track_name),
                            interview_type = CASE WHEN ? != 'other' THEN ? ELSE interview_type END,
                            primary_source_id = ?,
                            published_at = COALESCE(?, published_at),
                            last_verified_at = ?,
                            evidence_excerpt = ?,
                            evidence_level = ?,
                            verification_status = ?,
                            page_verified = ?,
                            content_hash = ?
                        WHERE record_id = ?
                        """,
                        (
                            record.track_name,
                            record.interview_type,
                            record.interview_type,
                            record.source_id,
                            record.published_at,
                            record.last_verified_at,
                            record.evidence_excerpt,
                            record.evidence_level,
                            record.verification_status,
                            int(record.page_verified),
                            record.content_hash,
                            record.record_id,
                        ),
                    )
                    updated = True
                elif not existing["published_at"] and record.published_at:
                    self._conn.execute(
                        "UPDATE experiences SET published_at = ? WHERE record_id = ?",
                        (record.published_at, record.record_id),
                    )
                    updated = True

            # Link primary source in join table (upgrade only, never downgrade).
            self._upsert_experience_source_locked(
                record.record_id,
                record.source_id,
                record.evidence_excerpt,
                record.page_verified,
                record.verification_status,
            )

            # Link any additional independent corroborating sources.
            for extra in additional_sources or []:
                extra_sid = extra.source_id
                if not extra_sid:
                    from app.interview_search.verifier import source_id_for
                    extra_sid = source_id_for(normalize_url(extra.url))
                self._upsert_source_locked(
                    extra_sid,
                    extra,
                    first_seen_at=record.first_seen_at,
                    last_verified_at=record.last_verified_at,
                )
                self._upsert_experience_source_locked(
                    record.record_id,
                    extra_sid,
                    extra.evidence_excerpt,
                    extra.page_verified,
                    extra.verification_status,
                )

            # Lightweight idempotent column additions for pre-Phase 1.1 databases.
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(experiences)").fetchall()}
            for col_name, col_def in (
                ("track_match_status", "TEXT NOT NULL DEFAULT 'track_not_specified'"),
                ("original_question_text", "TEXT"),
                ("supporting_sentence", "TEXT"),
                ("extraction_type", "TEXT NOT NULL DEFAULT 'verbatim_question'"),
                ("question_type", "TEXT NOT NULL DEFAULT 'actual_interview'"),
            ):
                if col_name not in cols:
                    self._conn.execute(f"ALTER TABLE experiences ADD COLUMN {col_name} {col_def}")
            self._conn.commit()
            return inserted, updated

    def _upsert_experience_source_locked(
        self,
        record_id: str,
        source_id: str,
        evidence_excerpt: str,
        page_verified: bool,
        verification_status: VerificationStatus,
    ) -> None:
        existing = self._conn.execute(
            "SELECT * FROM experience_sources WHERE record_id = ? AND source_id = ?",
            (record_id, source_id),
        ).fetchone()
        if existing is None:
            self._conn.execute(
                """
                INSERT INTO experience_sources (
                    record_id, source_id, evidence_excerpt, page_verified, verification_status
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (record_id, source_id, evidence_excerpt, int(page_verified), verification_status),
            )
            return
        existing_rank = (
            int(existing["page_verified"]),
            _VERIFICATION_RANK.get(existing["verification_status"], 0),
        )
        new_rank = (int(page_verified), _VERIFICATION_RANK.get(verification_status, 0))
        if new_rank > existing_rank:
            self._conn.execute(
                """
                UPDATE experience_sources
                SET evidence_excerpt = ?, page_verified = ?, verification_status = ?
                WHERE record_id = ? AND source_id = ?
                """,
                (evidence_excerpt, int(page_verified), verification_status, record_id, source_id),
            )

    def fetch_for_program(
        self,
        program_name: str,
        *,
        track_name: str | None = None,
        interview_type: InterviewType | None = None,
        include_nti_related: bool = True,
    ) -> list[StoredExperienceRecord]:
        """Retrieve historical records for a program (plus optional NTI-related records)."""
        with self._lock:
            clauses = ["e.program_name = ?"]
            params: list[object] = [program_name]
            if include_nti_related:
                clauses = ["(e.program_name = ? OR e.evidence_level = 'nti_related_evidence')"]
            if track_name:
                # Include exact track matches and program-level records (track_name IS NULL).
                clauses.append("(e.track_name IS NULL OR LOWER(e.track_name) = LOWER(?))")
                params.append(track_name)
            if interview_type and interview_type != "other":
                clauses.append("(e.interview_type = ? OR e.interview_type = 'other')")
                params.append(interview_type)

            sql = f"""
                SELECT e.*,
                       s.source_url, s.source_title, s.source_platform,
                       s.source_domain, s.published_at AS src_published_at
                FROM experiences e
                JOIN sources s ON s.source_id = e.primary_source_id
                WHERE {' AND '.join(clauses)}
                ORDER BY e.last_verified_at DESC
            """
            rows = self._conn.execute(sql, params).fetchall()

            results: list[StoredExperienceRecord] = []
            for row in rows:
                extra_rows = self._conn.execute(
                    """
                    SELECT es.source_id, es.evidence_excerpt, es.page_verified, es.verification_status,
                           s.source_url, s.source_title, s.source_platform, s.source_domain, s.published_at
                    FROM experience_sources es
                    JOIN sources s ON s.source_id = es.source_id
                    WHERE es.record_id = ? AND es.source_id != ?
                    """,
                    (row["record_id"], row["primary_source_id"]),
                ).fetchall()

                additional = [
                    SourceAttribution(
                        url=er["source_url"],
                        title=er["source_title"],
                        platform=er["source_platform"],
                        domain=er["source_domain"],
                        published_at=er["published_at"],
                        evidence_excerpt=er["evidence_excerpt"],
                        page_verified=bool(er["page_verified"]),
                        verification_status=er["verification_status"],
                        source_id=er["source_id"],
                    )
                    for er in extra_rows
                ]

                results.append(
                    StoredExperienceRecord(
                        record_id=row["record_id"],
                        program_name=row["program_name"],
                        track_name=row["track_name"],
                        track_match_status=row["track_match_status"],
                        interview_type=row["interview_type"],
                        question_text=row["question_text"],
                        original_question_text=row["original_question_text"] or row["question_text"],
                        normalized_question=row["normalized_question"],
                        supporting_sentence=row["supporting_sentence"],
                        extraction_type=row["extraction_type"],
                        question_type=row["question_type"] or "actual_interview",
                        source_id=row["primary_source_id"],
                        source_platform=row["source_platform"],
                        source_url=row["source_url"],
                        source_title=row["source_title"],
                        source_domain=row["source_domain"],
                        published_at=row["published_at"] or row["src_published_at"],
                        first_seen_at=row["first_seen_at"],
                        last_verified_at=row["last_verified_at"],
                        evidence_excerpt=row["evidence_excerpt"],
                        evidence_level=row["evidence_level"],
                        verification_status=row["verification_status"],
                        page_verified=bool(row["page_verified"]),
                        content_hash=row["content_hash"],
                        additional_sources=additional,
                    )
                )
            return results

    def count_sources(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM sources").fetchone()
            return int(row[0]) if row else 0

    def count_experiences(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM experiences").fetchone()
            return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
