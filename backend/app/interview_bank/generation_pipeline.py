"""Local Agent-Driven Validation, Import, Progress & Export Pipeline for the NTI Interview Question Bank.

Architecture guarantees:
- **Zero external LLM API calls, zero API keys, zero HTTP clients, zero rate-limit/retry code.**
- The AI Coding Agent generates structured JSON/JSONL batches directly; this module handles:
  1. Strict deterministic validation (required fields, catalog ownership, eligibility,
     curriculum availability, allowed enums, non-placeholder answers, normalization).
  2. Exact & near-duplicate detection against BOTH existing DB rows (approved, pending, rejected)
     and earlier records inside the same batch.
  3. Safe transactional SQLite import preserving existing schema, IDs, and records
     (always ``status = 'pending'``, ``source_type = 'ai_generated_agent'``, ``language = 'en'``).
  4. Authoritative SQLite-backed progress tracking per track and per ``(category, difficulty)`` slot.
  5. Read-only UTF-8-BOM CSV review export (Excel-compatible, zero extra dependencies).
- Tracks with zero extracted syllabus topics (e.g., diploma specializations) are **skipped**
  rather than accepting invented topics.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Sequence

from app.interview_bank.catalog_extractor import ExtractedTrack, extract_catalog_from_chunks
from app.interview_bank.db import (
    DEFAULT_DB_PATH,
    VALID_CATEGORIES,
    VALID_DIFFICULTIES,
    _utc_now_iso,
    backup_db,
    normalize_question_key,
)

# Canonical constants (strictly compatible with existing SQLite schema).
GENERATED_STATUS = "pending"
GENERATED_SOURCE_TYPE = "ai_generated_agent"
CANONICAL_LANGUAGE = "en"
MIN_CURRICULUM_TOPICS_REQUIRED = 1

DEFAULT_EXPORT_DIR = Path(__file__).resolve().parents[3] / "data" / "interview_question_exports"

# Exact target distribution: 30 unique NEW questions per eligible track (5 × 3 × 2).
TARGET_PER_CATEGORY_DIFFICULTY = 2
TARGET_TOTAL_PER_TRACK = len(VALID_CATEGORIES) * len(VALID_DIFFICULTIES) * TARGET_PER_CATEGORY_DIFFICULTY

TARGET_MATRIX: dict[tuple[str, str], int] = {
    (cat, diff): TARGET_PER_CATEGORY_DIFFICULTY
    for cat in VALID_CATEGORIES
    for diff in VALID_DIFFICULTIES
}

# Initial pilot scope (all 3 have 6 extracted curriculum topics in chunks.jsonl).
PILOT_TRACK_IDS: tuple[str, ...] = (
    "hireready-agentic-ai-developer",
    "creativa-machine-learning-for-data-analysis",
    "hireready-defensive-security-solutions",
)

EXPORT_HEADERS: tuple[str, ...] = (
    "Question ID",
    "Initiative",
    "Track",
    "Category",
    "Difficulty",
    "Question",
    "Expected Answer",
    "Language",
    "Status",
    "Source Type",
    "Created At",
)

_REQUIRED_FIELDS: tuple[str, ...] = (
    "initiative_id",
    "track_id",
    "question",
    "expected_answer",
    "category",
    "difficulty",
    "topic",
    "language",
)

_PLACEHOLDER_ANSWER_RE = re.compile(
    r"^\s*(?:tbd|todo|n/?a|none|placeholder|it depends\.?|sample answer\.?|answer goes here\.?)\s*$",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
_STOP_WORDS: frozenset[str] = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "of", "to",
    "for", "and", "or", "with", "that", "this", "it", "be", "can", "you", "your",
    "how", "what", "why", "when", "where", "which", "would", "could", "should",
    "do", "does", "explain", "describe", "tell", "me", "about", "track",
})


def _content_tokens(normalized_question: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", normalized_question.lower())
        if len(tok) > 2 and tok not in _STOP_WORDS
    }


def is_near_duplicate(norm_a: str, norm_b: str, *, jaccard_threshold: float = 0.80) -> bool:
    """Return True if two normalized questions are exact or near-duplicate paraphrases."""
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    ta = _content_tokens(norm_a)
    tb = _content_tokens(norm_b)
    if len(ta) < 3 or len(tb) < 3:
        return False
    union = len(ta | tb)
    return (len(ta & tb) / union) >= jaccard_threshold if union else False


def load_batch_file(path: Path | str) -> list[dict[str, Any]]:
    """Load an agent-generated ``.json`` or ``.jsonl`` batch file into a list of raw record dicts."""
    batch_path = Path(path)
    if not batch_path.is_file():
        raise FileNotFoundError(f"Batch file not found: {batch_path}")

    raw_text = batch_path.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        return []

    if batch_path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        for line_no, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {batch_path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} of {batch_path} must be a JSON object.")
            records.append(obj)
        return records

    parsed = json.loads(raw_text)
    if isinstance(parsed, dict):
        items = parsed.get("questions")
        if not isinstance(items, list):
            raise ValueError(f"{batch_path}: JSON object must contain a 'questions' list.")
        return [item for item in items if isinstance(item, dict)]
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    raise ValueError(f"{batch_path}: expected a JSON list or an object with 'questions'.")


@dataclass(frozen=True)
class ValidatedQuestion:
    """One deterministically validated question ready for pending SQLite insertion."""

    initiative_id: str
    track_id: str
    question: str
    normalized_question: str
    expected_answer: str
    category: str
    difficulty: str
    topic: str
    language: str = CANONICAL_LANGUAGE
    status: str = GENERATED_STATUS
    source_type: str = GENERATED_SOURCE_TYPE


@dataclass(frozen=True)
class TrackProgress:
    """Authoritative track progress computed strictly from committed SQLite rows."""

    track_id: str
    initiative_id: str
    track_name: str
    status: str  # "pending" | "completed" | "skipped"
    target: int
    saved: int
    remaining: int
    completion_pct: float
    slot_counts: dict[tuple[str, str], int]
    slot_gaps: dict[tuple[str, str], int]
    skip_reason: str | None = None


@dataclass
class BatchImportReport:
    """Summary returned after validating (and optionally importing) a batch file."""

    total_received: int = 0
    valid_count: int = 0
    inserted_count: int = 0
    duplicate_count: int = 0
    rejected_count: int = 0
    rejected_reasons: dict[str, int] = field(default_factory=dict)
    rejected_details: list[dict[str, Any]] = field(default_factory=list)
    remaining_slots_by_track: dict[str, dict[str, int]] = field(default_factory=dict)
    backup_path: str | None = None
    dry_run: bool = False

    def record_rejection(self, index: int, reason: str, raw: dict[str, Any]) -> None:
        self.rejected_count += 1
        self.rejected_reasons[reason] = self.rejected_reasons.get(reason, 0) + 1
        if reason in ("exact_duplicate", "near_duplicate"):
            self.duplicate_count += 1
        self.rejected_details.append({
            "index": index,
            "track_id": raw.get("track_id"),
            "reason": reason,
            "question_preview": str(raw.get("question") or "")[:90],
        })


def load_existing_normalized_questions(
    track_id: str,
    *,
    db_path: Path | str | None = None,
) -> set[str]:
    """Load all existing normalized questions for ``track_id`` (approved, pending, AND rejected)."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        return set()
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=15.0) as conn:
        rows = conn.execute(
            "SELECT normalized_question FROM questions WHERE track_id = ?",
            (track_id,),
        ).fetchall()
    return {str(r[0]) for r in rows if r and r[0]}


def load_saved_slot_counts(
    track_id: str,
    *,
    db_path: Path | str | None = None,
    source_type: str | None = GENERATED_SOURCE_TYPE,
) -> dict[tuple[str, str], int]:
    """Count committed questions per ``(category, difficulty)`` directly from SQLite (excludes rejected)."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        return {}
    clauses = ["track_id = ?", "status IN ('pending', 'approved')"]
    params: list[object] = [track_id]
    if source_type:
        clauses.append("source_type = ?")
        params.append(source_type)
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=15.0) as conn:
        rows = conn.execute(
            f"SELECT category, difficulty, COUNT(*) FROM questions WHERE {' AND '.join(clauses)} GROUP BY category, difficulty",
            params,
        ).fetchall()
    return {(str(r[0]), str(r[1])): int(r[2]) for r in rows}


def compute_track_progress(
    track: ExtractedTrack,
    *,
    db_path: Path | str | None = None,
    target_matrix: dict[tuple[str, str], int] | None = None,
    source_type: str | None = GENERATED_SOURCE_TYPE,
) -> TrackProgress:
    """Compute authoritative progress for one track strictly from committed SQLite records."""
    matrix = target_matrix or TARGET_MATRIX
    target = sum(matrix.values())

    if not track.interview_eligible:
        return TrackProgress(
            track_id=track.id,
            initiative_id=track.initiative_id,
            track_name=track.name,
            status="skipped",
            target=target,
            saved=0,
            remaining=target,
            completion_pct=0.0,
            slot_counts={},
            slot_gaps=dict(matrix),
            skip_reason="ineligible_track",
        )

    counts = load_saved_slot_counts(track.id, db_path=db_path, source_type=source_type)
    gaps: dict[tuple[str, str], int] = {}
    saved = 0
    for key, cell_target in matrix.items():
        have = min(counts.get(key, 0), cell_target)
        saved += have
        missing = cell_target - have
        if missing > 0:
            gaps[key] = missing
    remaining = max(0, target - saved)
    pct = round((saved / target) * 100.0, 1) if target > 0 else 100.0

    if remaining == 0:
        status = "completed"
        skip_reason = None
    elif len(track.topic_hints) < MIN_CURRICULUM_TOPICS_REQUIRED:
        status = "skipped"
        skip_reason = "missing_curriculum_topics"
    else:
        status = "pending"
        skip_reason = None

    return TrackProgress(
        track_id=track.id,
        initiative_id=track.initiative_id,
        track_name=track.name,
        status=status,
        target=target,
        saved=saved,
        remaining=remaining,
        completion_pct=pct,
        slot_counts=counts,
        slot_gaps=gaps,
        skip_reason=skip_reason,
    )


def validate_question_record(
    raw: dict[str, Any],
    *,
    catalog_tracks: dict[str, ExtractedTrack],
    existing_normalized_by_track: dict[str, set[str]],
    min_question_chars: int = 15,
    min_answer_chars: int = 40,
    near_dup_threshold: float = 0.80,
) -> tuple[ValidatedQuestion | None, str | None]:
    """Deterministically validate one agent-generated question record.

    Enforces required fields, valid initiative/track ownership, eligibility, curriculum
    presence, allowed enums, non-placeholder answers, and exact/near-duplicate checks.
    """
    if not isinstance(raw, dict):
        return None, "invalid_record_type"

    for field_name in _REQUIRED_FIELDS:
        if field_name not in raw or not str(raw.get(field_name) or "").strip():
            return None, f"missing_field:{field_name}"

    initiative_id = str(raw["initiative_id"]).strip()
    track_id = str(raw["track_id"]).strip()
    question = str(raw["question"]).strip()
    expected_answer = str(raw["expected_answer"]).strip()
    category = str(raw["category"]).strip()
    difficulty = str(raw["difficulty"]).strip()
    topic = str(raw["topic"]).strip()
    language = str(raw["language"]).strip().lower()

    track = catalog_tracks.get(track_id)
    if track is None:
        return None, "unknown_track"
    if track.initiative_id != initiative_id:
        return None, "initiative_track_mismatch"
    if not track.interview_eligible:
        return None, "ineligible_track"
    if len(track.topic_hints) < MIN_CURRICULUM_TOPICS_REQUIRED:
        return None, "missing_curriculum_topics"

    if category not in VALID_CATEGORIES:
        return None, "invalid_category"
    if difficulty not in VALID_DIFFICULTIES:
        return None, "invalid_difficulty"
    if language != CANONICAL_LANGUAGE:
        return None, "invalid_language"

    if len(question) < min_question_chars:
        return None, "question_too_short"
    if _PLACEHOLDER_ANSWER_RE.match(expected_answer):
        return None, "placeholder_answer"
    if len(expected_answer) < min_answer_chars:
        return None, "answer_too_short"
    if normalize_question_key(expected_answer) == normalize_question_key(question):
        return None, "answer_repeats_question"
    if _URL_RE.search(topic) or "**" in topic or "**" in question:
        return None, "markdown_or_url_noise"

    norm_q = normalize_question_key(question)
    if not norm_q:
        return None, "empty_normalized_question"

    seen_for_track = existing_normalized_by_track.setdefault(track_id, set())
    if norm_q in seen_for_track:
        return None, "exact_duplicate"
    for prev_norm in seen_for_track:
        if is_near_duplicate(norm_q, prev_norm, jaccard_threshold=near_dup_threshold):
            return None, "near_duplicate"

    return (
        ValidatedQuestion(
            initiative_id=initiative_id,
            track_id=track_id,
            question=question,
            normalized_question=norm_q,
            expected_answer=expected_answer,
            category=category,
            difficulty=difficulty,
            topic=topic[:120],
            language=CANONICAL_LANGUAGE,
            status=GENERATED_STATUS,
            source_type=GENERATED_SOURCE_TYPE,
        ),
        None,
    )


def insert_validated_batch(
    questions: Sequence[ValidatedQuestion],
    *,
    db_path: Path | str | None = None,
    create_backup: bool = True,
    backup_path: Path | str | None = None,
) -> tuple[int, int, str | None]:
    """Transactionally insert validated ``pending`` questions using ``INSERT OR IGNORE``.

    - Preserves all existing records and IDs.
    - Enforces ``PRAGMA foreign_keys = ON`` (composite FK + eligibility triggers).
    - Forces ``status = 'pending'`` and ``source_type = 'ai_generated_agent'``.
    - Returns ``(inserted_count, duplicates_skipped, backup_path_or_none)``.
    """
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Interview question bank database not found: {path}")

    bkp_str: str | None = None
    if create_backup and questions:
        bkp_str = str(backup_db(path, backup_path=backup_path))

    if not questions:
        return 0, 0, bkp_str

    now = _utc_now_iso()
    inserted = 0
    skipped = 0

    conn = sqlite3.connect(str(path), timeout=15.0)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            for q in questions:
                if q.status != GENERATED_STATUS or q.source_type != GENERATED_SOURCE_TYPE:
                    raise ValueError(
                        f"Generated questions must use status={GENERATED_STATUS!r} and "
                        f"source_type={GENERATED_SOURCE_TYPE!r}."
                    )
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO questions (
                        initiative_id, track_id, question, normalized_question, expected_answer,
                        category, difficulty, topic, language, status, source_type, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        q.initiative_id,
                        q.track_id,
                        q.question,
                        q.normalized_question,
                        q.expected_answer,
                        q.category,
                        q.difficulty,
                        q.topic,
                        q.language,
                        GENERATED_STATUS,
                        GENERATED_SOURCE_TYPE,
                        now,
                        now,
                    ),
                )
                if cur.rowcount == 1:
                    inserted += 1
                else:
                    skipped += 1
    finally:
        conn.close()

    return inserted, skipped, bkp_str


def import_question_batch(
    records: Sequence[dict[str, Any]],
    *,
    db_path: Path | str | None = None,
    chunks_path: Path | str | None = None,
    dry_run: bool = False,
    create_backup: bool = True,
    allowed_track_ids: set[str] | None = None,
    enforce_slot_quota: bool = True,
) -> BatchImportReport:
    """Validate and safely import an agent-generated question batch into SQLite.

    - Partially valid batches never lose valid records.
    - Repeated imports of the same batch are strictly idempotent.
    - ``dry_run=True`` performs full validation without backup or database writes.
    """
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    _inits, all_tracks = extract_catalog_from_chunks(chunks_path)
    catalog_tracks = {t.id: t for t in all_tracks}

    report = BatchImportReport(total_received=len(records), dry_run=dry_run)
    existing_norm_by_track: dict[str, set[str]] = {}
    slot_counts_by_track: dict[str, dict[tuple[str, str], int]] = {}
    accepted: list[ValidatedQuestion] = []
    touched_track_ids: set[str] = set()

    for idx, raw in enumerate(records):
        tid = str(raw.get("track_id") or "").strip() if isinstance(raw, dict) else ""
        if allowed_track_ids is not None and tid and tid not in allowed_track_ids:
            report.record_rejection(idx, "track_outside_filter", raw)
            continue

        if tid and tid not in existing_norm_by_track:
            existing_norm_by_track[tid] = load_existing_normalized_questions(tid, db_path=path)
            slot_counts_by_track[tid] = load_saved_slot_counts(tid, db_path=path)

        valid_q, err = validate_question_record(
            raw,
            catalog_tracks=catalog_tracks,
            existing_normalized_by_track=existing_norm_by_track,
        )
        if valid_q is None:
            report.record_rejection(idx, err or "validation_failed", raw if isinstance(raw, dict) else {})
            continue

        if enforce_slot_quota:
            slot = (valid_q.category, valid_q.difficulty)
            current = slot_counts_by_track.setdefault(valid_q.track_id, {}).get(slot, 0)
            if current >= TARGET_MATRIX[slot]:
                report.record_rejection(idx, "slot_quota_already_full", raw)
                continue
            slot_counts_by_track[valid_q.track_id][slot] = current + 1

        existing_norm_by_track[valid_q.track_id].add(valid_q.normalized_question)
        accepted.append(valid_q)
        touched_track_ids.add(valid_q.track_id)

    report.valid_count = len(accepted)

    if not dry_run and accepted:
        ins, skip, bkp = insert_validated_batch(accepted, db_path=path, create_backup=create_backup)
        report.inserted_count = ins
        report.duplicate_count += skip
        report.backup_path = bkp

    for tid in sorted(touched_track_ids):
        tr = catalog_tracks.get(tid)
        if tr is None:
            continue
        p = compute_track_progress(tr, db_path=path)
        report.remaining_slots_by_track[tid] = {f"{k[0]}|{k[1]}": v for k, v in p.slot_gaps.items()}

    return report


def export_questions_for_review(
    *,
    db_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    track_id: str | None = None,
    initiative_id: str | None = None,
    statuses: Sequence[str] = (GENERATED_STATUS,),
    source_type: str = GENERATED_SOURCE_TYPE,
) -> tuple[Path, int]:
    """Export saved generated questions to UTF-8-BOM CSV strictly read-only on SQLite.

    Returns ``(exported_csv_path, row_count)``.
    """
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Interview question bank database not found: {path}")

    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_EXPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    clauses = ["q.source_type = ?"]
    params: list[object] = [source_type]

    if statuses:
        placeholders = ", ".join("?" for _ in statuses)
        clauses.append(f"q.status IN ({placeholders})")
        params.extend(statuses)
    if track_id:
        clauses.append("q.track_id = ?")
        params.append(track_id)
    if initiative_id:
        clauses.append("q.initiative_id = ?")
        params.append(initiative_id)

    sql = f"""
        SELECT
            q.id,
            i.name_en,
            t.name,
            q.category,
            q.difficulty,
            q.question,
            q.expected_answer,
            q.language,
            q.status,
            q.source_type,
            q.created_at
        FROM questions q
        JOIN initiatives i ON i.id = q.initiative_id
        JOIN tracks t ON t.id = q.track_id
        WHERE {' AND '.join(clauses)}
        ORDER BY i.name_en ASC, t.name ASC, q.category ASC,
                 CASE q.difficulty WHEN 'Beginner' THEN 1 WHEN 'Intermediate' THEN 2 ELSE 3 END,
                 q.id ASC
    """

    with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=15.0) as conn:
        rows = conn.execute(sql, params).fetchall()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    scope_slug = re.sub(r"[^a-z0-9\-_]+", "_", (track_id or initiative_id or "all").lower()).strip("_")
    out_path = out_dir / f"interview_questions_review_{scope_slug}_{stamp}.csv"

    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(EXPORT_HEADERS)
        for row in rows:
            writer.writerow(row)

    return out_path, len(rows)
