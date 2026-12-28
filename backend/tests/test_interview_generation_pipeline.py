"""Offline isolated-DB tests for the agent-driven Interview Question Bank validation & import pipeline."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.assistant.interview_tool import run_interview_turn
from app.contract import ChatRequest
from app.interview_bank.catalog_extractor import extract_catalog_from_chunks
from app.interview_bank.db import VALID_CATEGORIES, VALID_DIFFICULTIES, query_approved_questions, sync_catalog_to_db
from app.interview_bank.generation_pipeline import (
    GENERATED_SOURCE_TYPE,
    GENERATED_STATUS,
    PILOT_TRACK_IDS,
    TARGET_TOTAL_PER_TRACK,
    compute_track_progress,
    export_questions_for_review,
    import_question_batch,
    load_batch_file,
)


_SLOT_TOPICS = {
    ("Fundamentals", "Beginner"): ("prompt templates", "tool schemas"),
    ("Fundamentals", "Intermediate"): ("token budgeting", "memory windows"),
    ("Fundamentals", "Advanced"): ("system boundaries", "grounding checks"),
    ("Technical", "Beginner"): ("JSON function calls", "vector indexing"),
    ("Technical", "Intermediate"): ("planning graphs", "state checkpoints"),
    ("Technical", "Advanced"): ("structured outputs", "guardrail layers"),
    ("Practical", "Beginner"): ("API onboarding", "retry wrappers"),
    ("Practical", "Intermediate"): ("citation formatting", "session cleanup"),
    ("Practical", "Advanced"): ("latency profiling", "schema evolution"),
    ("Problem Solving", "Beginner"): ("infinite loops", "invalid tool args"),
    ("Problem Solving", "Intermediate"): ("stale retrieval", "rate limit spikes"),
    ("Problem Solving", "Advanced"): ("partial failures", "conflicting state"),
    ("HR & Behavioral", "Beginner"): ("ambiguous specs", "pair debugging"),
    ("HR & Behavioral", "Intermediate"): ("incident ownership", "review feedback"),
    ("HR & Behavioral", "Advanced"): ("cross-team handoff", "deadline trade-offs"),
}


def _make_valid_30(track_id: str = "hireready-agentic-ai-developer", initiative_id: str = "hireready") -> list[dict]:
    records: list[dict] = []
    for cat in VALID_CATEGORIES:
        for diff in VALID_DIFFICULTIES:
            for focus in _SLOT_TOPICS[(cat, diff)]:
                records.append({
                    "initiative_id": initiative_id,
                    "track_id": track_id,
                    "question": f"In Agentic AI ({cat}/{diff}), how do you design and evaluate {focus}?",
                    "expected_answer": (
                        f"A strong {diff.lower()} answer explains how {focus} works in {cat.lower()} "
                        "workflows, including concrete trade-offs, failure modes, and verification steps."
                    ),
                    "category": cat,
                    "difficulty": diff,
                    "topic": focus.title(),
                    "language": "en",
                })
    return records


def test_no_external_api_dependencies_in_pipeline_or_cli():
    root = Path(__file__).resolve().parents[1]
    for rel in ("app/interview_bank/generation_pipeline.py", "scripts/generate_interview_questions.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        mods = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.extend(a.name.lower() for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.append(node.module.lower())
        for forbidden in ("httpx", "requests", "openai", "groq", "ollama", "tavily", "chat.llm"):
            assert not any(forbidden in m for m in mods), f"{rel} must not import {forbidden}"


def test_full_batch_import_idempotent_progress_export_and_runtime_isolation(tmp_path: Path):
    db = tmp_path / "agent_bank.sqlite"
    sync_catalog_to_db(db)

    # Pre-insert one manually curated approved question (must be preserved untouched).
    with sqlite3.connect(str(db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            INSERT INTO questions (
                initiative_id, track_id, question, normalized_question, expected_answer,
                category, difficulty, topic, language, status, source_type, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "hireready", "hireready-agentic-ai-developer",
                "Manual approved question?", "manual approved question",
                "This manually curated reference answer must stay untouched forever.",
                "Technical", "Intermediate", "Manual", "en", "approved", "manual_curator",
                "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z",
            ),
        )
        conn.commit()
        manual_id = conn.execute("SELECT id FROM questions").fetchone()[0]

    # Save JSONL and load via load_batch_file.
    records = _make_valid_30()
    batch_file = tmp_path / "batch.jsonl"
    batch_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    loaded = load_batch_file(batch_file)
    assert len(loaded) == 30

    # Dry-run writes zero rows and creates no backup.
    dry = import_question_batch(loaded, db_path=db, dry_run=True)
    assert dry.valid_count == 30
    assert dry.inserted_count == 0
    assert dry.backup_path is None

    # Real import inserts 30 pending ai_generated_agent rows and creates backup.
    rep1 = import_question_batch(loaded, db_path=db, create_backup=True)
    assert rep1.total_received == 30
    assert rep1.valid_count == 30
    assert rep1.inserted_count == 30
    assert rep1.rejected_count == 0
    assert rep1.backup_path is not None and Path(rep1.backup_path).is_file()
    assert rep1.remaining_slots_by_track["hireready-agentic-ai-developer"] == {}

    # Repeated import is strictly idempotent.
    rep2 = import_question_batch(loaded, db_path=db, create_backup=False)
    assert rep2.inserted_count == 0
    assert rep2.duplicate_count == 30

    # Progress reflects completed track (30/30).
    _, all_tracks = extract_catalog_from_chunks()
    agent_track = next(t for t in all_tracks if t.id == "hireready-agentic-ai-developer")
    prog = compute_track_progress(agent_track, db_path=db)
    assert prog.status == "completed"
    assert prog.saved == 30
    assert prog.remaining == 0

    # Runtime Interview Tool returns ONLY the approved manual question (never pending).
    approved = query_approved_questions(track_id=agent_track.id, db_path=db)
    assert [q.id for q in approved] == [manual_id]
    rt_resp, _ = run_interview_turn(
        ChatRequest(session_id="agent-rt", message="Agentic AI Developer in HireReady", lang="en"),
        db_path=db,
    )
    assert rt_resp.interview_questions is not None
    assert rt_resp.interview_questions.total_questions == 1

    # CSV export is read-only and includes all 30 pending ai_generated_agent rows (not manual row).
    csv_path, count = export_questions_for_review(db_path=db, output_dir=tmp_path / "exports", track_id=agent_track.id)
    assert count == 30
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 31
    assert rows[0][0] == "Question ID"
    assert all(r[8] == GENERATED_STATUS and r[9] == GENERATED_SOURCE_TYPE for r in rows[1:])


def test_validation_rejects_invalid_records_without_dropping_valid_ones(tmp_path: Path):
    db = tmp_path / "partial_val.sqlite"
    sync_catalog_to_db(db)

    valid_one = _make_valid_30()[0]
    batch = [
        valid_one,
        # Exact duplicate within same batch
        dict(valid_one),
        # Near duplicate within same batch
        {**valid_one, "question": valid_one["question"].replace("how do you design", "how can you design")},
        # Missing field
        {k: v for k, v in valid_one.items() if k != "topic"},
        # Placeholder answer
        {**valid_one, "question": "What is a planning loop in agentic systems?", "expected_answer": "It depends."},
        # Invalid category
        {**valid_one, "question": "What is memory compaction in agentic systems?", "category": "Trivia"},
        # Invalid difficulty
        {**valid_one, "question": "What is checkpointing in agentic workflows?", "difficulty": "Expert"},
        # Initiative/track mismatch
        {**valid_one, "question": "What is tool validation in agentic workflows?", "initiative_id": "creativa"},
        # Ineligible track
        {
            **valid_one,
            "initiative_id": "international-academies",
            "track_id": "international-academies-aws-academy",
            "question": "What is Amazon S3 object storage used for?",
        },
        # Missing curriculum topics (diploma specialization)
        {
            **valid_one,
            "initiative_id": "diploma-engineering",
            "track_id": "diploma-engineering-cybersecurity",
            "question": "What is defense in depth in cybersecurity?",
        },
    ]

    rep = import_question_batch(batch, db_path=db, create_backup=False)
    assert rep.total_received == len(batch)
    assert rep.valid_count == 1
    assert rep.inserted_count == 1
    assert rep.rejected_count == len(batch) - 1
    assert rep.rejected_reasons["exact_duplicate"] == 1
    assert rep.rejected_reasons["near_duplicate"] == 1
    assert rep.rejected_reasons["missing_field:topic"] == 1
    assert rep.rejected_reasons["placeholder_answer"] == 1
    assert rep.rejected_reasons["invalid_category"] == 1
    assert rep.rejected_reasons["invalid_difficulty"] == 1
    assert rep.rejected_reasons["initiative_track_mismatch"] == 1
    assert rep.rejected_reasons["ineligible_track"] == 1
    assert rep.rejected_reasons["missing_curriculum_topics"] == 1
    # Remaining slots accurately show 29 left (Fundamentals|Beginner now needs 1).
    assert rep.remaining_slots_by_track["hireready-agentic-ai-developer"]["Fundamentals|Beginner"] == 1


def test_pilot_tracks_exist_eligible_with_full_curriculum():
    _inits, all_tracks = extract_catalog_from_chunks()
    by_id = {t.id: t for t in all_tracks}
    for pid in PILOT_TRACK_IDS:
        assert pid in by_id
        assert by_id[pid].interview_eligible is True
        assert len(by_id[pid].topic_hints) >= 4
