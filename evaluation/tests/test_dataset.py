"""Tests for Golden Dataset direct .jsonl loading, validation, and filtering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation import DEFAULT_CHUNKS_PATH, DEFAULT_DATASET_PATH
from evaluation.config import PredictionRunConfig
from evaluation.dataset import (
    DatasetValidationError,
    compute_file_sha256,
    filter_golden_records,
    load_golden_dataset,
)


def test_real_golden_dataset_loads_and_validates_against_chunks():
    records = load_golden_dataset(
        DEFAULT_DATASET_PATH,
        chunks_path=DEFAULT_CHUNKS_PATH,
        validate_chunks=True,
    )
    assert len(records) == 200
    assert len({r.id for r in records}) == 200
    assert any(r.language == "ar" for r in records)
    assert any(r.language == "en" for r in records)
    assert any(r.language == "mixed" for r in records)
    assert any(r.answerability == "unanswerable" for r in records)
    assert any(r.answerability == "partially_answerable" for r in records)
    assert any(r.answerability == "ambiguous" for r in records)


def test_filter_golden_records_respects_language_and_limit():
    records = load_golden_dataset(DEFAULT_DATASET_PATH, validate_chunks=False)
    cfg = PredictionRunConfig(languages=["mixed"], max_questions=5)
    filtered = filter_golden_records(records, cfg)
    assert len(filtered) == 5
    assert all(r.language == "mixed" for r in filtered)


def test_invalid_json_or_duplicate_id_raises_clear_error(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    row = {
        "id": "Q1",
        "question": "سؤال تجريبي",
        "language": "ar",
        "question_type": "factual",
        "answerability": "answerable",
        "difficulty": "easy",
        "golden_answer": "إجابة",
        "expected_behavior": "answer",
        "supporting_chunks": [],
    }
    bad.write_text(
        json.dumps(row, ensure_ascii=False) + "\n" + json.dumps(row, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError, match="duplicate question id"):
        load_golden_dataset(bad, validate_chunks=False)


def test_missing_supporting_chunk_id_is_rejected(tmp_path: Path):
    ds = tmp_path / "ds.jsonl"
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(json.dumps({"chunk_id": "c1", "indexable": True}) + "\n", encoding="utf-8")
    row = {
        "id": "Q1",
        "question": "What is NTI?",
        "language": "en",
        "question_type": "factual",
        "answerability": "answerable",
        "difficulty": "easy",
        "golden_answer": "NTI is an institute.",
        "expected_behavior": "answer",
        "supporting_chunks": [
            {"chunk_id": "nonexistent_chunk", "relevance": "primary", "contribution": "x"}
        ],
    }
    ds.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="nonexistent_chunk"):
        load_golden_dataset(ds, chunks_path=chunks, validate_chunks=True)


def test_sha256_is_deterministic():
    h1 = compute_file_sha256(DEFAULT_DATASET_PATH)
    h2 = compute_file_sha256(DEFAULT_DATASET_PATH)
    assert len(h1) == 64 and h1 == h2
