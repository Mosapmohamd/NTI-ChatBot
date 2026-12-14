"""Direct loader and validator for the approved Golden Evaluation Dataset (.jsonl)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from pydantic import ValidationError

from evaluation import DEFAULT_CHUNKS_PATH, DEFAULT_DATASET_PATH
from evaluation.config import PredictionRunConfig
from evaluation.schemas import GoldenRecord


class DatasetValidationError(ValueError):
    """Raised when the Golden Dataset contains malformed or invalid records."""


def compute_file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file without modifying it."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def load_known_chunk_ids(chunks_path: Path = DEFAULT_CHUNKS_PATH) -> tuple[set[str], set[str]]:
    """Return (all_chunk_ids, indexable_chunk_ids) from chunks.jsonl for validation only."""
    all_ids: set[str] = set()
    indexable_ids: set[str] = set()
    with chunks_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    f"Invalid JSON in chunks reference file {chunks_path} at line {line_no}: {exc}"
                ) from exc
            cid = row.get("chunk_id")
            if not cid:
                raise DatasetValidationError(
                    f"Missing chunk_id in chunks reference file {chunks_path} at line {line_no}"
                )
            all_ids.add(str(cid))
            if row.get("indexable", True):
                indexable_ids.add(str(cid))
    return all_ids, indexable_ids


def load_golden_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    chunks_path: Path | None = DEFAULT_CHUNKS_PATH,
    validate_chunks: bool = True,
) -> list[GoldenRecord]:
    """Read and strictly validate the approved Golden Evaluation Dataset JSONL file."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Golden Dataset file not found: {dataset_path}")

    records: list[GoldenRecord] = []
    seen_ids: set[str] = set()
    errors: list[str] = []

    with dataset_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_no}: invalid JSON ({exc})")
                continue

            if not isinstance(payload, dict):
                errors.append(f"Line {line_no}: expected JSON object, got {type(payload).__name__}")
                continue

            try:
                record = GoldenRecord.model_validate(payload)
            except ValidationError as exc:
                errors.append(f"Line {line_no} (id={payload.get('id', '?')}): {exc}")
                continue

            if not record.question.strip():
                errors.append(f"Line {line_no} (id={record.id}): question must not be blank")
                continue

            if not record.golden_answer.strip():
                errors.append(f"Line {line_no} (id={record.id}): golden_answer must not be blank")
                continue

            if record.id in seen_ids:
                errors.append(f"Line {line_no}: duplicate question id {record.id!r}")
                continue

            seen_ids.add(record.id)
            records.append(record)

    if validate_chunks and chunks_path is not None and chunks_path.is_file():
        all_chunk_ids, indexable_chunk_ids = load_known_chunk_ids(chunks_path)
        for rec in records:
            for sc in rec.supporting_chunks:
                if sc.chunk_id not in all_chunk_ids:
                    errors.append(
                        f"Record {rec.id}: supporting chunk_id {sc.chunk_id!r} not found in {chunks_path}"
                    )
                elif sc.chunk_id not in indexable_chunk_ids:
                    errors.append(
                        f"Record {rec.id}: supporting chunk_id {sc.chunk_id!r} is marked non-indexable in {chunks_path}"
                    )

    if errors:
        preview = "\n".join(errors[:20])
        suffix = f"\n... and {len(errors) - 20} more error(s)" if len(errors) > 20 else ""
        raise DatasetValidationError(
            f"Golden Dataset validation failed with {len(errors)} error(s):\n{preview}{suffix}"
        )

    if not records:
        raise DatasetValidationError(f"Golden Dataset is empty: {dataset_path}")

    return records


def filter_golden_records(
    records: Iterable[GoldenRecord],
    config: PredictionRunConfig,
) -> list[GoldenRecord]:
    """Filter Golden Dataset records according to PredictionRunConfig without mutating order."""
    id_set = set(config.question_ids) if config.question_ids else None
    lang_set = set(config.languages) if config.languages else None
    qtype_set = set(config.question_types) if config.question_types else None
    diff_set = set(config.difficulties) if config.difficulties else None
    ans_set = set(config.answerabilities) if config.answerabilities else None

    selected: list[GoldenRecord] = []
    for rec in records:
        if id_set is not None and rec.id not in id_set:
            continue
        if lang_set is not None and rec.language not in lang_set:
            continue
        if qtype_set is not None and rec.question_type not in qtype_set:
            continue
        if diff_set is not None and rec.difficulty not in diff_set:
            continue
        if ans_set is not None and rec.answerability not in ans_set:
            continue
        selected.append(rec)
        if config.max_questions is not None and len(selected) >= config.max_questions:
            break

    return selected
