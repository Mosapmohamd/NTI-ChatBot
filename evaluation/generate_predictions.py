"""Stage 1 CLI: Generate and persist RAG predictions for manual review (no evaluation metrics).

Usage (from repository root):
    python -m evaluation.generate_predictions --mode end_to_end --top-k 5 --max-questions 10
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any, Sequence

from evaluation import DEFAULT_CHUNKS_PATH, DEFAULT_DATASET_PATH, DEFAULT_RESULTS_DIR
from evaluation.config import (
    AnswerabilityFilter,
    DifficultyFilter,
    LanguageFilter,
    PredictionRunConfig,
    RetrievalMode,
    Stage1Mode,
)
from evaluation.dataset import compute_file_sha256, filter_golden_records, load_golden_dataset
from evaluation.rag_adapter import ProductionRagRunner
from evaluation.schemas import GoldenRecord, PredictionRecord, RunMetadata

logger = logging.getLogger(__name__)

CSV_COLUMNS = [
    "id",
    "question",
    "language",
    "effective_generator_language",
    "language_limitation_note",
    "question_type",
    "difficulty",
    "answerability",
    "expected_behavior",
    "golden_answer",
    "supporting_chunk_ids",
    "retrieval_status",
    "retrieved_chunk_ids",
    "retrieved_chunk_contents",
    "retrieval_scores",
    "retrieval_ranks",
    "retrieved_metadata",
    "retrieved_chunks",
    "passed_gate_chunk_ids",
    "bm25_only_filtered_count",
    "max_dense_score",
    "below_dense_threshold",
    "retrieval_timings_ms",
    "generated_answer",
    "raw_reply",
    "citations",
    "refused",
    "generation_status",
    "generation_latency_ms",
    "execution_errors",
]


def _default_experiment_id(mode: Stage1Mode, results_dir: Path) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = f"exp_{stamp}_{mode}"
    candidate = base
    suffix = 1
    while (results_dir / candidate).exists():
        suffix += 1
        candidate = f"{base}_{suffix}"
    return candidate


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def write_predictions_jsonl(records: Sequence[PredictionRecord], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")


def write_predictions_csv(records: Sequence[PredictionRecord], path: Path) -> None:
    # UTF-8 with BOM preserves Arabic text cleanly when opened in Microsoft Excel.
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            dumped = rec.model_dump(mode="json")
            writer.writerow({col: _csv_cell(dumped.get(col)) for col in CSV_COLUMNS})


def run_prediction_generation(
    config: PredictionRunConfig,
    *,
    runner: ProductionRagRunner | None = None,
) -> tuple[Path, list[PredictionRecord], RunMetadata]:
    """Execute Stage 1 end-to-end or retrieval prediction generation and persist outputs."""
    all_records = load_golden_dataset(
        config.dataset_path,
        chunks_path=config.chunks_path,
        validate_chunks=True,
    )
    selected: list[GoldenRecord] = filter_golden_records(all_records, config)
    if not selected:
        raise ValueError("No Golden Dataset records matched the configured filters.")

    exp_id = config.experiment_id or _default_experiment_id(config.mode, config.results_dir)
    exp_dir = config.results_dir / exp_id
    if exp_dir.exists():
        raise FileExistsError(
            f"Experiment directory already exists and will not be overwritten: {exp_dir}"
        )
    exp_dir.mkdir(parents=True, exist_ok=False)

    active_runner = runner or ProductionRagRunner(config)
    predictions: list[PredictionRecord] = []

    total = len(selected)
    for start in range(0, total, config.batch_size):
        batch = selected[start : start + config.batch_size]
        logger.info(
            "Stage 1 [%s]: running batch %d-%d of %d",
            exp_id,
            start + 1,
            start + len(batch),
            total,
        )
        for rec in batch:
            pred = active_runner.run_record(rec)
            predictions.append(pred)

    succeeded = sum(
        1
        for p in predictions
        if not p.execution_errors and p.generation_status != "error"
    )
    failed = len(predictions) - succeeded

    prov = active_runner.provenance
    metadata = RunMetadata(
        experiment_id=exp_id,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        mode=config.mode,
        dataset_path=str(config.dataset_path),
        dataset_sha256=compute_file_sha256(config.dataset_path),
        dataset_total_records=len(all_records),
        selected_records=len(selected),
        filters={
            "languages": config.languages,
            "question_types": config.question_types,
            "difficulties": config.difficulties,
            "answerabilities": config.answerabilities,
            "question_ids": config.question_ids,
            "max_questions": config.max_questions,
        },
        retrieval_mode=config.retrieval_mode,
        top_k=config.top_k,
        dense_top_k=int(prov["dense_top_k"]),
        sparse_top_k=int(prov["sparse_top_k"]),
        rrf_k=int(prov["rrf_k"]),
        min_score_gate=float(prov["min_score_gate"]),
        max_chunks_per_record=int(prov["max_chunks_per_record"]),
        use_live_qdrant=config.use_live_qdrant,
        qdrant_info=prov.get("qdrant_info"),
        embedding_model=str(prov["embedding_model"]),
        reranker_configured=False,
        reranker_name=None,
        generation_model=config.llm_model if config.mode == "end_to_end" else None,
        prompt_version=str(prov["prompt_version"]),
        git_commit=prov.get("git_commit"),
        succeeded_count=succeeded,
        failed_count=failed,
    )

    jsonl_path = exp_dir / "predictions.jsonl"
    csv_path = exp_dir / "predictions.csv"
    meta_path = exp_dir / "run_metadata.json"

    write_predictions_jsonl(predictions, jsonl_path)
    write_predictions_csv(predictions, csv_path)
    meta_path.write_text(
        json.dumps(metadata.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return exp_dir, predictions, metadata


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 1: Generate RAG predictions using the production NTI RAG pipeline (no evaluation)."
    )
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    ap.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--experiment-id", default=None, help="Unique experiment folder name (auto-generated if omitted)")
    ap.add_argument("--mode", choices=["retrieval", "end_to_end"], default="end_to_end")
    ap.add_argument("--retrieval-mode", choices=["dense", "sparse", "hybrid"], default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--max-questions", type=int, default=None)
    ap.add_argument("--languages", nargs="*", choices=["en", "ar", "mixed"], default=[])
    ap.add_argument("--question-types", nargs="*", default=[])
    ap.add_argument("--difficulties", nargs="*", choices=["easy", "medium", "hard"], default=[])
    ap.add_argument(
        "--answerabilities",
        nargs="*",
        choices=["answerable", "unanswerable", "partially_answerable", "ambiguous"],
        default=[],
    )
    ap.add_argument("--question-ids", nargs="*", default=[])
    ap.add_argument("--in-memory", action="store_true", help="Use ExactDenseVectorStore instead of live Qdrant")
    ap.add_argument("--embedding-backend", default=None, help="bge-m3 | hash")
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--ollama-url", default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = _build_parser().parse_args(argv)
    kwargs: dict[str, Any] = {
        "dataset_path": args.dataset,
        "chunks_path": args.chunks,
        "results_dir": args.results_dir,
        "experiment_id": args.experiment_id,
        "mode": args.mode,  # type: ignore[arg-type]
        "batch_size": args.batch_size,
        "max_questions": args.max_questions,
        "languages": list(args.languages),
        "question_types": list(args.question_types),
        "difficulties": list(args.difficulties),
        "answerabilities": list(args.answerabilities),
        "question_ids": list(args.question_ids),
        "use_live_qdrant": not args.in_memory,
    }
    if args.retrieval_mode is not None:
        kwargs["retrieval_mode"] = args.retrieval_mode
    if args.top_k is not None:
        kwargs["top_k"] = args.top_k
    if args.embedding_backend is not None:
        kwargs["embedding_backend"] = args.embedding_backend
    if args.llm_model is not None:
        kwargs["llm_model"] = args.llm_model
    if args.ollama_url is not None:
        kwargs["ollama_url"] = args.ollama_url

    cfg = PredictionRunConfig(**kwargs)
    exp_dir, predictions, metadata = run_prediction_generation(cfg)

    print(
        json.dumps(
            {
                "stage": "1_prediction_generation_complete",
                "experiment_id": metadata.experiment_id,
                "output_dir": str(exp_dir),
                "predictions_jsonl": str(exp_dir / "predictions.jsonl"),
                "predictions_csv": str(exp_dir / "predictions.csv"),
                "run_metadata": str(exp_dir / "run_metadata.json"),
                "selected_records": len(predictions),
                "succeeded_count": metadata.succeeded_count,
                "failed_count": metadata.failed_count,
                "next_step": (
                    f"Manually review {exp_dir / 'predictions.csv'}, then run:\n"
                    f"python -m evaluation.evaluate_predictions --experiment {metadata.experiment_id} --mode {cfg.mode}"
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
