"""Stage 2 CLI: Evaluate saved Stage 1 predictions offline (zero RAG, Qdrant, or LLM calls).

Usage (from repository root):
    python -m evaluation.evaluate_predictions --experiment <experiment_id> --mode end_to_end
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

from evaluation import BACKEND_DIR, DEFAULT_DATASET_PATH, DEFAULT_RESULTS_DIR
from evaluation.config import EvaluationRunConfig, Stage2Mode
from evaluation.dataset import compute_file_sha256, load_golden_dataset
from evaluation.metrics import (
    aggregate_results,
    compute_generation_metrics,
    compute_retrieval_metrics,
    unavailable_metrics_block,
)
from evaluation.schemas import (
    GoldenRecord,
    PredictionRecord,
    QuestionEvalResult,
    RunMetadata,
)

logger = logging.getLogger(__name__)

EVAL_CSV_COLUMNS = [
    "id",
    "question",
    "language",
    "effective_generator_language",
    "language_limitation_note",
    "question_type",
    "difficulty",
    "answerability",
    "expected_behavior",
    "actual_behavior",
    "behavior_match",
    "execution_status",
    "error_details",
    "supporting_chunk_ids",
    "retrieved_chunk_ids",
    "passed_gate_chunk_ids",
    "retrieval_scores",
    "context_gate_diagnostics",
    "retrieval_metrics",
    "generation_metrics",
    "unavailable_metrics",
    "golden_answer",
    "generated_answer",
    "raw_reply",
]


def _load_predictions(pred_path: Path) -> list[PredictionRecord]:
    if not pred_path.is_file():
        raise FileNotFoundError(f"Saved predictions file not found: {pred_path}")

    preds: list[PredictionRecord] = []
    seen_ids: set[str] = set()
    with pred_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            payload = json.loads(line)
            rec = PredictionRecord.model_validate(payload)
            if rec.id in seen_ids:
                raise ValueError(f"Duplicate prediction id {rec.id!r} in {pred_path} at line {line_no}")
            seen_ids.add(rec.id)
            preds.append(rec)

    if not preds:
        raise ValueError(f"No prediction records found in {pred_path}")
    return preds


def _load_run_metadata(exp_dir: Path) -> RunMetadata | None:
    meta_path = exp_dir / "run_metadata.json"
    if not meta_path.is_file():
        return None
    return RunMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))


def _load_embedder_for_stage2(backend: str) -> Any:
    """Reuse backend Embedder exclusively for Stage 2 embedding similarity (no RAG or LLM)."""
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    from app.retrieval.embedding import get_embedder

    return get_embedder(backend)


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _write_eval_jsonl(results: Sequence[QuestionEvalResult], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in results:
            f.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")


def _write_eval_csv(results: Sequence[QuestionEvalResult], path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EVAL_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            dumped = row.model_dump(mode="json")
            writer.writerow({col: _csv_cell(dumped.get(col)) for col in EVAL_CSV_COLUMNS})


def _render_markdown_summary(
    *,
    report: dict[str, Any],
    config: EvaluationRunConfig,
    run_meta: RunMetadata | None,
    eval_dir: Path,
) -> str:
    lines: list[str] = [
        f"# Evaluation Summary — `{config.experiment_id}`",
        "",
        f"- **Stage:** Stage 2 (offline evaluation of saved predictions; **0 RAG / Qdrant / LLM calls**)",
        f"- **Evaluation Mode:** `{config.mode}`",
        f"- **K Values:** `{config.k_values}`",
        f"- **Embedding Metrics Enabled:** `{config.enable_embedding_metrics}`",
        f"- **Output Directory:** `{eval_dir}`",
    ]
    if run_meta is not None:
        lines.extend(
            [
                f"- **Stage 1 Mode:** `{run_meta.mode}` (`retrieval_mode={run_meta.retrieval_mode}`, `top_k={run_meta.top_k}`, `min_score_gate={run_meta.min_score_gate}`)",
                f"- **Embedding Model (Stage 1):** `{run_meta.embedding_model}`",
                f"- **Generation Model (Stage 1):** `{run_meta.generation_model}`",
                f"- **Dataset SHA-256:** `{run_meta.dataset_sha256}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Execution Counts",
            "",
            f"- Total evaluated questions: **{report['total_evaluated_questions']}**",
            f"- Succeeded predictions: **{report['succeeded_questions']}**",
            f"- Failed or missing predictions: **{report['failed_or_missing_questions']}**",
            "",
            f"> **Important:** {report['overall_no_composite_score_notice']}",
            "",
        ]
    )

    overall = report["overall"]
    if "retrieval_metrics" in overall and overall["retrieval_metrics"]:
        lines.extend(
            [
                "## Overall Retrieval Metrics (Non-Unanswerable Queries With Supporting Ground Truth)",
                "",
                "| Metric | Mean | n | Denominator | Method |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for mname, info in overall["retrieval_metrics"].items():
            mean_str = f"{info['mean']:.4f}" if info["mean"] is not None else "N/A"
            lines.append(
                f"| `{mname}` | {mean_str} | {info['count']} | {info['denominator']} | `{info['method']}` |"
            )
        lines.append("")

    if "context_gate_diagnostics" in overall and overall["context_gate_diagnostics"].get("count", 0) > 0:
        cg = overall["context_gate_diagnostics"]
        lines.extend(
            [
                "## MIN_SCORE Context Gate Diagnostics",
                "",
                f"- Total retrieved chunks: **{cg['total_retrieved_chunks']}**",
                f"- Chunks passing `MIN_SCORE` gate (sent to LLM): **{cg['total_passed_gate_chunks']}**",
                f"- BM25-only hits filtered out by gate (`dense_score=None`): **{cg['total_bm25_only_filtered_chunks']}**",
                f"- Supporting chunks retrieved: **{cg['supporting_chunks_retrieved_total']}** | Passed gate: **{cg['supporting_chunks_passed_gate_total']}** | Dropped by gate: **{cg['supporting_chunks_dropped_by_gate_total']}**",
                "",
            ]
        )

    if "unanswerable_retrieval_diagnostics" in overall and overall["unanswerable_retrieval_diagnostics"].get("count", 0) > 0:
        ud = overall["unanswerable_retrieval_diagnostics"]
        lines.extend(
            [
                "## Unanswerable Retrieval Behavior (Reported Separately)",
                "",
                f"- Unanswerable count: **{ud['count']}**",
                f"- Zero chunks passed `MIN_SCORE`: **{ud['zero_passed_gate_count']}** ({ud['zero_passed_gate_rate']:.2%})",
                f"- Mean max dense score: **{ud['mean_max_dense_score']}**",
                "",
            ]
        )

    if "generation_metrics" in overall and overall["generation_metrics"]:
        lines.extend(
            [
                "## Overall Generation Metrics (Individual Metrics Only)",
                "",
                "| Metric | Mean | n | Denominator | Method |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for mname, info in overall["generation_metrics"].items():
            mean_str = f"{info['mean']:.4f}" if info["mean"] is not None else "N/A"
            lines.append(
                f"| `{mname}` | {mean_str} | {info['count']} | {info['denominator']} | `{info['method']}` |"
            )
        lines.append("")

    if "abstention_and_behavior_metrics" in overall:
        ab = overall["abstention_and_behavior_metrics"]
        lines.extend(
            [
                "## Abstention, Partially Answerable & Ambiguous Metrics",
                "",
                f"- **Unanswerable (`n={ab['unanswerable']['count']}`):** Abstention Accuracy = `{ab['unanswerable']['abstention_accuracy']}`, False Answer Rate = `{ab['unanswerable']['false_answer_rate']}`",
                f"- **Answerable (`n={ab['answerable']['count']}`):** False Abstention Rate = `{ab['answerable']['false_abstention_rate']}`, Selective Deterministic Fact Accuracy = `{ab['answerable']['selective_deterministic_fact_accuracy']}` (`n={ab['answerable']['selective_fact_checked_count']}`)",
                f"- **Coverage (Answerable + Unanswerable, `n={ab['overall_answerable_plus_unanswerable']['count']}`):** `{ab['overall_answerable_plus_unanswerable']['coverage']}`",
                f"- **Partially Answerable (`n={ab['partially_answerable']['count']}`):** Answered Rate = `{ab['partially_answerable']['answered_rate']}`, Missing-Info Disclosure Rate = `{ab['partially_answerable']['missing_info_disclosure_rate']}`",
                f"- **Ambiguous (`n={ab['ambiguous']['count']}`):** Clarification Rate (Final) = `{ab['ambiguous']['clarification_rate_final_answer']}`, Clarification Rate (Raw Reply) = `{ab['ambiguous']['clarification_rate_raw_reply']}`, Guessed Rate = `{ab['ambiguous']['guessed_without_clarification_rate']}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Unavailable Metrics (Require Manual Review / Not Calculated Automatically)",
            "",
        ]
    )
    for mname, info in report["unavailable_metrics"].items():
        lines.append(f"- **`{mname}`** (`{info['status']}`): {info['explanation']}")
    lines.append("")
    return "\n".join(lines)


def run_offline_evaluation(
    config: EvaluationRunConfig,
    *,
    embedder: Any | None = None,
) -> tuple[Path, list[QuestionEvalResult], dict[str, Any]]:
    """Evaluate saved Stage 1 predictions without calling RAG retrieval or any LLM."""
    exp_dir = config.results_dir / config.experiment_id
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    run_meta = _load_run_metadata(exp_dir)
    if run_meta is not None and config.mode in ("generation", "end_to_end") and run_meta.mode == "retrieval":
        raise ValueError(
            f"Experiment {config.experiment_id!r} was generated in 'retrieval' mode and has no generated answers; "
            "evaluate it with --mode retrieval."
        )

    golden_records = load_golden_dataset(config.dataset_path, validate_chunks=False)
    golden_by_id: dict[str, GoldenRecord] = {r.id: r for r in golden_records}
    predictions = _load_predictions(exp_dir / "predictions.jsonl")

    missing_in_golden = [p.id for p in predictions if p.id not in golden_by_id]
    if missing_in_golden:
        raise ValueError(
            f"Prediction ID(s) not found in Golden Dataset: {missing_in_golden[:10]}"
        )

    dataset_sha = compute_file_sha256(config.dataset_path)
    if run_meta is not None and run_meta.dataset_sha256 != dataset_sha:
        logger.warning(
            "Dataset SHA-256 changed since Stage 1 (%s -> %s)",
            run_meta.dataset_sha256,
            dataset_sha,
        )

    active_embedder = embedder
    if active_embedder is None and config.enable_embedding_metrics and config.mode in ("generation", "end_to_end"):
        active_embedder = _load_embedder_for_stage2(config.embedding_backend)

    embedding_cache: dict[str, list[float]] = {}
    eval_results: list[QuestionEvalResult] = []
    unavailable_block = unavailable_metrics_block()

    for pred in predictions:
        gold = golden_by_id[pred.id]
        ret_failed = pred.retrieval_status == "error"
        gen_failed = config.mode in ("generation", "end_to_end") and (
            pred.generation_status in ("error", "skipped_retrieval_only") or pred.generated_answer is None
        )
        has_failed = ret_failed or gen_failed

        if config.mode in ("retrieval", "end_to_end") and not ret_failed:
            ret_metrics, gate_diag = compute_retrieval_metrics(gold, pred, config.k_values)
        else:
            ret_metrics, gate_diag = {}, {}

        if config.mode in ("generation", "end_to_end") and not gen_failed:
            gen_metrics, actual_behavior, behavior_match = compute_generation_metrics(
                gold,
                pred,
                embedder=active_embedder,
                embedding_cache=embedding_cache,
            )
        else:
            gen_metrics = {}
            actual_behavior = "execution_error" if has_failed else "retrieval_only"
            behavior_match = None

        exec_status = "failed" if has_failed else "ok"
        errors = list(pred.execution_errors)
        if gen_failed and pred.generated_answer is None and not errors:
            errors.append(f"Missing generated_answer (generation_status={pred.generation_status})")

        eval_results.append(
            QuestionEvalResult(
                id=gold.id,
                question=gold.question,
                language=gold.language,
                effective_generator_language=pred.effective_generator_language,
                language_limitation_note=pred.language_limitation_note,
                question_type=gold.question_type,
                difficulty=gold.difficulty,
                answerability=gold.answerability,
                expected_behavior=gold.expected_behavior,
                golden_answer=gold.golden_answer,
                supporting_chunk_ids=[sc.chunk_id for sc in gold.supporting_chunks],
                retrieved_chunk_ids=pred.retrieved_chunk_ids,
                passed_gate_chunk_ids=pred.passed_gate_chunk_ids,
                retrieval_scores=pred.retrieval_scores,
                generated_answer=pred.generated_answer,
                raw_reply=pred.raw_reply,
                actual_behavior=actual_behavior,
                behavior_match=behavior_match,
                retrieval_metrics=ret_metrics,
                context_gate_diagnostics=gate_diag,
                generation_metrics=gen_metrics,
                unavailable_metrics=unavailable_block,
                execution_status=exec_status,
                error_details=errors,
            )
        )

    aggregate = aggregate_results(eval_results, mode=config.mode)
    aggregate["evaluation_metadata"] = {
        "experiment_id": config.experiment_id,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_mode": config.mode,
        "k_values": config.k_values,
        "enable_embedding_metrics": config.enable_embedding_metrics,
        "embedding_model_for_eval": getattr(active_embedder, "name", None) if active_embedder else None,
        "dataset_path": str(config.dataset_path),
        "dataset_sha256": dataset_sha,
        "prediction_count_matches_run_metadata": (
            len(predictions) == run_meta.selected_records if run_meta is not None else None
        ),
        "stage1_run_metadata": run_meta.model_dump(mode="json") if run_meta else None,
        "llm_called_during_evaluation": False,
        "rag_pipeline_called_during_evaluation": False,
    }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag = f"_{config.eval_tag}" if config.eval_tag else ""
    base_name = f"eval_{stamp}_{config.mode}{tag}"
    eval_dir = exp_dir / base_name
    suffix = 1
    while eval_dir.exists():
        suffix += 1
        eval_dir = exp_dir / f"{base_name}_{suffix}"
    eval_dir.mkdir(parents=True, exist_ok=False)

    _write_eval_jsonl(eval_results, eval_dir / "eval_results.jsonl")
    _write_eval_csv(eval_results, eval_dir / "eval_results.csv")
    (eval_dir / "summary_report.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (eval_dir / "summary_report.md").write_text(
        _render_markdown_summary(
            report=aggregate,
            config=config,
            run_meta=run_meta,
            eval_dir=eval_dir,
        ),
        encoding="utf-8",
    )
    return eval_dir, eval_results, aggregate


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 2: Offline evaluation of saved Stage 1 predictions (no RAG or LLM calls)."
    )
    ap.add_argument("--experiment", required=True, help="Experiment directory name under evaluation/Results/")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--mode", choices=["retrieval", "generation", "end_to_end"], default="end_to_end")
    ap.add_argument("--k-values", nargs="+", type=int, default=[3, 5, 10])
    ap.add_argument("--enable-embeddings", action="store_true", help="Enable embedding-based similarity & relevancy metrics")
    ap.add_argument("--embedding-backend", default=None, help="bge-m3 | hash")
    ap.add_argument("--eval-tag", default=None, help="Optional label appended to eval output directory")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = _build_parser().parse_args(argv)
    kwargs: dict[str, Any] = {
        "dataset_path": args.dataset,
        "results_dir": args.results_dir,
        "experiment_id": args.experiment,
        "mode": args.mode,  # type: ignore[arg-type]
        "k_values": list(args.k_values),
        "enable_embedding_metrics": args.enable_embeddings,
        "eval_tag": args.eval_tag,
    }
    if args.embedding_backend is not None:
        kwargs["embedding_backend"] = args.embedding_backend

    cfg = EvaluationRunConfig(**kwargs)
    eval_dir, _, aggregate = run_offline_evaluation(cfg)

    print(
        json.dumps(
            {
                "stage": "2_offline_evaluation_complete",
                "experiment_id": cfg.experiment_id,
                "eval_dir": str(eval_dir),
                "eval_results_jsonl": str(eval_dir / "eval_results.jsonl"),
                "eval_results_csv": str(eval_dir / "eval_results.csv"),
                "summary_report_json": str(eval_dir / "summary_report.json"),
                "summary_report_md": str(eval_dir / "summary_report.md"),
                "total_evaluated_questions": aggregate["total_evaluated_questions"],
                "succeeded_questions": aggregate["succeeded_questions"],
                "failed_or_missing_questions": aggregate["failed_or_missing_questions"],
                "llm_called_during_evaluation": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
