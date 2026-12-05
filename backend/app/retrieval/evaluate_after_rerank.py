"""Evaluate retrieval quality AFTER Reciprocal Rank Fusion (RRF) reranking.

Reuses the exact benchmark dataset (docs/retrieval_eval_queries_expanded.jsonl),
corpus (data/chunked/chunks.jsonl or --live-qdrant), and ranking metrics from
backend/app/retrieval/evaluate.py, then runs backend/app/retrieval/reranker.py
on the dense + sparse candidate lists and reports side-by-side comparisons.

How to run (from repository root):
    # 1. Full evaluation with BGE-M3 (in-memory exact dense + BM25 + RRF rerank):
    python -m backend.app.retrieval.evaluate_after_rerank --backend bge-m3

    # 2. Save full JSON report to a file:
    python -m backend.app.retrieval.evaluate_after_rerank --backend bge-m3 --output docs/retrieval_eval_after_rerank.json

    # 3. Quick offline smoke run using the hash embedder (no 2 GB model needed):
    python -m backend.app.retrieval.evaluate_after_rerank --backend hash

    # 4. Evaluate against a live Qdrant collection:
    python -m backend.app.retrieval.evaluate_after_rerank --backend bge-m3 --live-qdrant

    # 5. Tune RRF weights / k / per-record cap:
    python -m backend.app.retrieval.evaluate_after_rerank --backend bge-m3 --rrf-k 60 --dense-weight 1.0 --sparse-weight 1.0 --max-chunks-per-record 0
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
from time import perf_counter
from typing import Any

from .. import config
from .embedding import Embedder
from .evaluate import (
    CachingQueryEmbedder,
    EXPANDED_QUERIES,
    _aggregate,
    _derive_formulation,
    _derive_intent,
    _score_query_ranking,
    _setup_eval_components,
)
from .query_processor import QueryProcessor
from .reranker import ReciprocalRankFusionReranker
from .retriever import BM25SparseIndex, Retriever, matches_filters
from .vector_store import DEFAULT_CHUNKS, ROOT, load_chunks

_COMPARISON_METRICS = (
    "hit@1",
    "hit@5",
    "hit@10",
    "recall@1",
    "recall@5",
    "recall@10",
    "precision@1",
    "precision@5",
    "precision@10",
    "ndcg@5",
    "ndcg@10",
    "mrr@10",
)


def _group_and_aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_intent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_formulation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_initiative: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        by_lang[row["language"]].append(row)
        by_split[row["split"]].append(row)
        by_intent[row["intent"]].append(row)
        by_formulation[row["formulation"]].append(row)
        for init in row["initiatives"]:
            by_initiative[init].append(row)

    return {
        "overall": _aggregate(rows),
        "by_language": {lang: _aggregate(r) for lang, r in sorted(by_lang.items())},
        "by_split": {sp: _aggregate(r) for sp, r in sorted(by_split.items())},
        "by_intent": {it: _aggregate(r) for it, r in sorted(by_intent.items())},
        "by_formulation": {fm: _aggregate(r) for fm, r in sorted(by_formulation.items())},
        "by_initiative": {ini: _aggregate(r) for ini, r in sorted(by_initiative.items())},
    }


def _make_eval_row(
    q: dict[str, Any],
    *,
    ranked_records: list[str],
    latency_ms: float,
    candidate_count: int,
    result_count: int,
) -> dict[str, Any]:
    relevant = set(q["source_record_ids"])
    return {
        "query_id": q["query_id"],
        "language": q["language"],
        "split": q["split"],
        "category": q["category"],
        "intent": _derive_intent(q),
        "formulation": _derive_formulation(q),
        "initiatives": list(q.get("initiatives") or []),
        "latency_ms": latency_ms,
        "candidate_count": candidate_count,
        "result_count": result_count,
        "metrics": _score_query_ranking(ranked_records, relevant),
    }


def _delta_against(
    reranked_overall: dict[str, Any],
    baseline_overall: dict[str, Any],
) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for metric in _COMPARISON_METRICS:
        if metric in reranked_overall and metric in baseline_overall:
            deltas[metric] = round(
                float(reranked_overall[metric]) - float(baseline_overall[metric]), 4
            )
    return deltas


def run_evaluation_after_rerank(
    *,
    chunks_path: Path = DEFAULT_CHUNKS,
    queries_path: Path = EXPANDED_QUERIES,
    backend: str = "bge-m3",
    top_k: int = 10,
    dense_top_k: int = 20,
    sparse_top_k: int = 20,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    max_chunks_per_record: int = 0,
    deduplicate_text: bool = True,
    auto_filters: bool = True,
    dense_min_score: float = 0.0,
    live_qdrant: bool = False,
    vector_store: Any | None = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Evaluate dense, sparse, baseline hybrid, and RRF-reranked retrieval on identical data."""
    chunks = [] if live_qdrant else load_chunks(chunks_path)
    all_queries = [
        json.loads(line)
        for line in queries_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    answerable = [q for q in all_queries if q.get("answerability") == "answerable"]
    non_answerable = [q for q in all_queries if q.get("answerability") != "answerable"]

    setup = _setup_eval_components(
        chunks=chunks,
        backend=backend,
        top_k=top_k,
        dense_top_k=dense_top_k,
        sparse_top_k=sparse_top_k,
        rrf_k=rrf_k,
        dense_min_score=dense_min_score,
        max_chunks_per_record=max_chunks_per_record,
        live_qdrant=live_qdrant,
        cache_queries=True,
        vector_store=vector_store,
        embedder=embedder,
    )
    retriever: Retriever = setup["retriever"]
    caching_embedder: CachingQueryEmbedder = setup["eval_embedder"]
    sparse_index: BM25SparseIndex = setup["sparse_index"]
    qp: QueryProcessor = retriever.query_processor

    reranker = ReciprocalRankFusionReranker(
        rrf_k=rrf_k,
        min_score=config.HYBRID_MIN_SCORE,
        default_top_k=top_k,
        max_chunks_per_record=max_chunks_per_record or None,
        deduplicate_text=deduplicate_text,
    )

    # Pre-warm query embeddings so latency matches evaluate.py.
    for q in answerable + non_answerable:
        pq = qp.process(
            q["query"],
            conversation_context=q.get("conversation_context"),
            enable_auto_filters=auto_filters,
        )
        caching_embedder.embed_query(pq.dense_query)

    filter_false_exclusions = 0
    for q in answerable:
        pq = qp.process(
            q["query"],
            conversation_context=q.get("conversation_context"),
            enable_auto_filters=auto_filters,
        )
        rel_ids = set(q["source_record_ids"])
        matching_rel = [
            doc
            for doc in sparse_index.docs
            if doc.get("record_id") in rel_ids and matches_filters(doc, pq.filters)
        ]
        if not matching_rel:
            filter_false_exclusions += 1

    dense_rows: list[dict[str, Any]] = []
    sparse_rows: list[dict[str, Any]] = []
    baseline_hybrid_rows: list[dict[str, Any]] = []
    reranked_rows: list[dict[str, Any]] = []

    candidate_dense_k = max(dense_top_k, top_k)
    candidate_sparse_k = max(sparse_top_k, top_k)

    for q in answerable:
        ctx = q.get("conversation_context")

        dense_resp = retriever.retrieve(
            q["query"],
            mode="dense",
            top_k=candidate_dense_k,
            conversation_context=ctx,
            auto_filters=auto_filters,
        )
        sparse_resp = retriever.retrieve(
            q["query"],
            mode="sparse",
            top_k=candidate_sparse_k,
            conversation_context=ctx,
            auto_filters=auto_filters,
        )
        baseline_hyb_resp = retriever.retrieve(
            q["query"],
            mode="hybrid",
            top_k=top_k,
            conversation_context=ctx,
            auto_filters=auto_filters,
        )

        t_rr0 = perf_counter()
        reranked_hits = reranker.rerank_hybrid(
            dense_resp.hits,
            sparse_resp.hits,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
            top_k=top_k,
        )
        rerank_ms = (perf_counter() - t_rr0) * 1000.0

        dense_top = dense_resp.hits[:top_k]
        sparse_top = sparse_resp.hits[:top_k]

        dense_rows.append(
            _make_eval_row(
                q,
                ranked_records=[h.record_id or "" for h in dense_top],
                latency_ms=dense_resp.latency_ms,
                candidate_count=dense_resp.dense_candidate_count,
                result_count=len(dense_top),
            )
        )
        sparse_rows.append(
            _make_eval_row(
                q,
                ranked_records=[h.record_id or "" for h in sparse_top],
                latency_ms=sparse_resp.latency_ms,
                candidate_count=sparse_resp.sparse_candidate_count,
                result_count=len(sparse_top),
            )
        )
        baseline_hybrid_rows.append(
            _make_eval_row(
                q,
                ranked_records=[h.record_id or "" for h in baseline_hyb_resp.hits],
                latency_ms=baseline_hyb_resp.latency_ms,
                candidate_count=(
                    baseline_hyb_resp.dense_candidate_count
                    + baseline_hyb_resp.sparse_candidate_count
                ),
                result_count=len(baseline_hyb_resp.hits),
            )
        )
        reranked_rows.append(
            _make_eval_row(
                q,
                ranked_records=[str(h.get("record_id") or "") for h in reranked_hits],
                latency_ms=dense_resp.latency_ms + sparse_resp.latency_ms + rerank_ms,
                candidate_count=len(dense_resp.hits) + len(sparse_resp.hits),
                result_count=len(reranked_hits),
            )
        )

    modes_report = {
        "dense": _group_and_aggregate(dense_rows),
        "sparse": _group_and_aggregate(sparse_rows),
        "baseline_hybrid": _group_and_aggregate(baseline_hybrid_rows),
        "reranked_rrf": _group_and_aggregate(reranked_rows),
    }

    reranked_overall = modes_report["reranked_rrf"]["overall"]
    comparison_vs_baseline = {
        "reranked_vs_dense": _delta_against(
            reranked_overall, modes_report["dense"]["overall"]
        ),
        "reranked_vs_sparse": _delta_against(
            reranked_overall, modes_report["sparse"]["overall"]
        ),
        "reranked_vs_baseline_hybrid": _delta_against(
            reranked_overall, modes_report["baseline_hybrid"]["overall"]
        ),
    }

    answerability_counts: dict[str, int] = defaultdict(int)
    for q in all_queries:
        answerability_counts[str(q.get("answerability") or "unknown")] += 1

    non_answerable_diag: dict[str, Any] = {}
    if non_answerable:
        diag_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        diag_k = min(top_k, 5)
        for q in non_answerable:
            ctx = q.get("conversation_context")
            d_resp = retriever.retrieve(
                q["query"],
                mode="dense",
                top_k=candidate_dense_k,
                conversation_context=ctx,
                auto_filters=auto_filters,
            )
            s_resp = retriever.retrieve(
                q["query"],
                mode="sparse",
                top_k=candidate_sparse_k,
                conversation_context=ctx,
                auto_filters=auto_filters,
            )
            rr_hits = reranker.rerank_hybrid(
                d_resp.hits,
                s_resp.hits,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
                top_k=diag_k,
            )
            dense_vals = [
                float(h["dense_score"])
                for h in rr_hits
                if h.get("dense_score") is not None
            ]
            max_dense = max(dense_vals) if dense_vals else None
            below_dense = max_dense is not None and max_dense < retriever.dense_min_score
            if not rr_hits:
                status = "needs_clarification" if d_resp.query.needs_clarification else "no_results"
            elif d_resp.query.needs_clarification:
                status = "needs_clarification"
            else:
                status = "ok"

            diag_by_type[str(q.get("answerability"))].append(
                {
                    "query_id": q["query_id"],
                    "result_status": status,
                    "needs_clarification": d_resp.query.needs_clarification,
                    "hit_count": len(rr_hits),
                    "max_dense_score": round(max_dense, 4) if max_dense is not None else None,
                    "below_dense_threshold": below_dense,
                }
            )

        for ans_type, items in sorted(diag_by_type.items()):
            dense_vals = [
                x["max_dense_score"] for x in items if x["max_dense_score"] is not None
            ]
            non_answerable_diag[ans_type] = {
                "queries": len(items),
                "sample_size_sufficient": len(items) >= 5,
                "needs_clarification_count": sum(
                    1 for x in items if x["needs_clarification"]
                ),
                "mean_max_dense_score": (
                    round(statistics.mean(dense_vals), 4) if dense_vals else None
                ),
                "below_dense_threshold_count": sum(
                    1 for x in items if x["below_dense_threshold"]
                ),
                "samples": items,
            }

    all_initiatives = {ini for q in all_queries for ini in (q.get("initiatives") or [])}
    report: dict[str, Any] = {
        "benchmark": (
            str(queries_path.relative_to(ROOT))
            if queries_path.is_relative_to(ROOT)
            else str(queries_path)
        ),
        "corpus": (
            f"qdrant:{setup['backend_meta']['qdrant_info'].get('collection')}"
            if live_qdrant
            else (
                str(chunks_path.relative_to(ROOT))
                if chunks_path.is_relative_to(ROOT)
                else str(chunks_path)
            )
        ),
        "vector_store_mode": setup["backend_meta"]["vector_store_mode"],
        "indexable_chunks": setup["backend_meta"]["indexable_chunks"],
        "total_queries": len(all_queries),
        "scored_answerable_queries": len(answerable),
        "answerability_counts": dict(sorted(answerability_counts.items())),
        "initiatives_represented": len(all_initiatives),
        "non_answerable_diagnostics_reranked": non_answerable_diag,
        "embedding_backend": caching_embedder.name,
        "embedding_dim": caching_embedder.dim,
        "config": {
            "top_k": top_k,
            "dense_top_k": dense_top_k,
            "sparse_top_k": sparse_top_k,
            "rrf_k": rrf_k,
            "dense_weight": dense_weight,
            "sparse_weight": sparse_weight,
            "max_chunks_per_record": max_chunks_per_record,
            "deduplicate_text": deduplicate_text,
            "auto_filters": auto_filters,
            "dense_min_score": dense_min_score,
            "bm25_k1": config.BM25_K1,
            "bm25_b": config.BM25_B,
        },
        "index_build_seconds": {
            "dense": round(setup["dense_index_s"], 3),
            "sparse": round(setup["sparse_index_s"], 3),
        },
        "mean_query_encode_ms": (
            round(statistics.mean(caching_embedder.encode_latencies_ms), 2)
            if caching_embedder.encode_latencies_ms
            else 0.0
        ),
        "filter_false_exclusions": filter_false_exclusions,
        "comparison_vs_baseline": comparison_vs_baseline,
        "modes": modes_report,
    }
    if live_qdrant:
        report["qdrant_info"] = setup["backend_meta"]["qdrant_info"]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Dense, Sparse, Baseline Hybrid, and RRF-Reranked retrieval."
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=EXPANDED_QUERIES,
        help="Path to evaluation JSONL queries file",
    )
    parser.add_argument("--backend", default="bge-m3", help="bge-m3 | hash")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--dense-top-k", type=int, default=20)
    parser.add_argument("--sparse-top-k", type=int, default=20)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--sparse-weight", type=float, default=1.0)
    parser.add_argument("--max-chunks-per-record", type=int, default=0)
    parser.add_argument("--no-deduplicate-text", action="store_true")
    parser.add_argument("--dense-min-score", type=float, default=0.0)
    parser.add_argument("--no-auto-filters", action="store_true")
    parser.add_argument(
        "--live-qdrant",
        action="store_true",
        help="Evaluate against live Qdrant VectorStore instead of in-memory ExactDenseVectorStore.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = run_evaluation_after_rerank(
        queries_path=args.queries,
        backend=args.backend,
        top_k=args.top_k,
        dense_top_k=args.dense_top_k,
        sparse_top_k=args.sparse_top_k,
        rrf_k=args.rrf_k,
        dense_weight=args.dense_weight,
        sparse_weight=args.sparse_weight,
        max_chunks_per_record=args.max_chunks_per_record,
        deduplicate_text=not args.no_deduplicate_text,
        dense_min_score=args.dense_min_score,
        auto_filters=not args.no_auto_filters,
        live_qdrant=args.live_qdrant,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
