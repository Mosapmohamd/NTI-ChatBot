"""Reproducible retrieval evaluation harness for Dense, Sparse, and Hybrid search.

Evaluates QueryProcessor + Retriever against the frozen benchmark
in evals/chunking_eval_queries.jsonl and chunks in data/chunked/chunks.jsonl.

Usage (from repository root):
    python -m backend.app.retrieval.evaluate --backend bge-m3 --output docs/retrieval_eval_bge_m3.json
    python -m backend.app.retrieval.evaluate --live-qdrant --output docs/retrieval_eval_live_qdrant.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import statistics
from time import perf_counter
from typing import Any

import numpy as np

from .. import config
from .embedding import Embedder, get_embedder
from .query_processor import MetadataFilters, QueryProcessor
from .retriever import BM25SparseIndex, Retriever, matches_filters
from .vector_store import DEFAULT_CHUNKS, ROOT, VectorStore, load_chunks, to_payload

DEFAULT_QUERIES = ROOT / "evals" / "chunking_eval_queries.jsonl"


class ExactDenseVectorStore:
    """In-memory exact cosine store replicating VectorStore.search() over BGE-M3 vectors."""

    alias = "nti_chunks_eval"

    def __init__(self, chunks: list[dict[str, Any]], embedder: Embedder) -> None:
        self.payloads = [to_payload(c, embedder.name) for c in chunks]
        texts = [c["embedding_text"] for c in chunks]
        vecs = embedder.embed_documents(texts)
        self.matrix = np.asarray(vecs, dtype=np.float32)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        *,
        language: str | None = None,
        initiative_id: str | None = None,
        record_type: str | None = None,
        section_type: str | None = None,
        min_score: float | None = None,
        category_id: str | None = None,
        track_code: str | None = None,
        audience: str | None = None,
        student_year: int | None = None,
        years_since_graduation: int | None = None,
    ) -> list[dict[str, Any]]:
        flt = MetadataFilters(
            language=language,
            initiative_id=initiative_id,
            record_type=record_type,
            section_type=section_type,
            category_id=category_id,
            track_code=track_code,
            audience=audience,  # type: ignore[arg-type]
            student_year=student_year,
            years_since_graduation=years_since_graduation,
        )
        q = np.asarray(query_vector, dtype=np.float32)
        scores = self.matrix @ q
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for idx, payload in enumerate(self.payloads):
            s = float(scores[idx])
            if min_score is not None and s < min_score:
                continue
            if not matches_filters(payload, flt):
                continue
            scored.append((s, str(payload.get("chunk_id") or idx), payload))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [{"score": s, **p} for s, _, p in scored[:top_k]]


class CachingQueryEmbedder:
    """Caches query vectors across modes so latency reflects pure retrieval & avoids duplicate work."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self._cache: dict[str, list[float]] = {}
        self.encode_latencies_ms: list[float] = []

    def embed_documents(self, texts):
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if text not in self._cache:
            t0 = perf_counter()
            self._cache[text] = self._inner.embed_query(text)
            self.encode_latencies_ms.append((perf_counter() - t0) * 1000.0)
        return self._cache[text]


def _score_query_ranking(ranked_record_ids: list[str], relevant_record_ids: set[str]) -> dict[str, float]:
    # Deduplicate by first occurrence of source record_id (matching evals/chunking_benchmark.py).
    unique_records: list[str] = []
    seen: set[str] = set()
    for rid in ranked_record_ids:
        if rid and rid not in seen:
            unique_records.append(rid)
            seen.add(rid)

    metrics: dict[str, float] = {}
    for k in (1, 5, 10):
        top_k_recs = unique_records[:k]
        hits = [1 if r in relevant_record_ids else 0 for r in top_k_recs]
        hit_count = sum(hits)
        metrics[f"hit@{k}"] = 1.0 if hit_count > 0 else 0.0
        metrics[f"recall@{k}"] = hit_count / len(relevant_record_ids)
        metrics[f"precision@{k}"] = hit_count / k
        if k > 1:
            ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant_record_ids))))
            dcg = sum(flag / math.log2(i + 2) for i, flag in enumerate(hits))
            metrics[f"ndcg@{k}"] = (dcg / ideal) if ideal > 0 else 0.0

    mrr = 0.0
    for rank, rid in enumerate(unique_records[:10], 1):
        if rid in relevant_record_ids:
            mrr = 1.0 / rank
            break
    metrics["mrr@10"] = mrr
    return metrics


def _derive_formulation(q: dict[str, Any]) -> str:
    if q.get("formulation"):
        return str(q["formulation"])
    diff = str(q.get("difficulty") or "").lower()
    cat = str(q.get("category") or "").lower()
    if diff == "multi-hop":
        return "comparison"
    if diff == "diagnostic":
        return "diagnostic"
    return "direct_faq" if cat == "faq" else "direct_query"


def _derive_intent(q: dict[str, Any]) -> str:
    if q.get("intent"):
        return str(q["intent"])
    ig = str(q.get("intent_group") or "").lower()
    cat = str(q.get("category") or "").lower()
    if any(k in ig for k in ("eligib", "employed", "nationality", "gpa", "allowance")):
        return "eligibility"
    if any(k in ig for k in ("comparison", "multi")):
        return "comparison"
    if any(k in ig for k in ("registr", "opening", "deadline", "start", "defer", "withdraw", "correction", "retest", "repeat", "interview", "result", "accepted", "preferences", "duplicate-account", "recovery")):
        return "application_and_registration"
    if any(k in ig for k in ("duration", "hours", "attendance", "practical", "certificate")):
        return "duration_and_format"
    if any(k in ig for k in ("url", "link", "contact", "about")):
        return "initiative_info_and_links"
    if cat == "diagnostic":
        return "diagnostic_or_unanswerable"
    return "technical_and_program_details"


def _aggregate(rows: list[dict[str, Any]], *, min_sample_size: int = 5) -> dict[str, Any]:
    if not rows:
        return {"queries": 0, "sample_size_sufficient": False}
    metric_keys = list(rows[0]["metrics"].keys())
    out: dict[str, Any] = {
        "queries": len(rows),
        "sample_size_sufficient": len(rows) >= min_sample_size,
    }
    if len(rows) < min_sample_size:
        out["sample_size_note"] = f"insufficient sample size (n={len(rows)} < {min_sample_size}); interpret with caution"
    for key in metric_keys:
        out[key] = round(statistics.mean(r["metrics"][key] for r in rows), 4)
    latencies = [r["latency_ms"] for r in rows]
    out["mean_latency_ms"] = round(statistics.mean(latencies), 3)
    out["p95_latency_ms"] = round(sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1], 3)
    out["mean_candidates"] = round(statistics.mean(r["candidate_count"] for r in rows), 2)
    out["mean_results"] = round(statistics.mean(r["result_count"] for r in rows), 2)
    return out


def _setup_eval_components(
    *,
    chunks: list[dict[str, Any]],
    backend: str,
    top_k: int,
    dense_top_k: int,
    sparse_top_k: int,
    rrf_k: int,
    dense_min_score: float,
    max_chunks_per_record: int,
    live_qdrant: bool,
    cache_queries: bool,
    vector_store: Any | None = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Initialize embedder, dense store, sparse BM25 index, and Retriever for eval runs."""
    t_init0 = perf_counter()
    raw_embedder = embedder or get_embedder(backend)
    model_init_s = perf_counter() - t_init0
    eval_embedder: Any = CachingQueryEmbedder(raw_embedder) if cache_queries else raw_embedder

    if live_qdrant:
        injected_store = vector_store is not None
        store = vector_store if injected_store else VectorStore()
        if (
            not injected_store
            and getattr(raw_embedder, "name", "") == "hash-test"
            and not os.environ.get("QDRANT_PATH")
        ):
            raise ValueError(
                "Refusing to run --live-qdrant evaluation with hash embedder against a real Qdrant server; "
                "use --backend bge-m3."
            )
        store_dim = getattr(store, "dim", raw_embedder.dim)
        if store_dim != raw_embedder.dim:
            raise ValueError(f"Embedder dim {raw_embedder.dim} != VectorStore dim {store_dim}.")
        qdrant_info = store.info()
        if not qdrant_info.get("collection") or int(qdrant_info.get("points", 0)) <= 0:
            raise RuntimeError(
                "Live Qdrant collection is missing or empty; populate it before running --live-qdrant evaluation."
            )
        dense_index_s = 0.0
        t_sp0 = perf_counter()
        sparse_index = BM25SparseIndex.from_vector_store(store)
        sparse_index_s = perf_counter() - t_sp0
        retriever = Retriever(
            embedder=eval_embedder,
            vector_store=store,
            sparse_index=sparse_index,
            query_processor=QueryProcessor(),
            sparse_source="vector_store",
            allow_chunks_fallback=False,
            fail_open=False,
            default_top_k=top_k,
            dense_top_k=dense_top_k,
            sparse_top_k=sparse_top_k,
            rrf_k=rrf_k,
            dense_min_score=dense_min_score,
            max_chunks_per_record=max_chunks_per_record,
        )
        backend_meta: dict[str, Any] = {
            "vector_store_mode": "live_qdrant",
            "qdrant_info": qdrant_info,
            "indexable_chunks": int(qdrant_info.get("points", sparse_index.size)),
        }
    else:
        t_idx0 = perf_counter()
        dense_store = ExactDenseVectorStore(chunks, eval_embedder)
        dense_index_s = perf_counter() - t_idx0
        t_sp0 = perf_counter()
        sparse_index = BM25SparseIndex([to_payload(c, "bm25") for c in chunks])
        sparse_index_s = perf_counter() - t_sp0
        retriever = Retriever(
            embedder=eval_embedder,
            vector_store=dense_store,  # type: ignore[arg-type]
            sparse_index=sparse_index,
            query_processor=QueryProcessor(),
            default_top_k=top_k,
            dense_top_k=dense_top_k,
            sparse_top_k=sparse_top_k,
            rrf_k=rrf_k,
            dense_min_score=dense_min_score,
            max_chunks_per_record=max_chunks_per_record,
        )
        backend_meta = {
            "vector_store_mode": "in_memory_exact",
            "indexable_chunks": len(chunks),
        }

    return {
        "retriever": retriever,
        "raw_embedder": raw_embedder,
        "eval_embedder": eval_embedder,
        "sparse_index": sparse_index,
        "model_init_s": model_init_s,
        "dense_index_s": dense_index_s,
        "sparse_index_s": sparse_index_s,
        "backend_meta": backend_meta,
    }


def run_evaluation(
    *,
    chunks_path: Path = DEFAULT_CHUNKS,
    queries_path: Path = DEFAULT_QUERIES,
    backend: str = "bge-m3",
    top_k: int = 10,
    dense_top_k: int = 20,
    sparse_top_k: int = 20,
    rrf_k: int = 60,
    auto_filters: bool = True,
    dense_min_score: float = 0.0,
    max_chunks_per_record: int = 0,
    live_qdrant: bool = False,
    vector_store: Any | None = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    chunks = [] if (live_qdrant and vector_store is not None) else (
        [] if live_qdrant else load_chunks(chunks_path)
    )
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
    qp = retriever.query_processor

    # Pre-warm query embeddings so per-mode latency reflects retrieval rather than cold model caching.
    for q in answerable + non_answerable:
        pq = qp.process(
            q["query"],
            conversation_context=q.get("conversation_context"),
            enable_auto_filters=auto_filters,
        )
        caching_embedder.embed_query(pq.dense_query)

    # Check filter correctness against ground truth records (uniformly over indexed payload docs).
    filter_false_exclusions = 0
    for q in answerable:
        pq = qp.process(
            q["query"],
            conversation_context=q.get("conversation_context"),
            enable_auto_filters=auto_filters,
        )
        rel_ids = set(q["source_record_ids"])
        matching_rel = [
            doc for doc in sparse_index.docs
            if doc.get("record_id") in rel_ids and matches_filters(doc, pq.filters)
        ]
        if not matching_rel:
            filter_false_exclusions += 1

    results_by_mode: dict[str, Any] = {}
    for mode in ("dense", "sparse", "hybrid"):
        per_query: list[dict[str, Any]] = []
        for q in answerable:
            resp = retriever.retrieve(
                q["query"],
                mode=mode,  # type: ignore[arg-type]
                top_k=top_k,
                conversation_context=q.get("conversation_context"),
                auto_filters=auto_filters,
            )
            ranked_records = [h.record_id or "" for h in resp.hits]
            relevant = set(q["source_record_ids"])
            q_metrics = _score_query_ranking(ranked_records, relevant)
            cand_count = (
                resp.dense_candidate_count
                if mode == "dense"
                else resp.sparse_candidate_count
                if mode == "sparse"
                else resp.dense_candidate_count + resp.sparse_candidate_count
            )
            per_query.append(
                {
                    "query_id": q["query_id"],
                    "language": q["language"],
                    "split": q["split"],
                    "category": q["category"],
                    "intent": _derive_intent(q),
                    "formulation": _derive_formulation(q),
                    "initiatives": list(q.get("initiatives") or []),
                    "latency_ms": resp.latency_ms,
                    "candidate_count": cand_count,
                    "result_count": len(resp.hits),
                    "metrics": q_metrics,
                }
            )

        by_lang = defaultdict(list)
        by_split = defaultdict(list)
        by_intent = defaultdict(list)
        by_formulation = defaultdict(list)
        by_initiative = defaultdict(list)
        for row in per_query:
            by_lang[row["language"]].append(row)
            by_split[row["split"]].append(row)
            by_intent[row["intent"]].append(row)
            by_formulation[row["formulation"]].append(row)
            for init in row["initiatives"]:
                by_initiative[init].append(row)

        results_by_mode[mode] = {
            "overall": _aggregate(per_query),
            "by_language": {lang: _aggregate(rows) for lang, rows in sorted(by_lang.items())},
            "by_split": {sp: _aggregate(rows) for sp, rows in sorted(by_split.items())},
            "by_intent": {it: _aggregate(rows) for it, rows in sorted(by_intent.items())},
            "by_formulation": {fm: _aggregate(rows) for fm, rows in sorted(by_formulation.items())},
            "by_initiative": {ini: _aggregate(rows) for ini, rows in sorted(by_initiative.items())},
        }

    # Diagnostic breakdown of answerable vs. unanswerable / snapshot / ambiguous queries
    answerability_counts = defaultdict(int)
    for q in all_queries:
        answerability_counts[str(q.get("answerability") or "unknown")] += 1
    non_answerable_diag: dict[str, Any] = {}
    if non_answerable:
        diag_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for q in non_answerable:
            resp = retriever.retrieve(
                q["query"],
                mode="hybrid",
                top_k=min(top_k, 5),
                conversation_context=q.get("conversation_context"),
                auto_filters=auto_filters,
            )
            diag_by_type[str(q.get("answerability"))].append(
                {
                    "query_id": q["query_id"],
                    "result_status": resp.result_status,
                    "needs_clarification": resp.query.needs_clarification,
                    "hit_count": len(resp.hits),
                    "max_dense_score": round(resp.max_dense_score, 4)
                    if resp.max_dense_score is not None
                    else None,
                    "below_dense_threshold": resp.below_dense_threshold,
                }
            )
        for ans_type, items in sorted(diag_by_type.items()):
            dense_vals = [x["max_dense_score"] for x in items if x["max_dense_score"] is not None]
            non_answerable_diag[ans_type] = {
                "queries": len(items),
                "sample_size_sufficient": len(items) >= 5,
                "needs_clarification_count": sum(1 for x in items if x["needs_clarification"]),
                "mean_max_dense_score": round(statistics.mean(dense_vals), 4) if dense_vals else None,
                "below_dense_threshold_count": sum(1 for x in items if x["below_dense_threshold"]),
                "samples": items,
            }

    all_initiatives = {ini for q in all_queries for ini in (q.get("initiatives") or [])}
    report: dict[str, Any] = {
        "benchmark": str(queries_path.relative_to(ROOT)) if queries_path.is_relative_to(ROOT) else str(queries_path),
        "corpus": (
            f"qdrant:{setup['backend_meta']['qdrant_info'].get('collection')}"
            if live_qdrant
            else (str(chunks_path.relative_to(ROOT)) if chunks_path.is_relative_to(ROOT) else str(chunks_path))
        ),
        "vector_store_mode": setup["backend_meta"]["vector_store_mode"],
        "indexable_chunks": setup["backend_meta"]["indexable_chunks"],
        "total_queries": len(all_queries),
        "scored_answerable_queries": len(answerable),
        "answerability_counts": dict(sorted(answerability_counts.items())),
        "initiatives_represented": len(all_initiatives),
        "non_answerable_diagnostics_hybrid": non_answerable_diag,
        "embedding_backend": caching_embedder.name,
        "embedding_dim": caching_embedder.dim,
        "config": {
            "top_k": top_k,
            "dense_top_k": dense_top_k,
            "sparse_top_k": sparse_top_k,
            "rrf_k": rrf_k,
            "auto_filters": auto_filters,
            "dense_min_score": dense_min_score,
            "max_chunks_per_record": max_chunks_per_record,
            "bm25_k1": config.BM25_K1,
            "bm25_b": config.BM25_B,
        },
        "index_build_seconds": {
            "dense": round(setup["dense_index_s"], 3),
            "sparse": round(setup["sparse_index_s"], 3),
        },
        "mean_query_encode_ms": round(statistics.mean(caching_embedder.encode_latencies_ms), 2)
        if caching_embedder.encode_latencies_ms
        else 0.0,
        "filter_false_exclusions": filter_false_exclusions,
        "modes": results_by_mode,
    }
    if live_qdrant:
        report["qdrant_info"] = setup["backend_meta"]["qdrant_info"]
    return report


def _percentile_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(values)
    p50 = statistics.median(ordered)
    p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
    return {
        "mean_ms": round(statistics.mean(ordered), 3),
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
    }


def run_latency_benchmark(
    *,
    chunks_path: Path = DEFAULT_CHUNKS,
    queries_path: Path = DEFAULT_QUERIES,
    backend: str = "bge-m3",
    top_k: int = 5,
    dense_top_k: int = 20,
    sparse_top_k: int = 20,
    rrf_k: int = 60,
    auto_filters: bool = True,
    live_qdrant: bool = False,
    vector_store: Any | None = None,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Measure uncached end-to-end query latency breakdown (cold-start vs warm queries)."""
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
        dense_min_score=config.DENSE_MIN_SCORE,
        max_chunks_per_record=config.MAX_CHUNKS_PER_RECORD,
        live_qdrant=live_qdrant,
        cache_queries=False,
        vector_store=vector_store,
        embedder=embedder,
    )
    retriever: Retriever = setup["retriever"]
    raw_embedder: Embedder = setup["raw_embedder"]

    stage_keys = (
        "query_processing_ms",
        "embedding_ms",
        "dense_search_ms",
        "sparse_search_ms",
        "fusion_ms",
        "selection_ms",
        "total_ms",
    )

    cold_start_by_mode: dict[str, dict[str, float]] = {}
    warm_by_mode: dict[str, dict[str, Any]] = {}

    for mode in ("dense", "sparse", "hybrid"):
        # Cold query: first uncached invocation for this mode right after setup.
        cold_resp = retriever.retrieve(
            answerable[0]["query"],
            mode=mode,  # type: ignore[arg-type]
            top_k=top_k,
            auto_filters=auto_filters,
        )
        cold_start_by_mode[mode] = dict(cold_resp.timings_ms)

        # Warm uncached end-to-end pass over all remaining answerable queries.
        buckets: dict[str, list[float]] = {k: [] for k in stage_keys}
        for q in answerable[1:]:
            resp = retriever.retrieve(
                q["query"],
                mode=mode,  # type: ignore[arg-type]
                top_k=top_k,
                auto_filters=auto_filters,
            )
            for k in stage_keys:
                buckets[k].append(float(resp.timings_ms.get(k, 0.0)))

        warm_by_mode[mode] = {
            "warm_query_count": len(answerable) - 1,
            "stages": {k: _percentile_summary(vals) for k, vals in buckets.items()},
        }

    report: dict[str, Any] = {
        "measurement_type": (
            "uncached_end_to_end_live_qdrant" if live_qdrant else "uncached_end_to_end_in_memory_dense"
        ),
        "vector_store_mode": setup["backend_meta"]["vector_store_mode"],
        "notes": (
            "Model initialization and index build are reported separately from query execution. "
            "Every query in the warm pass calls embedder.embed_query() uncached. "
            + (
                "Dense and sparse indexes run against live Qdrant."
                if live_qdrant
                else "Dense search runs against ExactDenseVectorStore in memory (no Qdrant HTTP round-trip)."
            )
        ),
        "embedding_backend": raw_embedder.name,
        "embedding_dim": raw_embedder.dim,
        "indexable_chunks": setup["backend_meta"]["indexable_chunks"],
        "initialization_seconds": {
            "model_load_s": round(setup["model_init_s"], 3),
            "dense_corpus_encode_s": round(setup["dense_index_s"], 3),
            "sparse_index_build_s": round(setup["sparse_index_s"], 3),
        },
        "config": {
            "top_k": top_k,
            "dense_top_k": dense_top_k,
            "sparse_top_k": sparse_top_k,
            "rrf_k": rrf_k,
            "auto_filters": auto_filters,
            "dense_min_score": config.DENSE_MIN_SCORE,
            "max_chunks_per_record": config.MAX_CHUNKS_PER_RECORD,
        },
        "cold_first_query_ms": cold_start_by_mode,
        "warm_queries": warm_by_mode,
    }
    if live_qdrant:
        report["qdrant_info"] = setup["backend_meta"]["qdrant_info"]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Dense, Sparse, and Hybrid retrieval.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES, help="Path to evaluation JSONL queries file")
    parser.add_argument("--backend", default="bge-m3", help="bge-m3 | hash")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--dense-top-k", type=int, default=20)
    parser.add_argument("--sparse-top-k", type=int, default=20)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--dense-min-score", type=float, default=0.0)
    parser.add_argument(
        "--max-chunks-per-record",
        type=int,
        default=0,
        help="Per-record result cap during evaluation (default: 0 = uncapped; runtime uses config.MAX_CHUNKS_PER_RECORD).",
    )
    parser.add_argument("--no-auto-filters", action="store_true")
    parser.add_argument(
        "--live-qdrant",
        action="store_true",
        help="Evaluate against live Qdrant VectorStore instead of in-memory ExactDenseVectorStore.",
    )
    parser.add_argument("--latency-report", action="store_true", help="Run uncached end-to-end latency breakdown")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.latency_report:
        report = run_latency_benchmark(
            queries_path=args.queries,
            backend=args.backend,
            top_k=args.top_k if args.top_k != 10 else 5,
            dense_top_k=args.dense_top_k,
            sparse_top_k=args.sparse_top_k,
            rrf_k=args.rrf_k,
            auto_filters=not args.no_auto_filters,
            live_qdrant=args.live_qdrant,
        )
    else:
        report = run_evaluation(
            queries_path=args.queries,
            backend=args.backend,
            top_k=args.top_k,
            dense_top_k=args.dense_top_k,
            sparse_top_k=args.sparse_top_k,
            rrf_k=args.rrf_k,
            dense_min_score=args.dense_min_score,
            max_chunks_per_record=args.max_chunks_per_record,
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
