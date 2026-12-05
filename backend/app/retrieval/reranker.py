"""Reciprocal Rank Fusion (RRF) reranker for NTI ChatBot retrieval chunks.

Fuses and reranks one or more ranked chunk lists (e.g. dense Qdrant results
and sparse BM25 results) using deterministic Reciprocal Rank Fusion:

    RRF(d) = sum_i(weight_i / (rrf_k + rank_i(d)))

This module is standalone and does not alter retriever.py or any other module.
"""

from __future__ import annotations

from collections import Counter
import hashlib
from typing import Any, Mapping, Sequence

from pydantic import BaseModel

try:
    from .. import config
except ImportError:  # pragma: no cover - standalone import fallback
    try:
        from app import config  # type: ignore
    except ImportError:
        from backend.app import config  # type: ignore

ChunkItem = Mapping[str, Any] | BaseModel


def _as_dict(item: ChunkItem) -> dict[str, Any]:
    """Convert a chunk dict or Pydantic model into a shallow mutable dict."""
    if isinstance(item, BaseModel):
        return item.model_dump()
    if isinstance(item, Mapping):
        return dict(item)
    raise TypeError(f"Unsupported chunk item type: {type(item).__name__}")


def chunk_identity(item: ChunkItem) -> str:
    """Return a stable, deterministic identifier for a chunk candidate."""
    data = _as_dict(item) if isinstance(item, BaseModel) else item
    cid = data.get("chunk_id") or data.get("id")
    if cid:
        return str(cid)
    rid = str(data.get("record_id") or "")
    text_hash = hashlib.sha256(str(data.get("text") or "").encode("utf-8")).hexdigest()[:16]
    return f"{rid}:{text_hash}"


def rrf_contribution(rank: int, *, rrf_k: int = 60, weight: float = 1.0) -> float:
    """Compute a single list's RRF score contribution for a 1-based rank."""
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}")
    if weight < 0:
        raise ValueError(f"weight must be >= 0, got {weight}")
    return float(weight) / float(rrf_k + rank)


def _validate_positive_int(value: int | None, name: str) -> None:
    if value is not None and (isinstance(value, bool) or value < 1):
        raise ValueError(f"{name} must be >= 1, got {value!r}")


def _resolve_weights(count: int, weights: Sequence[float] | None) -> list[float]:
    if weights is None:
        return [1.0] * count
    if len(weights) != count:
        raise ValueError(f"weights length ({len(weights)}) must match ranked_lists length ({count})")
    resolved = [float(w) for w in weights]
    if any(w < 0 for w in resolved):
        raise ValueError("All RRF weights must be non-negative")
    return resolved


def _resolve_list_names(count: int, list_names: Sequence[str] | None) -> list[str]:
    if list_names is None:
        return [f"list_{idx}" for idx in range(count)]
    if len(list_names) != count:
        raise ValueError(
            f"list_names length ({len(list_names)}) must match ranked_lists length ({count})"
        )
    return [str(name) for name in list_names]


class ReciprocalRankFusionReranker:
    """Rerank and fuse chunk candidate lists using Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        *,
        rrf_k: int | None = None,
        min_score: float | None = None,
        default_top_k: int | None = None,
        max_chunks_per_record: int | None = None,
        deduplicate_text: bool = True,
    ) -> None:
        resolved_k = config.RRF_K if rrf_k is None else rrf_k
        _validate_positive_int(resolved_k, "rrf_k")
        _validate_positive_int(default_top_k, "default_top_k")
        _validate_positive_int(max_chunks_per_record, "max_chunks_per_record")

        self.rrf_k: int = resolved_k
        self.min_score: float = config.HYBRID_MIN_SCORE if min_score is None else float(min_score)
        self.default_top_k: int | None = default_top_k
        self.max_chunks_per_record: int | None = max_chunks_per_record
        self.deduplicate_text: bool = deduplicate_text

    def rerank(
        self,
        ranked_lists: Sequence[Sequence[ChunkItem]],
        *,
        weights: Sequence[float] | None = None,
        list_names: Sequence[str] | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        max_chunks_per_record: int | None = None,
        deduplicate_text: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Fuse one or more ranked chunk lists via RRF and return reranked chunk dicts."""
        limit = self.default_top_k if top_k is None else top_k
        record_cap = (
            self.max_chunks_per_record if max_chunks_per_record is None else max_chunks_per_record
        )
        _validate_positive_int(limit, "top_k")
        _validate_positive_int(record_cap, "max_chunks_per_record")

        if not ranked_lists:
            return []

        resolved_weights = _resolve_weights(len(ranked_lists), weights)
        resolved_names = _resolve_list_names(len(ranked_lists), list_names)
        threshold = self.min_score if min_score is None else float(min_score)
        dedup_text = self.deduplicate_text if deduplicate_text is None else deduplicate_text

        by_key: dict[str, dict[str, Any]] = {}
        ranks_by_key: dict[str, dict[str, int]] = {}
        scores_by_key: dict[str, dict[str, float]] = {}
        rrf_scores: dict[str, float] = {}

        for list_name, weight, candidates in zip(resolved_names, resolved_weights, ranked_lists):
            seen_in_list: set[str] = set()
            for rank, raw_item in enumerate(candidates, 1):
                item = _as_dict(raw_item)
                key = chunk_identity(item)
                if key in seen_in_list:
                    continue
                seen_in_list.add(key)

                by_key.setdefault(key, item)
                ranks_by_key.setdefault(key, {})[list_name] = rank
                if "score" in item and item["score"] is not None:
                    scores_by_key.setdefault(key, {})[list_name] = float(item["score"])

                rrf_scores[key] = rrf_scores.get(key, 0.0) + rrf_contribution(
                    rank, rrf_k=self.rrf_k, weight=weight
                )

        if not by_key:
            return []

        fused: list[tuple[float, int, str, dict[str, Any]]] = []
        for key, base_item in by_key.items():
            fusion_score = rrf_scores[key]
            if fusion_score < threshold:
                continue

            item_ranks = ranks_by_key.get(key, {})
            item_scores = scores_by_key.get(key, {})
            best_rank = min(item_ranks.values()) if item_ranks else 10**9

            merged = dict(base_item)
            merged["score"] = fusion_score
            merged["fusion_score"] = fusion_score
            merged["rrf_ranks"] = item_ranks
            merged["rrf_scores"] = item_scores
            if "dense" in item_ranks:
                merged["dense_rank"] = item_ranks["dense"]
            if "sparse" in item_ranks:
                merged["sparse_rank"] = item_ranks["sparse"]
            if "dense" in item_scores:
                merged["dense_score"] = item_scores["dense"]
            if "sparse" in item_scores:
                merged["sparse_score"] = item_scores["sparse"]

            fused.append((fusion_score, best_rank, key, merged))

        # Deterministic sort: highest RRF score, then best single-list rank, then key.
        fused.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))

        selected: list[dict[str, Any]] = []
        seen_texts: set[str] = set()
        per_record_counts: Counter[str] = Counter()

        for _, _, _, chunk in fused:
            if dedup_text:
                norm_text = " ".join(str(chunk.get("text") or "").split())
                if norm_text and norm_text in seen_texts:
                    continue
            else:
                norm_text = ""

            rec_id = chunk.get("record_id")
            if record_cap and rec_id:
                rec_key = str(rec_id)
                if per_record_counts[rec_key] >= record_cap:
                    continue
                per_record_counts[rec_key] += 1

            if dedup_text and norm_text:
                seen_texts.add(norm_text)

            chunk["rank"] = len(selected) + 1
            selected.append(chunk)
            if limit is not None and len(selected) >= limit:
                break

        return selected

    def rerank_hybrid(
        self,
        dense_hits: Sequence[ChunkItem],
        sparse_hits: Sequence[ChunkItem],
        *,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        top_k: int | None = None,
        min_score: float | None = None,
        max_chunks_per_record: int | None = None,
        deduplicate_text: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Fuse dense and sparse hit lists with RRF and tag results as hybrid."""
        results = self.rerank(
            (dense_hits, sparse_hits),
            weights=(dense_weight, sparse_weight),
            list_names=("dense", "sparse"),
            top_k=top_k,
            min_score=min_score,
            max_chunks_per_record=max_chunks_per_record,
            deduplicate_text=deduplicate_text,
        )
        for chunk in results:
            chunk["retrieval_method"] = "hybrid"
            chunk.setdefault("dense_rank", None)
            chunk.setdefault("sparse_rank", None)
            chunk.setdefault("dense_score", None)
            chunk.setdefault("sparse_score", None)
        return results


RRFReranker = ReciprocalRankFusionReranker


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[ChunkItem]],
    *,
    rrf_k: int | None = None,
    weights: Sequence[float] | None = None,
    list_names: Sequence[str] | None = None,
    top_k: int | None = None,
    min_score: float | None = None,
    max_chunks_per_record: int | None = None,
    deduplicate_text: bool = True,
) -> list[dict[str, Any]]:
    """Functional wrapper around ReciprocalRankFusionReranker.rerank()."""
    reranker = ReciprocalRankFusionReranker(
        rrf_k=rrf_k,
        min_score=min_score,
        default_top_k=top_k,
        max_chunks_per_record=max_chunks_per_record,
        deduplicate_text=deduplicate_text,
    )
    return reranker.rerank(ranked_lists, weights=weights, list_names=list_names)


def rerank_hybrid_chunks(
    dense_hits: Sequence[ChunkItem],
    sparse_hits: Sequence[ChunkItem],
    *,
    rrf_k: int | None = None,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int | None = None,
    min_score: float | None = None,
    max_chunks_per_record: int | None = None,
    deduplicate_text: bool = True,
) -> list[dict[str, Any]]:
    """Functional wrapper around ReciprocalRankFusionReranker.rerank_hybrid()."""
    reranker = ReciprocalRankFusionReranker(
        rrf_k=rrf_k,
        min_score=min_score,
        default_top_k=top_k,
        max_chunks_per_record=max_chunks_per_record,
        deduplicate_text=deduplicate_text,
    )
    return reranker.rerank_hybrid(
        dense_hits,
        sparse_hits,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
    )
