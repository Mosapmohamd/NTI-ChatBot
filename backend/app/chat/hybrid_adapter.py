"""Plug the hybrid Retriever (retrieval/retriever.py) into the RAG pipeline.

The pipeline wants `retrieve(query, top_k) -> list[RetrievedChunk]` where
`score` is a relevance in 0..1 that `MIN_SCORE` can gate on. The hybrid
retriever ranks with RRF, whose score is at most ~0.033, so gating on it would
refuse every question. The dense cosine is the only calibrated score, so that
is what we hand over. A hit found only by BM25 has no dense score. If BM25 ranks it
in its top few it is an exact-keyword match (a branch or program name), so it is given
MIN_SCORE and passes the gate; weaker BM25-only hits get 0.0 and are filtered out.

Each chunk is prefixed with a one-line header (program, track, section, audience) so the
model sees the metadata, e.g. that a track is for graduates only.
"""

import re
from typing import Any
from urllib.parse import urlparse

from app.config import MIN_SCORE
from app.contract import RetrievedChunk

_TRACK_MODULE_ID_RE = re.compile(r"/(?:pages/)?modules/([1-9]\d*)\.html(?:$|[?#])", re.IGNORECASE)

SPARSE_PASS_RANK = 3
RETRIEVAL_DENSE_TOP_K = 100
RETRIEVAL_SPARSE_TOP_K = 30


def _score(hit) -> float:
    dense = getattr(hit, "dense_score", None)
    if dense is not None:
        return dense
    rank = getattr(hit, "sparse_rank", None)
    if rank is not None and rank <= SPARSE_PASS_RANK:
        return MIN_SCORE
    return 0.0


def _header(hit) -> str:
    meta = getattr(hit, "metadata", None) or {}
    audience = meta.get("audience_type") if isinstance(meta, dict) else None
    if isinstance(audience, (list, tuple, set)):
        audience = ", ".join(str(a) for a in audience)
    scraped = getattr(hit, "scraped_at", None)
    scraped_date = str(scraped).split("T", 1)[0] if scraped else None
    parts = [
        ("Program", getattr(hit, "initiative", None)),
        ("Track", getattr(hit, "track_name", None)),
        ("Section", getattr(hit, "section_type", None)),
        ("Audience", audience),
        ("Code", getattr(hit, "track_code", None)),
        ("Status", getattr(hit, "registration_status", None)),
        ("Apply", getattr(hit, "apply_url", None)),
        ("Updated", scraped_date),
    ]
    body = " | ".join(f"{k}: {v}" for k, v in parts if v)
    return f"[{body}]" if body else ""


def _hit_context(hit) -> dict[str, Any]:
    return {
        "chunk_id": getattr(hit, "chunk_id", None),
        "record_id": getattr(hit, "record_id", None),
        "initiative": getattr(hit, "initiative", None),
        "initiative_id": getattr(hit, "initiative_id", None),
        "track_name": getattr(hit, "track_name", None),
        "track_code": getattr(hit, "track_code", None),
        "section_type": getattr(hit, "section_type", None),
        "registration_status": getattr(hit, "registration_status", None),
        "apply_url": getattr(hit, "apply_url", None),
        "scraped_at": getattr(hit, "scraped_at", None),
        "retrieval_method": getattr(hit, "retrieval_method", None),
        "dense_score": getattr(hit, "dense_score", None),
        "sparse_score": getattr(hit, "sparse_score", None),
        "sparse_rank": getattr(hit, "sparse_rank", None),
        "fusion_score": getattr(hit, "fusion_score", None),
        "metadata": dict(getattr(hit, "metadata", None) or {}),
    }


def _display_title(hit) -> str:
    """Prefer the initiative/page title over sub-section or FAQ question titles in citations."""
    raw_title = (getattr(hit, "title", None) or "").strip()
    initiative = (getattr(hit, "initiative", None) or "").strip()
    if not initiative:
        return raw_title
    track_name = (getattr(hit, "track_name", None) or "").strip()
    record_type = (getattr(hit, "record_type", None) or "").strip().lower()
    if track_name or record_type in ("track", "course", "category"):
        return raw_title or initiative
    section_type = (getattr(hit, "section_type", None) or "").strip().lower()
    kind = (getattr(hit, "kind", None) or "").strip().lower()
    if (
        kind == "faq"
        or section_type in ("faq", "terms", "overview", "info")
        or raw_title.endswith(("?", "؟"))
        or raw_title.lower().startswith("part ")
    ):
        return initiative
    return raw_title or initiative


def _chunk_url(hit) -> str:
    """Attach `#track-<id>` when a track hit points to a category page so the UI opens its popup."""
    url = getattr(hit, "url", "") or ""
    if not url or "#" in url:
        return url
    parsed = urlparse(url)
    is_category = (
        url == getattr(hit, "category_url", None)
        or "catid=" in parsed.query.lower()
        or "centerid=" in parsed.query.lower()
        or "/courses" in parsed.path.lower()
        or "/modulessumm.php" in parsed.path.lower()
    )
    if not is_category:
        return url
    for candidate in (getattr(hit, "source_page_url", None), getattr(hit, "source_url", None)):
        if not isinstance(candidate, str):
            continue
        match = _TRACK_MODULE_ID_RE.search(candidate)
        if match:
            return f"{url}#track-{match.group(1)}"
    return url


def _to_retrieved_chunk(hit) -> RetrievedChunk:
    adjacent = [
        f"[Adjacent {snippet.relation} chunk]\n{snippet.text}"
        for snippet in (getattr(hit, "adjacent_chunks", None) or ())
        if snippet.text.strip()
    ]
    header = _header(hit)
    text = "\n\n".join(p for p in (header, hit.text, *adjacent) if p)
    return RetrievedChunk(
        text=text,
        url=_chunk_url(hit),
        title=_display_title(hit),
        kind=hit.kind,
        score=_score(hit),
    )


class HybridRetrieverAdapter:
    def __init__(self, retriever):
        self.retriever = retriever
        self.last_response = None

    def retrieve_with_context(self, query: str, top_k: int = 5) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        import inspect
        try:
            sig = inspect.signature(self.retriever.retrieve)
            supports_adaptive = "adaptive_k" in sig.parameters
        except (TypeError, ValueError):
            supports_adaptive = False
        if supports_adaptive:
            resp = self.retriever.retrieve(query, top_k=top_k, adaptive_k=(top_k >= 5))
        else:
            resp = self.retriever.retrieve(query, top_k=top_k)
        self.last_response = resp
        hits = list(getattr(resp, "hits", None) or [])
        chunks = [_to_retrieved_chunk(hit) for hit in hits]
        q_obj = getattr(resp, "query", None)
        context = {
            "result_status": getattr(resp, "result_status", "ok"),
            "mode": getattr(resp, "mode", "hybrid"),
            "intent": getattr(q_obj, "intent", "specific_fact"),
            "degraded": bool(getattr(resp, "degraded", False)),
            "errors": list(getattr(resp, "errors", None) or []),
            "max_dense_score": getattr(resp, "max_dense_score", None),
            "below_dense_threshold": bool(getattr(resp, "below_dense_threshold", False)),
            "query_locations": list(
                (getattr(getattr(q_obj, "filters", None), "soft_preferences", None) or {}).get("locations") or []
            ),
            "coverage_diagnostics": dict(getattr(resp, "coverage_diagnostics", None) or {}),
            "hit_details": [_hit_context(hit) for hit in hits],
        }
        return chunks, context

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        chunks, _ = self.retrieve_with_context(query, top_k=top_k)
        return chunks


def build_hybrid_retriever() -> HybridRetrieverAdapter:
    """Live Qdrant + BGE-M3, as run on the demo machine (see docs/retrieval.md)."""
    from app.retrieval.retriever import Retriever
    return HybridRetrieverAdapter(Retriever.for_production(
        dense_top_k=RETRIEVAL_DENSE_TOP_K, sparse_top_k=RETRIEVAL_SPARSE_TOP_K))