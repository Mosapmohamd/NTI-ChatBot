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

from app.config import MIN_SCORE
from app.contract import RetrievedChunk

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
    parts = [("Program", getattr(hit, "initiative", None)), ("Track", getattr(hit, "track_name", None)),
             ("Section", getattr(hit, "section_type", None)), ("Audience", audience)]
    body = " | ".join(f"{k}: {v}" for k, v in parts if v)
    return f"[{body}]" if body else ""


class HybridRetrieverAdapter:
    def __init__(self, retriever):
        self.retriever = retriever

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        resp = self.retriever.retrieve(query, top_k=top_k)
        chunks = []
        for hit in resp.hits:
            adjacent = [
                f"[Adjacent {snippet.relation} chunk]\n{snippet.text}"
                for snippet in (getattr(hit, "adjacent_chunks", None) or ())
                if snippet.text.strip()
            ]
            header = _header(hit)
            text = "\n\n".join(p for p in (header, hit.text, *adjacent) if p)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    url=hit.url,
                    title=hit.title,
                    kind=hit.kind,
                    score=_score(hit),
                )
            )
        return chunks


def build_hybrid_retriever() -> HybridRetrieverAdapter:
    """Live Qdrant + BGE-M3, as run on the demo machine (see docs/retrieval.md)."""
    from app.retrieval.retriever import Retriever
    return HybridRetrieverAdapter(Retriever.for_production(
        dense_top_k=RETRIEVAL_DENSE_TOP_K, sparse_top_k=RETRIEVAL_SPARSE_TOP_K))