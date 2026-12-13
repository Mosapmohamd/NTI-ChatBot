"""Plug the hybrid Retriever (retrieval/retriever.py) into the RAG pipeline.

The pipeline wants `retrieve(query, top_k) -> list[RetrievedChunk]` where
`score` is a relevance in 0..1 that `MIN_SCORE` can gate on. The hybrid
retriever ranks with RRF, whose score is at most ~0.033, so gating on it would
refuse every question. The dense cosine is the only calibrated score, so that
is what we hand over. A hit found only by BM25 has no dense score: it gets 0.0
and is filtered out by the generator rather than trusted blindly.
"""

from app.contract import RetrievedChunk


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
            text = "\n\n".join([hit.text, *adjacent])
            chunks.append(
                RetrievedChunk(
                    text=text,
                    url=hit.url,
                    title=hit.title,
                    kind=hit.kind,
                    score=hit.dense_score if hit.dense_score is not None else 0.0,
                )
            )
        return chunks


def build_hybrid_retriever() -> HybridRetrieverAdapter:
    """Live Qdrant + BGE-M3, as run on the demo machine (see docs/retrieval.md)."""
    from app.retrieval.retriever import Retriever
    return HybridRetrieverAdapter(Retriever.for_production())
