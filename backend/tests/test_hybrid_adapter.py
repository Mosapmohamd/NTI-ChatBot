from types import SimpleNamespace as NS

import pytest

from app.chat.hybrid_adapter import HybridRetrieverAdapter
from app.chat.rag_pipeline import RagPipeline
from app.contract import RetrievedChunk


def _hit(dense, text="t", url="https://www.nti.sci.eg/a.html", kind="page", rrf=0.03):
    return NS(text=text, url=url, title="T", kind=kind, dense_score=dense, score=rrf)


class FakeRetriever:
    def __init__(self, hits):
        self.hits, self.calls = hits, []

    def retrieve(self, query, *, top_k=None, **kw):
        self.calls.append((query, top_k))
        return NS(hits=self.hits)


def test_score_is_the_dense_cosine_not_the_rrf_score():
    out = HybridRetrieverAdapter(FakeRetriever([_hit(0.62, rrf=0.0328)])).retrieve("q", 5)
    assert out == [RetrievedChunk(text="t", url="https://www.nti.sci.eg/a.html", title="T", score=0.62, kind="page")]


def test_hit_found_only_by_bm25_gets_zero_so_it_cannot_pass_the_gate():
    out = HybridRetrieverAdapter(FakeRetriever([_hit(None)])).retrieve("q", 5)
    assert out[0].score == 0.0


def test_top_k_and_order_are_passed_through():
    r = FakeRetriever([_hit(0.5, text="a"), _hit(0.7, text="b")])
    out = HybridRetrieverAdapter(r).retrieve("hello", 3)
    assert r.calls == [("hello", 3)]
    assert [c.text for c in out] == ["a", "b"]


def test_faq_kind_is_kept():
    assert HybridRetrieverAdapter(FakeRetriever([_hit(0.5, kind="faq")])).retrieve("q", 5)[0].kind == "faq"


def test_adjacent_chunks_are_included_as_context_for_generation():
    hit = _hit(0.5, text="Main details.")
    hit.adjacent_chunks = [
        NS(relation="next", text="Additional requirements.", chunk_index=2),
        NS(relation="previous", text="  ", chunk_index=0),
    ]

    result = HybridRetrieverAdapter(FakeRetriever([hit])).retrieve("q", 5)[0]

    assert "Main details." in result.text
    assert "[Adjacent next chunk]\nAdditional requirements." in result.text
    assert "Adjacent previous" not in result.text


def test_no_hits_gives_empty_list():
    assert HybridRetrieverAdapter(FakeRetriever([])).retrieve("q", 5) == []


def test_real_hybrid_retriever_does_not_make_the_generator_refuse(tmp_path, monkeypatch):
    """Regression: RRF scores are <= 0.033, so gating on them refused every question."""
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path))
    pytest.importorskip("qdrant_client")
    from app.retrieval.embedding import HashEmbedder
    from app.retrieval.retriever import Retriever
    from app.retrieval.vector_store import VectorStore, load_chunks

    emb = HashEmbedder()
    store = VectorStore()
    store.rebuild(load_chunks(), emb)
    adapter = HybridRetrieverAdapter(Retriever(embedder=emb, vector_store=store))
    chunks = adapter.retrieve("Who can apply to the DEY Career Launch program?", 5)
    assert chunks and max(c.score for c in chunks) >= 0.35
    resp = RagPipeline(adapter, lambda m: "Answer [1].").answer("Who can apply to the DEY Career Launch program?", "en")
    assert resp.refused is False and resp.citations


def test_make_retriever_defaults_to_the_offline_stub():
    from app.chat.demo import make_retriever
    from app.chat.stub_retriever import KeywordRetriever
    assert isinstance(make_retriever(), KeywordRetriever)
