from types import SimpleNamespace as NS

import pytest

from app.chat.hybrid_adapter import HybridRetrieverAdapter
from app.chat.rag_pipeline import RagPipeline
from app.contract import RetrievedChunk


def _hit(dense, text="t", url="https://www.nti.sci.eg/a.html", kind="page", rrf=0.03, sparse_rank=None, **extra):
    return NS(text=text, url=url, title="T", kind=kind, dense_score=dense, score=rrf,
              sparse_rank=sparse_rank, **extra)


class FakeRetriever:
    def __init__(self, hits):
        self.hits, self.calls = hits, []

    def retrieve(self, query, *, top_k=None, **kw):
        self.calls.append((query, top_k))
        return NS(hits=self.hits)


def test_score_is_the_dense_cosine_not_the_rrf_score():
    out = HybridRetrieverAdapter(FakeRetriever([_hit(0.62, rrf=0.0328)])).retrieve("q", 5)
    assert out == [RetrievedChunk(text="t", url="https://www.nti.sci.eg/a.html", title="T", score=0.62, kind="page")]
    # no metadata on the hit -> no header, text unchanged


def test_weak_bm25_only_hit_gets_zero_so_it_cannot_pass_the_gate():
    out = HybridRetrieverAdapter(FakeRetriever([_hit(None), _hit(None, sparse_rank=9)])).retrieve("q", 5)
    assert [c.score for c in out] == [0.0, 0.0]


def test_top_ranked_bm25_only_hit_passes_the_gate():
    from app.config import MIN_SCORE
    out = HybridRetrieverAdapter(FakeRetriever([_hit(None, sparse_rank=2)])).retrieve("q", 5)
    assert out[0].score == MIN_SCORE


def test_metadata_header_is_prefixed_so_the_model_sees_the_audience():
    hit = _hit(0.5, text="Body.", initiative="Huawei ETA", track_name="Agentic AI Developer",
               section_type="course", metadata={"audience_type": ["graduates"]})
    text = HybridRetrieverAdapter(FakeRetriever([hit])).retrieve("q", 5)[0].text
    assert text.startswith("[Program: Huawei ETA | Track: Agentic AI Developer | Section: course | Audience: graduates]")
    assert text.endswith("Body.")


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


def test_retrieve_with_context_preserves_metadata_and_separate_scores():
    hit = _hit(
        rrf=0.032,
        dense=0.71,
        fusion_score=0.032,
        sparse_score=8.4,
        sparse_rank=1,
        initiative="ETA",
        track_name="Embedded Systems",
        track_code="W005",
        registration_status="open",
        apply_url="https://www.nti.sci.eg/apply/w005",
        scraped_at="2026-12-01T10:00:00Z",
        metadata={"audience_type": ["graduates"]},
        text="Track W005 training is free.",
    )

    class _DetailedRetriever:
        def retrieve(self, q, top_k=10):
            return NS(
                hits=[hit],
                result_status="ok",
                degraded=False,
                errors=[],
                processed_query=NS(locations=["nasr_city"]),
            )

    chunks, ctx = HybridRetrieverAdapter(_DetailedRetriever()).retrieve_with_context("W005", 5)
    assert len(chunks) == 1
    assert "Code: W005" in chunks[0].text
    assert "Status: open" in chunks[0].text
    assert "Apply: https://www.nti.sci.eg/apply/w005" in chunks[0].text
    assert "Updated: 2026-12-01" in chunks[0].text
    assert ctx["result_status"] == "ok"
    assert ctx["degraded"] is False
    detail = ctx["hit_details"][0]
    assert detail["dense_score"] == 0.71
    assert detail["sparse_score"] == 8.4
    assert detail["sparse_rank"] == 1
    assert detail["fusion_score"] == 0.032
    assert detail["registration_status"] == "open"
    assert detail["apply_url"] == "https://www.nti.sci.eg/apply/w005"
    assert detail["scraped_at"] == "2026-12-01T10:00:00Z"


def test_track_category_url_gets_track_hash_from_source_page_url():
    hits = [
        _hit(
            0.7,
            url="https://www.nti.sci.eg/dey/courses4m.php?catID=307",
            source_page_url="https://www.nti.sci.eg/dey/pages/modules/5517.html",
            category_url="https://www.nti.sci.eg/dey/courses4m.php?catID=307",
        ),
        _hit(
            0.65,
            url="https://www.nti.sci.eg/summertraining/modulesSumm.php?catID=501",
            source_page_url="https://www.nti.sci.eg/summertraining/modules/9014.html",
        ),
        _hit(
            0.6,
            url="https://www.nti.sci.eg/dey/courses4m.php?catID=307#track-5522",
            source_page_url="https://www.nti.sci.eg/dey/pages/modules/5522.html",
        ),
        _hit(
            0.55,
            url="https://www.nti.sci.eg/dey/HireReady.html",
            source_page_url="https://www.nti.sci.eg/dey/HireReady.html",
        ),
    ]
    out = HybridRetrieverAdapter(FakeRetriever(hits)).retrieve("Agentic AI", 5)
    assert [c.url for c in out] == [
        "https://www.nti.sci.eg/dey/courses4m.php?catID=307#track-5517",
        "https://www.nti.sci.eg/summertraining/modulesSumm.php?catID=501#track-9014",
        "https://www.nti.sci.eg/dey/courses4m.php?catID=307#track-5522",
        "https://www.nti.sci.eg/dey/HireReady.html",
    ]
