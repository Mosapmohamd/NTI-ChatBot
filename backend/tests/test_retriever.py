"""Unit and integration tests for backend/app/retrieval/retriever.py."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from app.contract import RetrievedChunk
from app.retrieval.embedding import HashEmbedder
from app.retrieval.query_processor import MetadataFilters, QueryProcessor
from app.retrieval.retriever import BM25SparseIndex, RetrievalHit, Retriever, matches_filters
from app.retrieval.vector_store import DEFAULT_CHUNKS, load_chunks, to_payload


# ---------------------------------------------------------------------------
# In-memory VectorStore test double mirroring Qdrant VectorStore.search()
# ---------------------------------------------------------------------------
class InMemoryVectorStore:
    """Faithful test double for VectorStore with exact cosine + metadata filter parity."""

    def __init__(self, payloads: list[dict[str, Any]], embedder: HashEmbedder):
        self.alias = "nti_chunks_test"
        self.embedder = embedder
        self.payloads = payloads
        self.vectors = embedder.embed_documents([p["text"] for p in payloads])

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
        scored: list[tuple[float, dict[str, Any]]] = []
        for vec, payload in zip(self.vectors, self.payloads):
            if not matches_filters(payload, flt):
                continue
            sim = sum(a * b for a, b in zip(query_vector, vec))
            if min_score is not None and sim < min_score:
                continue
            scored.append((float(sim), payload))
        scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("chunk_id") or "")))
        return [{"score": s, **p} for s, p in scored[:top_k]]


class BrokenVectorStore:
    """Simulates an unavailable Qdrant server."""

    alias = "nti_chunks_broken"

    class _Client:
        def scroll(self, *args, **kwargs):
            raise ConnectionError("Qdrant connection refused at http://localhost:6333")

    client = _Client()

    def search(self, *args, **kwargs):
        raise ConnectionError("Qdrant connection refused at http://localhost:6333")


def _sample_payloads() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "faq-hire-elig-1",
            "record_id": "faq_pair-hire-elig",
            "doc_id": "dey-hireready",
            "initiative_id": "dey-hireready",
            "initiative": "Digital Egypt Youth (DEY) – HireReady",
            "category_id": None,
            "category": None,
            "track_code": None,
            "track_name": None,
            "record_type": "faq_pair",
            "section_type": "faq",
            "kind": "faq",
            "language": "en",
            "title": "HireReady FAQ",
            "url": "https://www.nti.sci.eg/dey/HireReady.html",
            "source_url": "https://www.nti.sci.eg/dey/HireReady.html",
            "source_page_url": "https://www.nti.sci.eg/dey/HireReady.html",
            "recommendation_url": "https://www.nti.sci.eg/dey/HireReady.html",
            "apply_url": None,
            "registration_status": None,
            "scraped_at": "2026-12-01T18:47:34+00:00",
            "chunk_index": 1,
            "chunk_count": 1,
            "previous_chunk_id": None,
            "next_chunk_id": None,
            "metadata": {"audience_type": ["graduates"], "max_years_since_graduation": 5},
            "text": "Q: Who is eligible to apply for HireReady?\nA: Fresh graduates within 5 years of graduation.",
        },
        {
            "chunk_id": "track-agentic-1",
            "record_id": "track-agentic",
            "doc_id": "dey-hireready",
            "initiative_id": "dey-hireready",
            "initiative": "Digital Egypt Youth (DEY) – HireReady",
            "category_id": "306",
            "category": "Software Engineering",
            "track_code": "I017",
            "track_name": "Agentic AI Developer",
            "record_type": "track",
            "section_type": "course",
            "kind": "page",
            "language": "en",
            "title": "Agentic AI Developer",
            "url": "https://www.nti.sci.eg/dey/courses4m.php?catID=306",
            "source_url": "https://www.nti.sci.eg/dey/pages/modules/5517.html",
            "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/5517.html",
            "recommendation_url": "https://www.nti.sci.eg/dey/courses4m.php?catID=306",
            "apply_url": "https://www.nti.sci.eg/dey/modReg4m.php",
            "registration_status": "closed",
            "scraped_at": "2026-12-01T18:47:34+00:00",
            "chunk_index": 1,
            "chunk_count": 2,
            "previous_chunk_id": None,
            "next_chunk_id": "track-agentic-2",
            "metadata": {"audience_type": ["graduates"], "max_years_since_graduation": 5},
            "text": "Agentic AI Developer (Code I017). Technical Program: 294 Hours covering LLMs, RAG, and multi-agent frameworks.",
        },
        {
            "chunk_id": "track-agentic-2",
            "record_id": "track-agentic",
            "doc_id": "dey-hireready",
            "initiative_id": "dey-hireready",
            "initiative": "Digital Egypt Youth (DEY) – HireReady",
            "category_id": "306",
            "category": "Software Engineering",
            "track_code": "I017",
            "track_name": "Agentic AI Developer",
            "record_type": "track",
            "section_type": "course",
            "kind": "page",
            "language": "en",
            "title": "Agentic AI Developer",
            "url": "https://www.nti.sci.eg/dey/courses4m.php?catID=306",
            "source_url": "https://www.nti.sci.eg/dey/pages/modules/5517.html",
            "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/5517.html",
            "recommendation_url": "https://www.nti.sci.eg/dey/courses4m.php?catID=306",
            "apply_url": "https://www.nti.sci.eg/dey/modReg4m.php",
            "registration_status": "closed",
            "scraped_at": "2026-12-01T18:47:34+00:00",
            "chunk_index": 2,
            "chunk_count": 2,
            "previous_chunk_id": "track-agentic-1",
            "next_chunk_id": None,
            "metadata": {"audience_type": ["graduates"], "max_years_since_graduation": 5},
            "text": "Prerequisites: Python programming, Machine Learning basics, and NLP fundamentals.",
        },
        {
            "chunk_id": "track-analog-1",
            "record_id": "track-analog",
            "doc_id": "dey-hireready",
            "initiative_id": "dey-hireready",
            "initiative": "Digital Egypt Youth (DEY) – HireReady",
            "category_id": "301",
            "category": "Electronics and Embedded Systems",
            "track_code": "E005",
            "track_name": "Analog IC Design",
            "record_type": "track",
            "section_type": "course",
            "kind": "page",
            "language": "en",
            "title": "Analog IC Design",
            "url": "https://www.nti.sci.eg/dey/courses4m.php?catID=301",
            "source_url": "https://www.nti.sci.eg/dey/pages/modules/e005.html",
            "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/e005.html",
            "recommendation_url": "https://www.nti.sci.eg/dey/courses4m.php?catID=301",
            "apply_url": "https://www.nti.sci.eg/dey/modReg4m.php",
            "registration_status": "closed",
            "scraped_at": "2026-12-01T18:47:34+00:00",
            "chunk_index": 1,
            "chunk_count": 1,
            "previous_chunk_id": None,
            "next_chunk_id": None,
            "metadata": {"audience_type": ["graduates"], "max_years_since_graduation": 5},
            "text": "Analog IC Design (Code E005) covers CMOS analog circuit design and simulation.",
        },
        {
            "chunk_id": "progig-ar-1",
            "record_id": "init-progig-sec",
            "doc_id": "nti-progig",
            "initiative_id": "nti-progig",
            "initiative": "NTI ProGIG Laptop Initiative",
            "category_id": None,
            "category": None,
            "track_code": None,
            "track_name": None,
            "record_type": "initiative_section",
            "section_type": "terms",
            "kind": "page",
            "language": "ar",
            "title": "محددات تمويل أجهزة الحاسب الآلي المحمول",
            "url": "https://www.nti.sci.eg/ProGIG/labtop.pdf",
            "source_url": "https://www.nti.sci.eg/ProGIG/labtop.pdf",
            "source_page_url": "https://www.nti.sci.eg/ProGIG/labtop.pdf",
            "recommendation_url": "https://www.nti.sci.eg/ProGIG/labtop.pdf",
            "apply_url": None,
            "registration_status": None,
            "scraped_at": "2026-12-01T18:47:34+00:00",
            "chunk_index": 1,
            "chunk_count": 1,
            "previous_chunk_id": None,
            "next_chunk_id": None,
            "metadata": {"funding": "loan_zero_interest"},  # NOTE: audience_type is MISSING (unknown)
            "text": "مبادرة الحاسب المحمول ProGIG: الحد الأقصى للتمويل ٦٥٬٠٠٠ جنيه ومدة التمويل سنتان.",
        },
        {
            "chunk_id": "summer-stu-1",
            "record_id": "track-summer-1",
            "doc_id": "nti-summer-training",
            "initiative_id": "nti-summer-training",
            "initiative": "NTI Summer Training / Internship Program",
            "category_id": "501",
            "category": "Networks",
            "track_code": None,
            "track_name": "Network Infrastructure",
            "record_type": "track",
            "section_type": "course",
            "kind": "page",
            "language": "en",
            "title": "Network Infrastructure",
            "url": "https://www.nti.sci.eg/summertraining/modulesSumm.php?catID=501",
            "source_url": "https://www.nti.sci.eg/summertraining/modules/9014.html",
            "source_page_url": "https://www.nti.sci.eg/summertraining/modules/9014.html",
            "recommendation_url": "https://www.nti.sci.eg/summertraining/modulesSumm.php?catID=501",
            "apply_url": None,
            "registration_status": "unknown",
            "scraped_at": "2026-12-01T18:47:34+00:00",
            "chunk_index": 1,
            "chunk_count": 1,
            "previous_chunk_id": None,
            "next_chunk_id": None,
            "metadata": {"audience_type": ["students"], "student_years_allowed": [1, 2, 3]},
            "text": "Summer Training Network Infrastructure module duration: 90 Hours.",
        },
    ]


def _make_retriever(payloads: list[dict[str, Any]] | None = None, **kwargs) -> Retriever:
    data = _sample_payloads() if payloads is None else payloads
    embedder = HashEmbedder()
    store = InMemoryVectorStore(data, embedder)
    sparse = BM25SparseIndex(data)
    return Retriever(
        embedder=embedder,
        vector_store=store,  # type: ignore[arg-type]
        sparse_index=sparse,
        dense_min_score=0.0,  # HashEmbedder scores are low on short queries
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Core mode & multilingual tests (D.1 #1-#8, #13-#15)
# ---------------------------------------------------------------------------
def test_dense_sparse_and_hybrid_modes_and_contract_conversion():
    retriever = _make_retriever()
    q = "تراك Agentic AI كام ساعة تقني في I017؟"

    dense_resp = retriever.retrieve(q, mode="dense", top_k=3)
    sparse_resp = retriever.retrieve(q, mode="sparse", top_k=3)
    hybrid_resp = retriever.retrieve(q, mode="hybrid", top_k=3)

    assert dense_resp.mode == "dense" and len(dense_resp.hits) >= 1
    assert sparse_resp.mode == "sparse" and len(sparse_resp.hits) >= 1
    assert hybrid_resp.mode == "hybrid" and len(hybrid_resp.hits) >= 1

    top = hybrid_resp.hits[0]
    assert top.track_code == "I017"
    assert top.fusion_score == pytest.approx(top.score)
    assert top.apply_url == "https://www.nti.sci.eg/dey/modReg4m.php"
    assert top.registration_status == "closed"

    # Contract compatibility (without modifying app/contract.py)
    contract_items = hybrid_resp.to_retrieved_chunks()
    assert all(isinstance(c, RetrievedChunk) for c in contract_items)
    assert contract_items[0].url == top.url
    assert contract_items[0].score == pytest.approx(top.score)


def test_multilingual_queries_egyptian_msa_english_mixed_and_track_code():
    retriever = _make_retriever()

    # Egyptian Arabic FAQ query (cross-lingual via expansion + BM25)
    r_eg = retriever.retrieve("مين ينفع يقدم في منحة HireReady؟", mode="hybrid", top_k=3)
    assert r_eg.query.dialect == "ar-EG"
    assert r_eg.hits[0].chunk_id == "faq-hire-elig-1"

    # MSA Arabic PDF query with Arabic-Indic numbers and spelling variations
    r_msa = retriever.retrieve("ما الحد الاقصى للتمويل في مبادرة الحاسب المحمول 65؟", mode="sparse", top_k=3)
    assert r_msa.query.dialect == "ar-MSA"
    assert r_msa.hits[0].chunk_id == "progig-ar-1"

    # English query
    r_en = retriever.retrieve("Who is eligible for HireReady?", mode="hybrid", top_k=3)
    assert r_en.query.language == "en"
    assert r_en.hits[0].chunk_id == "faq-hire-elig-1"

    # Exact track code query
    r_code = retriever.retrieve("E005", mode="hybrid", top_k=3)
    assert r_code.query.filters.track_code == "E005"
    assert r_code.hits[0].chunk_id == "track-analog-1"


# ---------------------------------------------------------------------------
# Metadata filtering & unknown-metadata preservation (D.1 #9, #10, #17)
# ---------------------------------------------------------------------------
def test_metadata_filters_consistent_and_preserve_unknown_eligibility():
    retriever = _make_retriever()

    # Filter for students in year 2: summer-stu-1 matches (year 2 in [1,2,3]),
    # progig-ar-1 MUST ALSO BE PRESERVED because its audience_type & student_years_allowed are unknown!
    # HireReady chunks (audience_type=["graduates"]) MUST BE EXCLUDED.
    for mode in ("dense", "sparse", "hybrid"):
        resp = retriever.retrieve(
            "training",
            mode=mode,  # type: ignore[arg-type]
            top_k=10,
            filters={"audience": "students", "student_year": 2},
            auto_filters=False,
        )
        ids = {h.chunk_id for h in resp.hits}
        assert "faq-hire-elig-1" not in ids
        assert "track-analog-1" not in ids
        # progig has unknown audience_type, so when matched lexically/densely it is not hidden.
        if mode == "dense":
            assert "progig-ar-1" in ids
            assert "summer-stu-1" in ids

    # Filter with years_since_graduation=7: excludes HireReady (max 5), keeps unknown (progig, summer)
    r_grad = retriever.retrieve(
        "ProGIG",
        mode="sparse",
        top_k=5,
        filters={"years_since_graduation": 7},
        auto_filters=False,
    )
    assert any(h.chunk_id == "progig-ar-1" for h in r_grad.hits)


def test_invalid_filter_values_and_modes_raise_cleanly():
    retriever = _make_retriever()
    with pytest.raises(ValueError):
        retriever.retrieve("HireReady", mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        retriever.retrieve("HireReady", top_k=0)
    with pytest.raises(ValueError):
        retriever.retrieve("HireReady", filters={"audience": "aliens"})
    with pytest.raises(ValueError):
        retriever.retrieve("HireReady", filters={"student_year": 9})
    with pytest.raises(ValueError):
        retriever.retrieve("HireReady", filters={"years_since_graduation": -2})


# ---------------------------------------------------------------------------
# Edge cases: empty, no-result, duplicates, adjacent expansion, thresholds (D.1 #11, #12, #16)
# ---------------------------------------------------------------------------
def test_empty_and_no_result_queries():
    retriever = _make_retriever()

    empty_resp = retriever.retrieve("   ", mode="hybrid")
    assert empty_resp.hits == []
    assert empty_resp.query.is_empty is True

    no_res = retriever.retrieve("quantum teleportation unicorn", mode="sparse", auto_filters=False)
    assert no_res.hits == []


def test_unresolved_followup_returns_before_searching():
    retriever = _make_retriever()

    def unexpected_search(*args, **kwargs):
        raise AssertionError("retrieval should not run before an ambiguous follow-up is clarified")

    assert retriever._embedder is not None
    assert retriever._sparse_index is not None
    retriever._embedder.embed_query = unexpected_search
    retriever._sparse_index.search = unexpected_search
    response = retriever.retrieve("طب والسن؟", mode="hybrid")

    assert response.result_status == "needs_clarification"
    assert response.query.needs_clarification is True
    assert response.hits == []
    assert response.dense_candidate_count == response.sparse_candidate_count == 0


def test_duplicate_chunk_and_per_record_cap_and_adjacent_expansion():
    payloads = _sample_payloads()
    # Add an exact text duplicate under another chunk_id to verify dedup
    dup = dict(payloads[1], chunk_id="track-agentic-dup")
    payloads.append(dup)

    retriever = _make_retriever(payloads, max_chunks_per_record=1, expand_adjacent=True)
    resp = retriever.retrieve("Agentic AI I017 Python", mode="hybrid", top_k=5)
    cids = [h.chunk_id for h in resp.hits]
    # track-agentic has max 1 chunk due to max_chunks_per_record=1, and duplicate text is dropped.
    assert sum(1 for h in resp.hits if h.record_id == "track-agentic") == 1
    assert "track-agentic-dup" not in cids

    # Optional adjacent chunk expansion attaches neighbor from the same record
    agentic_hit = next(h for h in resp.hits if h.record_id == "track-agentic")
    assert len(agentic_hit.adjacent_chunks) == 1
    assert agentic_hit.adjacent_chunks[0].chunk_id == "track-agentic-2"


def test_separate_score_thresholds_not_misapplied():
    # Even with a high dense_min_score=0.95, sparse and hybrid (RRF ~ 0.016) must not use 0.95!
    retriever = _make_retriever()
    retriever.dense_min_score = 0.95

    dense_resp = retriever.retrieve("HireReady graduates", mode="dense", top_k=5)
    assert dense_resp.hits == []

    sparse_resp = retriever.retrieve("HireReady graduates", mode="sparse", top_k=5)
    assert len(sparse_resp.hits) >= 1

    hybrid_resp = retriever.retrieve("HireReady graduates", mode="hybrid", top_k=5)
    assert len(hybrid_resp.hits) >= 1
    assert all(h.score < 0.1 for h in hybrid_resp.hits)  # RRF scale


# ---------------------------------------------------------------------------
# Error handling: unavailable Qdrant connection (D.1 #18)
# ---------------------------------------------------------------------------
def test_unavailable_qdrant_degrades_gracefully_in_hybrid_and_safe_in_dense():
    data = _sample_payloads()
    retriever = Retriever(
        embedder=HashEmbedder(),
        vector_store=BrokenVectorStore(),  # type: ignore[arg-type]
        sparse_index=BM25SparseIndex(data),
        fail_open=True,
    )

    # Hybrid falls back to sparse cleanly with degraded=True and error recorded
    hyb = retriever.retrieve("HireReady eligibility", mode="hybrid", top_k=3)
    assert hyb.degraded is True
    assert any("dense_retrieval_error:ConnectionError" in e for e in hyb.errors)
    assert len(hyb.hits) >= 1
    assert hyb.hits[0].chunk_id == "faq-hire-elig-1"

    # Dense-only fails safely without crashing when fail_open=True
    den = retriever.retrieve("HireReady eligibility", mode="dense", top_k=3)
    assert den.degraded is True
    assert den.hits == []
    assert any("dense_retrieval_error:ConnectionError" in e for e in den.errors)

    # Strict mode raises when fail_open=False
    strict = Retriever(
        embedder=HashEmbedder(),
        vector_store=BrokenVectorStore(),  # type: ignore[arg-type]
        sparse_index=BM25SparseIndex(data),
        fail_open=False,
    )
    with pytest.raises(ConnectionError):
        strict.retrieve("HireReady eligibility", mode="dense", top_k=3)


# ---------------------------------------------------------------------------
# Integration smoke test against real data/chunked/chunks.jsonl
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not Path(DEFAULT_CHUNKS).is_file(), reason="chunks.jsonl not present")
def test_real_chunks_sparse_and_hybrid_smoke():
    chunks = load_chunks(DEFAULT_CHUNKS)
    payloads = [to_payload(c, "hash-test") for c in chunks]
    embedder = HashEmbedder()
    store = InMemoryVectorStore(payloads, embedder)
    sparse = BM25SparseIndex.from_chunks_file(DEFAULT_CHUNKS)
    retriever = Retriever(
        embedder=embedder,
        vector_store=store,  # type: ignore[arg-type]
        sparse_index=sparse,
        dense_min_score=0.0,
    )

    resp = retriever.retrieve("تراك Agentic AI كام ساعة تقني؟", mode="hybrid", top_k=5)
    assert len(resp.hits) == 5
    assert any(h.track_code == "I017" for h in resp.hits)
    # RRF scores are strictly non-increasing
    scores = [h.score for h in resp.hits]
    assert scores == sorted(scores, reverse=True)
    assert all(not math.isnan(s) for s in scores)


# ---------------------------------------------------------------------------
# Phase 2 & 3: Sparse index lifecycle, sync safety, and stage timings
# ---------------------------------------------------------------------------
class _ScrollableStore(InMemoryVectorStore):
    """Test double supporting Qdrant-style client.scroll(), info(), sync(), and rebuild()."""

    class _Point:
        def __init__(self, pid: str, payload: dict[str, Any]):
            self.id = pid
            self.payload = payload

    class _Client:
        def __init__(self, outer: "_ScrollableStore"):
            self._outer = outer

        def scroll(self, collection_name: str, limit: int = 512, offset=None, **kwargs):
            pts = [
                _ScrollableStore._Point(str(p.get("chunk_id") or i), p)
                for i, p in enumerate(self._outer.payloads)
            ]
            return pts, None

    def __init__(self, payloads: list[dict[str, Any]], embedder: HashEmbedder):
        super().__init__(payloads, embedder)
        self.collection = "nti_chunks_v1"
        self.client = _ScrollableStore._Client(self)
        self.sync_calls = 0

    def _target(self) -> str:
        return self.collection

    def info(self) -> dict[str, Any]:
        return {"alias": self.alias, "collection": self.collection, "versions": [self.collection], "points": len(self.payloads)}

    def sync(self, chunks: list[dict[str, Any]], embedder) -> dict[str, Any]:
        self.sync_calls += 1
        if not chunks:
            return {"added": 0, "updated": 0, "deleted": 0, "unchanged": len(self.payloads), "mode": "sync"}
        self.payloads = [dict(c) for c in chunks]
        self.vectors = self.embedder.embed_documents([p["text"] for p in self.payloads])
        return {"added": 1, "updated": 0, "deleted": 0, "unchanged": 0, "mode": "sync"}

    def rebuild(self, chunks: list[dict[str, Any]], embedder, keep_old: int = 1) -> str:
        self.collection = "nti_chunks_v2"
        self.payloads = [dict(c) for c in chunks]
        self.vectors = self.embedder.embed_documents([p["text"] for p in self.payloads])
        return self.collection


def test_sparse_source_explicit_no_silent_fallback(monkeypatch):
    retriever = Retriever(
        embedder=HashEmbedder(),
        vector_store=BrokenVectorStore(),  # type: ignore[arg-type]
        sparse_source="vector_store",
        allow_chunks_fallback=False,
        fail_open=False,
    )
    with pytest.raises(ConnectionError):
        retriever.get_sparse_index()

    # Even with sparse_source="auto" and allow_chunks_fallback=False, lazy store must be tried
    # rather than silently returning an empty BM25 index (mock VectorStore so live Qdrant is never hit).
    monkeypatch.setattr("app.retrieval.retriever.VectorStore", BrokenVectorStore)
    auto_strict = Retriever(
        embedder=HashEmbedder(),
        sparse_source="auto",
        allow_chunks_fallback=False,
        fail_open=False,
    )
    with pytest.raises(ConnectionError):
        auto_strict.get_sparse_index()


def test_sparse_refresh_skips_unchanged_and_preserves_valid_index_on_failure():
    data = _sample_payloads()
    embedder = HashEmbedder()
    store = _ScrollableStore(data, embedder)
    retriever = Retriever(
        embedder=embedder,
        vector_store=store,  # type: ignore[arg-type]
        sparse_source="vector_store",
        allow_chunks_fallback=False,
        dense_min_score=0.0,
    )

    idx1 = retriever.get_sparse_index()
    assert idx1.source == "vector_store"
    assert idx1.size == len(data)

    # Unchanged collection -> refresh(force=False) returns exact same index instance
    idx_same = retriever.refresh_sparse_index(force=False)
    assert idx_same is idx1

    # Simulate Qdrant scroll failure during refresh -> previous valid index must stay intact
    def _broken_scroll(*args, **kwargs):
        raise ConnectionError("Qdrant offline")

    store.client.scroll = _broken_scroll  # type: ignore[method-assign]
    idx_preserved = retriever.refresh_sparse_index(force=True)
    assert idx_preserved is idx1
    resp = retriever.retrieve("HireReady", mode="sparse", top_k=2)
    assert resp.sparse_source == "vector_store"
    assert len(resp.hits) >= 1


def test_sync_and_rebuild_lifecycle_and_stage_timings():
    data = _sample_payloads()
    embedder = HashEmbedder()
    store = _ScrollableStore(data, embedder)
    retriever = Retriever(
        embedder=embedder,
        vector_store=store,  # type: ignore[arg-type]
        sparse_source="vector_store",
        allow_chunks_fallback=False,
        dense_min_score=0.0,
    )

    # No-op sync should NOT refresh sparse index
    initial_idx = retriever.get_sparse_index()
    noop = retriever.sync_with_vector_store([])
    assert noop["sparse_refreshed"] is False
    assert retriever.get_sparse_index() is initial_idx

    # Real sync with updated chunk triggers sparse refresh
    new_doc = dict(data[0], chunk_id="faq-new-sync", text="New synced NTI scholarship update.")
    sync_res = retriever.sync_with_vector_store([*data, new_doc])
    assert sync_res["sparse_refreshed"] is True
    assert retriever.get_sparse_index().size == len(data) + 1

    # Rebuild updates collection name & refreshes sparse
    new_col = retriever.rebuild_with_vector_store(data)
    assert new_col == "nti_chunks_v2"
    assert retriever.get_sparse_index().collection_name == "nti_chunks_v2"

    # Hybrid response includes stage timings_ms breakdown
    hyb = retriever.retrieve("HireReady eligibility", mode="hybrid", top_k=3)
    for key in ("query_processing_ms", "embedding_ms", "dense_search_ms", "sparse_search_ms", "fusion_ms", "selection_ms", "total_ms"):
        assert key in hyb.timings_ms
        assert hyb.timings_ms[key] >= 0.0


def test_evaluate_live_qdrant_mode_uses_injected_vector_store(tmp_path: Path):
    import json
    from app.retrieval.evaluate import run_evaluation, run_latency_benchmark

    data = _sample_payloads()
    embedder = HashEmbedder()
    store = _ScrollableStore(data, embedder)
    queries_file = tmp_path / "queries.jsonl"
    queries = [
        {
            "query_id": "q1",
            "query": "HireReady eligibility",
            "language": "en",
            "split": "development",
            "category": "eligibility",
            "answerability": "answerable",
            "source_record_ids": [data[0]["record_id"]],
        },
        {
            "query_id": "q2",
            "query": "Agentic AI track I017",
            "language": "en",
            "split": "held_out",
            "category": "track",
            "answerability": "answerable",
            "source_record_ids": [data[2]["record_id"]],
        },
    ]
    queries_file.write_text("\n".join(json.dumps(q) for q in queries) + "\n", encoding="utf-8")

    eval_report = run_evaluation(
        queries_path=queries_file,
        top_k=2,
        live_qdrant=True,
        vector_store=store,
        embedder=embedder,
    )
    assert eval_report["vector_store_mode"] == "live_qdrant"
    assert eval_report["corpus"] == "qdrant:nti_chunks_v1"
    assert eval_report["indexable_chunks"] == len(data)
    assert eval_report["scored_answerable_queries"] == 2
    assert eval_report["qdrant_info"]["collection"] == "nti_chunks_v1"
    assert eval_report["filter_false_exclusions"] == 0
    for mode in ("dense", "sparse", "hybrid"):
        assert eval_report["modes"][mode]["overall"]["queries"] == 2

    latency_report = run_latency_benchmark(
        queries_path=queries_file,
        top_k=2,
        live_qdrant=True,
        vector_store=store,
        embedder=embedder,
    )
    assert latency_report["measurement_type"] == "uncached_end_to_end_live_qdrant"
    assert latency_report["vector_store_mode"] == "live_qdrant"
    assert latency_report["warm_queries"]["hybrid"]["warm_query_count"] == 1


def test_production_retriever_configuration_and_no_fallback():
    from app.retrieval.retriever import PRODUCTION_ALLOW_CHUNKS_FALLBACK, PRODUCTION_SPARSE_SOURCE

    data = _sample_payloads()
    embedder = HashEmbedder()
    store = _ScrollableStore(data, embedder)
    prod = Retriever.for_production(
        embedder=embedder,
        vector_store=store,  # type: ignore[arg-type]
        chunks_path=DEFAULT_CHUNKS,
        dense_min_score=0.0,
    )
    assert prod.sparse_source == PRODUCTION_SPARSE_SOURCE == "vector_store"
    assert prod.allow_chunks_fallback is PRODUCTION_ALLOW_CHUNKS_FALLBACK is False

    # Reject unsafe overrides in production factory
    with pytest.raises(ValueError):
        Retriever.for_production(sparse_source="chunks_file")
    with pytest.raises(ValueError):
        Retriever.for_production(allow_chunks_fallback=True)

    # Sparse index must be built from Qdrant payloads, NOT chunks.jsonl
    idx = prod.get_sparse_index()
    assert idx.source == "vector_store"
    assert idx.size == len(data)

    # Empty Qdrant collection must fail explicitly rather than falling back or returning silent empty index
    empty_store = _ScrollableStore([], embedder)
    prod_empty_strict = Retriever.for_production(
        embedder=embedder,
        vector_store=empty_store,  # type: ignore[arg-type]
        chunks_path=DEFAULT_CHUNKS,
        fail_open=False,
    )
    with pytest.raises(RuntimeError):
        prod_empty_strict.get_sparse_index()

    auto_empty_strict = Retriever(
        embedder=embedder,
        vector_store=empty_store,  # type: ignore[arg-type]
        sparse_source="auto",
        allow_chunks_fallback=False,
        chunks_path=DEFAULT_CHUNKS,
        fail_open=False,
    )
    with pytest.raises(RuntimeError):
        auto_empty_strict.get_sparse_index()

    # When Qdrant is down with fail_open=True, degraded_empty is surfaced without reading chunks.jsonl
    prod_broken = Retriever.for_production(
        embedder=embedder,
        vector_store=BrokenVectorStore(),  # type: ignore[arg-type]
        chunks_path=DEFAULT_CHUNKS,
        fail_open=True,
    )
    resp = prod_broken.retrieve("HireReady", mode="hybrid", top_k=3)
    assert resp.degraded is True
    assert resp.result_status == "degraded_empty"
    assert resp.hits == []
    assert resp.sparse_source is None
    assert len(resp.errors) == 2


def test_retrieval_content_metadata_table_and_result_status_integrity():
    long_table_text = (
        "## الضمانات المطلوبة\n\n"
        "| نوع الضمان | الشرط |\n"
        "| --- | --- |\n"
        "| موظف حكومي | تحويل مرتب الضامن |\n"
        "| أصحاب المعاشات | تحويل معاش الضامن |\n"
    )
    rich_payloads = [
        {
            "chunk_id": "rec-rich-0",
            "record_id": "rec-rich",
            "doc_id": "doc-rich",
            "parent_id": "parent-rich",
            "title": "Rich Record Intro",
            "text": "Introductory conditions: Egyptian nationality required and maximum 5 years graduation.",
            "url": "https://www.nti.sci.eg/rich.html",
            "page_url": "https://www.nti.sci.eg/rich.html",
            "source_page_url": "https://www.nti.sci.eg/rich.html",
            "initiative_id": "nti-progig",
            "initiative_url": "https://www.nti.sci.eg/progig.html",
            "category_id": "cat-rich",
            "category_url": "https://www.nti.sci.eg/cat.html",
            "track_id": "trk-rich",
            "heading_path": ["NTI ProGIG", "Conditions"],
            "dataset_version": "v2026-test",
            "token_count": 20,
            "word_count": 11,
            "source_file": "data/converted/nti_records.jsonl",
            "source_span": [0, 86],
            "table_header_repeated": False,
            "semantic_break_before": True,
            "shared_modules": ["career-dev-126h"],
            "record_type": "initiative_section",
            "section_type": "terms",
            "language": "en",
            "chunk_index": 0,
            "chunk_count": 3,
            "previous_chunk_id": None,
            "next_chunk_id": "rec-rich-1",
            "metadata": {"audience_type": ["graduates"]},
        },
        {
            "chunk_id": "rec-rich-1",
            "record_id": "rec-rich",
            "doc_id": "doc-rich",
            "parent_id": "parent-rich",
            "title": "Rich Record Table",
            "text": long_table_text,
            "url": "https://www.nti.sci.eg/rich.html",
            "page_url": "https://www.nti.sci.eg/rich.html",
            "source_page_url": "https://www.nti.sci.eg/rich.html",
            "initiative_id": "nti-progig",
            "heading_path": ["NTI ProGIG", "Guarantees"],
            "dataset_version": "v2026-test",
            "source_file": "data/converted/nti_records.jsonl",
            "source_span": [87, 250],
            "table_header_repeated": True,
            "semantic_break_before": True,
            "shared_modules": [],
            "record_type": "initiative_section",
            "section_type": "terms",
            "language": "ar",
            "chunk_index": 1,
            "chunk_count": 3,
            "previous_chunk_id": "rec-rich-0",
            "next_chunk_id": "rec-rich-2",
            "metadata": {},
        },
        {
            "chunk_id": "rec-rich-2",
            "record_id": "rec-rich",
            "doc_id": "doc-rich",
            "title": "Rich Record Outro",
            "text": "Additional required documents for applicant and guarantor.",
            "url": "https://www.nti.sci.eg/rich.html",
            "page_url": "https://www.nti.sci.eg/rich.html",
            "initiative_id": "nti-progig",
            "table_header_repeated": False,
            "semantic_break_before": False,
            "record_type": "initiative_section",
            "section_type": "terms",
            "language": "en",
            "chunk_index": 2,
            "chunk_count": 3,
            "previous_chunk_id": "rec-rich-1",
            "next_chunk_id": None,
            "metadata": {},
        },
    ]

    retriever = _make_retriever(rich_payloads, max_chunks_per_record=2, expand_adjacent=True)
    resp = retriever.retrieve("الضمانات المطلوبة موظف حكومي", mode="hybrid", top_k=3, auto_filters=False)
    assert resp.result_status == "ok"
    assert [h.rank for h in resp.hits] == [1, 2]
    # Primary hits returned full chunk text and all provenance/table metadata intact
    table_hit = next(h for h in resp.hits if h.chunk_id == "rec-rich-1")
    assert table_hit.text == long_table_text
    assert table_hit.page_url == "https://www.nti.sci.eg/rich.html"
    assert table_hit.dataset_version == "v2026-test"
    assert table_hit.source_file == "data/converted/nti_records.jsonl"
    assert table_hit.source_span == [87, 250]
    assert table_hit.table_header_repeated is True
    assert table_hit.semantic_break_before is True
    assert table_hit.heading_path == ["NTI ProGIG", "Guarantees"]
    assert table_hit.retrieval_method == "hybrid"

    # Adjacent expansion orders previous before next and omits neighbors already present in primary hits
    selected_ids = {h.chunk_id for h in resp.hits}
    for adj in table_hit.adjacent_chunks:
        assert adj.chunk_id not in selected_ids
    adj_relations = [a.relation for a in table_hit.adjacent_chunks]
    if len(adj_relations) == 2:
        assert adj_relations == ["previous", "next"]

    # Result status distinction: empty_query, needs_clarification, no_results, weak dense relevance
    assert retriever.retrieve("", mode="hybrid").result_status == "empty_query"
    clar_resp = retriever.retrieve("طب بتقبل موظفين؟", mode="hybrid")
    assert clar_resp.query.needs_clarification is True
    assert clar_resp.result_status == "needs_clarification"
    no_res = retriever.retrieve("zzzznonexistenttoken", mode="sparse", auto_filters=False)
    assert no_res.result_status == "no_results"

    # Hybrid weak dense relevance flag
    retriever.dense_min_score = 0.99
    weak_resp = retriever.retrieve("الضمانات المطلوبة", mode="hybrid", top_k=2, auto_filters=False)
    assert weak_resp.max_dense_score is not None and weak_resp.max_dense_score < 0.99
    assert weak_resp.below_dense_threshold is True


def test_expanded_benchmark_integrity_and_evaluation_reporting(tmp_path: Path):
    import json
    from app.retrieval.evaluate import DEFAULT_QUERIES, ROOT, run_evaluation

    expanded_path = ROOT / "docs" / "retrieval_eval_queries_expanded.jsonl"
    assert expanded_path.is_file()

    base = [json.loads(l) for l in DEFAULT_QUERIES.read_text(encoding="utf-8").splitlines() if l.strip()]
    exp = [json.loads(l) for l in expanded_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(exp) > len(base)
    assert exp[: len(base)] == base

    # Zero duplicate normalized queries & valid metadata
    seen_q = set()
    all_chunks = load_chunks(DEFAULT_CHUNKS)
    valid_record_ids = {c["record_id"] for c in all_chunks}
    # Record IDs from the pre-Dec-17 snapshot (PDF sections & retired tracks) that are
    # no longer emitted in data/chunked/chunks.jsonl but kept in the frozen benchmark.
    retired_snapshot_record_ids = {
        "initiative_section-99acacce44467bcdcb52",
        "initiative_section-91d8a0192db2d78630c2",
        "track-3432a6bdb84ca9ad2bbb",
        "track-ca37f74b3c2d9e29c6bb",
    }
    corpus_initiatives = {c["initiative_id"] for c in all_chunks if c.get("initiative_id")}
    covered_initiatives = set()

    for q in exp:
        norm = " ".join(q["query"].split()).lower()
        assert norm not in seen_q, f"Duplicate benchmark query: {q['query']}"
        seen_q.add(norm)
        assert q["language"] in {"ar", "ar-EG", "en", "mixed"}
        assert q["split"] in {"development", "held_out"}
        assert q["answerability"] in {
            "answerable",
            "snapshot-only",
            "requires live verification",
            "absent",
            "ambiguous",
        }
        if q["answerability"] == "answerable":
            assert q["source_record_ids"], f"Missing source_record_ids on {q['query_id']}"
            for rid in q["source_record_ids"]:
                assert rid in valid_record_ids or rid in retired_snapshot_record_ids, (
                    f"Invalid record_id {rid} in {q['query_id']}"
                )
        for ini in q.get("initiatives") or []:
            covered_initiatives.add(ini)

    assert corpus_initiatives.issubset(covered_initiatives)

    # Verify enhanced stratified reporting (by_intent, by_formulation, by_initiative, non_answerable_diagnostics)
    data = _sample_payloads()
    embedder = HashEmbedder()
    store = _ScrollableStore(data, embedder)
    mini_q = tmp_path / "mini_expanded.jsonl"
    mini_items = [
        {
            "query_id": "m1",
            "query": "HireReady eligibility",
            "language": "en",
            "category": "faq",
            "formulation": "direct_faq",
            "intent": "eligibility",
            "split": "development",
            "answerability": "answerable",
            "initiatives": ["dey-hireready"],
            "source_record_ids": [data[0]["record_id"]],
        },
        {
            "query_id": "m2",
            "query": "طب هي بتقبل موظفين؟",
            "language": "ar-EG",
            "category": "diagnostic",
            "formulation": "clarification",
            "intent": "clarification",
            "split": "held_out",
            "answerability": "ambiguous",
            "initiatives": [],
            "source_record_ids": [],
        },
    ]
    mini_q.write_text("\n".join(json.dumps(x) for x in mini_items) + "\n", encoding="utf-8")

    rep = run_evaluation(
        queries_path=mini_q,
        top_k=2,
        live_qdrant=True,
        vector_store=store,
        embedder=embedder,
    )
    assert rep["answerability_counts"] == {"ambiguous": 1, "answerable": 1}
    assert rep["non_answerable_diagnostics_hybrid"]["ambiguous"]["needs_clarification_count"] == 1
    hyb = rep["modes"]["hybrid"]
    assert "by_intent" in hyb and "eligibility" in hyb["by_intent"]
    assert hyb["by_intent"]["eligibility"]["sample_size_sufficient"] is False
    assert "by_formulation" in hyb and "direct_faq" in hyb["by_formulation"]
    assert "by_initiative" in hyb and "dey-hireready" in hyb["by_initiative"]





# ---------------------------------------------------------------------------
# Diversify by URL (broad questions should show several pages, not 2 chunks of one)
# ---------------------------------------------------------------------------
def _hit(i, url):
    return RetrievalHit(chunk_id=f"c{i}", record_id=f"r{i}", text=f"text {i}", title=f"T{i}", url=url, score=0.5,
                        retrieval_method="hybrid")


def test_diversify_urls_prefers_one_chunk_per_page_then_fills():
    r = _make_retriever(diversify_urls=True)
    cands = [_hit(1, "u/a"), _hit(2, "u/a"), _hit(3, "u/b"), _hit(4, "u/c"), _hit(5, "u/a")]
    assert [h.chunk_id for h in r._select_results(cands, top_k=3)] == ["c1", "c3", "c4"]
    # not enough distinct pages: the skipped chunks fill the remaining slots in rank order
    assert [h.chunk_id for h in r._select_results(cands, top_k=5)] == ["c1", "c3", "c4", "c2", "c5"]
    assert [h.rank for h in r._select_results(cands, top_k=3)] == [1, 2, 3]


def test_diversify_urls_off_keeps_rank_order():
    r = _make_retriever(diversify_urls=False)
    cands = [_hit(1, "u/a"), _hit(2, "u/a"), _hit(3, "u/b")]
    assert [h.chunk_id for h in r._select_results(cands, top_k=3)] == ["c1", "c2", "c3"]


def test_dedup_normalizes_irrelevant_markdown_while_preserving_meaningful_links():
    r = _make_retriever(diversify_urls=True, max_chunks_per_record=2)
    base_txt = (
        "## About NTI\n\n"
        "NTI has specialized laboratories across Cairo and governorates.\n"
        "[Courses](javascript:;)"
    )
    near_dup_img = (
        "About NTI\n\n"
        "NTI has specialized   laboratories across Cairo and governorates.\n"
        "Courses\n\n![](https://www.nti.sci.eg/images/directors/media1_1.jpg)"
    )
    meaningful_link_a = "Apply here: [Portal](https://www.nti.sci.eg/apply/program-a)"
    meaningful_link_b = "Apply here: [Portal](https://www.nti.sci.eg/apply/program-b)"

    cands = [
        RetrievalHit(
            chunk_id="about-1", record_id="rec-about", text=base_txt, title="NTI",
            url="https://www.nti.sci.eg/about_nti.html", score=0.9, retrieval_method="hybrid",
        ),
        RetrievalHit(
            chunk_id="about-2", record_id="rec-about", text=near_dup_img, title="NTI",
            url="https://www.nti.sci.eg/about_nti.html", score=0.88, retrieval_method="hybrid",
        ),
        RetrievalHit(
            chunk_id="apply-a", record_id="rec-a", text=meaningful_link_a, title="A",
            url="https://www.nti.sci.eg/a.html", score=0.85, retrieval_method="hybrid",
        ),
        RetrievalHit(
            chunk_id="apply-b", record_id="rec-b", text=meaningful_link_b, title="B",
            url="https://www.nti.sci.eg/b.html", score=0.84, retrieval_method="hybrid",
        ),
    ]
    selected = r._select_results(cands, top_k=4)
    assert [h.chunk_id for h in selected] == ["about-1", "apply-a", "apply-b"]
    # Original chunk text is returned intact without stripping Markdown
    assert selected[0].text == base_txt


def test_distinct_campus_locations_not_hidden_by_per_record_cap_or_diversify_urls():
    r = _make_retriever(max_chunks_per_record=2, diversify_urls=True)
    contact_url = "https://www.nti.sci.eg/contact_us.html"
    cands = [
        RetrievalHit(
            chunk_id="loc-nasr", record_id="initiative-a12a2bb98b4b1daa19f0",
            initiative_id="nti-contact", title="NTI Contact and Locations", url=contact_url,
            text="Location: NTI Nasr City campus\nAddress: 5 Mahmoud El Miligui Street, Nasr City, Cairo",
            score=0.9, retrieval_method="hybrid",
        ),
        RetrievalHit(
            chunk_id="loc-smart", record_id="initiative-a12a2bb98b4b1daa19f0",
            initiative_id="nti-contact", title="NTI Contact and Locations", url=contact_url,
            text="Location: NTI Smart Village campus\nAddress: KM 28, Cairo Alexandria Desert Road",
            score=0.88, retrieval_method="hybrid",
        ),
        RetrievalHit(
            chunk_id="loc-capital", record_id="initiative-a12a2bb98b4b1daa19f0",
            initiative_id="nti-contact", title="NTI Contact and Locations", url=contact_url,
            text="Location: NTI New Capital campus\nAddress: B04 knowledge City.",
            score=0.86, retrieval_method="hybrid",
        ),
        RetrievalHit(
            chunk_id="loc-creativa-giza", record_id="initiative-a12a2bb98b4b1daa19f0",
            initiative_id="nti-contact", title="NTI Contact and Locations", url=contact_url,
            text="Location: NTI Giza Creativa branch\nAddress: Cairo University.",
            score=0.84, retrieval_method="hybrid",
        ),
    ]
    selected = r._select_results(cands, top_k=4)
    assert [h.chunk_id for h in selected] == [
        "loc-nasr",
        "loc-smart",
        "loc-capital",
        "loc-creativa-giza",
    ]


def test_standalone_it_query_does_not_abort_retrieval():
    retriever = _make_retriever()
    resp = retriever.retrieve("What is IT and how does it relate to HireReady eligibility?", mode="hybrid", top_k=3)
    assert resp.result_status != "needs_clarification"
    assert resp.query.needs_clarification is False
    assert len(resp.hits) >= 1


def test_location_header_preference_demotes_highway_address_matches():
    payloads = [
        {
            "chunk_id": "loc-minya",
            "record_id": "initiative-a12a2bb98b4b1daa19f0",
            "initiative_id": "nti-contact",
            "title": "NTI Contact and Locations",
            "url": "https://www.nti.sci.eg/contact_us.html",
            "kind": "page",
            "heading_path": ["NTI Contact and Locations", "Contact Us", "Creativa branches"],
            "text": (
                "NTI Contact and Locations > Contact Us > Creativa branches\n\n"
                "Location: NTI Minya Creativa branch (مركز إبداع مصر الرقمية - المنيا)\n"
                "Address (العنوان): مراكز إبداع مصر الرقمية - الطريق الزراعي القاهرة أسوان"
            ),
        },
        {
            "chunk_id": "loc-banha",
            "record_id": "initiative-a12a2bb98b4b1daa19f0",
            "initiative_id": "nti-contact",
            "title": "NTI Contact and Locations",
            "url": "https://www.nti.sci.eg/contact_us.html",
            "kind": "page",
            "heading_path": ["NTI Contact and Locations", "Contact Us", "Creativa branches"],
            "text": (
                "NTI Contact and Locations > Contact Us > Creativa branches\n\n"
                "Location: NTI Banha Creativa branch (مركز إبداع مصر الرقمية - بنها)\n"
                "Address (العنوان): مركز إبداع مصر الرقمية - بجانب طريق القاهرة الإسكندرية الزراعى"
            ),
        },
        {
            "chunk_id": "loc-nasr",
            "record_id": "initiative-a12a2bb98b4b1daa19f0",
            "initiative_id": "nti-contact",
            "title": "NTI Contact and Locations",
            "url": "https://www.nti.sci.eg/contact_us.html",
            "kind": "page",
            "heading_path": ["NTI Contact and Locations", "Contact Us", "Nasr City"],
            "text": (
                "NTI Contact and Locations > Contact Us > Nasr City\n\n"
                "Location: NTI Nasr City campus (مدينة نصر)\n"
                "Address: 5 Mahmoud El Miligui Street, 6th district - Nasr City. Cairo - Egypt."
            ),
        },
        {
            "chunk_id": "loc-alex",
            "record_id": "initiative-a12a2bb98b4b1daa19f0",
            "initiative_id": "nti-contact",
            "title": "NTI Contact and Locations",
            "url": "https://www.nti.sci.eg/contact_us.html",
            "kind": "page",
            "heading_path": ["NTI Contact and Locations", "Contact Us", "Creativa branches"],
            "text": (
                "NTI Contact and Locations > Contact Us > Creativa branches\n\n"
                "Location: NTI Alexandria Creativa branch (مركز إبداع مصر الرقمية - الإسكندرية)\n"
                "Address (العنوان): مركز إبداع مصر الرقمية - الإسكندرية"
            ),
        },
    ]
    retriever = _make_retriever(payloads, max_chunks_per_record=2)

    cairo_resp = retriever.retrieve("فين فروع NTI في القاهرة؟", mode="hybrid", top_k=4)
    assert cairo_resp.hits[0].chunk_id == "loc-nasr"

    alex_resp = retriever.retrieve("فين فروع NTI في اسكندرية؟", mode="hybrid", top_k=4)
    assert alex_resp.hits[0].chunk_id == "loc-alex"


def test_evaluate_respects_configurable_max_chunks_per_record(tmp_path: Path):
    import json
    from app.retrieval.evaluate import run_evaluation

    chunks_path = tmp_path / "chunks.jsonl"
    queries_path = tmp_path / "queries.jsonl"
    sample_chunks = [
        {
            "chunk_id": "c1",
            "record_id": "r1",
            "initiative_id": "dey-hireready",
            "title": "HireReady",
            "text": "HireReady is a 4-month training scholarship for graduates.",
            "embedding_text": "HireReady is a 4-month training scholarship for graduates.",
            "source_url": "https://www.nti.sci.eg/dey/HireReady.html",
            "indexable": True,
        },
        {
            "chunk_id": "c2",
            "record_id": "r1",
            "initiative_id": "dey-hireready",
            "title": "HireReady",
            "text": "HireReady attendance and rules for graduates.",
            "embedding_text": "HireReady attendance and rules for graduates.",
            "source_url": "https://www.nti.sci.eg/dey/HireReady.html",
            "indexable": True,
        },
    ]
    chunks_path.write_text("\n".join(json.dumps(c) for c in sample_chunks) + "\n", encoding="utf-8")
    queries_path.write_text(
        json.dumps(
            {
                "query_id": "q1",
                "query": "What is HireReady?",
                "language": "en",
                "split": "development",
                "category": "overview",
                "answerability": "answerable",
                "source_record_ids": ["r1"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = run_evaluation(
        chunks_path=chunks_path,
        queries_path=queries_path,
        backend="hash",
        top_k=5,
        max_chunks_per_record=1,
    )
    assert report["config"]["max_chunks_per_record"] == 1
    assert report["modes"]["hybrid"]["overall"]["mean_results"] == 1


def test_track_code_query_preserves_full_track_sections_past_default_record_cap():
    payloads = [
        {
            "chunk_id": f"s009-{i}",
            "record_id": "track-s009",
            "initiative_id": "dey-hireready",
            "initiative": "DEY HireReady",
            "track_code": "S009",
            "track_name": "Blue Team Cyber Security",
            "section_type": "course",
            "title": "Blue Team Cyber Security",
            "source_url": "https://www.nti.sci.eg/dey/courses4m.php?catID=303",
            "text": text,
            "embedding_text": text,
            "metadata": {"audience_type": ["graduates"]},
        }
        for i, text in enumerate(
            [
                "Blue Team Cyber Security Code: S009",
                "Part 1: Technical Program Duration 294 Hours Overview.",
                "Practical defense labs using FortiGate and FortiAnalyzer.",
                "Certificates: FortiGate Administrator Voucher, Red Hat RHCSA Voucher.",
            ]
        )
    ]
    retriever = _make_retriever(payloads, max_chunks_per_record=2, diversify_urls=True)
    resp = retriever.retrieve(
        "In DEY HireReady Blue Team Cyber Security (S009), what international vouchers are included?",
        mode="hybrid",
        top_k=6,
    )
    texts = "\n".join(h.text for h in resp.hits)
    assert len(resp.hits) == 4
    assert "Voucher" in texts


def test_cross_lingual_msa_queries_retrieve_english_general_nti_pages():
    payloads = [
        {
            "chunk_id": "isdt-1",
            "record_id": "rec-isdt",
            "initiative_id": "nti-isdt",
            "section_type": "overview",
            "title": "NTI ISDT",
            "source_url": "https://www.nti.sci.eg/isdt.html",
            "text": "NTI Information Systems and Digital Transformation Center offers Web Services and IT Infrastructure Support.",
            "embedding_text": "NTI Information Systems and Digital Transformation Center offers Web Services and IT Infrastructure Support.",
        },
        {
            "chunk_id": "pub-1",
            "record_id": "rec-pub",
            "initiative_id": "nti-publications",
            "section_type": "overview",
            "title": "NTI Publications",
            "source_url": "https://www.nti.sci.eg/puplication.html",
            "text": "NTI Scientific Research and Publications in well-known scientific journals.",
            "embedding_text": "NTI Scientific Research and Publications in well-known scientific journals.",
        },
        {
            "chunk_id": "dept-1",
            "record_id": "rec-dept",
            "initiative_id": "nti-departments",
            "section_type": "overview",
            "title": "NTI Scientific Departments",
            "source_url": "https://www.nti.sci.eg/scientific_departments.html",
            "text": "NTI consists of five scientific departments including Network Planning Department.",
            "embedding_text": "NTI consists of five scientific departments including Network Planning Department.",
        },
        {
            "chunk_id": "contact-noise",
            "record_id": "rec-contact",
            "initiative_id": "nti-contact",
            "section_type": "overview",
            "title": "NTI Contact",
            "source_url": "https://www.nti.sci.eg/contact_us.html",
            "text": "NTI Contact Us branches and phone numbers.",
            "embedding_text": "NTI Contact Us branches and phone numbers.",
        },
    ]
    retriever = _make_retriever(payloads, max_chunks_per_record=2)

    r_isdt = retriever.retrieve("ما الخدمات التي يقدمها مركز نظم المعلومات والتحول الرقمي بالمعهد القومي للاتصالات؟", mode="hybrid", top_k=3)
    assert r_isdt.hits[0].url == "https://www.nti.sci.eg/isdt.html"

    r_pub = retriever.retrieve("أين يمكن الاطلاع على الأبحاث والمنشورات العلمية الصادرة عن المعهد القومي للاتصالات؟", mode="hybrid", top_k=3)
    assert "https://www.nti.sci.eg/puplication.html" in [h.url for h in r_pub.hits]
    assert retriever.retrieve("أين يمكن الاطلاع على الأبحاث والمنشورات العلمية الصادرة عن المعهد القومي للاتصالات؟", mode="sparse", top_k=2).hits[0].url == "https://www.nti.sci.eg/puplication.html"

    r_dept = retriever.retrieve("كم عدد الأقسام العلمية في المعهد القومي للاتصالات وما دور قسم تخطيط الشبكات؟", mode="hybrid", top_k=3)
    assert r_dept.hits[0].url == "https://www.nti.sci.eg/scientific_departments.html"


def test_broad_unscoped_query_diversifies_urls_across_programs():
    payloads = [
        {
            "chunk_id": f"ev-{i}",
            "record_id": f"rec-ev-{i}",
            "initiative_id": "dey-upskilling",
            "title": f"Career Development level {i}",
            "source_url": "https://www.nti.sci.eg/dey/coursesev.php?catID=207",
            "text": f"Upskilling training programs Career Development tracks level {i}.",
            "embedding_text": f"Upskilling training programs Career Development tracks level {i}.",
        }
        for i in (1, 2, 3)
    ] + [
        {
            "chunk_id": "cl-1",
            "record_id": "rec-cl",
            "initiative_id": "dey-career-launch",
            "title": "CIT Career Launch",
            "source_url": "https://www.nti.sci.eg/dey/CareerLaunch.html",
            "text": "Training programs and tracks available in NTI CIT Career Launch.",
            "embedding_text": "Training programs and tracks available in NTI CIT Career Launch.",
        },
        {
            "chunk_id": "hr-1",
            "record_id": "rec-hr",
            "initiative_id": "dey-hireready",
            "title": "HireReady",
            "source_url": "https://www.nti.sci.eg/dey/HireReady.html",
            "text": "Training programs and tracks available in NTI HireReady.",
            "embedding_text": "Training programs and tracks available in NTI HireReady.",
        },
    ]
    retriever = _make_retriever(payloads, diversify_urls=False)
    resp = retriever.retrieve("إيه البرامج والمسارات التدريبية المتاحة؟", mode="hybrid", top_k=3)
    urls = [h.url for h in resp.hits]
    assert len(set(urls)) == 3


def test_phase23_adaptive_depth_selective_adjacent_and_coverage_diagnostics():
    payloads = [
        {
            "chunk_id": "hr-terms-1",
            "record_id": "rec-hr-terms",
            "initiative_id": "dey-hireready",
            "section_type": "terms",
            "title": "Terms and General Regulations",
            "source_url": "https://www.nti.sci.eg/dey/HireReady.html",
            "previous_chunk_id": None,
            "next_chunk_id": "hr-terms-2",
            "chunk_index": 0,
            "text": "Terms and General Regulations: Submit graduation certificate.",
            "embedding_text": "Terms and General Regulations: Submit graduation certificate.",
        },
        {
            "chunk_id": "hr-terms-2",
            "record_id": "rec-hr-terms",
            "initiative_id": "dey-hireready",
            "section_type": "terms",
            "title": "Terms and General Regulations",
            "source_url": "https://www.nti.sci.eg/dey/HireReady.html",
            "previous_chunk_id": "hr-terms-1",
            "next_chunk_id": None,
            "chunk_index": 1,
            "text": "Additional regulations: 75% attendance required and national ID card.",
            "embedding_text": "Additional regulations: 75% attendance required and national ID card.",
        },
    ] + [
        {
            "chunk_id": f"prog-{i}",
            "record_id": f"rec-prog-{i}",
            "initiative_id": f"init-{i}",
            "section_type": "overview",
            "title": f"Program {i}",
            "source_url": f"https://www.nti.sci.eg/p{i}.html",
            "text": f"NTI training programs initiatives and tracks overview {i}.",
            "embedding_text": f"NTI training programs initiatives and tracks overview {i}.",
        }
        for i in range(1, 9)
    ]
    retriever = _make_retriever(payloads, max_chunks_per_record=2, expand_adjacent=None)

    # 1. Narrow specific query keeps top_k=5 (no adaptive expansion).
    spec = retriever.retrieve("HireReady graduation certificate", mode="hybrid", top_k=5, adaptive_k=True)
    assert spec.query.intent == "specific_fact"
    assert len(spec.hits) <= 5

    # 2. Broad discovery with adaptive_k=True expands to up to 10 diverse programs & reports diagnostics.
    broad = retriever.retrieve("What programs does NTI offer?", mode="hybrid", top_k=5, adaptive_k=True)
    assert broad.query.intent == "broad_discovery"
    assert len(broad.hits) >= 7
    diag = broad.coverage_diagnostics
    assert diag["intent"] == "broad_discovery"
    assert len(diag["subqueries"]) >= 2
    assert diag["unique_initiatives"] >= 6

    # 3. Complete-list terms query selectively attaches adjacent continuation chunk even with default False.
    elig = retriever.retrieve("What are all the eligibility requirements for HireReady?", mode="hybrid", top_k=5, adaptive_k=True)
    assert elig.query.intent == "complete_list"
    terms_hits = [h for h in elig.hits if h.section_type == "terms"]
    assert terms_hits
    assert any(h.adjacent_chunks for h in terms_hits) or len(terms_hits) == 2


