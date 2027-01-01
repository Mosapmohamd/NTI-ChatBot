"""Tests for multi-track retrieval fan-out, round-robin allocation, coverage notes, and filtering."""

from __future__ import annotations

from app.chat.rag_pipeline import RagPipeline, extract_mentioned_tracks
from app.contract import RetrievedChunk


def _chunk(text: str, url: str, title: str, score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(text=text, url=url, title=title, score=score, kind="page")


class _StubRetriever:
    def __init__(self, mapping: dict[str, list[RetrievedChunk]]):
        self.mapping = mapping
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int = 6) -> list[RetrievedChunk]:
        self.calls.append((query, top_k))
        return list(self.mapping.get(query, []))


class _StubContextRetriever:
    def __init__(self, mapping: dict[str, tuple[list[RetrievedChunk], dict]]):
        self.mapping = mapping
        self.calls: list[tuple[str, int]] = []

    def retrieve_with_context(self, query: str, top_k: int = 6):
        self.calls.append((query, top_k))
        return self.mapping.get(
            query,
            ([], {"result_status": "ok", "degraded": False, "hit_details": []}),
        )


def test_extract_mentioned_tracks_real_rewritten_query():
    query = (
        "ما هي تفاصيل محتوى وشروط تراكات "
        "AI For Business وProfessional Security Administrator وDataOps Engineering"
    )
    assert extract_mentioned_tracks(query) == [
        "AI For Business",
        "Professional Security Administrator",
        "DataOps Engineering",
    ]


def test_extract_mentioned_tracks_prefers_longest_non_overlapping_span():
    names = ["AI", "Cybersecurity", "Defensive Cybersecurity Solutions", "DataOps Engineering"]
    found = extract_mentioned_tracks(
        "Compare Defensive Cybersecurity Solutions and DataOps Engineering",
        track_names=names,
    )
    assert found == ["Defensive Cybersecurity Solutions", "DataOps Engineering"]


def test_two_tracks_balanced_allocation():
    tracks = ["AI For Business", "DataOps Engineering"]
    mapping = {
        t: [
            _chunk(f"{t} module {i} covers Python and applied skills.", f"https://nti.sci.eg/dey/{idx}-{i}.html", t)
            for i in range(6)
        ]
        for idx, t in enumerate(tracks)
    }
    retriever = _StubRetriever(mapping)
    llm = lambda _msgs: (
        "AI For Business covers Python and applied skills.\n"
        "DataOps Engineering covers Python and applied skills."
    )
    resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_with_trace(
        "Compare AI For Business and DataOps Engineering", "en"
    )
    assert len(used_chunks) == 12
    assert sum(1 for c in used_chunks if c.title == "AI For Business") == 6
    assert sum(1 for c in used_chunks if c.title == "DataOps Engineering") == 6
    assert resp.refused is False
    assert "could not be retrieved" not in resp.answer


def test_three_tracks_balanced_allocation():
    tracks = ["AI For Business", "Professional Security Administrator", "DataOps Engineering"]
    mapping = {
        t: [
            _chunk(f"{t} module {i} covers Python and practical labs.", f"https://nti.sci.eg/dey/{idx}-{i}.html", t)
            for i in range(6)
        ]
        for idx, t in enumerate(tracks)
    }
    retriever = _StubRetriever(mapping)
    llm = lambda _msgs: (
        "AI For Business covers Python and practical labs.\n"
        "Professional Security Administrator covers Python and practical labs.\n"
        "DataOps Engineering covers Python and practical labs."
    )
    resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_with_trace(
        "Details for AI For Business, Professional Security Administrator, and DataOps Engineering",
        "en",
    )
    assert len(used_chunks) == 12
    for t in tracks:
        assert sum(1 for c in used_chunks if c.title == t) == 4
    assert resp.refused is False
    assert "could not be retrieved" not in resp.answer
    assert "Limited supporting information" not in resp.answer


def test_four_tracks_fourth_track_receives_fair_allocation():
    tracks = [
        "AI For Business",
        "Professional Security Administrator",
        "DataOps Engineering",
        "Agentic AI Developer",
    ]
    mapping = {
        t: [
            _chunk(f"{t} unit {i} covers core curriculum.", f"https://nti.sci.eg/dey/{idx}-{i}.html", t)
            for i in range(6)
        ]
        for idx, t in enumerate(tracks)
    }
    retriever = _StubRetriever(mapping)
    llm = lambda _msgs: "\n".join(f"{t} covers core curriculum." for t in tracks)
    resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_with_trace(
        "Compare " + ", ".join(tracks), "en"
    )
    assert len(used_chunks) == 12
    for t in tracks:
        assert sum(1 for c in used_chunks if c.title == t) == 3
    assert resp.refused is False


def test_five_tracks_all_receive_fair_allocation():
    tracks = [
        "AI For Business",
        "Professional Security Administrator",
        "DataOps Engineering",
        "Agentic AI Developer",
        "Cloud Solutions Architect",
    ]
    mapping = {
        t: [
            _chunk(f"{t} topic {i} covers essential skills.", f"https://nti.sci.eg/dey/{idx}-{i}.html", t)
            for i in range(5)
        ]
        for idx, t in enumerate(tracks)
    }
    retriever = _StubRetriever(mapping)
    llm = lambda _msgs: "\n".join(f"{t} covers essential skills." for t in tracks)
    resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_with_trace(
        "Compare " + ", ".join(tracks), "en"
    )
    assert len(used_chunks) == 12
    counts = [sum(1 for c in used_chunks if c.title == t) for t in tracks]
    assert counts == [3, 3, 2, 2, 2]
    assert resp.refused is False


def test_one_track_zero_results_adds_cautious_missing_note():
    c1 = _chunk(
        "AI For Business covers AI basics and Python.",
        "https://nti.sci.eg/dey/ai-for-business.html",
        "AI For Business",
    )
    c2 = _chunk(
        "AI For Business requires graduation within 5 years.",
        "https://nti.sci.eg/dey/ai-for-business-req.html",
        "AI For Business",
    )
    retriever = _StubRetriever(
        {
            "AI For Business": [c1, c2],
            "DataOps Engineering": [],
        }
    )
    llm = lambda _msgs: "AI For Business covers AI basics and Python."
    resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_with_trace(
        "Compare AI For Business and DataOps Engineering", "en"
    )
    assert len(used_chunks) == 2
    assert resp.refused is False
    assert "Sufficient supporting information could not be retrieved for: DataOps Engineering." in resp.answer
    assert "does not exist" not in resp.answer.lower()


def test_one_track_only_below_threshold_chunks_marked_missing():
    c1 = _chunk(
        "AI For Business covers AI basics and Python.",
        "https://nti.sci.eg/dey/ai-for-business.html",
        "AI For Business",
    )
    c2 = _chunk(
        "AI For Business covers strategy and analytics.",
        "https://nti.sci.eg/dey/ai-for-business-2.html",
        "AI For Business",
    )
    low_score = _chunk(
        "Unrelated low similarity snippet for DataOps Engineering.",
        "https://nti.sci.eg/dey/dataops-low.html",
        "DataOps Engineering",
        score=0.05,
    )
    retriever = _StubRetriever(
        {
            "AI For Business": [c1, c2],
            "DataOps Engineering": [low_score],
        }
    )
    llm = lambda _msgs: "AI For Business covers AI basics and Python."
    resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_with_trace(
        "Compare AI For Business and DataOps Engineering", "en"
    )
    assert [c.title for c in used_chunks] == ["AI For Business", "AI For Business"]
    assert "Sufficient supporting information could not be retrieved for: DataOps Engineering." in resp.answer


def test_partially_covered_track_marked_degraded():
    c1 = _chunk(
        "AI For Business covers AI basics and Python.",
        "https://nti.sci.eg/dey/ai-for-business.html",
        "AI For Business",
    )
    c2 = _chunk(
        "AI For Business includes hands-on projects.",
        "https://nti.sci.eg/dey/ai-for-business-2.html",
        "AI For Business",
    )
    d1 = _chunk(
        "DataOps Engineering covers Docker pipelines.",
        "https://nti.sci.eg/dey/dataops.html",
        "DataOps Engineering",
    )
    retriever = _StubRetriever(
        {
            "AI For Business": [c1, c2],
            "DataOps Engineering": [d1],  # only 1 chunk (< min_expected=2) -> degraded
        }
    )
    llm = lambda _msgs: (
        "AI For Business covers AI basics and Python.\n"
        "DataOps Engineering covers Docker pipelines."
    )
    resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_with_trace(
        "Compare AI For Business and DataOps Engineering", "en"
    )
    assert len(used_chunks) == 3
    assert resp.refused is False
    assert "Limited supporting information was retrieved for: DataOps Engineering" in resp.answer


def test_deduplication_preserves_distinct_chunks_with_same_url_and_prefix():
    prefix = "[Program: Digital Egypt Youth (DEY) - Creativa]\n" + ("A" * 100) + " "
    url = "https://nti.sci.eg/dey/shared-page.html"
    c1 = _chunk(prefix + "Module 1 covers Python basics.", url, "AI For Business")
    c2 = _chunk(prefix + "Module 2 covers Machine Learning deployment.", url, "AI For Business")
    d1 = _chunk(
        "DataOps Engineering covers Docker and CI/CD pipelines.",
        "https://nti.sci.eg/dey/dataops.html",
        "DataOps Engineering",
    )
    assert c1.text[:120] == c2.text[:120]

    retriever = _StubRetriever(
        {
            "AI For Business": [c1, c2],
            "DataOps Engineering": [d1],
        }
    )
    llm = lambda _msgs: (
        "AI For Business covers Python basics and Machine Learning deployment.\n"
        "DataOps Engineering covers Docker and CI/CD pipelines."
    )
    resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_with_trace(
        "Compare AI For Business and DataOps Engineering", "en"
    )
    assert len(used_chunks) == 3
    assert any("Module 1" in c.text for c in used_chunks)
    assert any("Module 2" in c.text for c in used_chunks)
    assert resp.refused is False


def test_filtering_before_allocation_without_hit_details():
    bad_domain = _chunk(
        "AI For Business snippet from unauthorized domain.",
        "https://evil.example.com/fake.html",
        "AI For Business",
        score=0.99,
    )
    low_score = _chunk(
        "AI For Business very weak match.",
        "https://nti.sci.eg/dey/weak.html",
        "AI For Business",
        score=0.01,
    )
    good_ai = _chunk(
        "AI For Business covers AI basics and Python.",
        "https://nti.sci.eg/dey/ai.html",
        "AI For Business",
        score=0.90,
    )
    good_dataops = _chunk(
        "DataOps Engineering covers Docker pipelines.",
        "https://nti.sci.eg/dey/dataops.html",
        "DataOps Engineering",
        score=0.90,
    )
    retriever = _StubRetriever(
        {
            "AI For Business": [bad_domain, low_score, good_ai],
            "DataOps Engineering": [good_dataops],
        }
    )
    llm = lambda _msgs: (
        "AI For Business covers AI basics and Python.\n"
        "DataOps Engineering covers Docker pipelines."
    )
    _resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_with_trace(
        "Compare AI For Business and DataOps Engineering", "en"
    )
    assert {c.url for c in used_chunks} == {good_ai.url, good_dataops.url}


def test_multi_track_with_context_aligns_details_and_handles_degraded():
    query = "Compare AI For Business and DataOps Engineering"
    c1 = _chunk(
        "AI For Business covers AI basics and Python for Creativa.",
        "https://nti.sci.eg/dey/ai-for-business.html",
        "AI For Business",
    )
    c2 = _chunk(
        "DataOps Engineering covers Docker and Python pipelines for HireReady.",
        "https://nti.sci.eg/dey/dataops.html",
        "DataOps Engineering",
    )
    retriever = _StubContextRetriever(
        {
            "AI For Business": (
                [c1],
                {"result_status": "ok", "degraded": False, "hit_details": [{"dense_score": 0.9}]},
            ),
            "DataOps Engineering": (
                [c2],
                {"result_status": "ok", "degraded": False, "hit_details": [{"dense_score": 0.88}]},
            ),
        }
    )
    llm = lambda _msgs: (
        "AI For Business covers AI basics and Python for Creativa.\n"
        "DataOps Engineering covers Docker and Python pipelines for HireReady."
    )
    pipeline = RagPipeline(retriever, llm, top_k=6)
    resp, used_chunks = pipeline.answer_with_trace(query, "en")
    assert len(used_chunks) == 2
    assert resp.refused is False
    assert len(resp.citations) == 2

    degraded_retriever = _StubContextRetriever(
        {
            "AI For Business": ([], {"result_status": "degraded_empty", "degraded": True, "hit_details": []}),
            "DataOps Engineering": ([], {"result_status": "degraded_empty", "degraded": True, "hit_details": []}),
        }
    )
    degraded_resp, degraded_chunks = RagPipeline(degraded_retriever, llm, top_k=6).answer_with_trace(query, "en")
    assert degraded_chunks == []
    assert degraded_resp.refused is True
    assert "temporarily unavailable" in degraded_resp.answer.lower()


def test_single_track_and_general_query_remain_unchanged():
    query = "ما هي تفاصيل تراك DataOps Engineering؟"
    chunk = _chunk(
        "Track: DataOps Engineering. Duration: 4 months under HireReady.",
        "https://nti.sci.eg/dey/dataops.html",
        "DataOps Engineering",
    )
    retriever = _StubRetriever({query: [chunk]})
    llm = lambda _msgs: "تراك DataOps Engineering مدته 4 أشهر ضمن برنامج HireReady."

    resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_with_trace(query, "ar")
    assert len(retriever.calls) == 1
    assert retriever.calls[0][0] == query
    assert len(used_chunks) == 1
    assert resp.refused is False
    assert resp.citations

    gen_query = "ما هي عناوين مقرات المعهد؟"
    gen_chunk = _chunk(
        "NTI headquarters is located in Smart Village, Giza.",
        "https://nti.sci.eg/contact_us.html",
        "Contact Us",
    )
    gen_retriever = _StubRetriever({gen_query: [gen_chunk]})
    gen_llm = lambda _msgs: "مقر المعهد الرئيسي في القرية الذكية بالجيزة."
    gen_resp, gen_used = RagPipeline(gen_retriever, gen_llm, top_k=6).answer_with_trace(gen_query, "ar")
    assert len(gen_retriever.calls) == 1
    assert gen_retriever.calls[0][0] == gen_query
    assert len(gen_used) == 1
    assert gen_resp.refused is False
