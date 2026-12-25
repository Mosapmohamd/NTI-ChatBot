"""Phase 3.1 mocked tests for the independent track-specific Common Search path (Path B)."""

from __future__ import annotations

from pathlib import Path

from app.interview_search.config import InterviewSearchConfig
from app.interview_search.providers.base import ExtractedPage, ExtractionResult, SearchHit, SearchTimeoutError
from app.interview_search.query_builder import (
    allocate_dual_path_queries,
    build_common_search_queries,
    resolve_program,
)
from app.interview_search.service import InterviewSearchService
from app.interview_search.store import InterviewExperienceStore


class _RoutingFakeProvider:
    name = "fake"

    def __init__(self, hits_by_query=None, pages=None, error=None) -> None:
        self._hits_by_query = hits_by_query or {}
        self._pages = pages or {}
        self._error = error
        self.queries: list[str] = []

    def search(self, query, *, max_results=5, include_domains=None, exclude_domains=None):
        self.queries.append(query)
        if self._error is not None:
            raise self._error
        for key, hits in self._hits_by_query.items():
            if key.lower() in query.lower():
                return list(hits[:max_results])
        return []

    def extract(self, urls, *, query=None):
        return ExtractionResult(pages={u: self._pages[u] for u in urls if u in self._pages}, failed={})


def test_ai_track_generates_independent_common_queries_without_nti_anchors():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    qs = build_common_search_queries(res, max_queries=2)
    assert len(qs) == 2
    for q in qs:
        assert "nti" not in q.lower()
        assert "hireready" not in q.lower()
        assert ("interview questions" in q.lower() or "أسئلة مقابلات" in q or "أسئلة انترفيو" in q)
    assert "machine learning" in qs[0].lower()
    assert any("\u0600" <= ch <= "\u06ff" for ch in qs[1])


def test_data_science_track_generates_data_science_common_queries():
    res = resolve_program("HireReady", track_name="Data Science", interview_type="technical")
    qs = build_common_search_queries(res, max_queries=3)
    assert len(qs) == 3
    joined = " | ".join(qs).lower()
    assert "data science" in joined
    assert "statistics" in joined
    assert "sql" in joined
    assert "machine learning" in joined
    assert "علم البيانات" in joined
    assert "nti" not in joined


def test_unsupported_track_receives_no_common_queries():
    res = resolve_program("HireReady", track_name="Quantum Pottery")
    assert build_common_search_queries(res, max_queries=2) == []
    actual_q, common_q = allocate_dual_path_queries(res, max_queries=6)
    assert len(actual_q) == 6
    assert common_q == []


def test_query_budget_allocation_never_exceeds_budget():
    res_en = resolve_program("HireReady", track_name="AI", interview_type="technical")
    res_ar = resolve_program("HireReady", track_name="AI", interview_type="technical")

    expected_split = {1: (1, 0), 2: (1, 1), 3: (2, 1), 4: (2, 2), 6: (4, 2)}
    for budget, (exp_a, exp_c) in expected_split.items():
        aq, cq = allocate_dual_path_queries(res_en, language="en", max_queries=budget)
        assert len(aq) == exp_a
        assert len(cq) == exp_c
        assert len(aq) + len(cq) <= budget

        aq_ar, cq_ar = allocate_dual_path_queries(res_ar, language="ar", max_queries=budget)
        assert len(aq_ar) == exp_a
        assert len(cq_ar) == exp_c
        assert any(any("\u0600" <= ch <= "\u06ff" for ch in q) for q in aq_ar)


def test_service_executes_both_paths_and_returns_actual_and_common_and_fallback(tmp_path: Path):
    actual_url = "https://www.linkedin.com/posts/nti-hireready-ai-real"
    common_url = "https://towardsdatascience.com/common-ml-questions"
    edu_url = "https://example.com/generic-ml-tutorial"

    pages = {
        actual_url: ExtractedPage(
            url=actual_url,
            raw_content="During my NTI HireReady AI interview in Egypt, they asked me: What is gradient descent?",
            success=True,
        ),
        common_url: ExtractedPage(
            url=common_url,
            raw_content=(
                "Common Machine Learning interview questions:\n"
                "- What is overfitting?\n"
                "- What is gradient descent?\n"
            ),
            success=True,
        ),
        edu_url: ExtractedPage(
            url=edu_url,
            raw_content="Beginner Python guide. What is a variable in Python?",
            success=True,
        ),
    }

    # 1. Both paths return results; duplicate keeps Actual only; educational noise rejected.
    prov_both = _RoutingFakeProvider(
        hits_by_query={
            "hireready": [SearchHit(url=actual_url, title="My NTI HireReady AI Interview", content="snippet")],
            "common ai": [
                SearchHit(url=common_url, title="Common ML Interview Questions", content="snippet"),
                SearchHit(url=edu_url, title="Python Guide", content="snippet"),
            ],
        },
        pages=pages,
    )
    cfg = InterviewSearchConfig(
        tavily_api_key="tvly-test",
        db_path=str(tmp_path / "p31_both.sqlite"),
        max_queries_per_request=6,
        max_retries=0,
    )
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov_both, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert resp.status == "success"
        assert len(resp.queries_executed) == 6
        assert any("common ai" in q.lower() for q in resp.queries_executed)
        assert len(resp.results) == 1
        assert resp.results[0].question_type == "actual_interview"
        assert "gradient descent" in resp.results[0].question.lower()
        assert len(resp.common_interview_questions) == 1
        assert resp.common_interview_questions[0].question_type == "common_interview_question"
        assert resp.common_interview_questions[0].question == "What is overfitting?"
        assert resp.common_interview_questions[0].program_name is None
    finally:
        store.close()

    # 2. Common-only fallback when Actual queries return zero hits.
    prov_common = _RoutingFakeProvider(
        hits_by_query={
            "common ai": [SearchHit(url=common_url, title="Common ML Interview Questions", content="snippet")]
        },
        pages=pages,
    )
    store2 = InterviewExperienceStore(tmp_path / "p31_common.sqlite")
    svc2 = InterviewSearchService(config=cfg, provider=prov_common, store=store2)
    try:
        resp2 = svc2.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert resp2.status == "success"
        assert resp2.results == []
        assert len(resp2.common_interview_questions) == 2
        assert all(q.question_type == "common_interview_question" for q in resp2.common_interview_questions)
    finally:
        store2.close()

    # 3. Provider error stays error (never silent empty success).
    prov_err = _RoutingFakeProvider(error=SearchTimeoutError("timed out"))
    store3 = InterviewExperienceStore(tmp_path / "p31_err.sqlite")
    svc3 = InterviewSearchService(config=cfg, provider=prov_err, store=store3)
    try:
        resp3 = svc3.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert resp3.status == "error"
        assert resp3.live_search_status == "timeout"
    finally:
        store3.close()
