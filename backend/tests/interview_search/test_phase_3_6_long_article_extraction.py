"""Phase 3.6 regression tests for full-page long-article extraction (no Tavily query chunking)."""

from __future__ import annotations

from pathlib import Path

from app.interview_search.config import InterviewSearchConfig
from app.interview_search.providers.base import (
    ExtractedPage,
    ExtractionResult,
    ProviderError,
    SearchHit,
)
from app.interview_search.service import InterviewSearchService
from app.interview_search.store import InterviewExperienceStore


class _QueryCapturingProvider:
    name = "fake"

    def __init__(
        self,
        *,
        common_hits: list[SearchHit] | None = None,
        actual_hits: list[SearchHit] | None = None,
        pages_full: dict[str, ExtractedPage] | None = None,
        pages_chunked: dict[str, ExtractedPage] | None = None,
        extract_error: Exception | None = None,
    ) -> None:
        self._common_hits = common_hits or []
        self._actual_hits = actual_hits or []
        self._pages_full = pages_full or {}
        self._pages_chunked = pages_chunked or {}
        self._extract_error = extract_error
        self.extract_queries: list[str | None] = []
        self.extract_urls: list[list[str]] = []
        self._queries_seen = 0

    def search(self, query, *, max_results=5, include_domains=None, exclude_domains=None):
        self._queries_seen += 1
        ql = query.lower()
        if "common ai" in ql or "أسئلة مقابلات" in query:
            return list(self._common_hits[:max_results])
        if self._queries_seen == 1:
            return list(self._actual_hits[:max_results])
        return []

    def extract(self, urls, *, query=None):
        self.extract_queries.append(query)
        self.extract_urls.append(list(urls))
        if self._extract_error is not None:
            raise self._extract_error
        source_map = self._pages_full if query is None else self._pages_chunked
        return ExtractionResult(
            pages={u: source_map[u] for u in urls if u in source_map},
            failed={},
        )


def _cfg(tmp_path: Path, name: str, *, max_extract_urls: int = 6) -> InterviewSearchConfig:
    return InterviewSearchConfig(
        tavily_api_key="tvly-test",
        db_path=str(tmp_path / f"{name}.sqlite"),
        max_queries_per_request=6,
        max_results_per_query=5,
        max_extract_urls=max_extract_urls,
        max_retries=0,
    )


def test_service_requests_full_page_extract_without_query_chunking(tmp_path: Path):
    url = "https://example.com/long-ai-article"
    intro_only = (
        "## What are common interview questions in AI / ML roles?\n"
        "This guide covers essential preparation advice for aspiring engineers.\n" * 20
    )
    full_article = (
        f"{intro_only}\n\n"
        "Common Machine Learning interview questions:\n"
        "1. What is overfitting?\n"
        "2. Explain the bias-variance tradeoff.\n"
        "3. How does backpropagation work?\n\n"
        "General Python notes outside any interview list:\n"
        "1. Explain list comprehensions in Python.\n"
    )
    prov = _QueryCapturingProvider(
        common_hits=[SearchHit(url=url, title="AI ML Interview Questions", content="snippet")],
        pages_full={url: ExtractedPage(url=url, raw_content=full_article, success=True)},
        pages_chunked={url: ExtractedPage(url=url, raw_content=intro_only, success=True)},
    )
    cfg = _cfg(tmp_path, "full_page_extract")
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        # Service MUST pass query=None so Tavily returns the full article within 1 extract call.
        assert prov.extract_queries == [None]
        assert sum(len(u) for u in prov.extract_urls) == 1
        assert sum(len(u) for u in prov.extract_urls) <= cfg.max_extract_urls

        qs = [q.original_question_text for q in resp.common_interview_questions]
        assert "What is overfitting?" in qs
        assert "Explain the bias-variance tradeoff." in qs
        assert "How does backpropagation work?" in qs
        # Meta-FAQ heading and unrelated educational section MUST stay rejected.
        assert all("common interview questions in ai" not in q.lower() for q in qs)
        assert all("list comprehensions" not in q.lower() for q in qs)
        assert all(q.source.url == url for q in resp.common_interview_questions)
        assert all(q.source.page_verified is True for q in resp.common_interview_questions)
        assert resp.results == []
        # No duplicate questions.
        assert len(qs) == len({q.lower() for q in qs})
    finally:
        store.close()


def test_long_article_extraction_respects_budget_and_provider_error_bounds(tmp_path: Path):
    url = "https://example.com/failing-long-article"
    prov = _QueryCapturingProvider(
        common_hits=[SearchHit(url=url, title="AI Interview Guide", content="snippet")],
        extract_error=ProviderError("timeout"),
    )
    cfg = _cfg(tmp_path, "full_page_err", max_extract_urls=4)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert prov.extract_queries == [None]
        assert sum(len(u) for u in prov.extract_urls) <= cfg.max_extract_urls
        assert resp.live_search_status == "partial"
    finally:
        store.close()


def test_actual_verification_stays_strict_on_full_page_articles(tmp_path: Path):
    url = "https://example.com/nti-blog-with-common-list"
    full_page = (
        "NTI HireReady AI program overview in Egypt.\n\n"
        "Common Machine Learning interview questions:\n"
        "- What is overfitting?\n"
    )
    prov = _QueryCapturingProvider(
        actual_hits=[SearchHit(url=url, title="NTI HireReady AI Guide", content="snippet")],
        pages_full={url: ExtractedPage(url=url, raw_content=full_page, success=True)},
    )
    cfg = _cfg(tmp_path, "strict_actual_full")
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert resp.results == []
        assert len(resp.common_interview_questions) == 1
        assert resp.common_interview_questions[0].question_type == "common_interview_question"
        assert resp.common_interview_questions[0].program_name is None
    finally:
        store.close()
