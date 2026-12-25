"""Phase 3.1.2 mocked regression tests for Actual-first extraction and Common fallback."""

from __future__ import annotations

from pathlib import Path

from app.interview_search.config import InterviewSearchConfig
from app.interview_search.providers.base import (
    ExtractedPage,
    ExtractionResult,
    ProviderError,
    SearchHit,
    SearchTimeoutError,
)
from app.interview_search.service import InterviewSearchService
from app.interview_search.store import InterviewExperienceStore


class _RecordingFakeProvider:
    name = "fake"

    def __init__(
        self,
        *,
        actual_hits: list[SearchHit] | None = None,
        common_hits: list[SearchHit] | None = None,
        pages: dict[str, ExtractedPage] | None = None,
        failed_extract: dict[str, str] | None = None,
        search_error: Exception | None = None,
        extract_error: Exception | None = None,
    ) -> None:
        self._actual_hits = actual_hits or []
        self._common_hits = common_hits or []
        self._pages = pages or {}
        self._failed_extract = failed_extract or {}
        self._search_error = search_error
        self._extract_error = extract_error
        self.queries: list[str] = []
        self.extract_calls: list[list[str]] = []

    @property
    def total_extracted_urls(self) -> int:
        return sum(len(batch) for batch in self.extract_calls)

    @property
    def flat_extracted_urls(self) -> list[str]:
        return [u for batch in self.extract_calls for u in batch]

    def search(self, query, *, max_results=5, include_domains=None, exclude_domains=None):
        self.queries.append(query)
        if self._search_error is not None:
            raise self._search_error
        ql = query.lower()
        if "common ai" in ql or "frequently asked deep learning" in ql:
            return list(self._common_hits[:max_results])
        # Return actual_hits only on the first actual query to keep counts deterministic.
        if len(self.queries) == 1:
            return list(self._actual_hits[:max_results])
        return []

    def extract(self, urls, *, query=None):
        self.extract_calls.append(list(urls))
        if self._extract_error is not None:
            raise self._extract_error
        return ExtractionResult(
            pages={u: self._pages[u] for u in urls if u in self._pages},
            failed={u: self._failed_extract[u] for u in urls if u in self._failed_extract},
        )


def _make_actual_page(url: str, questions: list[str]) -> ExtractedPage:
    bullets = "\n".join(f"- {q}" for q in questions)
    return ExtractedPage(
        url=url,
        raw_content=f"During my NTI HireReady AI interview in Egypt, they asked me:\n{bullets}\n",
        success=True,
    )


def _make_common_page(url: str, questions: list[str]) -> ExtractedPage:
    bullets = "\n".join(f"- {q}" for q in questions)
    return ExtractedPage(
        url=url,
        raw_content=f"Common Machine Learning interview questions:\n{bullets}\n",
        success=True,
    )


def _make_cfg(tmp_path: Path, name: str, *, max_extract_urls: int = 6, max_queries: int = 6) -> InterviewSearchConfig:
    return InterviewSearchConfig(
        tavily_api_key="tvly-test",
        db_path=str(tmp_path / f"{name}.sqlite"),
        max_queries_per_request=max_queries,
        max_results_per_query=10,
        max_extract_urls=max_extract_urls,
        max_retries=0,
    )


_COMMON_QS = [
    "What is overfitting in machine learning?",
    "What is the difference between L1 and L2 regularization?",
    "What is gradient descent optimization?",
    "What is the bias variance tradeoff?",
    "What is cross validation in machine learning?",
    "What is precision and recall in classification?",
    "What is tokenization in natural language processing?",
]


def test_six_actual_questions_skip_common_search_and_extraction(tmp_path: Path):
    actual_url = "https://www.linkedin.com/posts/nti-actual-6"
    common_url = "https://towardsdatascience.com/common-ml"
    actual_qs = [
        "What is backpropagation in neural networks?",
        "What is transfer learning in deep learning?",
        "What is attention mechanism in transformers?",
        "What is dropout regularization in neural networks?",
        "What is batch normalization in deep learning?",
        "What is cosine similarity in NLP embeddings?",
    ]
    prov = _RecordingFakeProvider(
        actual_hits=[SearchHit(url=actual_url, title="NTI HireReady AI Interview", content="snippet")],
        common_hits=[SearchHit(url=common_url, title="Common ML Questions", content="snippet")],
        pages={actual_url: _make_actual_page(actual_url, actual_qs), common_url: _make_common_page(common_url, _COMMON_QS)},
    )
    cfg = _make_cfg(tmp_path, "six_actual")
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert len(resp.results) == 6
        assert resp.common_interview_questions == []
        assert prov.flat_extracted_urls == [actual_url]
        assert not any("common ai" in q.lower() for q in prov.queries)
        assert prov.total_extracted_urls <= cfg.max_extract_urls
    finally:
        store.close()


def test_five_actual_questions_fill_at_most_one_common(tmp_path: Path):
    actual_url = "https://www.linkedin.com/posts/nti-actual-5"
    common_url = "https://towardsdatascience.com/common-ml-5"
    actual_qs = [
        "What is backpropagation in neural networks?",
        "What is transfer learning in deep learning?",
        "What is attention mechanism in transformers?",
        "What is dropout regularization in neural networks?",
        "What is batch normalization in deep learning?",
    ]
    prov = _RecordingFakeProvider(
        actual_hits=[SearchHit(url=actual_url, title="NTI HireReady AI Interview", content="snippet")],
        common_hits=[SearchHit(url=common_url, title="Common ML Questions", content="snippet")],
        pages={actual_url: _make_actual_page(actual_url, actual_qs), common_url: _make_common_page(common_url, _COMMON_QS)},
    )
    cfg = _make_cfg(tmp_path, "five_actual")
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert len(resp.results) == 5
        assert len(resp.common_interview_questions) == 1
        assert all(q.question_type == "common_interview_question" for q in resp.common_interview_questions)
        assert all(q.evidence_level == "general_practice_question" for q in resp.common_interview_questions)
        assert prov.total_extracted_urls <= cfg.max_extract_urls
    finally:
        store.close()


def test_three_actual_questions_fill_at_most_three_common(tmp_path: Path):
    actual_url = "https://www.linkedin.com/posts/nti-actual-3"
    common_url = "https://towardsdatascience.com/common-ml-3"
    actual_qs = [
        "What is backpropagation in neural networks?",
        "What is transfer learning in deep learning?",
        "What is attention mechanism in transformers?",
    ]
    prov = _RecordingFakeProvider(
        actual_hits=[SearchHit(url=actual_url, title="NTI HireReady AI Interview", content="snippet")],
        common_hits=[SearchHit(url=common_url, title="Common ML Questions", content="snippet")],
        pages={actual_url: _make_actual_page(actual_url, actual_qs), common_url: _make_common_page(common_url, _COMMON_QS)},
    )
    cfg = _make_cfg(tmp_path, "three_actual")
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert len(resp.results) == 3
        assert len(resp.common_interview_questions) == 3
        assert prov.total_extracted_urls <= cfg.max_extract_urls
    finally:
        store.close()


def test_zero_actual_questions_fill_up_to_six_common(tmp_path: Path):
    common_url = "https://towardsdatascience.com/common-ml-0"
    prov = _RecordingFakeProvider(
        actual_hits=[],
        common_hits=[SearchHit(url=common_url, title="Common ML Questions", content="snippet")],
        pages={common_url: _make_common_page(common_url, _COMMON_QS)},
    )
    cfg = _make_cfg(tmp_path, "zero_actual")
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert resp.results == []
        assert len(resp.common_interview_questions) == 6
        assert all(q.program_name is None for q in resp.common_interview_questions)
        assert prov.total_extracted_urls <= cfg.max_extract_urls
    finally:
        store.close()


def test_unverified_and_failed_actual_candidates_do_not_count_toward_target(tmp_path: Path):
    snippet_only_url = "https://www.linkedin.com/posts/nti-snippet-only"
    failed_url = "https://www.linkedin.com/posts/nti-extract-fail"
    common_url = "https://towardsdatascience.com/common-ml-fallback"
    prov = _RecordingFakeProvider(
        actual_hits=[
            SearchHit(
                url=snippet_only_url,
                title="NTI HireReady AI Interview",
                content=(
                    "During my NTI HireReady AI interview in Egypt, they asked me:\n"
                    "- What is backpropagation in neural networks?\n"
                    "- What is transfer learning in deep learning?\n"
                    "- What is attention mechanism in transformers?\n"
                    "- What is dropout regularization in neural networks?\n"
                    "- What is batch normalization in deep learning?\n"
                    "- What is cosine similarity in NLP embeddings?\n"
                ),
            ),
            SearchHit(url=failed_url, title="NTI HireReady AI Interview 2", content="snippet"),
        ],
        common_hits=[SearchHit(url=common_url, title="Common ML Questions", content="snippet")],
        pages={common_url: _make_common_page(common_url, _COMMON_QS)},
        failed_extract={snippet_only_url: "blocked", failed_url: "timeout"},
    )
    cfg = _make_cfg(tmp_path, "unverified_actual", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        # None of the Actual items were page-verified, so Common still fills up to 6!
        assert common_url in prov.flat_extracted_urls
        assert len(resp.common_interview_questions) == 6
        assert prov.total_extracted_urls == 3
        assert prov.total_extracted_urls <= cfg.max_extract_urls
    finally:
        store.close()


def test_many_actual_urls_prioritized_and_global_extract_budget_never_exceeded(tmp_path: Path):
    actual_hits = [
        SearchHit(url=f"https://example.com/actual-{i}", title="Unrelated", content="No interview here")
        for i in range(8)
    ]
    common_url = "https://towardsdatascience.com/common-ml-starved"
    pages = {h.url: ExtractedPage(url=h.url, raw_content="Unrelated blog post about weather.", success=True) for h in actual_hits}
    pages[common_url] = _make_common_page(common_url, _COMMON_QS)
    prov = _RecordingFakeProvider(
        actual_hits=actual_hits,
        common_hits=[
            SearchHit(
                url=common_url,
                title="Common Machine Learning interview questions",
                content="Common Machine Learning interview questions: What is overfitting in machine learning?",
            )
        ],
        pages=pages,
    )
    cfg = _make_cfg(tmp_path, "budget_cap", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        # Phase 3.1.3 adaptive stall policy: after 4 noisy Actual URLs (2 consecutive stalled batches),
        # remaining global budget pivots to Common fallback without exceeding max_extract_urls (6).
        assert prov.total_extracted_urls == 5
        assert prov.total_extracted_urls <= cfg.max_extract_urls
        assert prov.flat_extracted_urls[:4] == [h.url for h in actual_hits[:4]]
        assert common_url in prov.flat_extracted_urls
        assert len(resp.common_interview_questions) == 6
        assert all(q.source.page_verified is True for q in resp.common_interview_questions)
    finally:
        store.close()


def test_remaining_budget_used_for_common_and_shared_url_extracted_once(tmp_path: Path):
    shared_url = "https://example.com/shared-actual-and-common"
    common_only_url = "https://towardsdatascience.com/common-only"
    prov = _RecordingFakeProvider(
        actual_hits=[SearchHit(url=shared_url, title="NTI HireReady AI Interview", content="snippet")],
        common_hits=[
            SearchHit(url=shared_url, title="NTI HireReady AI Interview", content="snippet"),
            SearchHit(url=common_only_url, title="Common ML Questions", content="snippet"),
        ],
        pages={
            shared_url: _make_actual_page(shared_url, ["What is backpropagation in neural networks?"]),
            common_only_url: _make_common_page(common_only_url, ["What is overfitting in machine learning?"]),
        },
    )
    cfg = _make_cfg(tmp_path, "shared_url", max_extract_urls=3)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert prov.flat_extracted_urls.count(shared_url) == 1
        assert common_only_url in prov.flat_extracted_urls
        assert prov.total_extracted_urls == 2
        assert prov.total_extracted_urls <= cfg.max_extract_urls
        assert len(resp.results) == 1
        assert len(resp.common_interview_questions) == 1
    finally:
        store.close()


def test_common_results_rank_page_verified_before_snippet_only_and_actual_wins_dedup(tmp_path: Path):
    actual_url = "https://www.linkedin.com/posts/nti-actual-dedup"
    snippet_common_url = "https://blog-a.example.com/common-snippet"
    verified_common_url = "https://towardsdatascience.com/common-verified"
    prov = _RecordingFakeProvider(
        actual_hits=[SearchHit(url=actual_url, title="NTI HireReady AI Interview", content="snippet")],
        common_hits=[
            SearchHit(
                url=snippet_common_url,
                title="Common ML interview questions",
                content="Common Machine Learning interview questions: What is a decision tree in ML?",
            ),
            SearchHit(url=verified_common_url, title="Common ML interview questions", content="snippet"),
        ],
        pages={
            actual_url: _make_actual_page(actual_url, ["What is gradient descent optimization?"]),
            verified_common_url: _make_common_page(
                verified_common_url,
                [
                    "What is gradient descent optimization?",
                    "What is overfitting in machine learning?",
                ],
            ),
        },
        failed_extract={snippet_common_url: "blocked"},
    )
    cfg = _make_cfg(tmp_path, "common_ranking", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert len(resp.results) == 1
        assert "gradient descent" in resp.results[0].question.lower()
        # Duplicate gradient descent stays ONLY in Actual.
        assert all("gradient descent" not in q.question.lower() for q in resp.common_interview_questions)
        assert len(resp.common_interview_questions) == 2
        # Page-verified ranks strictly BEFORE snippet-only despite appearing second in hits!
        assert resp.common_interview_questions[0].source.page_verified is True
        assert resp.common_interview_questions[0].verification_status == "verified"
        assert resp.common_interview_questions[1].source.page_verified is False
        assert resp.common_interview_questions[1].verification_status == "snippet_only"
    finally:
        store.close()


def test_provider_errors_stay_distinguishable_from_empty_results(tmp_path: Path):
    prov_timeout = _RecordingFakeProvider(search_error=SearchTimeoutError("timeout"))
    cfg = _make_cfg(tmp_path, "err_timeout")
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov_timeout, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert resp.status == "error"
        assert resp.live_search_status == "timeout"
    finally:
        store.close()

    prov_ext_err = _RecordingFakeProvider(
        actual_hits=[SearchHit(url="https://example.com/a", title="NTI HireReady AI", content="snippet")],
        extract_error=ProviderError("extract down"),
    )
    store2 = InterviewExperienceStore(tmp_path / "err_extract.sqlite")
    svc2 = InterviewSearchService(config=cfg, provider=prov_ext_err, store=store2)
    try:
        resp2 = svc2.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert resp2.live_search_status == "partial"
        assert resp2.status == "partial"
    finally:
        store2.close()
