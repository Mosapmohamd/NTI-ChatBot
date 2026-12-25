"""Phase 3.1.3 regression tests for adaptive Actual-first extraction & yield-stall policy."""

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


class _BatchRecordingProvider:
    name = "fake"

    def __init__(
        self,
        *,
        actual_hits: list[SearchHit] | None = None,
        common_hits: list[SearchHit] | None = None,
        pages: dict[str, ExtractedPage] | None = None,
        fail_extract_batches: set[int] | None = None,
        omit_urls: set[str] | None = None,
    ) -> None:
        self._actual_hits = actual_hits or []
        self._common_hits = common_hits or []
        self._pages = pages or {}
        self._fail_extract_batches = fail_extract_batches or set()
        self._omit_urls = omit_urls or set()
        self.queries: list[str] = []
        self.extract_calls: list[list[str]] = []

    @property
    def total_attempted(self) -> int:
        return sum(len(b) for b in self.extract_calls)

    @property
    def flat_urls(self) -> list[str]:
        return [u for b in self.extract_calls for u in b]

    def search(self, query, *, max_results=5, include_domains=None, exclude_domains=None):
        self.queries.append(query)
        ql = query.lower()
        if "common ai" in ql or "frequently asked deep learning" in ql:
            return list(self._common_hits[:max_results])
        if len(self.queries) == 1:
            return list(self._actual_hits[:max_results])
        return []

    def extract(self, urls, *, query=None):
        batch_idx = len(self.extract_calls)
        self.extract_calls.append(list(urls))
        if batch_idx in self._fail_extract_batches:
            raise ProviderError(f"extract failed on batch {batch_idx}")
        pages = {u: self._pages[u] for u in urls if u in self._pages and u not in self._omit_urls}
        return ExtractionResult(pages=pages, failed={})


def _actual_page(url: str, qs: list[str]) -> ExtractedPage:
    body = "\n".join(f"- {q}" for q in qs)
    return ExtractedPage(
        url=url,
        raw_content=f"During my NTI HireReady AI interview in Egypt, they asked me:\n{body}\n",
        success=True,
    )


def _common_page(url: str, qs: list[str]) -> ExtractedPage:
    body = "\n".join(f"- {q}" for q in qs)
    return ExtractedPage(
        url=url,
        raw_content=f"Common Machine Learning interview questions:\n{body}\n",
        success=True,
    )


def _noise_page(url: str) -> ExtractedPage:
    return ExtractedPage(url=url, raw_content="Weather forecast and general news article.", success=True)


def _cfg(tmp_path: Path, name: str, *, max_extract_urls: int = 6) -> InterviewSearchConfig:
    return InterviewSearchConfig(
        tavily_api_key="tvly-test",
        db_path=str(tmp_path / f"{name}.sqlite"),
        max_queries_per_request=6,
        max_results_per_query=10,
        max_extract_urls=max_extract_urls,
        max_retries=0,
    )


_SIX_ACTUAL_QS = [
    "What is backpropagation in neural networks?",
    "What is transfer learning in deep learning?",
    "What is attention mechanism in transformers?",
    "What is dropout regularization in neural networks?",
    "What is batch normalization in deep learning?",
    "What is cosine similarity in NLP embeddings?",
]


def test_first_batch_reaches_six_stops_immediately(tmp_path: Path):
    urls = [f"https://example.com/a-{i}" for i in range(6)]
    hits = [SearchHit(url=u, title="NTI HireReady AI Interview", content="snippet") for u in urls]
    pages = {urls[0]: _actual_page(urls[0], _SIX_ACTUAL_QS)}
    for u in urls[1:]:
        pages[u] = _noise_page(u)
    prov = _BatchRecordingProvider(
        actual_hits=hits,
        common_hits=[SearchHit(url="https://common.example.com/c", title="Common ML", content="snippet")],
        pages=pages,
    )
    cfg = _cfg(tmp_path, "first_batch_six", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert len(resp.results) == 6
        assert resp.common_interview_questions == []
        # Stopped right after batch 1 (2 URLs) — saved 4 extraction credits!
        assert len(prov.extract_calls) == 1
        assert prov.total_attempted == 2
        assert "https://common.example.com/c" not in prov.flat_urls
    finally:
        store.close()


def test_single_unproductive_batch_does_not_trigger_fallback_immediately(tmp_path: Path):
    urls = [f"https://example.com/u-{i}" for i in range(4)]
    hits = [SearchHit(url=u, title="NTI HireReady AI Interview", content="snippet") for u in urls]
    pages = {
        urls[0]: _noise_page(urls[0]),
        urls[1]: _noise_page(urls[1]),
        urls[2]: _actual_page(urls[2], ["What is backpropagation in neural networks?"]),
        urls[3]: _noise_page(urls[3]),
    }
    common_url = "https://common.example.com/c1"
    prov = _BatchRecordingProvider(
        actual_hits=hits,
        common_hits=[SearchHit(url=common_url, title="Common ML", content="snippet")],
        pages={**pages, common_url: _common_page(common_url, ["What is overfitting in machine learning?"])},
    )
    cfg = _cfg(tmp_path, "single_unprod", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        # Both Actual batches ran before Common fallback!
        assert prov.flat_urls[:4] == urls
        assert common_url in prov.flat_urls
        assert len(resp.results) == 1
        assert len(resp.common_interview_questions) == 1
        assert prov.total_attempted == 5
    finally:
        store.close()


def test_two_consecutive_unproductive_batches_trigger_fallback_with_remaining_budget(tmp_path: Path):
    urls = [f"https://example.com/n-{i}" for i in range(8)]
    common_urls = ["https://common.example.com/c1", "https://common.example.com/c2"]
    pages = {u: _noise_page(u) for u in urls}
    pages[common_urls[0]] = _common_page(common_urls[0], ["What is overfitting in machine learning?"])
    pages[common_urls[1]] = _common_page(common_urls[1], ["What is gradient descent optimization?"])
    prov = _BatchRecordingProvider(
        actual_hits=[SearchHit(url=u, title="Unrelated", content="snippet") for u in urls],
        common_hits=[SearchHit(url=u, title="Common ML", content="snippet") for u in common_urls],
        pages=pages,
    )
    cfg = _cfg(tmp_path, "stall_triggers", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        # 2 Actual batches (4 URLs) -> stall -> remaining 2 slots go to Common!
        assert prov.flat_urls == [*urls[:4], *common_urls]
        assert prov.total_attempted == 6
        assert len(resp.common_interview_questions) == 2
        assert all(q.source.page_verified for q in resp.common_interview_questions)
        assert any("switched to common fallback" in w.lower() for w in resp.warnings)
    finally:
        store.close()


def test_partially_productive_batch_resets_stall_counter_and_continues_actual(tmp_path: Path):
    urls = [f"https://example.com/p-{i}" for i in range(6)]
    common_url = "https://common.example.com/c-reset"
    pages = {
        urls[0]: _noise_page(urls[0]),
        urls[1]: _noise_page(urls[1]),
        urls[2]: _actual_page(urls[2], ["What is backpropagation in neural networks?"]),
        urls[3]: _noise_page(urls[3]),
        urls[4]: _actual_page(urls[4], ["What is transfer learning in deep learning?"]),
        urls[5]: _noise_page(urls[5]),
        common_url: _common_page(common_url, ["What is overfitting in machine learning?"]),
    }
    prov = _BatchRecordingProvider(
        actual_hits=[SearchHit(url=u, title="NTI HireReady AI", content="snippet") for u in urls],
        common_hits=[SearchHit(url=common_url, title="Common ML", content="snippet")],
        pages=pages,
    )
    cfg = _cfg(tmp_path, "reset_stall", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        # Batch 1 stalled (1), Batch 2 productive (reset to 0), Batch 3 productive -> all 6 Actual URLs extracted!
        assert prov.flat_urls == urls
        assert prov.total_attempted == 6
        assert len(resp.results) == 2
        assert common_url not in prov.flat_urls
    finally:
        store.close()


def test_pool_exhaustion_with_remaining_budget_activates_common(tmp_path: Path):
    actual_url = "https://example.com/only-one"
    common_url = "https://common.example.com/c-exhaust"
    prov = _BatchRecordingProvider(
        actual_hits=[SearchHit(url=actual_url, title="NTI HireReady AI", content="snippet")],
        common_hits=[SearchHit(url=common_url, title="Common ML", content="snippet")],
        pages={
            actual_url: _actual_page(actual_url, ["What is backpropagation in neural networks?"]),
            common_url: _common_page(common_url, ["What is overfitting in machine learning?"]),
        },
    )
    cfg = _cfg(tmp_path, "pool_exhaust", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert prov.flat_urls == [actual_url, common_url]
        assert len(resp.results) == 1
        assert len(resp.common_interview_questions) == 1
    finally:
        store.close()


def test_two_consecutive_extraction_errors_skip_common_extraction_and_allow_snippet_fallback(tmp_path: Path):
    urls = [f"https://example.com/f-{i}" for i in range(6)]
    common_url = "https://common.example.com/c-after-fail"
    pages = {u: _noise_page(u) for u in urls}
    pages[common_url] = _common_page(common_url, ["What is overfitting in machine learning?"])
    prov = _BatchRecordingProvider(
        actual_hits=[SearchHit(url=u, title="NTI HireReady AI", content="snippet") for u in urls],
        common_hits=[
            SearchHit(
                url=common_url,
                title="Common Machine Learning interview questions",
                content="Common Machine Learning interview questions: What is overfitting in machine learning?",
            )
        ],
        pages=pages,
        fail_extract_batches={0, 1},
    )
    cfg = _cfg(tmp_path, "extract_fail_stall", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert resp.live_search_status == "partial"
        assert resp.status == "partial"
        # Stopped after 2 consecutive ProviderErrors; Common URL was NOT extracted!
        assert prov.flat_urls == urls[:4]
        assert common_url not in prov.flat_urls
        assert prov.total_attempted == 4
        # Common snippet-only fallback still works honestly.
        assert len(resp.common_interview_questions) == 1
        assert resp.common_interview_questions[0].source.page_verified is False
        assert resp.common_interview_questions[0].verification_status == "snippet_only"
        assert any("consecutive extraction provider failures" in w.lower() for w in resp.warnings)
    finally:
        store.close()


def test_single_extraction_error_then_success_resets_error_counter(tmp_path: Path):
    urls = [f"https://example.com/r-{i}" for i in range(6)]
    common_url = "https://common.example.com/c-reset-err"
    pages = {u: _noise_page(u) for u in urls}
    pages[common_url] = _common_page(common_url, ["What is overfitting in machine learning?"])
    prov = _BatchRecordingProvider(
        actual_hits=[SearchHit(url=u, title="NTI HireReady AI", content="snippet") for u in urls],
        common_hits=[SearchHit(url=common_url, title="Common ML", content="snippet")],
        pages=pages,
        fail_extract_batches={0, 2},
    )
    cfg = _cfg(tmp_path, "reset_extract_err", max_extract_urls=8)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert resp.live_search_status == "partial"
        # Batch 0 failed (err=1), Batch 1 succeeded (err=0, stall=1), Batch 2 failed (err=1 < 2!).
        # Because err reset to 0 after Batch 1, Common extraction was NOT skipped!
        assert common_url in prov.flat_urls
        assert len(resp.common_interview_questions) == 1
        assert resp.common_interview_questions[0].source.page_verified is True
        assert prov.total_attempted <= cfg.max_extract_urls
    finally:
        store.close()


def test_remaining_unextracted_actual_candidates_stay_snippet_only_after_stall(tmp_path: Path):
    urls = [f"https://example.com/st-{i}" for i in range(6)]
    hits = [
        SearchHit(
            url=u,
            title="NTI HireReady AI Interview",
            content=(
                "During my NTI HireReady AI interview in Egypt, they asked me: "
                "What is gradient descent optimization?"
                if i >= 4
                else "snippet"
            ),
        )
        for i, u in enumerate(urls)
    ]
    pages = {u: _noise_page(u) for u in urls}
    common_url = "https://common.example.com/c-after-stall"
    pages[common_url] = _common_page(common_url, ["What is overfitting in machine learning?"])
    prov = _BatchRecordingProvider(
        actual_hits=hits,
        common_hits=[SearchHit(url=common_url, title="Common ML", content="snippet")],
        pages=pages,
    )
    cfg = _cfg(tmp_path, "unextracted_snippet_only", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        assert prov.flat_urls == [*urls[:4], common_url]
        # Any Actual item derived from unextracted candidates MUST be page_verified=False and snippet_only!
        actual_items = [*resp.results, *resp.program_level_results, *resp.different_track_results]
        assert actual_items
        for item in actual_items:
            assert item.source.page_verified is False
            assert item.verification_status == "snippet_only"
        # They did NOT count toward the 6-question verified Actual target, so Common still ran.
        assert resp.metrics.exact_program_verified_count == 0
        assert len(resp.common_interview_questions) == 1
        assert resp.common_interview_questions[0].source.page_verified is True
    finally:
        store.close()


def test_duplicate_actual_questions_do_not_inflate_target_and_omitted_pages_not_refunded(tmp_path: Path):
    urls = [f"https://example.com/d-{i}" for i in range(6)]
    dup_q = "What is backpropagation in neural networks?"
    common_url = "https://common.example.com/c-dup"
    pages = {
        urls[0]: _actual_page(urls[0], [dup_q]),
        urls[1]: _actual_page(urls[1], [dup_q]),
        urls[2]: _actual_page(urls[2], [dup_q]),
        urls[3]: _actual_page(urls[3], [dup_q]),
        common_url: _common_page(common_url, ["What is overfitting in machine learning?"]),
    }
    prov = _BatchRecordingProvider(
        actual_hits=[SearchHit(url=u, title="NTI HireReady AI", content="snippet") for u in urls],
        common_hits=[SearchHit(url=common_url, title="Common ML", content="snippet")],
        pages=pages,
        omit_urls={urls[1]},
    )
    cfg = _cfg(tmp_path, "dup_and_omit", max_extract_urls=6)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=prov, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", interview_type="technical", language="en")
        # Batch 1 gave 1 unique Q (urls[1] omitted, still consumes budget!).
        # Batch 2 gave 0 NEW unique Qs (all dup_q) -> stall=1.
        # Batch 3 gave 0 NEW unique Qs -> stall=2 -> total 6 URLs attempted, no refund!
        assert prov.total_attempted == 6
        assert prov.flat_urls == urls
        assert len(resp.results) == 1
    finally:
        store.close()
