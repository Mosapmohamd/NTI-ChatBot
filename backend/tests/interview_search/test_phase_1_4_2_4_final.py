"""Phase 1.4.2.4 regression tests:
- Direct common-question evidence linkage (bounded list + heading; rejects loose prose)
- Track relevance (shared ML overlap vs unrelated NLP under Data Science, program-level without track)
- Result prioritization (actual first, common supplementary, common-only fallback, actual-only, empty,
  duplicate question prefers actual_interview over common_interview_question)
- Cross-section isolation

Makes ZERO external network calls.
"""

from __future__ import annotations

from pathlib import Path

from app.interview_search.config import InterviewSearchConfig
from app.interview_search.providers.base import ExtractedPage, ExtractionResult, SearchHit
from app.interview_search.query_builder import resolve_program
from app.interview_search.service import InterviewSearchService
from app.interview_search.store import InterviewExperienceStore
from app.interview_search.verifier import verify_and_extract_with_metrics


class _MockProvider:
    name = "mock"

    def __init__(self, hits: list[SearchHit], pages: dict[str, ExtractedPage]) -> None:
        self._hits = hits
        self._pages = pages

    def search(self, query, *, max_results=5, include_domains=None, exclude_domains=None):
        return list(self._hits[:max_results])

    def extract(self, urls, *, query=None):
        return ExtractionResult(pages={u: self._pages[u] for u in urls if u in self._pages}, failed={})


# ---------------------------------------------------------------------------
# Evidence Linkage (Previous Audit False Positive + Bounded Lists)
# ---------------------------------------------------------------------------

def test_loose_prose_common_interview_mention_rejected():
    """Previous audit false positive: prose mention MUST NOT verify a following question."""
    res = resolve_program("HireReady", track_name="AI")
    url = "https://example.com/article"
    hit = SearchHit(url=url, title="ML Article", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content="This article discusses common interview questions.\nWhat is overfitting?\n",
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("not_an_actual_interview_question", 0) == 1


def test_bounded_common_ml_list_accepted_and_post_list_prose_rejected():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://towardsdatascience.com/common-ml-list"
    hit = SearchHit(url=url, title="Common ML Interview Questions", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "Common Machine Learning interview questions:\n"
            "- What is overfitting?\n"
            "- What is underfitting?\n"
            "General Python learning notes for beginners.\n"
            "What is a Python decorator?\n"
        ),
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    qs = [c.question for c in cands]
    assert qs == ["What is overfitting?", "What is underfitting?"]
    assert all(c.question_type == "common_interview_question" for c in cands)
    assert all(c.program_name is None for c in cands)
    assert all(c.track_name == "AI" for c in cands)


def test_numbered_deep_learning_list_accepted():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://example.com/dl-interview"
    hit = SearchHit(url=url, title="Deep Learning Questions", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "Frequently asked Deep Learning interview questions:\n"
            "1. Explain the difference between CNN and RNN?\n"
        ),
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    assert cands[0].question_type == "common_interview_question"
    assert "cnn and rnn" in cands[0].question.lower()


def test_cross_section_common_heading_does_not_leak_to_other_section():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://example.com/multi-section"
    hit = SearchHit(url=url, title="AI Guide", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "# Common Machine Learning interview questions\n"
            "Read our other tutorials below.\n\n"
            "# Python Basics\n"
            "What is overfitting in machine learning?\n"
        ),
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("not_an_actual_interview_question", 0) == 1


# ---------------------------------------------------------------------------
# Track Relevance (Overlap vs Unrelated + Program-Level Without Track)
# ---------------------------------------------------------------------------

def test_shared_ml_question_accepted_for_both_ai_and_data_science():
    url = "https://example.com/ml-common"
    hit = SearchHit(url=url, title="Common ML Interview Questions", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content="Common Machine Learning interview questions: What is overfitting in machine learning?",
        success=True,
    )
    for track in ("AI", "Data Science"):
        res = resolve_program("HireReady", track_name=track)
        cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
        assert len(cands) == 1
        assert cands[0].question_type == "common_interview_question"
        assert cands[0].track_name == track


def test_nlp_specific_question_rejected_under_data_science():
    res = resolve_program("HireReady", track_name="Data Science")
    url = "https://example.com/nlp-common"
    hit = SearchHit(url=url, title="Common NLP Interview Questions", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content="Common NLP interview questions: What is tokenization in NLP?",
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("not_an_actual_interview_question", 0) == 1


def test_common_question_without_track_requires_program_scope():
    res = resolve_program("HireReady", track_name=None)
    url = "https://example.com/generic-common"
    hit = SearchHit(url=url, title="Common ML Interview Questions", content="snippet")
    # External generic common question (no NTI HireReady context) -> rejected when no track is chosen.
    page = ExtractedPage(
        url=url,
        raw_content="Common Machine Learning interview questions: What is overfitting in machine learning?",
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("unrelated_source", 0) == 1


# ---------------------------------------------------------------------------
# Result Prioritization, Fallback & Duplicate Precedence
# ---------------------------------------------------------------------------

def test_prioritization_actual_only_common_only_and_dedup_precedence(tmp_path: Path):
    actual_url = "https://www.linkedin.com/posts/hireready-actual-1"
    common_dup_url = "https://towardsdatascience.com/common-ml-1"
    common_extra_url = "https://towardsdatascience.com/common-ml-2"

    actual_hit = SearchHit(url=actual_url, title="My NTI HireReady AI Interview", content="snippet")
    common_dup_hit = SearchHit(url=common_dup_url, title="Common ML Interview Questions", content="snippet")
    common_extra_hit = SearchHit(url=common_extra_url, title="Common DL Interview Questions", content="snippet")

    pages = {
        actual_url: ExtractedPage(
            url=actual_url,
            raw_content="During my NTI HireReady AI interview in Egypt, they asked me: What is overfitting?",
            success=True,
        ),
        common_dup_url: ExtractedPage(
            url=common_dup_url,
            raw_content="Common Machine Learning interview questions: What is overfitting?",
            success=True,
        ),
        common_extra_url: ExtractedPage(
            url=common_extra_url,
            raw_content="Common Deep Learning interview questions: Explain the difference between CNN and RNN?",
            success=True,
        ),
    }

    # 1. Both available: actual first, duplicate keeps actual_interview only, supplementary common kept.
    cfg1 = InterviewSearchConfig(tavily_api_key="tvly-test", db_path=str(tmp_path / "both.sqlite"), max_retries=0)
    store1 = InterviewExperienceStore(cfg1.db_path)
    svc1 = InterviewSearchService(
        config=cfg1,
        provider=_MockProvider([actual_hit, common_dup_hit, common_extra_hit], pages),
        store=store1,
    )
    try:
        r_both = svc1.search_interview_experiences("HireReady", track_name="AI")
        assert r_both.status == "success"
        assert len(r_both.results) == 1
        assert r_both.results[0].question_type == "actual_interview"
        assert r_both.results[0].question == "What is overfitting?"
        assert len(r_both.common_interview_questions) == 1
        assert r_both.common_interview_questions[0].question_type == "common_interview_question"
        assert "cnn and rnn" in r_both.common_interview_questions[0].question.lower()
    finally:
        store1.close()

    # 2. Common-only fallback (no actual interview experiences found).
    cfg2 = InterviewSearchConfig(tavily_api_key="tvly-test", db_path=str(tmp_path / "common.sqlite"), max_retries=0)
    store2 = InterviewExperienceStore(cfg2.db_path)
    svc2 = InterviewSearchService(
        config=cfg2,
        provider=_MockProvider([common_extra_hit], {common_extra_url: pages[common_extra_url]}),
        store=store2,
    )
    try:
        r_common = svc2.search_interview_experiences("HireReady", track_name="AI")
        assert r_common.status == "success"
        assert r_common.results == []
        assert len(r_common.common_interview_questions) == 1
        assert r_common.common_interview_questions[0].question_type == "common_interview_question"
    finally:
        store2.close()

    # 3. Actual-only (no common questions available).
    cfg3 = InterviewSearchConfig(tavily_api_key="tvly-test", db_path=str(tmp_path / "actual.sqlite"), max_retries=0)
    store3 = InterviewExperienceStore(cfg3.db_path)
    svc3 = InterviewSearchService(
        config=cfg3,
        provider=_MockProvider([actual_hit], {actual_url: pages[actual_url]}),
        store=store3,
    )
    try:
        r_actual = svc3.search_interview_experiences("HireReady", track_name="AI")
        assert r_actual.status == "success"
        assert len(r_actual.results) == 1
        assert r_actual.common_interview_questions == []
    finally:
        store3.close()
