"""Phase 1.3 isolated mocked tests for brand/acronym disambiguation, boilerplate filtering,
balanced Arabic query allocation, status consistency invariants, and search quality metrics.

Makes ZERO external network calls.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError
import pytest

from app.interview_search.config import InterviewSearchConfig
from app.interview_search.models import SourceAttribution
from app.interview_search.providers.base import ExtractedPage, ExtractionResult, SearchHit
from app.interview_search.query_builder import build_search_queries, resolve_program
from app.interview_search.service import InterviewSearchService
from app.interview_search.store import InterviewExperienceStore
from app.interview_search.verifier import verify_and_extract_with_metrics


class _FakeProvider:
    name = "fake"

    def __init__(self, hits: list[SearchHit], pages: dict[str, ExtractedPage]) -> None:
        self._hits = hits
        self._pages = pages
        self.queries: list[str] = []

    def search(self, query, *, max_results=5, include_domains=None, exclude_domains=None):
        self.queries.append(query)
        return list(self._hits[:max_results])

    def extract(self, urls, *, query=None):
        return ExtractionResult(pages={u: self._pages[u] for u in urls if u in self._pages}, failed={})


# ---------------------------------------------------------------------------
# A. HireReady Brand Collision
# ---------------------------------------------------------------------------

def test_unrelated_hireready_saas_rejected_as_brand_collision():
    res = resolve_program("HireReady", track_name="AI")
    hit = SearchHit(
        url="https://imhireready.com",
        title="HireReady | Technical Interview Prep with AI Voice Interviews",
        content="Practice mock interviews with AI.",
    )
    page = ExtractedPage(
        url="https://imhireready.com",
        raw_content=(
            "HireReady | Technical Interview Prep with AI Voice Interviews\n"
            "Tell me about a time you disagreed with a teammate on a technical decision. What did you do?\n"
        ),
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("brand_collision") == 1


def test_legitimate_nti_hireready_experience_passes():
    res = resolve_program("HireReady", track_name="AI")
    hit = SearchHit(
        url="https://www.linkedin.com/posts/dev-egypt-hireready-ai",
        title="My NTI HireReady AI interview experience (Digital Egypt Youth)",
        content="snippet",
    )
    page = ExtractedPage(
        url=hit.url,
        raw_content=(
            "Yesterday I completed my NTI HireReady AI technical interview in Egypt.\n"
            "The interviewer asked me to explain the difference between supervised and unsupervised learning."
        ),
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    assert cands[0].evidence_level == "exact_program_evidence"
    assert cands[0].verification_status == "verified"
    assert cands[0].source.page_verified is True
    assert rej == {}


# ---------------------------------------------------------------------------
# B. NTI Acronym Collision
# ---------------------------------------------------------------------------

def test_unrelated_company_using_nti_acronym_rejected():
    res = resolve_program("Summer Training")
    hit = SearchHit(
        url="https://www.indeed.com/cmp/Nti",
        title="NTI Careers and Employment | Indeed.com",
        content="Employee reviews and interview tips at NTI.",
    )
    page = ExtractedPage(
        url=hit.url,
        raw_content=(
            "NTI employee reviews.\n"
            "What tips or advice would you give to someone interviewing at NTI?\n"
            "What advice would you give the CEO of NTI about how to improve it?\n"
            "What is the vacation policy like at NTI? How many vacation days do you get per year?\n"
        ),
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("acronym_collision") == 1


def test_legitimate_national_telecommunication_institute_source_eligible():
    res = resolve_program("Summer Training")
    hit = SearchHit(
        url="https://www.reddit.com/r/Egypt/comments/123/nti_interview",
        title="National Telecommunication Institute (NTI) interview experience",
        content="snippet",
    )
    page = ExtractedPage(
        url=hit.url,
        raw_content=(
            "I finished my interview at the National Telecommunication Institute in Egypt.\n"
            "They asked me: What is the difference between TCP and UDP protocols?"
        ),
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    assert cands[0].evidence_level == "nti_related_evidence"
    assert cands[0].verification_status == "verified"
    assert cands[0].source.page_verified is True


# ---------------------------------------------------------------------------
# C. Boilerplate, UI Chrome, Corporate HR & Official FAQ Filtering
# ---------------------------------------------------------------------------

def test_glassdoor_ui_boilerplate_and_official_faq_filtered():
    res = resolve_program("Creativa")
    hit = SearchHit(
        url="http://nti.sci.eg/dey/creativa.html",
        title="NTI - National Telecommunication Institute Creativa",
        content="snippet",
    )
    page = ExtractedPage(
        url=hit.url,
        raw_content=(
            "NTI through its Creativa Innovation Hubs interview experience, candidates were asked:\n"
            "- Is this your company?\n"
            "- Who is eligible to apply for the initiative?\n"
            "- Can I withdraw from the training unit?\n"
            "- What is the vacation policy like at NTI?\n"
            "- institute's premises?\n"
            "- purely theoretical?\n"
            "- What is your experience with routing and switching protocols?\n"
        ),
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    qs = [c.question for c in cands]
    assert qs == ["What is your experience with routing and switching protocols?"]


def test_genuine_candidate_testimonial_on_official_nti_page_not_blocked():
    res = resolve_program("HireReady", track_name="AI")
    hit = SearchHit(
        url="https://www.nti.sci.eg/dey/testimonials/hireready-ai.html",
        title="NTI HireReady Graduate Story",
        content="snippet",
    )
    page = ExtractedPage(
        url=hit.url,
        raw_content=(
            "During my NTI HireReady AI technical interview at the National Telecommunication Institute, "
            "the interviewer asked me to explain how gradient descent updates model weights."
        ),
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    assert cands[0].evidence_level == "exact_program_evidence"
    assert cands[0].verification_status == "verified"


# ---------------------------------------------------------------------------
# D & F. Balanced Arabic Query Allocation & Budget Respect
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("program_name", ["HireReady", "Creativa", "4-Month Diploma", "Summer Training"])
def test_arabic_query_executed_even_with_small_budget(program_name: str):
    res = resolve_program(program_name, track_name="AI")

    # max_queries=1 -> MUST execute primary Arabic query
    queries_1 = build_search_queries(res, language="ar", max_queries=1)
    assert len(queries_1) == 1
    assert "تجربتي" in queries_1[0] and "انترفيو" in queries_1[0]

    # max_queries=2 -> 1 Arabic + 1 English complementary query
    queries_2 = build_search_queries(res, language="ar", max_queries=2)
    assert len(queries_2) == 2
    assert any("\u0600" <= ch <= "\u06ff" for ch in queries_2[0])
    assert not any("\u0600" <= ch <= "\u06ff" for ch in queries_2[1])

    # max_queries=3 -> 2 Arabic + 1 English, no duplicates
    queries_3 = build_search_queries(res, language="ar", max_queries=3)
    assert len(queries_3) == 3
    assert len(set(q.lower() for q in queries_3)) == 3
    ar_count_3 = sum(1 for q in queries_3 if any("\u0600" <= ch <= "\u06ff" for ch in q))
    assert ar_count_3 == 2

    # Larger budget -> includes both Arabic variants plus English track/type/official queries
    queries_6 = build_search_queries(res, language="ar", max_queries=6)
    assert len(queries_6) == 6
    assert len(set(q.lower() for q in queries_6)) == 6
    assert sum(1 for q in queries_6 if any("\u0600" <= ch <= "\u06ff" for ch in q)) == 2


def test_english_query_allocation_unchanged():
    # Phase 3.2: query generation is language-independent — English requests also search AR + EN.
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    queries = build_search_queries(res, language="en", max_queries=4)
    assert len(queries) == 4
    assert any(any("\u0600" <= ch <= "\u06ff" for ch in q) for q in queries)
    assert any("Egypt interview experience" in q for q in queries)


# ---------------------------------------------------------------------------
# Phase 1.3.1 Regression: Reddit Egypt URL MUST NOT establish NTI identity alone
# ---------------------------------------------------------------------------

def test_reddit_egypt_food_post_without_nti_rejected():
    res = resolve_program("HireReady", track_name="AI")
    hit = SearchHit(
        url="https://www.reddit.com/r/Egypt/comments/1/best_shawarma",
        title="Best shawarma in Cairo?",
        content="Where can I find the best shawarma place in Nasr City?",
    )
    page = ExtractedPage(
        url=hit.url,
        raw_content="Best shawarma in Cairo? Looking for recommendations after my interview.",
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("unrelated_source") == 1


def test_reddit_egypt_hireready_saas_without_nti_never_verified():
    res = resolve_program("HireReady", track_name="AI")
    hit = SearchHit(
        url="https://www.reddit.com/r/Egypt/comments/2/hireready_saas",
        title="HireReady SaaS review",
        content="Tried HireReady AI mock interview app.",
    )
    page = ExtractedPage(
        url=hit.url,
        raw_content="I tried HireReady for my technical interview. What is the difference between list and tuple in Python?",
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("brand_collision") == 1


def test_reddit_egypt_generic_nti_corporate_review_rejected():
    res = resolve_program("HireReady", track_name="AI")
    hit = SearchHit(
        url="https://www.reddit.com/r/Egypt/comments/3/nti_corp",
        title="Working at NTI Corp",
        content="Employee review",
    )
    page = ExtractedPage(
        url=hit.url,
        raw_content=(
            "NTI employee review.\n"
            "What is the vacation policy like at NTI? How many vacation days do you get per year?\n"
        ),
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("acronym_collision") == 1


def test_reddit_post_explicitly_discussing_nti_and_hireready_remains_eligible():
    res = resolve_program("HireReady", track_name="AI")
    hit = SearchHit(
        url="https://www.reddit.com/r/Egypt/comments/4/nti_hireready_ai",
        title="National Telecommunication Institute HireReady AI interview",
        content="snippet",
    )
    page = ExtractedPage(
        url=hit.url,
        raw_content=(
            "I had my HireReady AI technical interview at the National Telecommunication Institute.\n"
            "They asked me to explain the difference between precision and recall."
        ),
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    assert cands[0].evidence_level == "exact_program_evidence"
    assert cands[0].verification_status == "verified"
    assert cands[0].track_match_status == "exact_track_match"
    assert rej == {}


# ---------------------------------------------------------------------------
# E. Verification Status Consistency Invariants
# ---------------------------------------------------------------------------

def test_source_attribution_forbids_inconsistent_status_combinations():
    with pytest.raises(ValidationError):
        SourceAttribution(
            url="https://www.glassdoor.com/Interview/example",
            platform="Glassdoor",
            domain="glassdoor.com",
            evidence_excerpt="example",
            page_verified=True,
            verification_status="snippet_only",
        )
    with pytest.raises(ValidationError):
        SourceAttribution(
            url="https://www.linkedin.com/posts/example",
            platform="LinkedIn",
            domain="linkedin.com",
            evidence_excerpt="example",
            page_verified=False,
            verification_status="verified",
        )


def test_nti_related_extracted_page_uses_partially_verified_not_snippet_only():
    res = resolve_program("HireReady", track_name="AI")
    hit = SearchHit(
        url="https://www.glassdoor.com/Interview/NTI-E588996.htm",
        title="National Telecommunication Institute Interview",
        content="snippet",
    )
    page = ExtractedPage(
        url=hit.url,
        raw_content=(
            "# National Telecommunication Institute Overview\n"
            "NTI Egypt offers various ICT training programs.\n\n"
            "# Interview Section\n"
            "Candidates were asked: What is the difference between HTTP and HTTPS?"
        ),
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    assert cands[0].source.page_verified is True
    assert cands[0].verification_status == "partially_verified"
    assert cands[0].source.verification_status == "partially_verified"


def test_blocked_page_never_becomes_verified_or_exact_program_evidence():
    res = resolve_program("HireReady", track_name="AI")
    hit = SearchHit(
        url="https://www.linkedin.com/posts/private-hireready",
        title="NTI HireReady AI Interview (Egypt)",
        content="In my NTI HireReady AI technical interview in Egypt they asked: What is overfitting in machine learning?",
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, None, res)
    assert len(cands) == 1
    assert cands[0].source.page_verified is False
    assert cands[0].verification_status == "snippet_only"
    assert cands[0].evidence_level == "program_related_evidence"


# ---------------------------------------------------------------------------
# 5. Auditable Search Quality Metrics in Service Pipeline
# ---------------------------------------------------------------------------

def test_service_reports_accurate_search_quality_metrics(tmp_path: Path):
    good_url = "https://www.linkedin.com/posts/egypt-hireready-ai-good"
    saas_url = "https://imhireready.com"
    hits = [
        SearchHit(url=good_url, title="NTI HireReady AI Interview (Egypt)", content="snippet"),
        SearchHit(url=saas_url, title="HireReady AI Mock Prep", content="SaaS snippet"),
    ]
    pages = {
        good_url: ExtractedPage(
            url=good_url,
            raw_content=(
                "In my NTI HireReady AI technical interview in Egypt, "
                "the interviewer asked me to explain the bias variance tradeoff."
            ),
            success=True,
        ),
        saas_url: ExtractedPage(
            url=saas_url,
            raw_content="HireReady SaaS interview prep. What is included in Pro plan?",
            success=True,
        ),
    }
    provider = _FakeProvider(hits, pages)
    cfg = InterviewSearchConfig(
        tavily_api_key="tvly-test",
        db_path=str(tmp_path / "metrics.sqlite"),
        max_queries_per_request=3,
        max_retries=0,
    )
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=provider, store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI", language="ar")
        assert resp.metrics is not None
        assert resp.metrics.arabic_query_executed is True
        assert resp.metrics.exact_program_verified_count == 1
        assert resp.metrics.relevant_sources_count == 1
        assert resp.metrics.rejected_noise_counts.get("brand_collision", 0) == 1
        assert resp.metrics.search_latency_ms >= 0.0
        assert resp.metrics.extract_latency_ms >= 0.0
        assert len(resp.queries_executed) == 3
        assert resp.results[0].source.url == good_url
        assert resp.results[0].original_question_text == "to explain the bias variance tradeoff"
    finally:
        store.close()
