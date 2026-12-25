"""Targeted Phase 1.1 tests covering reliability, evidence verification, track matching,
narrative extraction, original wording preservation, URL matching, SSRF guards, and score parsing.

All tests are fully isolated with mocked responses and perform ZERO external network calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from app.interview_search.config import InterviewSearchConfig
from app.interview_search.providers.base import ExtractedPage, ExtractionResult, SearchHit
from app.interview_search.providers.tavily import TavilyProvider
from app.interview_search.query_builder import load_catalog_programs, resolve_program
from app.interview_search.service import InterviewSearchService
from app.interview_search.store import InterviewExperienceStore
from app.interview_search.url_utils import normalize_url, urls_match, validate_public_url
from app.interview_search.verifier import question_supported_in_text, verify_and_extract_from_hit


class _MockProvider:
    name = "mock"

    def __init__(self, hits: list[SearchHit], pages: dict[str, ExtractedPage]) -> None:
        self._hits = hits
        self._pages = pages

    def search(self, query, *, max_results=5, include_domains=None, exclude_domains=None):
        return list(self._hits[:max_results])

    def extract(self, urls, *, query=None):
        return ExtractionResult(pages=dict(self._pages), failed={})


# ---------------------------------------------------------------------------
# FIX 1: Strict Program Resolution backed by programs.yaml
# ---------------------------------------------------------------------------

def test_catalog_loads_approved_official_programs():
    catalog = load_catalog_programs()
    assert "hireready" in catalog
    assert "creativa" in catalog
    assert "upskilling" in catalog
    assert "summer-training" in catalog
    assert "diploma-engineering" in catalog
    assert len(catalog["hireready"].known_tracks) > 0


@pytest.mark.parametrize(
    "raw_name,expected_id",
    [
        ("HireReady", "hireready"),
        ("hire   ready", "hireready"),
        ("Digital Egypt Youth (DEY) – HireReady", "hireready"),
        ("هاير ريدي", "hireready"),
        ("Creativa Innovation Hubs", "creativa"),
        ("4-Month Diploma", "diploma-engineering"),
        ("Engineering Diploma", "diploma-engineering"),
        ("9-Month Diploma", "diploma-professional"),
        ("NTI Huawei ETA", "eta"),
        ("Summer Training", "summer-training"),
    ],
)
def test_strict_resolution_known_programs_and_variations(raw_name: str, expected_id: str):
    res = resolve_program(raw_name)
    assert res.ok is True
    assert res.resolution_status == "resolved"
    assert res.program_id == expected_id
    assert res.canonical_program is not None


@pytest.mark.parametrize("unrelated", ["Google", "Meta", "Amazon Step", "Coursera AI", "MIT OpenCourseWare"])
def test_unknown_unrelated_program_never_prefixed_with_nti(unrelated: str):
    res = resolve_program(unrelated)
    assert res.ok is False
    assert res.resolution_status == "unsupported_program"
    assert res.canonical_program is None
    assert res.clarification_message is not None


@pytest.mark.parametrize("ambiguous", ["NTI", "program", "DEY", "Digital Egypt Youth", "diploma"])
def test_ambiguous_or_umbrella_program_requires_clarification(ambiguous: str):
    res = resolve_program(ambiguous)
    assert res.ok is False
    assert res.resolution_status == "ambiguous_program"
    assert res.clarification_message is not None


def test_service_returns_unsupported_program_without_searching(tmp_path: Path):
    cfg = InterviewSearchConfig(tavily_api_key="tvly-test", db_path=str(tmp_path / "db.sqlite"))
    store = InterviewExperienceStore(cfg.db_path)
    provider = _MockProvider([], {})
    svc = InterviewSearchService(config=cfg, provider=provider, store=store)
    try:
        resp = svc.search_interview_experiences("Google")
        assert resp.status == "unsupported_program"
        assert resp.live_search_performed is False
        assert resp.results == []
    finally:
        store.close()


# ---------------------------------------------------------------------------
# FIX 2: Evidence Verification Must Establish Relationships
# ---------------------------------------------------------------------------

def test_unrelated_sections_on_same_page_not_exact_program_evidence():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://medium.com/@author/egypt-tech-guide"
    hit = SearchHit(url=url, title="Tech Guide in Egypt", content="Guide")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "# NTI HireReady Program Overview\n"
            "NTI HireReady is a scholarship for Egyptian university graduates.\n\n"
            "# General Python Interview Questions\n"
            "In technical interviews, candidates are often asked:\n"
            "- What is the difference between a list and a tuple in Python?\n"
        ),
        success=True,
    )
    cands, _ = verify_and_extract_from_hit(hit, page, res)
    assert len(cands) == 1
    assert cands[0].evidence_level == "program_related_evidence"
    assert cands[0].verification_status == "partially_verified"
    assert cands[0].evidence_audit.program_evidence_excerpt is not None
    assert cands[0].evidence_audit.question_evidence_excerpt is not None


def test_program_with_no_interview_context_returns_nothing():
    res = resolve_program("HireReady")
    url = "https://www.nti.sci.eg/dey/HireReady.html"
    hit = SearchHit(url=url, title="HireReady", content="Scholarship info")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "Digital Egypt Youth HireReady offers training in AI and Cybersecurity.\n"
            "Who can apply? Fresh Egyptian graduates within five years of graduation.\n"
        ),
        success=True,
    )
    cands, _ = verify_and_extract_from_hit(hit, page, res)
    assert cands == []


def test_linked_program_interview_and_question_produces_auditable_exact_evidence():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    url = "https://www.linkedin.com/posts/candidate_hireready-ai-exp"
    hit = SearchHit(url=url, title="My HireReady AI Interview", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "Yesterday I finished my NTI HireReady AI technical interview.\n"
            "The interviewer asked me to explain the difference between supervised and unsupervised learning."
        ),
        success=True,
    )
    cands, _ = verify_and_extract_from_hit(hit, page, res)
    assert len(cands) == 1
    c = cands[0]
    assert c.evidence_level == "exact_program_evidence"
    assert c.verification_status == "verified"
    assert c.evidence_audit.program_evidence_excerpt is not None
    assert c.evidence_audit.interview_evidence_excerpt is not None
    assert c.evidence_audit.question_evidence_excerpt is not None


# ---------------------------------------------------------------------------
# FIX 3: Strict Track Matching
# ---------------------------------------------------------------------------

def test_different_track_never_returned_as_exact_track_match(tmp_path: Path):
    url_ai = "https://www.linkedin.com/posts/ai-candidate"
    url_cyber = "https://www.linkedin.com/posts/cyber-candidate"
    url_prog_only = "https://www.linkedin.com/posts/general-hireready"

    hits = [
        SearchHit(url=url_ai, title="HireReady AI Interview", content="snippet"),
        SearchHit(url=url_cyber, title="HireReady Cybersecurity Interview", content="snippet"),
        SearchHit(url=url_prog_only, title="HireReady Interview", content="snippet"),
    ]
    pages = {
        url_ai: ExtractedPage(
            url=url_ai,
            raw_content="My NTI HireReady AI technical interview asked: What is gradient descent in deep learning?",
            success=True,
        ),
        url_cyber: ExtractedPage(
            url=url_cyber,
            raw_content="My NTI HireReady Cybersecurity technical interview asked: What is a firewall in network security?",
            success=True,
        ),
        url_prog_only: ExtractedPage(
            url=url_prog_only,
            raw_content="In my NTI HireReady interview they asked: Tell me about yourself and your goals?",
            success=True,
        ),
    }

    cfg = InterviewSearchConfig(tavily_api_key="tvly-test", db_path=str(tmp_path / "tracks.sqlite"), max_retries=0)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=_MockProvider(hits, pages), store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI")
        assert len(resp.results) == 1
        assert resp.results[0].track_match_status == "exact_track_match"
        assert "gradient descent" in resp.results[0].question.lower()

        assert len(resp.program_level_results) == 1
        assert resp.program_level_results[0].track_match_status == "program_level_match"

        assert len(resp.different_track_results) == 1
        assert resp.different_track_results[0].track_match_status == "different_track"
        assert "firewall" in resp.different_track_results[0].question.lower()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# FIX 4 & FIX 5: Narrative Extraction + Strict Original Question Preservation
# ---------------------------------------------------------------------------

def test_narrative_extraction_handles_prose_and_arabic_and_rejects_topic_only():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://www.linkedin.com/posts/narrative-exp"
    hit = SearchHit(url=url, title="HireReady AI Interview Experience", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "During my NTI HireReady AI interview, they talked briefly about my university.\n"
            "The interviewer asked me to explain the difference between supervised and unsupervised learning.\n"
            "I was asked about handling imbalanced datasets in classification.\n"
            "One of the technical questions was how to implement binary search in Python.\n"
        ),
        success=True,
    )
    cands, _ = verify_and_extract_from_hit(hit, page, res)
    questions = [c.question.lower() for c in cands]
    assert any("supervised and unsupervised learning" in q for q in questions)
    assert any("imbalanced datasets" in q for q in questions)
    assert any("implement binary search" in q for q in questions)
    assert not any("university" in q for q in questions)
    assert all(c.original_question_text == c.question for c in cands)
    assert all(c.supporting_sentence for c in cands)
    assert all(c.extraction_type == "narrative_extraction" for c in cands)


def test_strict_preservation_rejects_altered_wording_and_llm_hallucinations():
    source_text = "In my NTI HireReady AI interview, the interviewer asked: What is overfitting in machine learning?"
    assert question_supported_in_text("What is overfitting in machine learning?", source_text) is True
    assert question_supported_in_text("  What is overfitting   in machine learning  ", source_text) is True
    # Added technical details / altered wording MUST be rejected (no loose overlap!).
    assert question_supported_in_text("What is overfitting in machine learning and how does L2 regularization fix it?", source_text) is False
    assert question_supported_in_text("Explain overfitting in neural networks?", source_text) is False

    res = resolve_program("HireReady", track_name="AI")
    hit = SearchHit(url="https://medium.com/@u/exp", title="HireReady AI", content="snippet")
    page = ExtractedPage(url="https://medium.com/@u/exp", raw_content=source_text, success=True)

    def bad_llm(messages):
        return json.dumps([
            {
                "question": "Explain overfitting in neural networks with dropout?",
                "supporting_sentence": source_text,
                "extraction_type": "verbatim_question",
                "confidence": 0.99,
            },
            {
                "question": "What is overfitting in machine learning?",
                "supporting_sentence": "Completely invented sentence not in the post.",
                "extraction_type": "verbatim_question",
                "confidence": 0.99,
            },
        ])

    cands, _ = verify_and_extract_from_hit(hit, page, res, extractor_llm=bad_llm)
    assert len(cands) == 1
    assert cands[0].original_question_text == "What is overfitting in machine learning?"


# ---------------------------------------------------------------------------
# FIX 6: Robust URL Matching Between Search and Extraction
# ---------------------------------------------------------------------------

def test_url_matching_handles_trailing_slash_tracking_and_encoding_without_mutating_original(tmp_path: Path):
    search_url = "https://www.linkedin.com/posts/hireready%2Dai-123/?utm_source=share&fbclid=abc"
    extracted_url = "https://linkedin.com/posts/hireready-ai-123"
    assert urls_match(search_url, extracted_url) is True
    assert urls_match("https://example.com/a?id=1", "https://example.com/a?id=2") is False
    assert urls_match("https://example.com/a", "https://other.com/a") is False
    assert normalize_url("https://example.com:443/path/") == "https://example.com/path"

    hit = SearchHit(url=search_url, title="HireReady AI", content="short snippet")
    page = ExtractedPage(
        url=extracted_url,
        raw_content="NTI HireReady AI technical interview:\n- What is regularization in machine learning?\n",
        success=True,
    )
    cfg = InterviewSearchConfig(tavily_api_key="tvly-test", db_path=str(tmp_path / "url.sqlite"), max_retries=0)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=_MockProvider([hit], {extracted_url: page}), store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI")
        assert len(resp.results) == 1
        assert resp.results[0].source.page_verified is True
        # Original search URL preserved verbatim!
        assert resp.results[0].source.url == search_url
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Security & Robustness: SSRF Validation & Malformed Tavily Scores
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://127.0.0.1/admin",
        "http://10.0.0.5/internal",
        "http://172.16.0.1/api",
        "http://192.168.1.10/router",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/secret",
        "http://[::ffff:127.0.0.1]/secret",
        "http://localhost/test",
        "http://service.internal/data",
        "http://metadata.google.internal/",
        "http://user:pass@example.com/post",
        "http://2130706433/",
        "http://0x7f000001/",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ftp://example.com/file.txt",
    ],
)
def test_ssrf_non_public_urls_rejected(unsafe_url: str):
    assert validate_public_url(unsafe_url) is False


def test_tavily_malformed_scores_do_not_crash_search():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "A", "url": "https://www.linkedin.com/posts/1", "content": "text 1", "score": None},
                    {"title": "B", "url": "https://www.linkedin.com/posts/2", "content": "text 2", "score": "not-a-number"},
                    {"title": "C", "url": "https://www.linkedin.com/posts/3", "content": "text 3"},
                    {"title": "D", "url": "https://www.linkedin.com/posts/4", "content": "text 4", "score": True},
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = InterviewSearchConfig(tavily_api_key="tvly-mock", max_retries=0)
    provider = TavilyProvider(cfg, client=client)
    hits = provider.search("NTI HireReady")
    assert len(hits) == 4
    assert all(h.score == 0.0 for h in hits)
    client.close()
