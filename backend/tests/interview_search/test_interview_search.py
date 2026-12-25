"""Isolated unit & integration tests for ``app.interview_search``.

Uses mocked provider responses and temporary SQLite databases.
Makes ZERO external network calls.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path

import httpx
import pytest

from app.interview_search.config import InterviewSearchConfig
from app.interview_search.dedup import deduplicate_results, is_duplicate_question
from app.interview_search.models import (
    InterviewQuestionResult,
    InterviewSearchResponse,
    SourceAttribution,
    StoredExperienceRecord,
)
from app.interview_search.providers.base import (
    ConfigurationError,
    ExtractedPage,
    ExtractionResult,
    ProviderError,
    RateLimitError,
    SearchHit,
    SearchTimeoutError,
)
from app.interview_search.providers.tavily import TavilyProvider
from app.interview_search.query_builder import build_search_queries, resolve_program
from app.interview_search.ranker import rank_and_partition
from app.interview_search.service import InterviewSearchService, search_interview_experiences
from app.interview_search.store import InterviewExperienceStore
from app.interview_search.url_utils import (
    detect_platform,
    extract_domain,
    is_search_result_url,
    normalize_url,
    validate_public_url,
)
from app.interview_search.verifier import (
    content_hash_for,
    normalize_question_text,
    record_id_for,
    source_id_for,
    verify_and_extract_from_hit,
)


class FakeProvider:
    """In-memory mock SearchProvider with zero external network activity."""

    name = "fake"

    def __init__(
        self,
        *,
        hits: list[SearchHit] | None = None,
        extracted: dict[str, ExtractedPage] | None = None,
        failed_extractions: dict[str, str] | None = None,
        search_error: Exception | None = None,
        extract_error: Exception | None = None,
    ) -> None:
        self._hits = hits or []
        self._extracted = extracted or {}
        self._failed_extractions = failed_extractions or {}
        self._search_error = search_error
        self._extract_error = extract_error
        self.search_calls: list[str] = []
        self.extract_calls: list[list[str]] = []

    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        include_domains: Sequence[str] | None = None,
        exclude_domains: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        self.search_calls.append(query)
        if self._search_error is not None:
            raise self._search_error
        return list(self._hits[:max_results])

    def extract(self, urls: Sequence[str], *, query: str | None = None) -> ExtractionResult:
        self.extract_calls.append(list(urls))
        if self._extract_error is not None:
            raise self._extract_error
        pages = {u: self._extracted[u] for u in urls if u in self._extracted}
        failed = {u: self._failed_extractions[u] for u in urls if u in self._failed_extractions}
        return ExtractionResult(pages=pages, failed=failed)


def _make_service(tmp_path: Path, provider, *, extractor_llm=None) -> tuple[InterviewSearchService, InterviewExperienceStore]:
    db_path = tmp_path / "interview_test.sqlite"
    cfg = InterviewSearchConfig(
        tavily_api_key="tvly-test-key",
        db_path=str(db_path),
        max_queries_per_request=4,
        max_results_per_query=5,
        max_extract_urls=10,
        max_retries=0,
    )
    store = InterviewExperienceStore(db_path)
    svc = InterviewSearchService(config=cfg, provider=provider, store=store, extractor_llm=extractor_llm)
    return svc, store


# ---------------------------------------------------------------------------
# 1. Query construction & Program/Track resolution
# ---------------------------------------------------------------------------

def test_query_construction_covers_program_track_and_type():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    assert res.ok is True
    assert res.canonical_program == "NTI HireReady"
    assert res.normalized_track == "AI"
    assert res.interview_type == "technical"

    queries = build_search_queries(res, language="en", max_queries=6)
    assert len(queries) >= 4
    joined = " | ".join(queries).lower()
    assert "hireready" in joined
    assert "ai" in joined
    assert "technical interview" in joined
    assert "digital egypt youth" in joined


def test_query_construction_supports_other_nti_programs_and_arabic():
    res = resolve_program("4-Month Diploma", track_name="Cybersecurity", interview_type="english")
    assert res.ok is True
    assert res.canonical_program == "NTI Engineering Diploma (4-Month)"
    assert res.program_id == "diploma-engineering"
    queries = build_search_queries(res, language="ar", max_queries=6)
    assert any("انترفيو" in q for q in queries)
    assert any("english" in q.lower() for q in queries)


def test_ambiguous_program_triggers_clarification():
    provider = FakeProvider()
    service_resp = resolve_program("NTI")
    assert service_resp.ok is False
    assert service_resp.clarification_message

    res_blank = resolve_program("   ")
    assert res_blank.ok is False


def test_service_returns_clarification_without_calling_provider(tmp_path: Path):
    provider = FakeProvider()
    svc, store = _make_service(tmp_path, provider)
    try:
        resp = svc.search_interview_experiences("program")
        assert resp.status == "clarification_required"
        assert resp.live_search_performed is False
        assert provider.search_calls == []
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Missing API key & Tavily error handling (no secrets leaked)
# ---------------------------------------------------------------------------

def test_missing_api_key_fails_gracefully_without_request(tmp_path: Path):
    cfg = InterviewSearchConfig(tavily_api_key="", db_path=str(tmp_path / "no_key.sqlite"), max_retries=0)
    provider = TavilyProvider(cfg)
    svc = InterviewSearchService(config=cfg, provider=provider)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI")
        assert resp.status == "error"
        assert resp.live_search_performed is False
        assert resp.live_search_status == "configuration_error"
        assert resp.error_code == "configuration_error"
        assert resp.results == []
        assert "tvly-" not in (resp.error_message or "")
    finally:
        svc.close()


def test_config_repr_never_exposes_api_key():
    secret = "tvly-super-secret-value-12345"
    cfg = InterviewSearchConfig(tavily_api_key=secret)
    assert secret not in repr(cfg)
    assert "***configured***" in repr(cfg)


def test_tavily_provider_success_and_url_filtering():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tvly-mock-key"
        if request.url.path == "/search":
            return httpx.Response(
                200,
                json={
                    "query": "NTI HireReady interview",
                    "results": [
                        {
                            "title": "My HireReady AI Interview Experience",
                            "url": "https://www.linkedin.com/posts/candidate_hireready-123",
                            "content": "In my NTI HireReady AI technical interview they asked: What is overfitting in machine learning?",
                            "score": 0.92,
                            "published_date": "2025-10-15",
                        },
                        {
                            "title": "Search listing",
                            "url": "https://www.google.com/search?q=nti+hireready",
                            "content": "Google search page",
                            "score": 0.5,
                        },
                    ],
                },
            )
        if request.url.path == "/extract":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://www.linkedin.com/posts/candidate_hireready-123",
                            "raw_content": "Full post about NTI HireReady AI technical interview.\n- What is overfitting in machine learning?",
                        }
                    ],
                    "failed_results": [],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    cfg = InterviewSearchConfig(tavily_api_key="tvly-mock-key", max_retries=0)
    provider = TavilyProvider(cfg, client=client)

    hits = provider.search("NTI HireReady interview", max_results=5)
    assert len(hits) == 1  # Google search-results URL filtered out
    assert hits[0].url == "https://www.linkedin.com/posts/candidate_hireready-123"
    assert hits[0].published_at == "2025-10-15"

    ext = provider.extract([hits[0].url, "ftp://invalid.example.com/a"])
    assert hits[0].url in ext.pages
    assert "ftp://invalid.example.com/a" in ext.failed
    client.close()


def test_tavily_provider_rate_limit():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "1"}, json={"detail": "rate limit"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = InterviewSearchConfig(tavily_api_key="tvly-mock-key", max_retries=0)
    provider = TavilyProvider(cfg, client=client)
    with pytest.raises(RateLimitError):
        provider.search("NTI HireReady")
    client.close()


def test_tavily_provider_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = InterviewSearchConfig(tavily_api_key="tvly-mock-key", max_retries=0)
    provider = TavilyProvider(cfg, client=client)
    with pytest.raises(SearchTimeoutError):
        provider.search("NTI HireReady")
    client.close()


def test_search_with_no_results(tmp_path: Path):
    provider = FakeProvider(hits=[])
    svc, store = _make_service(tmp_path, provider)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI")
        assert resp.status == "empty"
        assert resp.live_search_performed is True
        assert resp.live_search_status == "empty"
        assert resp.results == []
        assert len(provider.search_calls) >= 2
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Evidence verification, classification & extraction
# ---------------------------------------------------------------------------

def test_exact_program_evidence_classification_and_page_verification():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    url = "https://www.linkedin.com/posts/dev_nti-hireready-ai-interview-789"
    hit = SearchHit(
        url=url,
        title="My NTI HireReady AI Track Interview",
        content="Snippet about NTI HireReady interview",
        published_at="2025-11-01",
    )
    page = ExtractedPage(
        url=url,
        raw_content=(
            "I had my NTI HireReady AI technical interview last week.\n"
            "Questions asked:\n"
            "- What is the difference between bagging and boosting in machine learning?\n"
            "- Introduce yourself and explain your graduation project?\n"
        ),
        success=True,
    )
    cands, warnings = verify_and_extract_from_hit(hit, page, res)
    assert warnings == []
    assert len(cands) == 2
    assert all(c.evidence_level == "exact_program_evidence" for c in cands)
    assert all(c.verification_status == "verified" for c in cands)
    assert all(c.source.page_verified is True for c in cands)
    assert all(c.source.url == url for c in cands)
    assert all(c.source.platform == "LinkedIn" for c in cands)
    # Multiple questions extracted from ONE post share the same source_id.
    assert cands[0].source.source_id == cands[1].source.source_id
    types = {c.interview_type for c in cands}
    assert "technical" in types
    assert "english" in types


def test_nti_related_unspecified_program_never_attributed_to_hireready():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://www.reddit.com/r/Egypt/comments/abc/nti_interview/"
    hit = SearchHit(
        url=url,
        title="My NTI interview experience",
        content="Snippet from Reddit",
    )
    page = ExtractedPage(
        url=url,
        raw_content=(
            "I just finished my NTI technical interview today.\n"
            "- What is polymorphism in OOP and how do you use it?\n"
        ),
        success=True,
    )
    cands, _ = verify_and_extract_from_hit(hit, page, res)
    assert len(cands) == 1
    assert cands[0].evidence_level == "nti_related_evidence"
    assert cands[0].program_name is None  # NEVER attributed to HireReady!
    assert cands[0].track_name is None


def test_inaccessible_source_not_marked_page_verified():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://www.linkedin.com/posts/private_nti-hireready-456"
    hit = SearchHit(
        url=url,
        title="NTI HireReady Interview",
        content="In my NTI HireReady AI technical interview they asked: What is gradient descent in deep learning?",
    )
    # extracted_page is None (page inaccessible / blocked)
    cands, _ = verify_and_extract_from_hit(hit, None, res)
    assert len(cands) == 1
    assert cands[0].source.page_verified is False
    assert cands[0].verification_status == "snippet_only"
    assert cands[0].evidence_level == "program_related_evidence"


def test_unsupported_llm_question_is_rejected():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://medium.com/@user/hireready-interview"
    hit = SearchHit(url=url, title="HireReady Interview", content="NTI HireReady interview.")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "NTI HireReady technical interview experience:\n"
            "- What is a confusion matrix in classification?\n"
        ),
        success=True,
    )

    def hallucinating_llm(messages):
        return json.dumps([
            "What is a confusion matrix in classification?",
            "Explain Kubernetes StatefulSets vs DaemonSets in production?",  # NOT in source!
        ])

    cands, _ = verify_and_extract_from_hit(hit, page, res, extractor_llm=hallucinating_llm)
    qs = [c.question for c in cands]
    assert len(qs) == 1
    assert "confusion matrix" in qs[0].lower()
    assert not any("kubernetes" in q.lower() for q in qs)


def test_general_practice_questions_kept_separate_in_ranker():
    now = "2026-01-10T10:00:00+00:00"
    exact = InterviewQuestionResult(
        question="What is overfitting in machine learning?",
        normalized_question="what is overfitting in machine learning",
        interview_type="technical",
        evidence_level="exact_program_evidence",
        is_new=True,
        first_seen_at=now,
        last_verified_at=now,
        verification_status="verified",
        program_name="NTI HireReady",
        source=SourceAttribution(
            url="https://www.linkedin.com/posts/a",
            platform="LinkedIn",
            domain="linkedin.com",
            evidence_excerpt="What is overfitting in machine learning?",
            page_verified=True,
            verification_status="verified",
        ),
    )
    nti_only = exact.model_copy(
        update={
            "question": "Explain TCP three-way handshake?",
            "normalized_question": "explain tcp three-way handshake",
            "evidence_level": "nti_related_evidence",
            "program_name": None,
        }
    )
    practice = exact.model_copy(
        update={
            "question": "Tell me about a challenging bug you fixed?",
            "normalized_question": "tell me about a challenging bug you fixed",
            "evidence_level": "general_practice_question",
            "program_name": None,
        }
    )
    prog_list, nti_list, gen_list = rank_and_partition(
        [practice, nti_only, exact],
        requested_program="NTI HireReady",
        requested_interview_type="technical",
    )
    assert len(prog_list) == 1 and prog_list[0].evidence_level == "exact_program_evidence"
    assert len(nti_list) == 1 and nti_list[0].evidence_level == "nti_related_evidence"
    assert len(gen_list) == 1 and gen_list[0].evidence_level == "general_practice_question"


# ---------------------------------------------------------------------------
# 4. Deduplication & multi-source preservation
# ---------------------------------------------------------------------------

def test_dedup_preserves_distinct_questions_on_same_topic():
    assert is_duplicate_question(
        normalize_question_text("What is overfitting in machine learning?"),
        normalize_question_text("How do you prevent overfitting in machine learning?"),
    ) is False


def test_dedup_merges_same_question_and_preserves_multiple_independent_sources():
    now = "2026-01-10T10:00:00+00:00"
    q_linkedin = InterviewQuestionResult(
        question="What is the difference between bagging and boosting?",
        normalized_question=normalize_question_text("What is the difference between bagging and boosting?"),
        interview_type="technical",
        evidence_level="exact_program_evidence",
        is_new=True,
        first_seen_at=now,
        last_verified_at=now,
        verification_status="verified",
        program_name="NTI HireReady",
        source=SourceAttribution(
            url="https://www.linkedin.com/posts/user1-111",
            title="LinkedIn Post",
            platform="LinkedIn",
            domain="linkedin.com",
            evidence_excerpt="bagging and boosting",
            page_verified=True,
            verification_status="verified",
        ),
    )
    q_reddit = q_linkedin.model_copy(
        update={
            "source": SourceAttribution(
                url="https://www.reddit.com/r/Egypt/comments/xyz",
                title="Reddit Thread",
                platform="Reddit",
                domain="reddit.com",
                evidence_excerpt="asked about bagging vs boosting",
                page_verified=True,
                verification_status="verified",
            )
        }
    )
    deduped = deduplicate_results([q_linkedin, q_reddit])
    assert len(deduped) == 1
    urls = {deduped[0].source.url, *(s.url for s in deduped[0].additional_sources)}
    assert urls == {
        "https://www.linkedin.com/posts/user1-111",
        "https://www.reddit.com/r/Egypt/comments/xyz",
    }


# ---------------------------------------------------------------------------
# 5. Historical store, non-downgrade updates & live-failure fallback
# ---------------------------------------------------------------------------

def test_store_insertion_shared_source_and_no_downgrade(tmp_path: Path):
    store = InterviewExperienceStore(tmp_path / "hist.sqlite")
    try:
        url = "https://www.linkedin.com/posts/same-source-1"
        sid = source_id_for(normalize_url(url))
        src_verified = SourceAttribution(
            url=url,
            title="Original Post",
            platform="LinkedIn",
            domain="linkedin.com",
            published_at="2025-09-01",
            evidence_excerpt="Strong verified excerpt",
            page_verified=True,
            verification_status="verified",
            source_id=sid,
        )
        # Insert 2 questions sharing ONE source record.
        for q_text in (
            "What is regularization in machine learning?",
            "What is cross validation?",
        ):
            nq = normalize_question_text(q_text)
            rec = StoredExperienceRecord(
                record_id=record_id_for("NTI HireReady", nq),
                program_name="NTI HireReady",
                track_name="AI",
                interview_type="technical",
                question_text=q_text,
                normalized_question=nq,
                source_id=sid,
                source_platform="LinkedIn",
                source_url=url,
                source_title="Original Post",
                source_domain="linkedin.com",
                published_at="2025-09-01",
                first_seen_at="2026-01-01T00:00:00+00:00",
                last_verified_at="2026-01-01T00:00:00+00:00",
                evidence_excerpt="Strong verified excerpt",
                evidence_level="exact_program_evidence",
                verification_status="verified",
                page_verified=True,
                content_hash=content_hash_for(nq, "NTI HireReady", normalize_url(url)),
            )
            inserted, _ = store.upsert_experience(rec, src_verified)
            assert inserted is True

        assert store.count_sources() == 1  # Shared source not duplicated!
        assert store.count_experiences() == 2

        # Attempt to overwrite with a weaker snippet-only record -> MUST NOT downgrade.
        nq1 = normalize_question_text("What is regularization in machine learning?")
        weak_src = src_verified.model_copy(
            update={"page_verified": False, "verification_status": "snippet_only", "evidence_excerpt": "weak"}
        )
        weak_rec = StoredExperienceRecord(
            record_id=record_id_for("NTI HireReady", nq1),
            program_name="NTI HireReady",
            track_name="AI",
            interview_type="technical",
            question_text="What is regularization in machine learning?",
            normalized_question=nq1,
            source_id=sid,
            source_platform="LinkedIn",
            source_url=url,
            source_title="Original Post",
            source_domain="linkedin.com",
            published_at=None,
            first_seen_at="2026-02-01T00:00:00+00:00",
            last_verified_at="2026-02-01T00:00:00+00:00",
            evidence_excerpt="weak",
            evidence_level="program_related_evidence",
            verification_status="snippet_only",
            page_verified=False,
            content_hash=content_hash_for(nq1, "NTI HireReady", normalize_url(url)),
        )
        store.upsert_experience(weak_rec, weak_src)

        fetched = store.fetch_for_program("NTI HireReady")
        reg_rec = next(r for r in fetched if "regularization" in r.normalized_question)
        assert reg_rec.page_verified is True
        assert reg_rec.verification_status == "verified"
        assert reg_rec.evidence_level == "exact_program_evidence"
        assert reg_rec.source_url == url
        assert reg_rec.published_at == "2025-09-01"
    finally:
        store.close()


def test_live_search_failure_falls_back_to_historical_with_warning(tmp_path: Path):
    url = "https://www.linkedin.com/posts/hireready-ai-exp-100"
    hit = SearchHit(
        url=url,
        title="HireReady AI Interview",
        content="HireReady AI interview experience",
        published_at="2025-08-20",
    )
    page = ExtractedPage(
        url=url,
        raw_content="NTI HireReady AI technical interview:\n- Explain precision versus recall in classification?\n",
        success=True,
    )
    good_provider = FakeProvider(hits=[hit], extracted={url: page})
    svc1, store = _make_service(tmp_path, good_provider)
    try:
        first = svc1.search_interview_experiences("HireReady", track_name="AI", interview_type="technical")
        assert first.status == "success"
        assert first.new_questions_count == 1
        assert first.results[0].is_new is True
        assert first.results[0].source.url == url

        # Second request: live search fails with timeout -> historical record returned + explicit warning.
        failing_provider = FakeProvider(search_error=SearchTimeoutError("Tavily timed out"))
        svc2 = InterviewSearchService(config=svc1.config, provider=failing_provider, store=store)
        second = svc2.search_interview_experiences("HireReady", track_name="AI", interview_type="technical")
        assert second.status == "partial"
        assert second.live_search_status == "timeout"
        assert second.historical_questions_count == 1
        assert len(second.results) == 1
        assert second.results[0].is_new is False
        assert second.results[0].source.url == url
        assert second.results[0].source.page_verified is True
        assert any("unsuccessful" in w.lower() for w in second.warnings)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 6. Full pipeline source URL integrity & structured output contract
# ---------------------------------------------------------------------------

def test_url_integrity_and_platform_detection():
    assert validate_public_url("https://www.linkedin.com/posts/abc") is True
    assert validate_public_url("http://example.com/post") is True
    assert validate_public_url("javascript:alert(1)") is False
    assert validate_public_url("http://localhost:8000/test") is False
    assert validate_public_url("") is False
    assert is_search_result_url("https://www.google.com/search?q=nti") is True
    assert is_search_result_url("https://www.linkedin.com/search/results/all/?keywords=nti") is True
    assert is_search_result_url("https://www.linkedin.com/posts/user_123") is False
    assert detect_platform("https://www.linkedin.com/posts/user_123") == "LinkedIn"
    assert detect_platform("https://www.glassdoor.com/Interview/abc") == "Glassdoor"
    assert extract_domain("https://www.reddit.com/r/Egypt/comments/1") == "reddit.com"


def test_public_function_output_contract_and_source_links(tmp_path: Path):
    url1 = "https://www.linkedin.com/posts/user1-hireready-ai"
    url2 = "https://www.reddit.com/r/Egypt/comments/hireready_ai"
    hit1 = SearchHit(url=url1, title="HireReady AI Post", content="snippet 1", published_at="2025-11-10")
    hit2 = SearchHit(url=url2, title="Reddit HireReady AI", content="snippet 2", published_at="2025-11-12")
    p1 = ExtractedPage(
        url=url1,
        raw_content="NTI HireReady AI technical interview:\n- What is gradient descent in deep learning?\n",
        success=True,
    )
    p2 = ExtractedPage(
        url=url2,
        raw_content="NTI HireReady AI technical interview:\n- What is gradient descent in deep learning?\n",
        success=True,
    )
    provider = FakeProvider(hits=[hit1, hit2], extracted={url1: p1, url2: p2})
    svc, store = _make_service(tmp_path, provider)
    try:
        raw = search_interview_experiences("HireReady", track_name="AI", interview_type="technical", service=svc)
        parsed = InterviewSearchResponse.model_validate(raw)
        assert parsed.status == "success"
        assert parsed.live_search_performed is True
        assert parsed.live_search_status == "success"
        assert len(parsed.results) == 1
        item = parsed.results[0]
        assert item.source.url in (url1, url2)
        all_urls = {item.source.url, *(s.url for s in item.additional_sources)}
        assert all_urls == {url1, url2}
        assert item.source.page_verified is True
        assert item.published_at in ("2025-11-10", "2025-11-12")
        assert item.first_seen_at
        assert item.last_verified_at
    finally:
        store.close()


def test_invalid_or_missing_source_url_excluded_from_verified_results(tmp_path: Path):
    bad_hits = [
        SearchHit(url="", title="Empty URL", content="NTI HireReady interview? What is Python?"),
        SearchHit(url="not-a-url", title="Bad URL", content="NTI HireReady interview? What is SQL?"),
        SearchHit(
            url="https://www.google.com/search?q=nti+hireready",
            title="Search Results",
            content="NTI HireReady interview? What is Docker?",
        ),
    ]
    provider = FakeProvider(hits=bad_hits)
    svc, store = _make_service(tmp_path, provider)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI")
        assert resp.results == []
        assert resp.nti_related_results == []
        assert resp.status == "empty"
    finally:
        store.close()
