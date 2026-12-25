"""Phase 1.4.2.3 dual-path verification tests:
- Path A: actual_interview (explicit real interview-event evidence required)
- Path B: common_interview_question (explicit common-interview framing + track relevance required)
- Track relevance & mismatch rejection
- Legacy record backward compatibility
- Finding A–G regression coverage

Makes ZERO external network calls.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3

from app.interview_search.config import InterviewSearchConfig
from app.interview_search.models import InterviewQuestionResult, InterviewSearchResponse, SourceAttribution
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
# Finding A: Bare interview mention MUST NOT verify an actual question
# ---------------------------------------------------------------------------

def test_bare_interview_mention_rejected_as_actual_and_common():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://example.com/blog/nti-hireready-ai"
    hit = SearchHit(url=url, title="NTI HireReady AI Overview & Interview Guide", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "NTI HireReady AI at National Telecommunication Institute includes an interview.\n"
            "What is overfitting?\n"
        ),
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("not_an_actual_interview_question", 0) == 1


# ---------------------------------------------------------------------------
# Finding B: Explicit common-question context accepted under Path B
# ---------------------------------------------------------------------------

def test_common_ai_interview_question_accepted_under_common_path():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://towardsdatascience.com/common-ml-interview-questions"
    hit = SearchHit(url=url, title="Common Machine Learning Interview Questions", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content="Common Machine Learning interview questions: What is overfitting in machine learning?",
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    c = cands[0]
    assert c.question_type == "common_interview_question"
    assert c.evidence_level == "general_practice_question"
    assert c.verification_status == "verified"
    assert c.program_name is None  # Never falsely claimed as asked at NTI
    assert c.track_name == "AI"
    assert c.source.url == url
    assert "overfitting" in c.original_question_text.lower()
    assert rej == {}


def test_finding_b_nti_page_with_common_questions_classified_as_common_not_actual():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://example.com/blog/hireready-prep"
    hit = SearchHit(url=url, title="Prepare for NTI HireReady AI Interview", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "NTI HireReady AI at National Telecommunication Institute in Egypt.\n"
            "Common interview questions include: What is overfitting?\n"
        ),
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    assert cands[0].question_type == "common_interview_question"
    assert cands[0].question == "What is overfitting?"
    assert cands[0].program_name is None


def test_common_data_science_question_accepted_for_data_science_track():
    res = resolve_program("HireReady", track_name="Data Science")
    url = "https://analyticsvidhya.com/ds-interview-questions"
    hit = SearchHit(url=url, title="Top 50 Data Science Interview Questions", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content="Frequently asked Data Science interview questions: What is a p-value in hypothesis testing?",
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    assert cands[0].question_type == "common_interview_question"
    assert cands[0].track_name == "Data Science"


def test_common_question_unrelated_to_selected_track_rejected():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://example.com/cybersecurity-interview-questions"
    hit = SearchHit(url=url, title="Common Cybersecurity Interview Questions", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content="Common Cybersecurity interview questions: How does a firewall inspect network packets?",
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("not_an_actual_interview_question", 0) == 1


def test_generic_educational_article_without_interview_framing_rejected():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://example.com/learn-ml-overfitting"
    hit = SearchHit(url=url, title="Introduction to Overfitting in ML", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content="Machine learning tutorial for beginners. What is overfitting in machine learning?",
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("unrelated_source", 0) == 1


# ---------------------------------------------------------------------------
# Finding C: First-person actual interview evidence remains Path A
# ---------------------------------------------------------------------------

def test_first_person_interview_remains_actual_interview():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://www.linkedin.com/posts/cand-hireready-ai"
    hit = SearchHit(url=url, title="My NTI HireReady AI Interview", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content="During my NTI HireReady AI interview in Egypt, they asked me: What is overfitting?",
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    assert cands[0].question_type == "actual_interview"
    assert cands[0].evidence_level == "exact_program_evidence"
    assert cands[0].verification_status == "verified"
    assert cands[0].program_name == "NTI HireReady"


# ---------------------------------------------------------------------------
# Service partitioning, serialization & legacy backward compatibility
# ---------------------------------------------------------------------------

def test_service_partitions_actual_and_common_interview_questions(tmp_path: Path):
    actual_url = "https://www.linkedin.com/posts/actual-hireready-ai"
    common_url = "https://towardsdatascience.com/common-ai-questions"
    hits = [
        SearchHit(url=actual_url, title="My NTI HireReady AI Interview", content="snippet"),
        SearchHit(url=common_url, title="Common AI Interview Questions", content="snippet"),
    ]
    pages = {
        actual_url: ExtractedPage(
            url=actual_url,
            raw_content="During my NTI HireReady AI interview in Egypt, they asked me: What is gradient descent?",
            success=True,
        ),
        common_url: ExtractedPage(
            url=common_url,
            raw_content="Top 10 NLP interview questions: What is tokenization in NLP?",
            success=True,
        ),
    }
    cfg = InterviewSearchConfig(tavily_api_key="tvly-test", db_path=str(tmp_path / "dual.sqlite"), max_retries=0)
    store = InterviewExperienceStore(cfg.db_path)
    svc = InterviewSearchService(config=cfg, provider=_MockProvider(hits, pages), store=store)
    try:
        resp = svc.search_interview_experiences("HireReady", track_name="AI")
        parsed = InterviewSearchResponse.model_validate(resp.model_dump(mode="json"))
        assert parsed.status == "success"
        assert len(parsed.results) == 1
        assert parsed.results[0].question_type == "actual_interview"
        assert parsed.results[0].source.url == actual_url

        assert len(parsed.common_interview_questions) == 1
        assert parsed.common_interview_questions[0].question_type == "common_interview_question"
        assert parsed.common_interview_questions[0].source.url == common_url
        assert parsed.common_interview_questions[0].program_name is None
        assert parsed.metrics is not None
        assert parsed.metrics.common_interview_questions_count == 1
    finally:
        store.close()


def test_legacy_records_without_question_type_remain_valid(tmp_path: Path):
    # Model-level backward compatibility (missing question_type defaults to actual_interview)
    legacy_item = InterviewQuestionResult(
        question="What is overfitting?",
        normalized_question="what is overfitting",
        evidence_level="exact_program_evidence",
        first_seen_at="2025-01-01T00:00:00+00:00",
        last_verified_at="2025-01-01T00:00:00+00:00",
        verification_status="verified",
        source=SourceAttribution(
            url="https://www.linkedin.com/posts/legacy",
            platform="LinkedIn",
            domain="linkedin.com",
            evidence_excerpt="What is overfitting?",
            page_verified=True,
            verification_status="verified",
        ),
    )
    assert legacy_item.question_type == "actual_interview"

    # SQLite migration backward compatibility (old experiences table without question_type column)
    legacy_db = tmp_path / "legacy_1_4_2_3.sqlite"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE sources (
            source_id TEXT PRIMARY KEY,
            source_url TEXT NOT NULL,
            normalized_url TEXT NOT NULL UNIQUE,
            source_title TEXT,
            source_platform TEXT NOT NULL,
            source_domain TEXT NOT NULL,
            published_at TEXT,
            page_verified INTEGER NOT NULL DEFAULT 0,
            verification_status TEXT NOT NULL,
            first_seen_at TEXT NOT NULL,
            last_verified_at TEXT NOT NULL
        );
        CREATE TABLE experiences (
            record_id TEXT PRIMARY KEY,
            program_name TEXT NOT NULL,
            track_name TEXT,
            track_match_status TEXT NOT NULL DEFAULT 'track_not_specified',
            interview_type TEXT NOT NULL,
            question_text TEXT NOT NULL,
            original_question_text TEXT,
            normalized_question TEXT NOT NULL,
            supporting_sentence TEXT,
            extraction_type TEXT NOT NULL DEFAULT 'verbatim_question',
            primary_source_id TEXT NOT NULL,
            published_at TEXT,
            first_seen_at TEXT NOT NULL,
            last_verified_at TEXT NOT NULL,
            evidence_excerpt TEXT NOT NULL,
            evidence_level TEXT NOT NULL,
            verification_status TEXT NOT NULL,
            page_verified INTEGER NOT NULL DEFAULT 0,
            content_hash TEXT NOT NULL
        );
        CREATE TABLE experience_sources (
            record_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            evidence_excerpt TEXT NOT NULL,
            page_verified INTEGER NOT NULL DEFAULT 0,
            verification_status TEXT NOT NULL,
            PRIMARY KEY (record_id, source_id)
        );
        INSERT INTO sources VALUES ('s1', 'https://www.linkedin.com/posts/old', 'https://linkedin.com/posts/old', 'Old', 'LinkedIn', 'linkedin.com', NULL, 1, 'verified', '2025-01-01T00:00:00+00:00', '2025-01-01T00:00:00+00:00');
        INSERT INTO experiences VALUES ('e1', 'NTI HireReady', 'AI', 'exact_track_match', 'technical', 'What is overfitting?', 'What is overfitting?', 'what is overfitting', 'What is overfitting?', 'verbatim_question', 's1', NULL, '2025-01-01T00:00:00+00:00', '2025-01-01T00:00:00+00:00', 'What is overfitting?', 'exact_program_evidence', 'verified', 1, 'h1');
        """
    )
    conn.close()

    store = InterviewExperienceStore(legacy_db)
    try:
        rows = store.fetch_for_program("NTI HireReady")
        assert len(rows) == 1
        assert rows[0].question_type == "actual_interview"
    finally:
        store.close()
