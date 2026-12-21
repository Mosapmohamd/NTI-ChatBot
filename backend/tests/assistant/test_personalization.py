from __future__ import annotations

from app.assistant.personalization import (
    PersonalizationService,
    QdrantCandidateRanker,
    RecommendationCandidate,
    candidates_from_hits,
)
from app.chat.llm_support import LLMError
from app.contract import ChatRequest, Profile


class _UnavailableLLM:
    def complete(self, system, messages, json_schema=None):
        raise LLMError("not configured")


class _StaticRanker:
    def __init__(self, candidates: list[RecommendationCandidate]) -> None:
        self._candidates = candidates

    def candidates(self, profile: Profile, message: str) -> list[RecommendationCandidate]:
        return self._candidates


def _hit(
    *,
    status: str,
    scraped_at: str,
    score: float,
    source_page_url: str = "https://www.nti.sci.eg/dey/pages/modules/5006.html",
) -> dict:
    return {
        "record_type": "track",
        "initiative": "Digital Egypt Youth (DEY) HireReady",
        "initiative_id": "dey-hireready",
        "track_name": "Electronics and PCB Design for Industry",
        "track_code": "E006",
        "registration_status": status,
        "scraped_at": scraped_at,
        "source_page_url": source_page_url,
        "apply_url": "https://www.nti.sci.eg/dey/modReg4m.php",
        "score": score,
    }


def test_candidate_status_comes_from_latest_indexed_record_and_unknown_stays_unknown():
    candidates = candidates_from_hits(
        [
            _hit(status="open", scraped_at="2026-12-15T12:00:00+00:00", score=0.9),
            _hit(status="unknown", scraped_at="2026-12-16T12:00:00+00:00", score=0.7),
        ]
    )

    assert len(candidates) == 1
    assert candidates[0].status == "unknown"
    assert candidates[0].score == 0.9
    assert candidates[0].url == "https://www.nti.sci.eg/dey/pages/modules/5006.html"


def test_qdrant_ranker_requests_track_records_for_a_graduate():
    class Embedder:
        def embed_query(self, query: str) -> list[float]:
            assert query == "engineering"
            return [1.0]

    class Store:
        def __init__(self) -> None:
            self.options = {}

        def search(self, vector: list[float], **kwargs) -> list[dict]:
            self.options = kwargs
            return [_hit(status="unknown", scraped_at="2026-12-16", score=0.8)]

    store = Store()
    ranker = QdrantCandidateRanker(lambda: Embedder(), lambda: store)

    results = ranker.candidates(
        Profile(qualification="bachelor", field_of_study="engineering"),
        "أنا خريج هندسة وعايز أقدم في ايه؟",
    )

    assert results[0].name == "Electronics and PCB Design for Industry"
    assert store.options["record_type"] == "track"
    assert store.options["audience"] == "graduates"


def test_engineering_graduate_gets_indexed_candidate_with_unconfirmed_status():
    candidate = RecommendationCandidate(
        id="dey-hireready|E006",
        name="Electronics and PCB Design for Industry",
        initiative="Digital Egypt Youth (DEY) HireReady",
        url="https://www.nti.sci.eg/dey/pages/modules/5006.html",
        status="unknown",
        score=0.8,
        scraped_at="2026-12-16T12:00:00+00:00",
    )
    service = PersonalizationService(_UnavailableLLM(), ranker=_StaticRanker([candidate]))

    response = service.handle(
        ChatRequest(
            session_id="test",
            message="أنا خريج هندسة وعايز أقدم في ايه؟",
            lang="ar",
        )
    )

    assert candidate.name in response.answer
    assert "حالة التسجيل غير مؤكدة" in response.answer
    assert "مفيش تراك مفتوح" not in response.answer
    assert response.citations[0].url == candidate.url


def test_closed_index_status_is_reported_instead_of_implied_open():
    candidate = RecommendationCandidate(
        id="dey-hireready|S005",
        name="Security Operation Center Engineering",
        initiative="Digital Egypt Youth (DEY) HireReady",
        url="https://www.nti.sci.eg/dey/pages/modules/5205.html",
        status="closed",
        score=0.8,
        scraped_at="2026-12-16T12:00:00+00:00",
    )
    service = PersonalizationService(_UnavailableLLM(), ranker=_StaticRanker([candidate]))

    response = service.handle(
        ChatRequest(
            session_id="test",
            message="أنا خريج هندسة وعايز أقدم في ايه؟",
            lang="ar",
        )
    )

    assert "ظاهر كمغلق" in response.answer
    assert "مفتوح" not in response.answer
