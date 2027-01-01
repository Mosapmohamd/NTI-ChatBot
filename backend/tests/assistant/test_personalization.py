from __future__ import annotations

from app.assistant.personalization import (
    PersonalizationService,
    QdrantCandidateRanker,
    RecommendationCandidate,
    build_query,
    candidates_from_hits,
    extract_known_skills,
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
    track_name: str = "Electronics and PCB Design for Industry",
    track_code: str = "E006",
    category: str = "Electronics and Embedded Systems",
    text: str = "",
    source_page_url: str = "https://www.nti.sci.eg/dey/pages/modules/5006.html",
) -> dict:
    return {
        "record_type": "track",
        "initiative": "Digital Egypt Youth (DEY) HireReady",
        "initiative_id": "dey-hireready",
        "track_name": track_name,
        "track_code": track_code,
        "category": category,
        "text": text,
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


def test_build_query_prioritizes_skills_without_diluting_with_generic_field():
    profile = Profile(
        qualification="bachelor",
        field_of_study="engineering",
        skills=["Python", "Docker"],
    )

    query = build_query(profile, "أنا خريج هندسة")

    assert "Python" in query
    assert "Docker" in query
    assert "engineering" not in query


def test_faculty_only_message_asks_for_skills_before_recommending():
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

    response, state = service.run(
        ChatRequest(
            session_id="test",
            message="أنا خريج هندسة وعايز أقدم في ايه؟",
            lang="ar",
        ),
        None,
    )

    assert response.reply_kind == "clarify"
    assert response.profile_missing == ["skills"]
    assert "المهارات" in response.answer
    assert state["asks"] == 1


def test_engineering_graduate_with_skills_gets_indexed_candidate_with_unconfirmed_status():
    candidate = RecommendationCandidate(
        id="dey-hireready|E006",
        name="Electronics and PCB Design for Industry",
        initiative="Digital Egypt Youth (DEY) HireReady",
        url="https://www.nti.sci.eg/dey/pages/modules/5006.html",
        status="unknown",
        score=0.8,
        scraped_at="2026-12-16T12:00:00+00:00",
        matched_content_skills=("PCB",),
        evidence_tier="weak_content_only",
    )

    class _PCBLLM:
        def complete(self, system, messages, json_schema=None) -> str:
            return (
                '{"qualification": "bachelor", "age": null, "field_of_study": "engineering", '
                '"skills": ["PCB"], "interests": [], "goal": null}'
            )

    service = PersonalizationService(_PCBLLM(), ranker=_StaticRanker([candidate]))

    response = service.handle(
        ChatRequest(
            session_id="test",
            message="أنا خريج هندسة وعندي خبرة عملية ومشاريع في PCB، وعايز أقدم في ايه؟",
            lang="ar",
        )
    )

    assert candidate.name in response.answer
    assert "حالة التسجيل غير مؤكدة" in response.answer
    assert "PCB" in response.answer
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
        matched_prereq_skills=("Cybersecurity",),
        prereq_total_count=1,
        prereq_matched_unit_count=1,
        evidence_tier="full_prereq",
    )

    class _CyberLLM:
        def complete(self, system, messages, json_schema=None) -> str:
            return (
                '{"qualification": "bachelor", "age": null, "field_of_study": "engineering", '
                '"skills": ["Cybersecurity"], "interests": [], "goal": null}'
            )

    service = PersonalizationService(_CyberLLM(), ranker=_StaticRanker([candidate]))

    response = service.handle(
        ChatRequest(
            session_id="test",
            message="أنا خريج هندسة وعندي خبرة عملية ومشاريع في Cybersecurity، وعايز أقدم في ايه؟",
            lang="ar",
        )
    )

    assert "ظاهر كمغلق" in response.answer
    assert "مفتوح" not in response.answer


def test_skills_matching_prerequisites_and_content_outrank_generic_faculty_track():
    hits = [
        _hit(
            status="open",
            scraped_at="2026-12-16",
            score=0.72,
            track_name="Electronics and PCB Design for Industry",
            track_code="E006",
            category="Electronics and Embedded Systems",
            text="### Prerequisites:\n* Basic Electronics\n### Contents:\n* Power Supply Design\n* PCB Layout",
            source_page_url="https://www.nti.sci.eg/dey/pages/modules/5006.html",
        ),
        _hit(
            status="open",
            scraped_at="2026-12-16",
            score=0.60,
            track_name="Cloud Solutions Architect",
            track_code="N005",
            category="Network Infrastructure and Enablers",
            text=(
                "### Prerequisites:\n* Network Fundamentals (CCNA).\n* Linux Foundations.\n"
                "### Contents:\n* AWS Solutions Architect.\n* Docker & Containers & Kubernetes."
            ),
            source_page_url="https://www.nti.sci.eg/dey/pages/modules/5105.html",
        ),
    ]
    profile = Profile(
        qualification="bachelor",
        field_of_study="engineering",
        skills=["CCNA", "Linux", "Docker"],
    )

    candidates = candidates_from_hits(hits, profile=profile)

    assert candidates[0].name == "Cloud Solutions Architect"
    assert set(candidates[0].matched_prereq_skills) == {"CCNA", "Linux"}
    assert "Docker" in candidates[0].matched_content_skills
    assert candidates[0].effective_score > candidates[1].effective_score


def test_arabic_skills_match_english_prerequisites_and_content():
    hits = [
        _hit(
            status="open",
            scraped_at="2026-12-16",
            score=0.55,
            track_name="AI in Data Analysis",
            track_code="I020",
            category="Software Engineering",
            text="### Prerequisites:\n* Python programming basics.\n### Contents:\n* Data Analysis, SQL, and Power BI.",
            source_page_url="https://www.nti.sci.eg/dey/pages/modules/5520.html",
        ),
        _hit(
            status="open",
            scraped_at="2026-12-16",
            score=0.68,
            track_name="Electronics and PCB Design for Industry",
            track_code="E006",
            text="### Prerequisites:\n* Circuit design\n### Contents:\n* PCB Layout",
            source_page_url="https://www.nti.sci.eg/dey/pages/modules/5006.html",
        ),
    ]
    profile = Profile(
        qualification="bachelor",
        field_of_study="engineering",
        skills=["بايثون", "تحليل بيانات"],
    )

    candidates = candidates_from_hits(hits, profile=profile)

    assert candidates[0].name == "AI in Data Analysis"
    assert "بايثون" in candidates[0].matched_prereq_skills
    assert "تحليل بيانات" in candidates[0].matched_content_skills


def test_multi_turn_collects_skills_then_recommends_and_handles_beginner():
    hits = [
        _hit(
            status="open",
            scraped_at="2026-12-16",
            score=0.70,
            track_name="Electronics and PCB Design for Industry",
            track_code="E006",
            text="### Prerequisites:\n* Basic Electronics",
            source_page_url="https://www.nti.sci.eg/dey/pages/modules/5006.html",
        ),
        _hit(
            status="open",
            scraped_at="2026-12-16",
            score=0.58,
            track_name="Cloud Solutions Architect",
            track_code="N005",
            text="### Prerequisites:\n* CCNA\n* Linux\n### Contents:\n* Docker & Kubernetes",
            source_page_url="https://www.nti.sci.eg/dey/pages/modules/5105.html",
        ),
    ]

    class DynamicRanker:
        def candidates(self, profile: Profile, message: str) -> list[RecommendationCandidate]:
            return candidates_from_hits(hits, profile=profile)

    service = PersonalizationService(_UnavailableLLM(), ranker=DynamicRanker())

    # Turn 1: faculty only -> asks for skills
    r1, st1 = service.run(
        ChatRequest(session_id="s1", message="أنا خريج هندسة", lang="ar"),
        None,
    )
    assert r1.reply_kind == "clarify"
    assert r1.profile_missing == ["skills"]

    # Turn 2: user provides skills -> Phase 2 asks experience_level before recommending
    r2, st2 = service.run(
        ChatRequest(session_id="s1", message="معايا CCNA و Linux و Docker", lang="ar"),
        st1,
    )
    assert r2.reply_kind == "clarify"
    assert r2.profile_missing == ["experience_level"]

    # Turn 3: user provides practical/project experience -> recommends matching track with explanation
    r3_match, st3_match = service.run(
        ChatRequest(session_id="s1", message="طبقت عملي وعملت مشاريع", lang="ar"),
        st2,
    )
    assert r3_match.reply_kind == "answer"
    assert "Cloud Solutions Architect" in r3_match.answer
    assert "CCNA" in r3_match.answer
    assert st3_match["experience_level"] == "project_work"

    # Beginner path: user says they have no skills -> asks interests first (no premature retrieval)
    r3, st3 = service.run(
        ChatRequest(session_id="s2", message="أنا خريج هندسة", lang="ar"),
        None,
    )
    assert r3.reply_kind == "clarify"
    r4, st4 = service.run(
        ChatRequest(session_id="s2", message="أنا مبتدئ معنديش مهارات", lang="ar"),
        st3,
    )
    assert r4.reply_kind == "clarify"
    assert r4.profile_missing == ["interests"]
    assert st4["no_skills"] is True


def test_skill_extraction_and_word_boundaries():
    extracted = extract_known_skills("I know Java, C++, and Python")
    assert set(extracted) >= {"Java", "C++", "Python"}
    assert "JavaScript" not in extracted

    js_only = extract_known_skills("I know JavaScript and React")
    assert "JavaScript" in js_only
    assert "React" in js_only
    assert "Java" not in js_only


def test_switching_faculty_after_completed_recommendation_resets_old_skills():
    hits = [
        _hit(
            status="open",
            scraped_at="2026-12-16",
            score=0.70,
            track_name="AI in Data Analysis",
            track_code="I020",
            text="### Prerequisites:\n* Python",
            source_page_url="https://www.nti.sci.eg/dey/pages/modules/5520.html",
        ),
        _hit(
            status="open",
            scraped_at="2026-12-16",
            score=0.68,
            track_name="Electronics and PCB Design for Industry",
            track_code="E006",
            text="### Prerequisites:\n* Basic Electronics\n### Contents:\n* PCB Layout",
            source_page_url="https://www.nti.sci.eg/dey/pages/modules/5006.html",
        ),
    ]

    class DynamicRanker:
        def candidates(self, profile: Profile, message: str) -> list[RecommendationCandidate]:
            return candidates_from_hits(hits, profile=profile)

    service = PersonalizationService(_UnavailableLLM(), ranker=DynamicRanker())

    # Turn 1, 2 & 3: CS graduate + Python + project experience -> completes recommendation
    r1, st1 = service.run(ChatRequest(session_id="s-sw", message="خريج حاسبات", lang="ar"), None)
    assert r1.reply_kind == "clarify"
    r2, st2 = service.run(ChatRequest(session_id="s-sw", message="بايثون", lang="ar"), st1)
    assert r2.reply_kind == "clarify"
    assert r2.profile_missing == ["experience_level"]
    r3_done, st3_done = service.run(
        ChatRequest(session_id="s-sw", message="عملت مشاريع عملي", lang="ar"), st2
    )
    assert r3_done.reply_kind == "answer"
    assert "Python" in r3_done.answer
    assert st3_done["asks"] == 0

    # Turn 4: Same session switches faculty ("خريج هندسة") -> preserves confirmed Python per Phase 2
    r4, st4 = service.run(
        ChatRequest(session_id="s-sw", message="اي مناسب اكتر لخريج هندسة يقدم", lang="ar"),
        st3_done,
    )
    assert r4.reply_kind == "answer"
    assert st4["profile"]["field_of_study"] == "engineering"
    assert "Python" in st4["profile"]["skills"]
