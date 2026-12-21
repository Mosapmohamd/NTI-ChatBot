from __future__ import annotations

from app.assistant.personalization import PersonalizationService, RecommendationCandidate
from app.chat.llm_support import LLMError
from app.contract import ChatRequest, Profile
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.spellcheck import correct_typos


class _UnavailableLLM:
    def complete(self, system, messages, json_schema=None):
        raise LLMError("not configured")


class _StaticRanker:
    def __init__(self, candidates: list[RecommendationCandidate]) -> None:
        self._candidates = candidates

    def candidates(self, profile: Profile, message: str) -> list[RecommendationCandidate]:
        return self._candidates


def test_arabic_faculty_and_qualification_typos():
    r1 = correct_typos("خريج من جاسبات")
    assert r1.corrected == "خريج من حاسبات"
    assert r1.changed is True

    r2 = correct_typos("حريج هندصة")
    assert r2.corrected == "خريج هندسة"


def test_arabic_query_and_initiative_typos():
    r1 = correct_typos("ايه سروط التقدييم في كريتفا؟")
    assert "شروط" in r1.corrected
    assert "التقديم" in r1.corrected
    assert "كريتيفا" in r1.corrected

    r2 = correct_typos("ترااكات ابسكيلنح وانترفيوا القبول")
    assert "تراكات" in r2.corrected
    assert "ابسكيلنج" in r2.corrected
    assert "وانترفيو" in r2.corrected


def test_english_domain_and_skill_typos():
    r1 = correct_typos("What are the requriements for HireRaedy?")
    assert r1.corrected == "What are the requirements for HireReady?"

    r2 = correct_typos("I know Pyhton and Cybersecuirty")
    assert r2.corrected == "I know Python and Cybersecurity"


def test_protected_places_words_urls_and_codes_are_never_corrupted():
    for safe in (
        "فين فرع الشروق؟",
        "خروج من البرنامج",
        "How do I cook pasta in France?",
        "Check https://www.nti.sci.eg/dey/modReg4m.php and track I021 or E006",
        "contact test@nti.sci.eg",
    ):
        res = correct_typos(safe)
        assert res.corrected == safe, f"Unexpectedly altered {safe!r} -> {res.corrected!r}"
        assert res.changed is False


def test_personalization_understands_typo_in_faculty_name():
    service = PersonalizationService(_UnavailableLLM(), ranker=_StaticRanker([]))
    resp, state = service.run(
        ChatRequest(session_id="s-typo", message="خريج من جاسبات", lang="ar"),
        None,
    )

    assert resp.reply_kind == "clarify"
    assert resp.profile_missing == ["skills"]
    assert state["profile"]["qualification"] == "bachelor"
    assert state["profile"]["field_of_study"] == "computer_science"


def test_query_processor_resolves_initiative_with_typo():
    qp = QueryProcessor()
    pq = qp.process("ايه سروط التقدييم في كريتفا؟")

    assert pq.original_query == "ايه سروط التقدييم في كريتفا؟"
    assert pq.filters.initiative_id == "dey-creativa"

    pq_tracks = qp.process("عايز اعرف ايه كل تركات الai الموجوده في هاير ريدى")
    assert pq_tracks.intent == "complete_list"
    assert pq_tracks.filters.initiative_id == "dey-hireready"
    assert "tracks" in pq_tracks.expanded_terms
