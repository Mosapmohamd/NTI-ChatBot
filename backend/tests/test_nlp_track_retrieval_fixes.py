"""Regression tests for:
1. Retriever `_apply_intent_preference()` preserving query-matching track chunks during `broad_discovery`.
2. Session memory cross-program rewrite rules and official parenthetical track acronym matching.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.assistant.memory import (
    _REWRITE_SYSTEM_PROMPT,
    _match_track,
    empty_structured_memory,
    rewrite_contextual_query,
    update_structured_state,
)
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.retriever import RetrievalHit, _apply_intent_preference


def _make_hit(
    *,
    chunk_id: str,
    initiative_id: str,
    initiative: str,
    section_type: str,
    record_type: str,
    track_name: str | None = None,
    score: float = 0.55,
    dense_score: float = 0.55,
) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        text=f"{initiative} {track_name or ''}",
        title=track_name or initiative,
        url=f"https://www.nti.sci.eg/{initiative_id}",
        initiative_id=initiative_id,
        initiative=initiative,
        section_type=section_type,
        record_type=record_type,
        track_name=track_name,
        score=score,
        dense_score=dense_score,
        retrieval_method="hybrid",
    )


def _sample_broad_candidates() -> list[RetrievalHit]:
    return [
        _make_hit(
            chunk_id="ov-progig",
            initiative_id="nti-progig",
            initiative="NTI ProGIG",
            section_type="overview",
            record_type="initiative",
            score=0.52,
        ),
        _make_hit(
            chunk_id="ov-about",
            initiative_id="nti-about",
            initiative="NTI About",
            section_type="overview",
            record_type="initiative",
            score=0.51,
        ),
        _make_hit(
            chunk_id="cat-upskilling",
            initiative_id="dey-upskilling-evening",
            initiative="Digital Egypt Youth (DEY) – Upskilling Programs",
            section_type="category",
            record_type="category",
            score=0.49,
        ),
        _make_hit(
            chunk_id="trk-nlp-summer",
            initiative_id="nti-summer-training",
            initiative="NTI Summer Training / Internship Program",
            section_type="course",
            record_type="track",
            track_name="Natural Language Processing (NLP)",
            score=0.62,
        ),
        _make_hit(
            chunk_id="trk-nlp-upskilling",
            initiative_id="dey-upskilling-evening",
            initiative="Digital Egypt Youth (DEY) – Upskilling Programs",
            section_type="course",
            record_type="track",
            track_name="Natural Language Processing (NLP)",
            score=0.56,
        ),
        _make_hit(
            chunk_id="trk-cyber-hire",
            initiative_id="dey-hireready",
            initiative="Digital Egypt Youth (DEY) – HireReady",
            section_type="course",
            record_type="track",
            track_name="Cybersecurity Operations Engineer",
            score=0.54,
        ),
        _make_hit(
            chunk_id="trk-testing-hire",
            initiative_id="dey-hireready",
            initiative="Digital Egypt Youth (DEY) – HireReady",
            section_type="course",
            record_type="track",
            track_name="Software Testing Engineer",
            score=0.50,
        ),
    ]


# ---- 1. Retriever Regression Tests ----

def test_broad_discovery_preserves_nlp_track_chunks() -> None:
    qp = QueryProcessor()
    pq = qp.process("هل تراك NLP موجود في منح NTI؟")
    assert pq.intent == "broad_discovery"
    ranked = _apply_intent_preference(_sample_broad_candidates(), pq)
    top2_ids = [h.chunk_id for h in ranked[:2]]
    assert set(top2_ids) == {"trk-nlp-summer", "trk-nlp-upskilling"}


def test_broad_discovery_preserves_other_exact_track_name() -> None:
    qp = QueryProcessor()
    pq = qp.process("هل تراك Cybersecurity موجود في برامج المعهد؟")
    assert pq.intent == "broad_discovery"
    ranked = _apply_intent_preference(_sample_broad_candidates(), pq)
    assert ranked[0].chunk_id == "trk-cyber-hire"


def test_general_scholarship_discovery_remains_overview_first() -> None:
    qp = QueryProcessor()
    pq = qp.process("إيه هي منح وبرامج المعهد؟")
    assert pq.intent == "broad_discovery"
    ranked = _apply_intent_preference(_sample_broad_candidates(), pq)
    assert ranked[0].section_type == "overview"
    assert ranked[1].section_type == "overview"
    # Course tracks stay demoted below overviews & categories
    assert all(h.section_type == "course" for h in ranked[-4:])


def test_non_matching_track_chunks_not_promoted() -> None:
    qp = QueryProcessor()
    pq = qp.process("هل تراك NLP موجود في منح NTI؟")
    ranked = _apply_intent_preference(_sample_broad_candidates(), pq)
    ids = [h.chunk_id for h in ranked]
    assert ids.index("trk-nlp-summer") < ids.index("ov-progig")
    assert ids.index("trk-nlp-upskilling") < ids.index("ov-progig")
    assert ids.index("ov-progig") < ids.index("trk-cyber-hire")
    assert ids.index("ov-progig") < ids.index("trk-testing-hire")


def test_generic_and_short_ambiguous_tokens_do_not_false_match_tracks() -> None:
    qp = QueryProcessor()
    # Contains generic NTI/role/short tokens ("engineer", "program", "in", "NTI") — must NOT promote tracks
    pq = qp.process("what NTI programs and scholarships exist for engineer in Egypt?")
    if pq.intent == "broad_discovery":
        ranked = _apply_intent_preference(_sample_broad_candidates(), pq)
        assert ranked[0].section_type == "overview"
        assert ranked[1].section_type == "overview"


# ---- 2. Memory Regression Tests ----

def test_match_track_captures_official_parenthetical_acronyms() -> None:
    assert _match_track("حد عنده فكرة عن أسئلة مقابلة NTI لتراك NLP؟") == "Natural Language Processing (NLP)"
    assert _match_track("عايز تفاصيل تراك GRC") == "Governance Risk Compliance (GRC)"
    # Unrelated generic text must not false-match
    assert _match_track("إيه هي مقرات المعهد في القاهرة؟") is None


def test_memory_cross_program_nlp_does_not_inject_creativa() -> None:
    state = empty_structured_memory()
    state = update_structured_state(state, "حد عنده فكرة عن أسئلة مقابلة NTI لتراك NLP؟")
    assert state["current_track"] == "Natural Language Processing (NLP)"
    state = update_structured_state(state, "Creativa", refused=True)
    assert state["current_program"] == "Creativa"
    assert state["current_track"] == "Natural Language Processing (NLP)"

    captured_prompts: list[list[dict[str, str]]] = []

    def fake_llm(messages: list[dict[str, str]]) -> str:
        captured_prompts.append(messages)
        # Verify the system prompt explicitly instructs cross-program handling
        assert "NEVER inject or restrict the rewritten query to `current_program`" in messages[0]["content"]
        return "REWRITE: هل تراك Natural Language Processing (NLP) موجود في أي من برامج أو منح المعهد (NTI)؟"

    res = rewrite_contextual_query(
        "التراك nlp ده موجود في منحه من المنح ال بيقدمها المعهد؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[
            {"role": "user", "content": "حد عنده فكرة عن أسئلة مقابلة NTI لتراك NLP؟"},
            {"role": "user", "content": "Creativa"},
        ],
        rewrite_llm=fake_llm,
    )
    assert "creativa" not in res.query.lower()
    assert "nlp" in res.query.lower()
    assert len(captured_prompts) == 1


def test_memory_program_scoped_followup_retains_creativa() -> None:
    state = {
        "current_program": "Creativa",
        "current_track": None,
        "current_topic": "program information",
        "current_location": None,
    }

    def fake_llm(messages: list[dict[str, str]]) -> str:
        assert "Program-scoped follow-up" in messages[0]["content"]
        return "REWRITE: إيه التراكات المتاحة في Creativa؟"

    res = rewrite_contextual_query(
        "إيه التراكات المتاحة؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "كلمني عن Creativa"}],
        rewrite_llm=fake_llm,
    )
    assert res.was_rewritten is True
    assert "Creativa" in res.query


def test_memory_explicit_creativa_scope_retains_creativa() -> None:
    state = {
        "current_program": "Summer Training",
        "current_track": "Natural Language Processing (NLP)",
        "current_topic": "tracks and courses",
        "current_location": None,
    }
    # Explicitly names both NLP and Creativa -> fast-path skips LLM, preserves Creativa verbatim
    called = False

    def fail_if_called(_messages: list[dict[str, str]]) -> str:
        nonlocal called
        called = True
        return "INDEPENDENT"

    res = rewrite_contextual_query(
        "هل NLP موجود في Creativa؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "كلمني عن Summer Training"}],
        rewrite_llm=fail_if_called,
    )
    assert called is False
    assert res.was_rewritten is False
    assert "Creativa" in res.query and "NLP" in res.query


def test_memory_pronoun_cross_program_resolves_nlp_without_creativa() -> None:
    state = {
        "current_program": "Creativa",
        "current_track": "Natural Language Processing (NLP)",
        "current_topic": "admission exam and interview",
        "current_location": None,
    }

    def fake_llm(messages: list[dict[str, str]]) -> str:
        assert "Natural Language Processing (NLP)" in messages[1]["content"]
        return "REWRITE: هل تراك Natural Language Processing (NLP) موجود في أي منحة من منح NTI؟"

    res = rewrite_contextual_query(
        "التراك ده موجود في أي منحة؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "Creativa"}],
        rewrite_llm=fake_llm,
    )
    assert res.was_rewritten is True
    assert "NLP" in res.query
    assert "Creativa" not in res.query


def test_memory_independent_question_remains_independent() -> None:
    state = {
        "current_program": "Creativa",
        "current_track": "Natural Language Processing (NLP)",
        "current_topic": "admission exam and interview",
        "current_location": None,
    }

    def fake_llm(_messages: list[dict[str, str]]) -> str:
        return "INDEPENDENT"

    res = rewrite_contextual_query(
        "إيه الفرق بين SQL و NoSQL؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "Creativa"}],
        rewrite_llm=fake_llm,
    )
    assert res.was_rewritten is False
    assert res.query == "إيه الفرق بين SQL و NoSQL؟"


def test_memory_english_and_mixed_cross_program_prompt_rules() -> None:
    assert "Which NTI programs offer this track?" in _REWRITE_SYSTEM_PROMPT
    assert "Is this track available in any NTI scholarship?" in _REWRITE_SYSTEM_PROMPT
    state = {
        "current_program": "Creativa",
        "current_track": "Natural Language Processing (NLP)",
        "current_topic": "tracks and courses",
        "current_location": None,
    }

    def fake_llm(_messages: list[dict[str, str]]) -> str:
        return "REWRITE: Is the Natural Language Processing (NLP) track available in any NTI scholarship?"

    res = rewrite_contextual_query(
        "Is this track available in any NTI scholarship?",
        lang="en",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "Creativa"}],
        rewrite_llm=fake_llm,
    )
    assert res.was_rewritten is True
    assert "NLP" in res.query
    assert "Creativa" not in res.query
