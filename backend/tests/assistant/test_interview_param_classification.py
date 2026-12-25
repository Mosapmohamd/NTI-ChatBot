"""Regression tests for catalog-driven Program vs Track parameter classification
in the Interview Tool (`backend/app/assistant/interview.py`).
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.assistant.interview import extract_interview_params
from app.assistant.memory import (
    empty_structured_memory,
    rewrite_contextual_query,
    update_structured_state,
)
from app.interview_search.query_builder import resolve_program as interview_resolve_program


def test_main_reported_issue_agentic_ai_reclassified_using_hireready_memory() -> None:
    prog, track, itype = extract_interview_params(
        "agentic ai",
        program_name="agentic ai",
        track_name=None,
        structured_state={"current_program": "HireReady", "current_track": None},
    )
    assert prog == "NTI HireReady"
    assert track == "Agentic AI Developer"
    assert itype is None


def test_other_recognized_tracks_from_different_programs_reclassified() -> None:
    # Creativa + UI/UX Design
    prog1, track1, _ = extract_interview_params(
        "UI/UX Design",
        program_name="UI/UX Design",
        track_name=None,
        structured_state={"current_program": "Creativa", "current_track": None},
    )
    assert prog1 == "NTI Creativa"
    assert track1 == "UI/UX Design"

    # Upskilling + NLP
    prog2, track2, _ = extract_interview_params(
        "NLP",
        program_name="NLP",
        track_name=None,
        structured_state={"current_program": "Upskilling", "current_track": None},
    )
    assert prog2 == "NTI Upskilling"
    assert track2 == "Natural Language Processing (NLP)"

    # HireReady + AIOps
    prog3, track3, _ = extract_interview_params(
        "AIOps",
        program_name="AIOps",
        track_name=None,
        structured_state={"current_program": "HireReady", "current_track": None},
    )
    assert prog3 == "NTI HireReady"
    assert track3 == "AIOps Engineer"


def test_explicit_program_takes_priority_over_session_memory() -> None:
    prog, track, _ = extract_interview_params(
        "Creativa",
        program_name="Creativa",
        track_name=None,
        structured_state={"current_program": "HireReady", "current_track": "Agentic AI Developer"},
    )
    assert prog == "Creativa"
    # Stale HireReady track must NOT leak into explicit Creativa switch
    assert track is None


def test_valid_program_and_track_preserved_and_existing_track_not_overwritten() -> None:
    prog, track, _ = extract_interview_params(
        "agentic ai in hireready",
        program_name="HireReady",
        track_name="Agentic AI Developer",
        structured_state={"current_program": "Creativa"},
    )
    assert prog == "HireReady"
    assert track == "Agentic AI Developer"

    # If a valid track_name was already supplied, misclassified program_name must NOT overwrite it
    prog2, track2, _ = extract_interview_params(
        "AIOps Engineer",
        program_name="agentic ai",
        track_name="AIOps Engineer",
        structured_state={"current_program": "HireReady"},
    )
    assert prog2 == "NTI HireReady"
    assert track2 == "AIOps Engineer"


def test_unknown_program_not_silently_reclassified_or_substituted_with_memory() -> None:
    prog, track, _ = extract_interview_params(
        "Google",
        program_name="Google",
        track_name=None,
        structured_state={"current_program": "HireReady", "current_track": None},
    )
    assert prog == "Google"
    assert track is None
    res = interview_resolve_program(prog)
    assert not res.ok
    assert res.resolution_status == "unsupported_program"


def test_no_current_program_resolves_only_single_owner_track_and_clarifies_multi_owner() -> None:
    # Agentic AI Developer is uniquely owned by HireReady in chunks.jsonl
    prog_unique, track_unique, _ = extract_interview_params(
        "agentic ai",
        program_name="agentic ai",
        track_name=None,
        structured_state={},
    )
    assert prog_unique == "NTI HireReady"
    assert track_unique == "Agentic AI Developer"

    # UI/UX Design belongs to BOTH Creativa and Summer Training -> must NOT guess!
    prog_shared1, track_shared1, _ = extract_interview_params(
        "UI/UX Design",
        program_name="UI/UX Design",
        track_name=None,
        structured_state={},
    )
    assert prog_shared1 is None
    assert track_shared1 == "UI/UX Design"

    # Natural Language Processing (NLP) belongs to BOTH Upskilling and Summer Training -> must NOT guess!
    prog_shared2, track_shared2, _ = extract_interview_params(
        "Natural Language Processing (NLP)",
        program_name="Natural Language Processing (NLP)",
        track_name=None,
        structured_state={},
    )
    assert prog_shared2 is None
    assert track_shared2 == "Natural Language Processing (NLP)"


def test_memory_safety_independent_cross_program_and_switches() -> None:
    state = empty_structured_memory()
    state = update_structured_state(state, "هاير ريدى")
    assert state["current_program"] == "HireReady"

    # Follow-up retains HireReady
    def fake_followup_llm(_msgs: list[dict[str, str]]) -> str:
        return "REWRITE: إيه التراكات المتاحة في HireReady؟"

    rw_follow = rewrite_contextual_query(
        "إيه التراكات المتاحة؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "هاير ريدى"}],
        rewrite_llm=fake_followup_llm,
    )
    assert rw_follow.was_rewritten and "HireReady" in rw_follow.query

    # Independent question does NOT inherit HireReady
    rw_indep = rewrite_contextual_query(
        "إيه الفرق بين SQL و NoSQL؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "هاير ريدى"}],
        rewrite_llm=lambda _m: "INDEPENDENT",
    )
    assert not rw_indep.was_rewritten
    assert "HireReady" not in rw_indep.query

    # Cross-program question does NOT inherit HireReady
    rw_cross = rewrite_contextual_query(
        "هل تراك NLP موجود في أي منحة من منح المعهد؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "هاير ريدى"}],
        rewrite_llm=lambda _m: "INDEPENDENT",
    )
    assert "HireReady" not in rw_cross.query

    # Explicit program switch updates active program & clears stale track
    state = update_structured_state(state, "agentic ai")
    assert state["current_track"] == "Agentic AI Developer"
    state = update_structured_state(state, "كرياتيفا")
    assert state["current_program"] == "Creativa"
    assert state["current_track"] is None
