"""Focused tests for Interactive Interview Practice with balanced 6-question batches
and LLM-driven (non-deterministic) continuation intent handling.

All tests run strictly against isolated temporary SQLite databases (never touching production data).
Covers:
- Balanced 6-question selection (2 Beginner, 2 Intermediate, 2 Advanced; all 5 categories).
- Dynamic repeated-category balancing across consecutive batches.
- Strict track scoping and pending/rejected exclusion.
- Full 30-question exhaustion across 5 batches with zero duplicates and varied follow-up prompts.
- Session persistence across turns via SessionStore, independent session isolation,
  track switching resets, and explicit new-session resets.
- Normal Agent/ToolNode routing for agreement (EN/AR/Egyptian AR), refusal, ambiguous
  clarification, unrelated questions (preserving state), and new-session reset.
- Fewer than 6 remaining and zero approved questions.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, SystemMessage

from app.assistant import graph as graph_module
from app.assistant import interview_tool as iv_module
from app.assistant.graph import ASSISTANT_SYSTEM_PROMPT, MainAssistantAgent
from app.assistant.interview_tool import (
    COMPLETION_MSG_AR,
    COMPLETION_MSG_EN,
    CONTINUATION_PROMPTS_AR,
    CONTINUATION_PROMPTS_EN,
    run_interview_turn,
)
from app.assistant.session_store import SessionStore
from app.assistant.tools import ToolRegistry, make_interview_tool, make_knowledge_tool
from app.contract import ChatRequest, ChatResponse
from app.interview_bank.db import (
    VALID_CATEGORIES,
    VALID_DIFFICULTIES,
    init_db,
    insert_question,
    sync_catalog_to_db,
)

TRACK_A = "hireready-agentic-ai-developer"
INIT_A = "hireready"
TRACK_B = "creativa-machine-learning-for-data-analysis"
INIT_B = "creativa"


def _build_temp_bank(
    tmp_path: Path,
    *,
    per_cell: int = 2,
    extra_tracks: bool = True,
    add_pending_and_rejected: bool = True,
) -> Path:
    """Create an isolated SQLite DB with real catalog entries and controlled approved questions.

    With ``per_cell=2``: 5 categories × 3 difficulties × 2 = 30 approved questions per track.
    """
    db = tmp_path / "batch_test.sqlite"
    init_db(db)
    sync_catalog_to_db(db)

    tracks = [(INIT_A, TRACK_A)]
    if extra_tracks:
        tracks.append((INIT_B, TRACK_B))

    for init_id, track_id in tracks:
        for cat in VALID_CATEGORIES:
            for diff in VALID_DIFFICULTIES:
                for n in range(1, per_cell + 1):
                    insert_question(
                        initiative_id=init_id,
                        track_id=track_id,
                        question=f"[{track_id}] {cat} {diff} question #{n}?",
                        expected_answer=f"Expected answer for {cat} {diff} #{n}.",
                        category=cat,
                        difficulty=diff,
                        topic=f"{cat} Topic",
                        language="en",
                        status="approved",
                        source_type="ai_generated_agent",
                        db_path=db,
                    )

    if add_pending_and_rejected:
        insert_question(
            initiative_id=INIT_A,
            track_id=TRACK_A,
            question="PENDING question that must NEVER appear?",
            expected_answer="Hidden pending answer.",
            category="Technical",
            difficulty="Beginner",
            status="pending",
            source_type="ai_generated_agent",
            db_path=db,
        )
        insert_question(
            initiative_id=INIT_A,
            track_id=TRACK_A,
            question="REJECTED question that must NEVER appear?",
            expected_answer="Hidden rejected answer.",
            category="Technical",
            difficulty="Intermediate",
            status="rejected",
            source_type="ai_generated_agent",
            db_path=db,
        )
    return db


class _StubLLM:
    """Minimal ToolCallingLLM stub capturing system prompts & verifying every turn reaches the Agent."""

    def __init__(self, tool_call_fn):
        self._tool_call_fn = tool_call_fn
        self.calls = 0
        self.seen_system_prompts: list[str] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        if messages:
            combined_system = "\n\n".join(
                str(m.content) for m in messages if isinstance(m, SystemMessage)
            )
            self.seen_system_prompts.append(combined_system)
        return self._tool_call_fn(messages, self.calls)


class _StubPipeline:
    def answer(self, query: str, lang: str) -> ChatResponse:
        return ChatResponse(
            message_id="kb-1",
            answer=f"KB answer for: {query}",
            citations=[],
            refused=False,
            reply_kind="answer",
        )


def test_no_deterministic_intent_classifier_remains() -> None:
    """Ensure deterministic keyword/phrase intent classification was fully removed."""
    for removed in (
        "classify_continuation_intent",
        "is_explicit_new_session",
        "_AGREE_PHRASES",
        "_DECLINE_PHRASES",
        "_AMBIGUOUS_PHRASES",
        "_NEW_SESSION_PHRASES",
        "_NEW_SESSION_RE",
    ):
        assert not hasattr(iv_module, removed), f"{removed} should be removed from interview_tool"
    assert not hasattr(graph_module, "classify_continuation_intent")

    # System prompt must include Interactive Interview Practice instructions.
    assert "Interactive Interview Practice" in ASSISTANT_SYSTEM_PROMPT
    assert 'action="continue"' in ASSISTANT_SYSTEM_PROMPT
    assert 'action="stop"' in ASSISTANT_SYSTEM_PROMPT
    assert 'action="clarify"' in ASSISTANT_SYSTEM_PROMPT
    assert 'action="new_session"' in ASSISTANT_SYSTEM_PROMPT


def test_initial_batch_distribution_and_status_filtering(tmp_path: Path) -> None:
    db = _build_temp_bank(tmp_path)
    resp, state = run_interview_turn(
        ChatRequest(session_id="b1", message="Practice interview questions for Agentic AI in HireReady", lang="en"),
        db_path=db,
        rng=random.Random(42),
    )

    assert resp.reply_kind == "answer"
    assert resp.interview_questions is not None
    qs = resp.interview_questions.questions
    assert len(qs) == 6
    assert resp.interview_questions.total_questions == 6

    diffs = Counter(q.difficulty for q in qs)
    assert diffs == {"Beginner": 2, "Intermediate": 2, "Advanced": 2}

    cats = Counter(q.category for q in qs)
    assert set(cats.keys()) == set(VALID_CATEGORIES)
    assert sorted(cats.values()) == [1, 1, 1, 1, 2]

    for diff in VALID_DIFFICULTIES:
        diff_cats = [q.category for q in qs if q.difficulty == diff]
        assert len(set(diff_cats)) == 2, f"Duplicate category within {diff}: {diff_cats}"

    for q in qs:
        assert TRACK_A in q.question
        assert "PENDING" not in q.question
        assert "REJECTED" not in q.question

    assert resp.answer in CONTINUATION_PROMPTS_EN
    assert state is not None
    assert state["awaiting_more_questions"] is True
    assert state["awaiting"] == "more_questions"
    assert state["practice_status"] == "in_progress"
    assert state["current_batch_number"] == 1
    assert len(state["asked_question_ids"]) == 6
    assert len(set(state["asked_question_ids"])) == 6


def test_full_30_question_exhaustion_zero_duplicates_and_varied_prompts(tmp_path: Path) -> None:
    db = _build_temp_bank(tmp_path)
    rng = random.Random(7)

    seen_ids: list[int] = []
    repeated_cats: list[str] = []
    followups_seen: list[str] = []
    state = None

    r, state = run_interview_turn(
        ChatRequest(session_id="exh", message="عايز أسئلة انترفيو في Agentic AI في HireReady", lang="ar"),
        held=state,
        db_path=db,
        rng=rng,
    )
    for batch_idx in range(1, 6):
        assert r.interview_questions is not None
        qs = r.interview_questions.questions
        assert len(qs) == 6
        assert Counter(q.difficulty for q in qs) == {"Beginner": 2, "Intermediate": 2, "Advanced": 2}
        cat_counts = Counter(q.category for q in qs)
        assert set(cat_counts.keys()) == set(VALID_CATEGORIES)
        rep = [c for c, n in cat_counts.items() if n == 2]
        assert len(rep) == 1
        repeated_cats.append(rep[0])

        batch_ids = [q.id for q in qs]
        assert len(set(batch_ids).intersection(seen_ids)) == 0
        seen_ids.extend(batch_ids)
        assert state is not None and state["current_batch_number"] == batch_idx

        if batch_idx < 5:
            assert state["awaiting_more_questions"] is True
            assert state["practice_status"] == "in_progress"
            assert r.answer in CONTINUATION_PROMPTS_AR
            followups_seen.append(r.answer)
            r, state = run_interview_turn(
                ChatRequest(session_id="exh", message="أيوه كمل", lang="ar"),
                action="continue",
                held=state,
                db_path=db,
                rng=rng,
            )
        else:
            assert state["awaiting_more_questions"] is False
            assert state["practice_status"] == "completed"
            assert COMPLETION_MSG_AR in r.answer
            assert r.answer not in CONTINUATION_PROMPTS_AR

    # Varied conversational follow-ups (not repeating the exact same prompt every round)
    assert len(set(followups_seen)) == 4
    assert len(seen_ids) == 30
    assert len(set(seen_ids)) == 30
    assert state["category_usage"] == {c: 6 for c in VALID_CATEGORIES}
    assert set(repeated_cats) == set(VALID_CATEGORIES)

    # Asking again on exhausted track never recycles questions
    r_after, state_after = run_interview_turn(
        ChatRequest(session_id="exh", message="عايز أسئلة Agentic AI في HireReady", lang="ar"),
        held=state,
        db_path=db,
        rng=rng,
    )
    assert r_after.interview_questions is None
    assert COMPLETION_MSG_AR in r_after.answer
    assert state_after["practice_status"] == "completed"
    assert len(state_after["asked_question_ids"]) == 30


def test_session_isolation_track_switch_and_explicit_new_session(tmp_path: Path) -> None:
    db = _build_temp_bank(tmp_path)
    rng = random.Random(99)

    r1_s1, st_s1 = run_interview_turn(
        ChatRequest(session_id="s1", message="Interview questions for Agentic AI in HireReady", lang="en"),
        db_path=db,
        rng=rng,
    )
    _, st_s2 = run_interview_turn(
        ChatRequest(session_id="s2", message="Interview questions for Agentic AI in HireReady", lang="en"),
        db_path=db,
        rng=rng,
    )
    r2_s1, st_s1 = run_interview_turn(
        ChatRequest(session_id="s1", message="Yes, give me more", lang="en"),
        action="continue",
        held=st_s1,
        db_path=db,
        rng=rng,
    )
    assert len(st_s1["asked_question_ids"]) == 12
    assert len(st_s2["asked_question_ids"]) == 6
    assert set(q.id for q in r1_s1.interview_questions.questions).isdisjoint(
        {q.id for q in r2_s1.interview_questions.questions}
    )

    # Changing tracks MUST reset old track history
    r_switch, st_switch = run_interview_turn(
        ChatRequest(session_id="s1", message="Machine Learning for Data Analysis in Creativa", lang="en"),
        held=st_s1,
        initiative_hint="Creativa",
        track_hint="Machine Learning for Data Analysis",
        db_path=db,
        rng=rng,
    )
    assert r_switch.interview_questions is not None
    assert r_switch.interview_questions.track_id == TRACK_B
    assert len(st_switch["asked_question_ids"]) == 6
    assert st_switch["current_batch_number"] == 1
    assert set(st_switch["asked_question_ids"]).isdisjoint(set(st_s1["asked_question_ids"]))

    # Explicit new_session resets history back to Batch 1
    r_new, st_new = run_interview_turn(
        ChatRequest(session_id="s1", message="Start a new session", lang="en"),
        action="new_session",
        held=st_s1,
        db_path=db,
        rng=rng,
    )
    assert r_new.interview_questions is not None
    assert r_new.interview_questions.track_id == TRACK_A
    assert len(st_new["asked_question_ids"]) == 6
    assert st_new["current_batch_number"] == 1
    assert st_new["practice_status"] == "in_progress"


def test_fewer_than_six_and_zero_approved_questions(tmp_path: Path) -> None:
    db_small = tmp_path / "small.sqlite"
    init_db(db_small)
    sync_catalog_to_db(db_small)
    for i, (cat, diff) in enumerate(
        [("Fundamentals", "Beginner"), ("Technical", "Intermediate"), ("Practical", "Advanced"), ("HR & Behavioral", "Beginner")],
        start=1,
    ):
        insert_question(
            initiative_id=INIT_A,
            track_id=TRACK_A,
            question=f"Small Q{i}?",
            expected_answer=f"Small A{i}",
            category=cat,
            difficulty=diff,
            status="approved",
            source_type="ai_generated_agent",
            db_path=db_small,
        )
    r_small, st_small = run_interview_turn(
        ChatRequest(session_id="sm", message="Agentic AI in HireReady", lang="en"),
        db_path=db_small,
    )
    assert r_small.interview_questions is not None
    assert len(r_small.interview_questions.questions) == 4
    assert "4" in r_small.answer
    assert COMPLETION_MSG_EN in r_small.answer
    assert st_small["awaiting_more_questions"] is False
    assert st_small["practice_status"] == "completed"

    db_empty = tmp_path / "empty.sqlite"
    init_db(db_empty)
    sync_catalog_to_db(db_empty)
    insert_question(
        initiative_id=INIT_A,
        track_id=TRACK_A,
        question="Pending only?",
        expected_answer="Hidden",
        category="Fundamentals",
        difficulty="Beginner",
        status="pending",
        source_type="ai_generated_agent",
        db_path=db_empty,
    )
    r_empty, st_empty = run_interview_turn(
        ChatRequest(session_id="em", message="Agentic AI in HireReady", lang="en"),
        db_path=db_empty,
    )
    assert r_empty.reply_kind == "not_found"
    assert r_empty.interview_questions is not None
    assert r_empty.interview_questions.total_questions == 0
    assert st_empty["awaiting_more_questions"] is False


def test_agent_receives_all_continuation_turns_and_routes_via_action(tmp_path: Path) -> None:
    """Integration test: normal Agent LLM receives every reply (no fast-path interception)
    and drives continue / clarify / unrelated / stop / new_session via tool calls.
    """
    db = _build_temp_bank(tmp_path)
    mem_db = tmp_path / "session_mem.sqlite"
    store = SessionStore(db_path=mem_db, ttl_minutes=30)

    def _agent_router(messages, call_num):
        user_text = str(messages[-1].content)
        if call_num == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"c_{call_num}",
                        "name": "interview",
                        "args": {
                            "query": user_text,
                            "lang": "en",
                            "initiative": "HireReady",
                            "track": "Agentic AI",
                            "action": "practice",
                        },
                    }
                ],
            )
        if call_num == 2:
            # Ambiguous response ("okay") -> Agent asks for clarification without advancing batch
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": f"c_{call_num}", "name": "interview", "args": {"query": user_text, "lang": "en", "action": "clarify"}}
                ],
            )
        if call_num == 3:
            # Unrelated question -> Agent calls `knowledge` and preserves pending interview state
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": f"c_{call_num}", "name": "knowledge", "args": {"query": user_text, "lang": "en"}}
                ],
            )
        if call_num == 4:
            # Egyptian Arabic agreement ("عايز كمان") -> Agent calls `interview(action="continue")`
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": f"c_{call_num}", "name": "interview", "args": {"query": user_text, "lang": "ar", "action": "continue"}}
                ],
            )
        if call_num == 5:
            # Natural refusal ("خلاص كفاية كده") -> Agent calls `interview(action="stop")`
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": f"c_{call_num}", "name": "interview", "args": {"query": user_text, "lang": "ar", "action": "stop"}}
                ],
            )
        # Explicit restart ("Start over") -> Agent calls `interview(action="new_session")`
        return AIMessage(
            content="",
            tool_calls=[
                {"id": f"c_{call_num}", "name": "interview", "args": {"query": user_text, "lang": "en", "action": "new_session"}}
            ],
        )

    llm = _StubLLM(_agent_router)
    reg = ToolRegistry()
    reg.register(make_knowledge_tool(_StubPipeline()))
    reg.register(make_interview_tool(db_path=str(db)))
    agent = MainAssistantAgent(reg, llm, session_store=store)

    # Turn 1: Batch 1
    s1 = agent.invoke_state(
        ChatRequest(session_id="ag-1", message="Practice interview questions for Agentic AI in HireReady", lang="en")
    )
    assert llm.calls == 1
    b1_ids = [q.id for q in s1["response"].interview_questions.questions]
    assert len(b1_ids) == 6
    assert s1["interview"]["awaiting_more_questions"] is True

    # Turn 2: Ambiguous reply MUST reach the Agent (llm.calls increments!) and preserve state
    s2 = agent.invoke_state(ChatRequest(session_id="ag-1", message="okay", lang="en"))
    assert llm.calls == 2
    assert "INTERVIEW IN PROGRESS" in llm.seen_system_prompts[-1]
    assert "action='continue'" in llm.seen_system_prompts[-1]
    assert s2["response"].reply_kind == "clarify"
    assert s2["response"].interview_questions is None
    assert s2["interview"]["awaiting_more_questions"] is True
    assert s2["interview"]["asked_question_ids"] == b1_ids

    # Turn 3: Unrelated question MUST reach the Agent, route to `knowledge`, clear pending
    # continuation prompt (`awaiting`/`awaiting_more_questions`), and preserve all interview history
    s3 = agent.invoke_state(ChatRequest(session_id="ag-1", message="What are the admission fees for HireReady?", lang="en"))
    assert llm.calls == 3
    assert s3["selected_tool"] == "knowledge"
    assert s3["interview"]["awaiting"] is None
    assert s3["interview"]["awaiting_more_questions"] is False
    assert s3["interview"]["asked_question_ids"] == b1_ids
    assert s3["interview"]["category_usage"] == s2["interview"]["category_usage"]
    assert s3["interview"]["current_batch_number"] == s2["interview"]["current_batch_number"]
    assert s3["interview"]["initiative_id"] == s2["interview"]["initiative_id"]
    assert s3["interview"]["track_id"] == s2["interview"]["track_id"]
    assert s3["interview"]["last_repeated_category"] == s2["interview"]["last_repeated_category"]
    assert s3["interview"]["practice_status"] == s2["interview"]["practice_status"]

    # Turn 4: Natural Egyptian Arabic agreement MUST reach the Agent and return Batch 2 with zero duplicates
    s4 = agent.invoke_state(ChatRequest(session_id="ag-1", message="عايز كمان من فضلك", lang="ar"))
    assert llm.calls == 4
    b2_ids = [q.id for q in s4["response"].interview_questions.questions]
    assert len(b2_ids) == 6
    assert set(b1_ids).isdisjoint(set(b2_ids))
    assert s4["interview"]["current_batch_number"] == 2
    assert s4["response"].answer in CONTINUATION_PROMPTS_AR

    # Turn 5: Natural refusal MUST reach the Agent and stop politely with zero new questions
    s5 = agent.invoke_state(ChatRequest(session_id="ag-1", message="خلاص كفاية كده", lang="ar"))
    assert llm.calls == 5
    assert s5["response"].interview_questions is None
    assert s5["interview"]["awaiting_more_questions"] is False
    assert s5["interview"]["practice_status"] == "stopped"

    # Turn 6: Explicit new session resets history and serves Batch 1 again
    s6 = agent.invoke_state(ChatRequest(session_id="ag-1", message="Start over with a new session", lang="en"))
    assert llm.calls == 6
    assert len(s6["response"].interview_questions.questions) == 6
    assert s6["interview"]["current_batch_number"] == 1
    assert s6["interview"]["practice_status"] == "in_progress"

    store.close()
