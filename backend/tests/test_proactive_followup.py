"""Focused tests for optional proactive follow-up suggestions (ChatResponse.followup)."""

from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage

from app.assistant.graph import (
    MainAssistantAgent,
    _should_add_proactive_followup,
    generate_proactive_followup,
)
from app.assistant.tools import (
    ToolRegistry,
    make_complaints_tool,
    make_interview_tool,
    make_knowledge_tool,
    make_personalization_tool,
)
from app.assistant.complaint import ComplaintContext
from app.contract import ChatRequest, ChatResponse, Citation, ComplaintDraft
from app.interview_bank.db import init_db, insert_question, sync_catalog_to_db


class _StubToolLLM:
    def __init__(self, tool_name: str, args: dict | None = None):
        self._tool_name = tool_name
        self._args = args or {}

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        user_text = str(messages[-1].content)
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": self._tool_name,
                    "args": {"query": user_text, **self._args},
                }
            ],
        )


class _StubPipeline:
    def __init__(self, answer: str, *, refused: bool = False, reply_kind: str = "answer"):
        self._answer = answer
        self._refused = refused
        self._reply_kind = reply_kind

    def answer(self, query: str, lang: str) -> ChatResponse:
        return ChatResponse(
            message_id="kb-1",
            answer=self._answer,
            citations=[Citation(title="Official HireReady", url="https://www.nti.sci.eg/dey/")],
            refused=self._refused,
            reply_kind=self._reply_kind,
        )


class _StubPersonalizationService:
    def run(self, request: ChatRequest, held):
        return (
            ChatResponse(
                message_id="pers-1",
                answer="HireReady AI track matches your engineering background.",
                citations=[Citation(title="HireReady", url="https://www.nti.sci.eg/dey/")],
                refused=False,
                reply_kind="answer",
            ),
            {"profile": {}, "asks": 0},
        )

    def handle(self, request: ChatRequest) -> ChatResponse:
        return self.run(request, None)[0]


def test_eligibility_guards_cover_all_tools_and_states() -> None:
    base = ChatResponse(
        message_id="1",
        answer="HireReady is a 3-month training initiative.",
        citations=[Citation(title="HireReady", url="https://www.nti.sci.eg/dey/")],
        refused=False,
        reply_kind="answer",
    )
    assert _should_add_proactive_followup(selected_tool="knowledge", response=base) is True
    assert _should_add_proactive_followup(selected_tool="personalization", response=base) is True
    assert _should_add_proactive_followup(selected_tool="interview", response=base) is False
    assert _should_add_proactive_followup(selected_tool="complaints", response=base) is False
    assert _should_add_proactive_followup(selected_tool=None, response=base) is False

    assert _should_add_proactive_followup(
        selected_tool="knowledge", response=base.model_copy(update={"refused": True})
    ) is False
    assert _should_add_proactive_followup(
        selected_tool="knowledge", response=base.model_copy(update={"unavailable": True})
    ) is False
    assert _should_add_proactive_followup(
        selected_tool="knowledge", response=base.model_copy(update={"ask_feedback": True})
    ) is False
    assert _should_add_proactive_followup(
        selected_tool="knowledge", response=base.model_copy(update={"reply_kind": "clarify"})
    ) is False
    assert _should_add_proactive_followup(
        selected_tool="knowledge", response=base.model_copy(update={"reply_kind": "not_found"})
    ) is False
    assert _should_add_proactive_followup(
        selected_tool="knowledge", response=base.model_copy(update={"reply_kind": "chat"})
    ) is False
    assert _should_add_proactive_followup(
        selected_tool="knowledge",
        response=base.model_copy(
            update={
                "complaint": ComplaintDraft(
                    to="d4m@nti.sci.eg",
                    subject="Issue",
                    body="Body",
                    source_url="https://www.nti.sci.eg/",
                )
            }
        ),
    ) is False
    assert _should_add_proactive_followup(
        selected_tool="knowledge", response=base.model_copy(update={"answer": "Which track do you prefer?"})
    ) is False
    assert _should_add_proactive_followup(
        selected_tool="knowledge", response=base.model_copy(update={"answer": "تقصد أنهي تراك؟"})
    ) is False


def test_knowledge_and_personalization_preserve_answer_and_populate_followup() -> None:
    captured_prompts: list[str] = []

    def _followup_llm(messages):
        captured_prompts.append(messages[-1]["content"])
        return "SUGGESTION: تحب تعرف شروط القبول في HireReady؟"

    # Knowledge
    reg_kb = ToolRegistry()
    orig_answer = "HireReady is an official NTI initiative for graduates."
    reg_kb.register(make_knowledge_tool(_StubPipeline(orig_answer)))
    agent_kb = MainAssistantAgent(reg_kb, _StubToolLLM("knowledge", {"lang": "ar"}), summary_llm=_followup_llm)
    s_kb = agent_kb.invoke_state(ChatRequest(session_id="fk-1", message="إيه هي مبادرة HireReady؟", lang="ar"))
    resp_kb = s_kb["response"]
    assert resp_kb.answer == orig_answer  # 100% verbatim!
    assert len(resp_kb.citations) == 1
    assert resp_kb.followup == "تحب تعرف شروط القبول في HireReady؟"
    # Verify prompt received final user-facing answer (NOT raw JSON ToolMessage wrapper)
    assert f"assistant_answer: {orig_answer}" in captured_prompts[-1]
    assert '"status": "executed"' not in captured_prompts[-1]
    # Verify mixed/Arabic user wording passed through faithfully
    assert "user_message: إيه هي مبادرة HireReady؟" in captured_prompts[-1]

    # Personalization
    reg_p = ToolRegistry()
    reg_p.register(make_personalization_tool(_StubPersonalizationService()))
    agent_p = MainAssistantAgent(
        reg_p,
        _StubToolLLM("personalization", {"lang": "en"}),
        summary_llm=lambda msgs: "SUGGESTION: Want to try a few practice interview questions for the AI track?",
    )
    s_p = agent_p.invoke_state(ChatRequest(session_id="fp-1", message="Recommend a track for me", lang="en"))
    resp_p = s_p["response"]
    assert resp_p.answer == "HireReady AI track matches your engineering background."
    assert resp_p.followup == "Want to try a few practice interview questions for the AI track?"


def test_interview_and_complaints_never_receive_proactive_followup(tmp_path: Path) -> None:
    db = tmp_path / "iv_test.sqlite"
    init_db(db)
    sync_catalog_to_db(db)
    insert_question(
        initiative_id="hireready",
        track_id="hireready-agentic-ai-developer",
        question="What is an AI agent?",
        expected_answer="An autonomous loop.",
        category="Fundamentals",
        difficulty="Beginner",
        status="approved",
        source_type="ai_generated_agent",
        db_path=db,
    )
    called = []

    def _spy_llm(messages):
        called.append(messages)
        return "Should never be called"

    reg_iv = ToolRegistry()
    reg_iv.register(make_interview_tool(db_path=str(db)))
    agent_iv = MainAssistantAgent(
        reg_iv,
        _StubToolLLM("interview", {"lang": "en", "initiative": "HireReady", "track": "Agentic AI"}),
        summary_llm=_spy_llm,
    )
    s_iv = agent_iv.invoke_state(ChatRequest(session_id="fi-1", message="Agentic AI in HireReady", lang="en"))
    assert s_iv["response"].followup is None
    assert len(called) == 0

    ctx = ComplaintContext(programs=[], contact_us_url="https://www.nti.sci.eg/contact_us.html")
    reg_c = ToolRegistry()
    reg_c.register(make_complaints_tool(ctx))
    agent_c = MainAssistantAgent(
        reg_c,
        _StubToolLLM("complaints", {"lang": "en"}),
        summary_llm=_spy_llm,
    )
    s_c = agent_c.invoke_state(ChatRequest(session_id="fc-1", message="I have a complaint about registration", lang="en"))
    assert s_c["response"].followup is None
    assert len(called) == 0


def test_history_context_passed_none_escape_and_timeout_safety() -> None:
    seen: list[str] = []

    def _capture(messages):
        seen.append(messages[-1]["content"])
        return "NONE"

    res_none = generate_proactive_followup(
        user_message="Tell me about Creativa fees",
        assistant_answer="Creativa training is free.",
        lang="en",
        selected_tool="knowledge",
        followup_llm=_capture,
        recent_messages=[
            {"role": "user", "content": "No thanks, I don't want interview prep."},
            {"role": "assistant", "content": "Got it!"},
        ],
        rolling_summary="User already checked Creativa eligibility.",
        structured_state={"current_program": "Creativa", "current_track": None},
    )
    assert res_none is None
    assert "No thanks, I don't want interview prep." in seen[0]
    assert "User already checked Creativa eligibility." in seen[0]
    assert "current_program=Creativa" in seen[0]

    # Real wall-clock timeout safety (must NOT block waiting for the slow worker thread)
    def _slow(messages):
        time.sleep(2.5)
        return "Too late"

    t0 = time.monotonic()
    timed_out = generate_proactive_followup(
        user_message="What is HireReady?",
        assistant_answer="An NTI program.",
        lang="en",
        selected_tool="knowledge",
        followup_llm=_slow,
        timeout=0.5,
    )
    elapsed = time.monotonic() - t0
    assert timed_out is None
    assert elapsed < 1.2, f"Expected real timeout near 0.5s, blocked for {elapsed:.2f}s"

    # Exception safety
    def _boom(messages):
        raise RuntimeError("provider down")

    assert (
        generate_proactive_followup(
            user_message="What is HireReady?",
            assistant_answer="An NTI program.",
            lang="en",
            selected_tool="knowledge",
            followup_llm=_boom,
        )
        is None
    )


def test_followup_recorded_exactly_once_in_memory_and_summary() -> None:
    followup_q = "Would you like to check HireReady admission requirements?"
    summary_inputs: list[str] = []

    def _dual_llm(messages):
        sys_txt = str(messages[0].get("content", ""))
        if "actionable follow-up question" in sys_txt:
            return f"SUGGESTION: {followup_q}"
        summary_inputs.append(str(messages[-1].get("content", "")))
        return "Summary: user learned about HireReady and was offered requirements."

    reg = ToolRegistry()
    orig_answer = "HireReady is an official NTI initiative."
    reg.register(make_knowledge_tool(_StubPipeline(orig_answer)))
    agent = MainAssistantAgent(
        reg,
        _StubToolLLM("knowledge", {"lang": "en"}),
        summary_llm=_dual_llm,
        recent_messages_limit=2,
        summary_threshold=2,
        summary_timeout=0.5,
    )

    state = agent.invoke_state(ChatRequest(session_id="mem-once", message="What is HireReady?", lang="en"))
    resp = state["response"]
    assert resp.answer == orig_answer
    assert resp.followup == followup_q

    # recent_messages stores the single assistant entry containing answer + followup exactly once
    assistant_msgs = [m["content"] for m in state["recent_messages"] if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].count(orig_answer) == 1
    assert assistant_msgs[0].count(followup_q) == 1

    # Also test overflow into rolling_summary via update_conversation_memory directly
    from app.assistant.memory import update_conversation_memory, empty_structured_memory

    recent2, pending2, summary2, _ = update_conversation_memory(
        recent_messages=state["recent_messages"],
        pending_summary_messages=state["pending_summary_messages"],
        rolling_summary=state["rolling_summary"],
        structured_state=empty_structured_memory(),
        user_message="What about duration?",
        assistant_response="HireReady lasts 3 months.",
        refused=False,
        summary_llm=_dual_llm,
        recent_limit=2,
        summary_threshold=2,
        summary_timeout=0.5,
    )
    assert len(summary_inputs) == 1
    assert summary_inputs[0].count(followup_q) == 1
    assert summary2.startswith("Summary:")
    assert pending2 == []
    assert len([m for m in recent2 if m["role"] == "assistant"]) == 1


def test_concurrency_cap_skips_when_all_three_slots_busy(monkeypatch) -> None:
    import threading
    from app.assistant import graph as g

    # Isolate from the timed-out sleeping worker left by the previous timeout test.
    monkeypatch.setattr(g, "_FOLLOWUP_SEMAPHORE", threading.BoundedSemaphore(3))

    release = threading.Event()
    started = threading.Event()
    all_finished = threading.Event()
    started_count = 0
    finished_count = 0
    lock = threading.Lock()

    def _blocking(messages):
        nonlocal started_count, finished_count
        with lock:
            started_count += 1
            if started_count == 3:
                started.set()
        release.wait(timeout=3.0)
        with lock:
            finished_count += 1
            if finished_count == 3:
                all_finished.set()
        return "Late suggestion"

    # Occupy all 3 semaphore slots with timed-out workers
    threads = []
    for _ in range(3):
        t = threading.Thread(
            target=lambda: g.generate_proactive_followup(
                user_message="What is HireReady?",
                assistant_answer="An NTI program.",
                lang="en",
                selected_tool="knowledge",
                followup_llm=_blocking,
                timeout=0.5,
            )
        )
        t.start()
        threads.append(t)

    assert started.wait(timeout=2.0)

    # 4th call MUST skip immediately with None (slot retained by timed-out workers)
    t0 = time.monotonic()
    skipped = g.generate_proactive_followup(
        user_message="What is Creativa?",
        assistant_answer="Another NTI program.",
        lang="en",
        selected_tool="knowledge",
        followup_llm=lambda m: "Should never run",
        timeout=0.5,
    )
    assert skipped is None
    assert (time.monotonic() - t0) < 0.2

    # Release workers and wait for all 3 inner daemon workers to exit and release slots
    release.set()
    for t in threads:
        t.join(timeout=3.0)
    assert all_finished.wait(timeout=2.0)
    time.sleep(0.05)

    assert (
        g.generate_proactive_followup(
            user_message="What is Creativa?",
            assistant_answer="Another NTI program.",
            lang="en",
            selected_tool="knowledge",
            followup_llm=lambda m: "SUGGESTION: Would you like to see Creativa tracks?",
            timeout=1.0,
        )
        == "Would you like to see Creativa tracks?"
    )


def test_chat_response_backward_compatibility() -> None:
    legacy = ChatResponse(message_id="m1", answer="Hello", citations=[], refused=False)
    assert legacy.followup is None
    dumped = legacy.model_dump(mode="json")
    assert dumped["followup"] is None


def test_long_answer_beyond_1200_chars_is_passed_up_to_limit() -> None:
    captured: list[str] = []

    def _spy(messages):
        captured.append(messages[-1]["content"])
        return "NONE"

    tail_marker = "UNIQUE_TRACK_DETAILS_AFTER_1200_CHARS"
    long_answer = ("A" * 1500) + " " + tail_marker + (" B" * 1200)
    assert len(long_answer) > 3500
    res = generate_proactive_followup(
        user_message="Tell me about all three tracks",
        assistant_answer=long_answer,
        lang="en",
        selected_tool="knowledge",
        followup_llm=_spy,
    )
    assert res is None
    assert tail_marker in captured[0]


def test_previous_followup_passed_explicitly_even_when_prior_answer_exceeds_280_chars() -> None:
    captured: list[str] = []

    def _spy(messages):
        captured.append(messages[-1]["content"])
        return "NONE"

    prior_offer = "تحب تعرف شروط القبول في HireReady؟"
    long_prev_assistant = ("ت" * 500) + "\n\n" + prior_offer
    res = generate_proactive_followup(
        user_message="تمام شكراً، طب إيه المدة؟",
        assistant_answer="المدة 4 شهور.",
        lang="ar",
        selected_tool="knowledge",
        followup_llm=_spy,
        recent_messages=[{"role": "assistant", "content": long_prev_assistant}],
        previous_followup=prior_offer,
    )
    assert res is None
    assert f"previous_followup_offered: {prior_offer}" in captured[0]


def test_generic_closing_and_malformed_output_rejected_and_not_saved_as_last_followup() -> None:
    for bad_output in (
        "لو حابة تعرفي أي حاجة تانية أنا معاكي.",
        "SUGGESTION: لو حابة تعرفي أي حاجة تانية أنا معاكي.",
        "Is there anything else I can help you with?",
        "Random text without prefix?",
        "SUGGESTION: ",
        "NONE",
    ):
        reg = ToolRegistry()
        orig = "HireReady is a 4-month training program."
        reg.register(make_knowledge_tool(_StubPipeline(orig)))
        agent = MainAssistantAgent(
            reg,
            _StubToolLLM("knowledge", {"lang": "ar"}),
            summary_llm=lambda _msgs, out=bad_output: out,
        )
        state = agent.invoke_state(
            ChatRequest(session_id="close-reject", message="إيه هي مدة HireReady؟", lang="ar")
        )
        resp = state["response"]
        assert resp.answer == orig
        assert resp.followup is None
        assert state["last_followup"] is None
        # Ensure nothing extra was appended to stored assistant message
        assistant_msgs = [m["content"] for m in state["recent_messages"] if m["role"] == "assistant"]
        assert assistant_msgs == [orig]


def test_actionable_suggestion_saved_and_passed_on_mixed_language_turn() -> None:
    captured: list[str] = []

    def _followup(messages):
        captured.append(messages[-1]["content"])
        return "SUGGESTION: تحب أقارن بين AI For Business وDataOps Engineering؟"

    reg = ToolRegistry()
    orig = "Both tracks are available in NTI."
    reg.register(make_knowledge_tool(_StubPipeline(orig)))
    agent = MainAssistantAgent(
        reg,
        _StubToolLLM("knowledge", {"lang": "ar"}),
        summary_llm=_followup,
    )
    state = agent.invoke_state(
        ChatRequest(
            session_id="mixed-1",
            message="قولي details عن الـ tracks المتاحة",
            lang="ar",
        )
    )
    assert "user_message: قولي details عن الـ tracks المتاحة" in captured[0]
    assert "lang: ar" in captured[0]
    assert state["response"].followup == "تحب أقارن بين AI For Business وDataOps Engineering؟"
    assert state["last_followup"] == "تحب أقارن بين AI For Business وDataOps Engineering؟"


def test_declarative_and_question_suggestions_accepted_while_closings_rejected() -> None:
    decl = "لو حابب تعرف أكتر عن شروط HireReady، قولّي."
    assert (
        generate_proactive_followup(
            user_message="كلمني عن HireReady",
            assistant_answer="HireReady is a 4-month training program.",
            lang="ar",
            selected_tool="knowledge",
            followup_llm=lambda _m: f"SUGGESTION: {decl}",
        )
        == decl
    )
    q_ar = "تحب تعرف شروط القبول في HireReady؟"
    assert (
        generate_proactive_followup(
            user_message="كلمني عن HireReady",
            assistant_answer="HireReady is a 4-month training program.",
            lang="ar",
            selected_tool="knowledge",
            followup_llm=lambda _m: f"SUGGESTION: {q_ar}",
        )
        == q_ar
    )
    for rejected in (
        "SUGGESTION: لو حابة تعرفي أي حاجة تانية أنا معاكي.",
        "SUGGESTION: Is there anything else I can help you with?",
        "Random unprefixed text.",
        "NONE",
    ):
        assert (
            generate_proactive_followup(
                user_message="كلمني عن HireReady",
                assistant_answer="HireReady is a 4-month training program.",
                lang="ar",
                selected_tool="knowledge",
                followup_llm=lambda _m, out=rejected: out,
            )
            is None
        )
