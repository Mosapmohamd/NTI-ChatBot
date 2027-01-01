"""Regression tests for Interview continuation state lifecycle & Pass-1 latest follow-up context."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage

from app.assistant.complaint import ComplaintContext
from app.assistant.graph import MainAssistantAgent
from app.assistant.session_store import SessionStore
from app.assistant.tools import (
    ToolRegistry,
    make_complaints_tool,
    make_interview_tool,
    make_knowledge_tool,
    make_personalization_tool,
)
from app.contract import ChatRequest, ChatResponse, Citation
from app.interview_bank.db import (
    VALID_CATEGORIES,
    VALID_DIFFICULTIES,
    init_db,
    insert_question,
    sync_catalog_to_db,
)

INIT_ID = "hireready"
TRACK_ID = "hireready-agentic-ai-developer"


def _make_bank(tmp_path: Path) -> Path:
    db = tmp_path / "lifecycle.sqlite"
    init_db(db)
    sync_catalog_to_db(db)
    for cat in VALID_CATEGORIES:
        for diff in VALID_DIFFICULTIES:
            for n in (1, 2):
                insert_question(
                    initiative_id=INIT_ID,
                    track_id=TRACK_ID,
                    question=f"{cat} {diff} Q{n}?",
                    expected_answer=f"{cat} {diff} A{n}.",
                    category=cat,
                    difficulty=diff,
                    status="approved",
                    source_type="ai_generated_agent",
                    db_path=db,
                )
    return db


class _StubPipeline:
    def answer(self, query: str, lang: str) -> ChatResponse:
        return ChatResponse(
            message_id="kb-1",
            answer=f"Official answer for: {query}",
            citations=[Citation(title="HireReady", url="https://www.nti.sci.eg/dey/")],
            refused=False,
            reply_kind="answer",
        )


class _StubPersonalization:
    def run(self, request: ChatRequest, held):
        return (
            ChatResponse(
                message_id="pers-1",
                answer="HireReady AI fits your profile.",
                citations=[],
                refused=False,
                reply_kind="answer",
            ),
            {"profile": {}, "asks": 0},
        )

    def handle(self, request: ChatRequest) -> ChatResponse:
        return self.run(request, None)[0]


class _ScriptedLLM:
    def __init__(self, fn):
        self._fn = fn
        self.system_prompts: list[str] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if messages:
            self.system_prompts.append(str(messages[0].content))
        return self._fn(messages, len(self.system_prompts))


def _build_agent(tmp_path: Path, llm, followup_llm=None, rewrite_llm=None):
    db = _make_bank(tmp_path)
    store = SessionStore(db_path=tmp_path / "sessions.sqlite", ttl_minutes=30)
    reg = ToolRegistry()
    reg.register(make_knowledge_tool(_StubPipeline()))
    reg.register(make_personalization_tool(_StubPersonalization()))
    reg.register(make_complaints_tool(ComplaintContext(programs=[], contact_us_url="https://www.nti.sci.eg/contact_us.html")))
    reg.register(make_interview_tool(db_path=str(db)))
    agent = MainAssistantAgent(
        reg,
        llm,
        session_store=store,
        summary_llm=followup_llm,
        rewrite_llm=rewrite_llm,
    )
    return agent, store


def test_a_and_b_and_c_reported_bug_short_acceptance_and_resume(tmp_path: Path) -> None:
    followup_text = "هل تحب تعرف إزاي تقدر تتقدم على مسار Agentic AI Developer؟"

    def _router(messages, turn_num):
        sys_prompt = str(messages[0].content)
        user_text = str(messages[-1].content)
        if turn_num == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "t1",
                        "name": "interview",
                        "args": {"query": user_text, "lang": "ar", "initiative": "HireReady", "track": "Agentic AI", "action": "practice"},
                    }
                ],
            )
        if turn_num == 2:
            return AIMessage(
                content="",
                tool_calls=[{"id": "t2", "name": "knowledge", "args": {"query": user_text, "lang": "ar"}}],
            )
        if turn_num == 3:
            # Verify Pass 1 sees the latest follow-up and NO stale INTERVIEW IN PROGRESS hint!
            assert f'LATEST FOLLOW-UP OFFERED: "{followup_text}"' in sys_prompt
            assert "INTERVIEW IN PROGRESS" not in sys_prompt
            return AIMessage(
                content="",
                tool_calls=[{"id": "t3", "name": "knowledge", "args": {"query": user_text, "lang": "ar"}}],
            )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "t4",
                    "name": "interview",
                    "args": {"query": user_text, "lang": "ar", "initiative": "HireReady", "track": "Agentic AI", "action": "continue"},
                }
            ],
        )

    def _followup_llm(messages):
        return f"SUGGESTION: {followup_text}"

    llm = _ScriptedLLM(_router)
    agent, store = _build_agent(
        tmp_path,
        llm,
        followup_llm=_followup_llm,
        rewrite_llm=lambda m: "طريقة التقديم على مسار Agentic AI Developer في HireReady",
    )

    # Test A step 1-2: Start Interview Practice (Batch 1)
    s1 = agent.invoke_state(ChatRequest(session_id="bug-1", message="أسئلة انترفيو Agentic AI في HireReady", lang="ar"))
    iv1 = s1["interview"]
    b1_ids = list(iv1["asked_question_ids"])
    assert len(b1_ids) == 6
    assert iv1["awaiting"] == "more_questions"
    assert iv1["awaiting_more_questions"] is True

    # Test A step 3-5: Switch to Knowledge -> clears continuation prompt, preserves ALL history
    s2 = agent.invoke_state(ChatRequest(session_id="bug-1", message="لا، عرفني أكتر عن البرنامج", lang="ar"))
    assert s2["selected_tool"] == "knowledge"
    assert s2["last_followup"] == followup_text
    iv2 = s2["interview"]
    assert iv2["awaiting"] is None
    assert iv2["awaiting_more_questions"] is False
    assert iv2["asked_question_ids"] == b1_ids
    assert iv2["category_usage"] == iv1["category_usage"]
    assert iv2["current_batch_number"] == iv1["current_batch_number"]
    assert iv2["initiative_id"] == iv1["initiative_id"]
    assert iv2["track_id"] == iv1["track_id"]
    assert iv2["last_repeated_category"] == iv1["last_repeated_category"]
    assert iv2["practice_status"] == iv1["practice_status"]

    # Test B: Short "آه" routes to Knowledge (NOT Interview!)
    s3 = agent.invoke_state(ChatRequest(session_id="bug-1", message="آه", lang="ar"))
    assert s3["selected_tool"] == "knowledge"
    assert s3["response"].interview_questions is None
    assert "Official answer for:" in s3["response"].answer

    # Test C: Returning to Interview Practice delivers Batch 2 with 6 NEW unique questions
    s4 = agent.invoke_state(ChatRequest(session_id="bug-1", message="يلا نكمل تدريب الانترفيو", lang="ar"))
    assert s4["selected_tool"] == "interview"
    b2_ids = [q.id for q in s4["response"].interview_questions.questions]
    assert len(b2_ids) == 6
    assert set(b1_ids).isdisjoint(set(b2_ids))
    assert s4["interview"]["current_batch_number"] == 2

    store.close()


def test_d_other_tool_switches_clear_pending_interview_prompt(tmp_path: Path) -> None:
    def _router(messages, turn_num):
        if turn_num in (1, 3, 5):
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": f"iv_{turn_num}", "name": "interview", "args": {"query": "q", "lang": "en", "initiative": "HireReady", "track": "Agentic AI", "action": "practice"}}
                ],
            )
        if turn_num == 2:
            return AIMessage(
                content="",
                tool_calls=[{"id": "p2", "name": "personalization", "args": {"query": "Recommend", "lang": "en"}}],
            )
        if turn_num == 4:
            return AIMessage(
                content="",
                tool_calls=[{"id": "c4", "name": "complaints", "args": {"query": "I have a problem", "lang": "en"}}],
            )
        return AIMessage(content="[GREETING] You're welcome!")

    agent, store = _build_agent(tmp_path, _ScriptedLLM(_router))

    # Start -> switch to personalization
    s1 = agent.invoke_state(ChatRequest(session_id="sw-1", message="Agentic AI HireReady", lang="en"))
    b1_ids = list(s1["interview"]["asked_question_ids"])
    s2 = agent.invoke_state(ChatRequest(session_id="sw-1", message="Recommend a track", lang="en"))
    assert s2["interview"]["awaiting"] is None
    assert s2["interview"]["awaiting_more_questions"] is False
    assert s2["interview"]["asked_question_ids"] == b1_ids

    # Resume -> switch to complaints
    s3 = agent.invoke_state(ChatRequest(session_id="sw-1", message="Continue interview", lang="en"))
    b12_ids = list(s3["interview"]["asked_question_ids"])
    s4 = agent.invoke_state(ChatRequest(session_id="sw-1", message="I have a complaint", lang="en"))
    assert s4["interview"]["awaiting"] is None
    assert s4["interview"]["awaiting_more_questions"] is False
    assert s4["interview"]["asked_question_ids"] == b12_ids

    # Resume -> standalone greeting
    s5 = agent.invoke_state(ChatRequest(session_id="sw-1", message="Continue interview", lang="en"))
    b123_ids = list(s5["interview"]["asked_question_ids"])
    s6 = agent.invoke_state(ChatRequest(session_id="sw-1", message="Thanks!", lang="en"))
    assert s6["interview"]["awaiting"] is None
    assert s6["interview"]["awaiting_more_questions"] is False
    assert s6["interview"]["asked_question_ids"] == b123_ids

    store.close()


def test_e_mixed_intent_handles_primary_and_preserves_interview_history(tmp_path: Path) -> None:
    followup_text = "Would you like to know how to apply to Agentic AI Developer?"

    def _router(messages, turn_num):
        if turn_num == 1:
            return AIMessage(
                content="",
                tool_calls=[{"id": "t1", "name": "interview", "args": {"query": "q", "lang": "en", "initiative": "HireReady", "track": "Agentic AI", "action": "practice"}}],
            )
        if turn_num == 2:
            return AIMessage(
                content="",
                tool_calls=[{"id": "t2", "name": "knowledge", "args": {"query": "program details", "lang": "en"}}],
            )
        # Mixed intent: accepts Knowledge follow-up AND asks to resume interview later
        return AIMessage(
            content="",
            tool_calls=[{"id": "t3", "name": "knowledge", "args": {"query": "how to apply to Agentic AI Developer", "lang": "en"}}],
        )

    llm = _ScriptedLLM(_router)
    agent, store = _build_agent(tmp_path, llm, followup_llm=lambda m: f"SUGGESTION: {followup_text}")

    s1 = agent.invoke_state(ChatRequest(session_id="mix-1", message="Agentic AI HireReady", lang="en"))
    b1_ids = list(s1["interview"]["asked_question_ids"])
    s2 = agent.invoke_state(ChatRequest(session_id="mix-1", message="Tell me about the program", lang="en"))
    assert s2["last_followup"] == followup_text

    s3 = agent.invoke_state(
        ChatRequest(session_id="mix-1", message="Yes tell me how to apply, and let's continue interview questions after", lang="en")
    )
    assert s3["selected_tool"] == "knowledge"
    assert "Official answer for:" in s3["response"].answer
    # Primary intent handled AND interview history preserved cleanly for immediate resume
    assert s3["interview"]["asked_question_ids"] == b1_ids
    assert s3["interview"]["awaiting"] is None
    assert s3["interview"]["awaiting_more_questions"] is False

    store.close()
