"""Comprehensive tests for Temporary Per-Session Conversation Memory (LangGraph + SQLite)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import time

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.assistant.graph import MainAssistantAgent, build_main_assistant
from app.assistant.memory import (
    empty_structured_memory,
    rewrite_contextual_query,
    update_conversation_memory,
    update_structured_state,
)
from app.assistant.session_store import (
    SessionExpiredError,
    SessionStore,
    SessionTerminatedError,
)
from app.assistant.tools import build_default_registry
from app.contract import ChatRequest, ChatResponse, Citation
from app.main import create_app


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _StubRagPipeline:
    def __init__(self, answer_fn=None) -> None:
        self.calls: list[tuple[str, str]] = []
        self._answer_fn = answer_fn

    def answer(self, question: str, lang: str) -> ChatResponse:
        self.calls.append((question, lang))
        if self._answer_fn is not None:
            return self._answer_fn(question, lang)
        return ChatResponse(
            message_id=f"rag-{len(self.calls)}",
            answer=f"Grounded answer for: {question}",
            citations=[Citation(title="NTI Official", url="https://www.nti.sci.eg/dey/")],
            refused=False,
        )


class _ScriptedToolLLM:
    """Mock LLM implementing bind_tools() -> invoke() with pre-scripted AIMessages."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.invocations: list[list] = []

    def bind_tools(self, tools):
        parent = self

        class _Bound:
            def invoke(self, messages):
                parent.invocations.append(list(messages))
                if not parent._responses:
                    raise AssertionError("Mock LLM called more times than expected!")
                return parent._responses.pop(0)

        return _Bound()


def _make_store(tmpdir: str, *, ttl_minutes: float = 30.0, clock=None) -> SessionStore:
    db_path = Path(tmpdir) / "test_sessions.sqlite"
    return SessionStore(
        db_path=db_path,
        ttl_minutes=ttl_minutes,
        cleanup_interval_minutes=60.0,
        clock=clock or time.time,
    )


# ---- A. Active Session Persistence ----


def test_active_session_persists_across_turns_and_backend_recreation():
    with tempfile.TemporaryDirectory() as tmp:
        clock = _FakeClock()
        store1 = _make_store(tmp, clock=clock)
        pipe1 = _StubRagPipeline()
        llm1 = _ScriptedToolLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "c1", "name": "knowledge", "args": {"query": "Tell me about DEY"}}],
                )
            ]
        )
        agent1 = build_main_assistant(pipe1, llm=llm1, session_store=store1)
        st1 = agent1.invoke_state(ChatRequest(session_id="sess-A", message="Tell me about DEY", lang="en"))

        assert store1.has_checkpoint("sess-A") is True
        assert st1["structured_state"]["current_program"] == "DEY"
        assert len(st1["recent_messages"]) == 2
        assert len(llm1.invocations) == 1  # Knowledge skipped Pass 2!
        store1.close()

        # Recreate store & agent on the same SQLite DB while session is still active
        store2 = _make_store(tmp, clock=clock)
        pipe2 = _StubRagPipeline()
        llm2 = _ScriptedToolLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "c2", "name": "knowledge", "args": {"query": "What are its requirements?"}}],
                )
            ]
        )
        rewrite_calls: list[list[dict[str, str]]] = []

        def _fake_rewrite(msgs):
            rewrite_calls.append(msgs)
            return "What are the admission requirements for DEY?"

        agent2 = build_main_assistant(pipe2, llm=llm2, session_store=store2, rewrite_llm=_fake_rewrite)
        st2 = agent2.invoke_state(
            ChatRequest(session_id="sess-A", message="What are its requirements?", lang="en")
        )

        # Previous context was restored from SQLite and used to rewrite the follow-up!
        assert len(rewrite_calls) == 1
        assert pipe2.calls == [("What are the admission requirements for DEY?", "en")]
        assert st2["rewritten_query"] == "What are the admission requirements for DEY?"
        # Original user message (not rewritten query) is stored in recent_messages
        assert st2["recent_messages"][-2] == {"role": "user", "content": "What are its requirements?"}
        assert len(st2["recent_messages"]) == 4
        assert len(llm2.invocations) == 1  # Knowledge still skipped Pass 2!

        # A brand-new session starts completely empty
        llm3 = _ScriptedToolLLM([AIMessage(content="[GREETING] Hello! Welcome to NTI.")])
        agent3 = build_main_assistant(pipe2, llm=llm3, session_store=store2)
        st3 = agent3.invoke_state(ChatRequest(session_id="sess-NEW", message="Hello", lang="en"))
        assert len(st3["recent_messages"]) == 2
        assert st3["structured_state"] == empty_structured_memory()
        store2.close()


# ---- B. Session Isolation ----


def test_session_isolation_and_selective_termination():
    with tempfile.TemporaryDirectory() as tmp:
        store = _make_store(tmp)
        pipe = _StubRagPipeline()

        llm_a = _ScriptedToolLLM(
            [AIMessage(content="", tool_calls=[{"id": "ca", "name": "knowledge", "args": {"query": "Tell me about HireReady"}}])]
        )
        llm_b = _ScriptedToolLLM(
            [AIMessage(content="", tool_calls=[{"id": "cb", "name": "knowledge", "args": {"query": "Tell me about Creativa in Mansoura"}}])]
        )

        st_a = build_main_assistant(pipe, llm=llm_a, session_store=store).invoke_state(
            ChatRequest(session_id="sess-A", message="Tell me about HireReady", lang="en")
        )
        st_b = build_main_assistant(pipe, llm=llm_b, session_store=store).invoke_state(
            ChatRequest(session_id="sess-B", message="Tell me about Creativa in Mansoura", lang="en")
        )

        assert st_a["structured_state"]["current_program"] == "HireReady"
        assert st_a["structured_state"]["current_location"] is None
        assert st_b["structured_state"]["current_program"] == "Creativa"
        assert st_b["structured_state"]["current_location"] == "Mansoura"

        # Terminate Session A -> Session A checkpoint deleted, Session B completely unaffected
        res = store.terminate_session("sess-A")
        assert res["status"] == "terminated" and res["existed"] is True
        assert store.has_checkpoint("sess-A") is False
        assert store.has_checkpoint("sess-B") is True

        # Session B continues working with its own memory intact
        llm_b2 = _ScriptedToolLLM([AIMessage(content="[GREETING] You're welcome!")])
        st_b2 = build_main_assistant(pipe, llm=llm_b2, session_store=store).invoke_state(
            ChatRequest(session_id="sess-B", message="Thanks!", lang="en")
        )
        assert st_b2["structured_state"]["current_program"] == "Creativa"
        assert st_b2["structured_state"]["current_location"] == "Mansoura"
        assert len(st_b2["recent_messages"]) == 4
        store.close()


# ---- C. Structured State ----


def test_structured_state_extraction_preservation_and_explicit_correction():
    s0 = empty_structured_memory()
    s1 = update_structured_state(s0, "I am interested in HireReady Agentic AI Developer in Nasr City")
    assert s1["current_program"] == "HireReady"
    assert s1["current_track"] == "Agentic AI Developer"
    assert s1["current_location"] == "Nasr City"

    # Follow-up without program/track/location preserves existing values and updates topic
    s2 = update_structured_state(s1, "What are the admission requirements?")
    assert s2["current_program"] == "HireReady"
    assert s2["current_track"] == "Agentic AI Developer"
    assert s2["current_location"] == "Nasr City"
    assert s2["current_topic"] == "admission requirements"

    # Explicit program correction updates program and clears stale track from previous program
    s3 = update_structured_state(s2, "Actually I want Creativa in Alexandria")
    assert s3["current_program"] == "Creativa"
    assert s3["current_track"] is None
    assert s3["current_location"] == "Alexandria"


# ---- D & E. Recent Messages & Incremental Rolling Summary ----


def test_recent_messages_window_and_incremental_rolling_summary_with_failure_recovery():
    recent: list = []
    pending: list = []
    summary = ""
    structured = empty_structured_memory()
    summary_calls: list[list[dict[str, str]]] = []

    def _mock_summary_llm(msgs):
        summary_calls.append(msgs)
        return f"Summary cycle {len(summary_calls)}: User discussed HireReady and Creativa."

    # Limit recent=4 (2 exchanges), threshold=4 (2 overflow exchanges -> triggers after 4th exchange)
    for i in range(1, 5):
        recent, pending, summary, structured = update_conversation_memory(
            recent_messages=recent,
            pending_summary_messages=pending,
            rolling_summary=summary,
            structured_state=structured,
            user_message=f"User question {i} about HireReady",
            assistant_response=f"Assistant answer {i}",
            summary_llm=_mock_summary_llm,
            recent_limit=4,
            summary_threshold=4,
            summary_max_chars=200,
        )

    assert len(recent) == 4
    assert recent[0]["role"] == "user" and recent[0]["content"] == "User question 3 about HireReady"
    assert recent[-1]["role"] == "assistant" and recent[-1]["content"] == "Assistant answer 4"
    # Summarization triggered exactly once on turn 4 (not on every turn!)
    assert len(summary_calls) == 1
    assert summary == "Summary cycle 1: User discussed HireReady and Creativa."
    assert pending == []

    # Now test failure / empty output / timeout recovery: previous summary AND pending messages MUST be preserved!
    def _failing_llm(msgs):
        raise RuntimeError("Groq 503")

    for i in range(5, 7):
        recent, pending, summary, structured = update_conversation_memory(
            recent_messages=recent,
            pending_summary_messages=pending,
            rolling_summary=summary,
            structured_state=structured,
            user_message=f"User question {i}",
            assistant_response=f"Assistant answer {i}",
            summary_llm=_failing_llm,
            recent_limit=4,
            summary_threshold=4,
        )
    assert summary == "Summary cycle 1: User discussed HireReady and Creativa."
    assert len(pending) == 4  # Not discarded on failure!

    # Empty output also preserves previous summary and pending messages
    recent, pending, summary, structured = update_conversation_memory(
        recent_messages=recent,
        pending_summary_messages=pending,
        rolling_summary=summary,
        structured_state=structured,
        user_message="User question 7",
        assistant_response="Assistant answer 7",
        summary_llm=lambda msgs: "   ",
        recent_limit=4,
        summary_threshold=4,
    )
    assert summary == "Summary cycle 1: User discussed HireReady and Creativa."
    assert len(pending) == 6

    # Timeout also preserves previous summary and pending messages
    def _slow_llm(msgs):
        time.sleep(0.3)
        return "too late"

    recent, pending, summary, structured = update_conversation_memory(
        recent_messages=recent,
        pending_summary_messages=pending,
        rolling_summary=summary,
        structured_state=structured,
        user_message="User question 8",
        assistant_response="Assistant answer 8",
        summary_llm=_slow_llm,
        recent_limit=4,
        summary_threshold=4,
        summary_timeout=0.05,
    )
    assert summary == "Summary cycle 1: User discussed HireReady and Creativa."
    assert len(pending) == 8

    # Next successful cycle incorporates previous summary + pending messages and respects max_chars
    recent, pending, summary, structured = update_conversation_memory(
        recent_messages=recent,
        pending_summary_messages=pending,
        rolling_summary=summary,
        structured_state=structured,
        user_message="User question 9",
        assistant_response="Assistant answer 9",
        summary_llm=lambda msgs: "X" * 300,
        recent_limit=4,
        summary_threshold=4,
        summary_max_chars=120,
    )
    assert len(summary) == 120
    assert pending == []


# ---- F. Contextual Query Rewriting ----


def test_contextual_query_rewriting_en_ar_mixed_standalone_and_clarification():
    ctx_state = {
        "current_program": "DEY",
        "current_track": "Agentic AI Developer",
        "current_topic": "tracks and courses",
        "current_location": "Nasr City",
    }
    recent = [
        {"role": "user", "content": "Tell me about DEY tracks in Nasr City"},
        {"role": "assistant", "content": "1. Agentic AI Developer\n2. AIOps Engineer"},
    ]

    # 1. Standalone query -> NOT rewritten, zero LLM calls
    calls = []
    rw_standalone = rewrite_contextual_query(
        "What is the duration of Summer Training?",
        lang="en",
        structured_state=ctx_state,
        rolling_summary="",
        recent_messages=recent,
        rewrite_llm=lambda msgs: calls.append(msgs) or "should not run",
    )
    assert rw_standalone.was_rewritten is False
    assert rw_standalone.query == "What is the duration of Summer Training?"
    assert calls == []

    # 2. English pronoun follow-up ("What are its admission requirements?")
    rw_en = rewrite_contextual_query(
        "What are its admission requirements?",
        lang="en",
        structured_state=ctx_state,
        rolling_summary="",
        recent_messages=recent,
        rewrite_llm=lambda msgs: "What are the admission requirements for DEY Agentic AI Developer?",
    )
    assert rw_en.was_rewritten is True
    assert "DEY" in rw_en.query

    # 3. Arabic follow-up ("إيه شروطها؟")
    rw_ar = rewrite_contextual_query(
        "إيه شروطها؟",
        lang="ar",
        structured_state=ctx_state,
        rolling_summary="",
        recent_messages=recent,
        rewrite_llm=lambda msgs: "ما هي شروط التقديم في برنامج DEY مسار Agentic AI Developer؟",
    )
    assert rw_ar.was_rewritten is True
    assert "DEY" in rw_ar.query

    # 4. Mixed Arabic/English follow-up ("هل في كورسات AI هناك؟")
    rw_mix = rewrite_contextual_query(
        "هل في كورسات AI هناك؟",
        lang="ar",
        structured_state=ctx_state,
        rolling_summary="",
        recent_messages=recent,
        rewrite_llm=lambda msgs: "هل توجد كورسات AI في فرع المعهد بمدينة نصر (Nasr City)؟",
    )
    assert rw_mix.was_rewritten is True
    assert "Nasr City" in rw_mix.query

    # 5. Ambiguous follow-up with no context -> asks clarification instead of guessing
    rw_ambig = rewrite_contextual_query(
        "What are its requirements?",
        lang="en",
        structured_state=empty_structured_memory(),
        rolling_summary="",
        recent_messages=[],
        rewrite_llm=lambda msgs: "CLARIFY: Which NTI program do you mean?",
    )
    assert rw_ambig.needs_clarification is True
    assert rw_ambig.clarification_question


# ---- G & J. Session Lifecycle, TTL Expiration, Concurrency, and FastAPI Endpoints ----


def test_session_termination_ttl_cleanup_and_fastapi_endpoints():
    with tempfile.TemporaryDirectory() as tmp:
        clock = _FakeClock()
        store = _make_store(tmp, ttl_minutes=30.0, clock=clock)
        pipe = _StubRagPipeline()
        llm = _ScriptedToolLLM(
            [
                AIMessage(content="", tool_calls=[{"id": "c1", "name": "knowledge", "args": {"query": "What is DEY?"}}]),
                AIMessage(content="", tool_calls=[{"id": "c2", "name": "knowledge", "args": {"query": "What is HireReady?"}}]),
                AIMessage(content="", tool_calls=[{"id": "c3", "name": "knowledge", "args": {"query": "What is Creativa?"}}]),
            ]
        )
        agent = build_main_assistant(pipe, llm=llm, session_store=store)
        app = create_app(get_assistant=lambda: agent, session_store=store)

        with TestClient(app) as client:
            # 1. Active session works via POST /chat
            r1 = client.post("/chat", json={"session_id": "s-term", "message": "What is DEY?", "lang": "en"})
            assert r1.status_code == 200
            assert store.has_checkpoint("s-term") is True

            # 2. Explicit termination via DELETE /sessions/{id} deletes checkpoint and is idempotent
            d1 = client.delete("/sessions/s-term")
            assert d1.status_code == 200
            assert d1.json()["status"] == "terminated"
            assert store.has_checkpoint("s-term") is False

            # Repeated termination is safe & idempotent
            d2 = client.delete("/sessions/s-term")
            assert d2.status_code == 200
            assert client.delete("/sessions/never-existed").status_code == 200

            # 3. Terminated session CANNOT be loaded or recreated (returns 410 Gone)
            r_dead = client.post("/chat", json={"session_id": "s-term", "message": "Hello?", "lang": "en"})
            assert r_dead.status_code == 410
            assert store.has_checkpoint("s-term") is False

            # 4. Beacon POST /sessions/{id}/terminate works identically
            r2 = client.post("/chat", json={"session_id": "s-beacon", "message": "What is HireReady?", "lang": "en"})
            assert r2.status_code == 200
            b1 = client.post("/sessions/s-beacon/terminate")
            assert b1.status_code == 200
            assert store.has_checkpoint("s-beacon") is False
            assert client.post("/chat", json={"session_id": "s-beacon", "message": "Still here?", "lang": "en"}).status_code == 410

            # 5. TTL expiration and automatic cleanup
            r3 = client.post("/chat", json={"session_id": "s-exp", "message": "What is Creativa?", "lang": "en"})
            assert r3.status_code == 200
            assert store.has_checkpoint("s-exp") is True

            # Before TTL expires, cleanup does NOT delete active session
            clock.advance(10 * 60)
            assert store.cleanup_expired_sessions() == 0
            assert store.has_checkpoint("s-exp") is True

            # After TTL passes (>30 min), cleanup deletes expired checkpoint & rejects old session_id
            clock.advance(25 * 60)
            assert store.cleanup_expired_sessions() == 1
            assert store.has_checkpoint("s-exp") is False
            assert client.post("/chat", json={"session_id": "s-exp", "message": "Back again", "lang": "en"}).status_code == 410

        store.close()


def test_concurrent_same_session_requests_and_termination_race_safety():
    with tempfile.TemporaryDirectory() as tmp:
        store = _make_store(tmp)
        pipe = _StubRagPipeline()
        # 4 direct greeting turns submitted concurrently on the same session_id
        llm = _ScriptedToolLLM([AIMessage(content=f"[GREETING] Hi #{i}!") for i in range(4)])
        agent = build_main_assistant(pipe, llm=llm, session_store=store)

        def _send(idx: int):
            return agent.handle(ChatRequest(session_id="s-conc", message=f"Hi {idx}", lang="en"))

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_send, range(4)))

        assert len(results) == 4
        assert all(not r.refused for r in results)

        # After termination, a late request must raise SessionTerminatedError and never recreate checkpoint
        store.terminate_session("s-conc")
        try:
            agent.handle(ChatRequest(session_id="s-conc", message="Late message", lang="en"))
            raise AssertionError("Expected SessionTerminatedError")
        except SessionTerminatedError:
            pass
        assert store.has_checkpoint("s-conc") is False
        store.close()
