"""The complaints tool: the LLM picks it, the shared ToolNode runs it with the graph state injected,
it collects the problem and the program (at most two questions, across turns through the session
checkpoint) and drafts an email the visitor sends themselves."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
import pytest

from app.assistant.complaint import ComplaintContext, run_complaint
from app.assistant.graph import build_main_assistant
from app.assistant.session_store import SessionStore
from app.assistant.tools import build_default_registry
from app.catalog.loader import load_programs
from app.contract import ChatRequest, ChatResponse

CONTACT = "https://www.nti.sci.eg/contact_us.html"
PROBLEM = "الموقع مبيفتحش ومحدش رد عليا من اسبوعين على الايميل في برنامج ProGIG"


class _StubRag:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def answer(self, question: str, lang: str) -> ChatResponse:
        self.calls.append(question)
        return ChatResponse(message_id="rag", answer="from rag", refused=False)


class _ScriptedToolLLM:
    """bind_tools() -> invoke() returning pre-scripted AIMessages; records every call."""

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


def _calls(tool: str, query: str, n: int = 1) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": f"c{n}", "name": tool, "args": {"query": query}}])


def _draft_llm(reply):
    seen: list[list[dict]] = []

    def llm(messages):
        seen.append(messages)
        if isinstance(reply, Exception):
            raise reply
        return reply

    llm.seen = seen  # type: ignore[attr-defined]
    return llm


@pytest.fixture
def store():
    with tempfile.TemporaryDirectory() as tmp:
        yield SessionStore(db_path=Path(tmp) / "s.sqlite", ttl_minutes=30.0,
                           cleanup_interval_minutes=60.0, clock=time.time)


def _agent(llm, store=None, draft=None, rag=None):
    return build_main_assistant(rag or _StubRag(), llm=llm, session_store=store,
                                summary_llm=lambda m: "", rewrite_llm=lambda m: "",
                                complaint_llm=draft or _draft_llm(RuntimeError("no model")),
                                enable_memory=store is not None)


def _ask(agent, text, sid="s1"):
    return agent.invoke_state(ChatRequest(session_id=sid, message=text, lang="ar"))


# ---- graph shape ----

def test_complaints_runs_in_the_shared_tool_node_not_a_node_of_its_own():
    agent = _agent(_ScriptedToolLLM([]))
    nodes = {n for n in agent._graph.nodes if not n.startswith("__")}
    assert nodes == {"agent", "tools", "update_memory"}


def test_the_complaints_tool_reads_the_state_the_tool_node_injects():
    tool = next(t for t in build_default_registry(_StubRag()).as_langchain_tools()
                if t.name == "complaints")
    visible = set(tool.tool_call_schema.model_json_schema()["properties"])
    assert visible == {"query", "lang", "session_id"}  # the state is injected, not asked of the LLM


def test_complaints_is_no_longer_a_placeholder():
    registry = build_default_registry(_StubRag())
    assert registry.is_implemented("complaints")
    assert "placeholder" not in registry.get("complaints").description.lower()


# ---- one turn ----

def test_a_bare_complaint_asks_for_the_problem_without_the_rag_or_a_second_llm_pass():
    llm, rag = _ScriptedToolLLM([_calls("complaints", "عايز اقدم شكوى")]), _StubRag()
    state = _ask(_agent(llm, rag=rag), "عايز اقدم شكوى")
    assert state["selected_tool"] == "complaints"
    assert state["execution_status"] == "executed"
    assert state["response"].complaint is None and not state["response"].refused
    assert state["complaint"] == {"program_id": None, "problem": "", "asks": 1}
    assert rag.calls == [] and len(llm.invocations) == 1


def test_the_tool_answers_the_tool_call_it_took():
    llm = _ScriptedToolLLM([_calls("complaints", "عايز اقدم شكوى", n=7)])
    state = _ask(_agent(llm), "عايز اقدم شكوى")
    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [(m.name, m.tool_call_id) for m in tool_msgs] == [("complaints", "c7")]


def test_a_complaint_with_problem_and_program_is_drafted_at_once():
    text = "الموقع مبيفتحش ومحدش رد عليا من اسبوعين على الايميل في برنامج HireReady"
    llm = _ScriptedToolLLM([_calls("complaints", text)])
    response = _ask(_agent(llm), text)["response"]
    hireready = next(p for p in load_programs() if p.id == "hireready")
    assert response.complaint is not None
    assert response.complaint.to == hireready.contact_email == "D4m@nti.sci.eg"
    assert response.complaint.subject and response.complaint.body
    assert response.citations[0].url == hireready.source_url


def test_a_program_without_an_email_points_to_contact_us():
    llm = _ScriptedToolLLM([_calls("complaints", PROBLEM)])  # ProGIG: no address on its page
    response = _ask(_agent(llm), PROBLEM)["response"]
    assert response.complaint.to is None
    assert response.complaint.source_url == CONTACT


def test_the_draft_comes_from_the_model_when_it_passes_the_checks():
    draft = _draft_llm(json.dumps({"subject": "شكوى بخصوص الموقع",
                                   "body": "الموقع لا يفتح ولم يرد أحد على بريدي منذ أسبوعين."}))
    llm = _ScriptedToolLLM([_calls("complaints", PROBLEM)])
    response = _ask(_agent(llm, draft=draft), PROBLEM)["response"]
    assert response.complaint.subject == "شكوى بخصوص الموقع"
    assert len(draft.seen) == 1


def test_a_failing_model_falls_back_to_the_template():
    llm = _ScriptedToolLLM([_calls("complaints", PROBLEM)])
    response = _ask(_agent(llm, draft=_draft_llm(RuntimeError("groq down"))), PROBLEM)["response"]
    assert response.complaint is not None and response.complaint.body


def test_personal_data_never_reaches_the_draft():
    text = PROBLEM + " رقمي 01012345678"
    draft = _draft_llm(RuntimeError("no model"))
    llm = _ScriptedToolLLM([_calls("complaints", text)])
    response = _ask(_agent(llm, draft=draft), text)["response"]
    assert "01012345678" not in response.complaint.body


# ---- across turns (session memory) ----

def test_the_complaint_continues_on_the_next_turn(store):
    llm = _ScriptedToolLLM([_calls("complaints", "عايز اقدم شكوى", 1),
                            _calls("complaints", PROBLEM, 2)])
    agent = _agent(llm, store=store)
    first = _ask(agent, "عايز اقدم شكوى")
    assert first["complaint"]["asks"] == 1
    second = _ask(agent, PROBLEM)
    assert second["response"].complaint is not None
    assert second["complaint"] is None  # cleared once drafted


def test_the_agent_is_told_a_complaint_is_in_progress(store):
    llm = _ScriptedToolLLM([_calls("complaints", "عايز اقدم شكوى", 1),
                            _calls("complaints", PROBLEM, 2)])
    agent = _agent(llm, store=store)
    _ask(agent, "عايز اقدم شكوى")
    _ask(agent, PROBLEM)
    system = "\n\n".join(m.content for m in llm.invocations[1] if isinstance(m, SystemMessage))
    assert "COMPLAINT IN PROGRESS" in system


def test_a_complaint_can_be_cancelled(store):
    llm = _ScriptedToolLLM([_calls("complaints", "عايز اقدم شكوى", 1), _calls("complaints", "خلاص", 2)])
    agent = _agent(llm, store=store)
    _ask(agent, "عايز اقدم شكوى")
    state = _ask(agent, "خلاص")
    assert state["complaint"] is None and state["response"].complaint is None


def test_moving_to_another_tool_drops_the_unfinished_complaint(store):
    llm = _ScriptedToolLLM([_calls("complaints", "عايز اقدم شكوى", 1),
                            _calls("knowledge", "ايه شروط التقديم؟", 2)])
    agent = _agent(llm, store=store)
    _ask(agent, "عايز اقدم شكوى")
    state = _ask(agent, "ايه شروط التقديم؟")
    assert state["response"].answer == "from rag"
    assert state["complaint"] is None


def test_after_two_questions_it_drafts_with_what_it_has(store):
    llm = _ScriptedToolLLM([_calls("complaints", "شكوى", i) for i in range(1, 4)])
    agent = _agent(llm, store=store)
    _ask(agent, "شكوى")
    _ask(agent, "شكوى")
    assert _ask(agent, "شكوى")["response"].complaint is not None


# ---- the function itself ----

def test_run_complaint_uses_the_program_of_the_conversation():
    ctx = ComplaintContext(programs=load_programs(), contact_us_url=CONTACT, text_llm=None)
    request = ChatRequest(session_id="x", message="الموقع مبيفتحش ومحدش رد عليا من اسبوعين خالص", lang="ar")
    response, held = run_complaint(ctx, request, held=None, current_program="ProGIG")
    assert held is None and response.complaint.program_id == "progig"
