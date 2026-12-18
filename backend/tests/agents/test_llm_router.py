from datetime import date

import pytest

from app.agents.base import AgentContext
from app.agents.graph.build import GraphDeps, build_graph
from app.agents.llm_router import classify
from app.agents.session import SessionStore
from app.catalog.loader import load_programs
from app.catalog.locations import load_locations
from app.catalog.tracks import load_tracks
from app.contract import ChatRequest, ChatResponse

CONTACT = "https://www.nti.sci.eg/contact_us.html"
UNHAPPY = "الخدمة عندكم وحشة جدا ومحدش بيرد عليا"  # the rules see a plain question


class FakeLLM:
    """Answers every call with `reply` (or raises it) and records the messages it was given."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, messages, json_schema=None):
        self.calls.append(messages[-1].content)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.mark.parametrize("raw,intent", [
    ('{"intent": "complaint"}', "complaint"),
    ('<think>hmm</think>\n```json\n{"intent": "location"}\n```', "location"),
    ("list_available", "list_available"),
    ('{"intent": "list_tracks"}', "list_tracks"),
])
def test_classify_reads_the_label_the_model_chose(raw, intent):
    assert classify(FakeLLM(raw), "anything", "ar") == intent


@pytest.mark.parametrize("raw", [
    '{"intent": "question"}',       # the model agrees with the rules: nothing to change
    '{"intent": "recommend"}',      # no agent: the RAG answers it anyway
    '{"intent": "delete_my_account"}',
    "I am not sure",
    "",
])
def test_classify_keeps_the_question_for_anything_else(raw):
    assert classify(FakeLLM(raw), "anything", "ar") is None


def test_classify_keeps_the_question_when_the_model_fails():
    assert classify(FakeLLM(RuntimeError("groq down")), "anything", "ar") is None


def rag(ctx, request, session):
    return ChatResponse(message_id="q", answer="from rag", refused=False)


def make_graph(llm, router=True):
    ctx = AgentContext(programs=load_programs(), tracks=load_tracks(), locations=load_locations(),
                       contact_us_url=CONTACT, llm=llm, llm_router=router)
    sessions = SessionStore()
    return build_graph(GraphDeps(ctx=ctx, question=rag, sessions=sessions)), sessions


def path(graph, text, sid="s1"):
    start = {"request": ChatRequest(session_id=sid, message=text, lang="ar"), "today": date.today()}
    return [node for step in graph.stream(start, stream_mode="updates") for node in step]


def test_a_message_the_rules_miss_is_routed_by_the_model():
    llm = FakeLLM('{"intent": "complaint"}')
    graph, sessions = make_graph(llm)
    assert path(graph, UNHAPPY) == ["detect", "llm_route", "complaint", "finish"]
    assert sessions.get("s1").pending == "complaint"  # the next message continues the complaint


def test_the_model_agreeing_keeps_the_message_on_the_rag():
    graph, _ = make_graph(FakeLLM('{"intent": "question"}'))
    assert path(graph, UNHAPPY) == ["detect", "llm_route", "question", "finish"]


def test_a_failing_model_keeps_the_message_on_the_rag():
    graph, _ = make_graph(FakeLLM(RuntimeError("timeout")))
    assert path(graph, UNHAPPY) == ["detect", "llm_route", "question", "finish"]


@pytest.mark.parametrize("text,node", [
    ("السلام عليكم", "courtesy"),
    ("فين مقر المعهد في العاصمة الادارية؟", "location"),
    ("عايز اقدم شكوى", "complaint"),
])
def test_what_the_rules_are_sure_of_never_reaches_the_model(text, node):
    llm = FakeLLM('{"intent": "list_available"}')
    graph, _ = make_graph(llm)
    assert path(graph, text) == ["detect", node, "finish"]
    assert llm.calls == []


def test_a_reply_to_a_pending_ask_never_reaches_the_model():
    llm = FakeLLM('{"intent": "list_available"}')
    graph, _ = make_graph(llm)
    path(graph, "عايز اقدم شكوى")
    path(graph, "الموقع مبيفتحش")
    assert llm.calls == []


def test_with_the_router_off_the_model_is_not_asked():
    llm = FakeLLM('{"intent": "complaint"}')
    graph, _ = make_graph(llm, router=False)
    assert path(graph, UNHAPPY) == ["detect", "question", "finish"]
    assert llm.calls == []
