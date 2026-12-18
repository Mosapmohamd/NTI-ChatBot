from datetime import date
from typing import get_args

import pytest

from app.agents.base import AgentContext
from app.agents.graph.build import ENTRY, GraphDeps, after_prepare, build_graph, route
from app.agents.session import SessionStore
from app.catalog.loader import load_programs
from app.catalog.locations import load_locations
from app.catalog.tracks import load_tracks
from app.chat.intent import Intent
from app.contract import ChatRequest, ChatResponse

CONTACT = "https://www.nti.sci.eg/contact_us.html"
AGENT_NODES = {"courtesy", "location", "tracks", "complaint", "prepare", "list_available", "question"}


def rag(ctx, request, session):
    return ChatResponse(message_id="q", answer="from rag", refused=False)


@pytest.fixture
def deps():
    ctx = AgentContext(programs=load_programs(), tracks=load_tracks(),
                       locations=load_locations(), contact_us_url=CONTACT, llm=None)
    return GraphDeps(ctx=ctx, question=rag, sessions=SessionStore())


@pytest.fixture
def graph(deps):
    return build_graph(deps)


def path(graph, text, sid="s1"):
    """The nodes one message visits, in order."""
    start = {"request": ChatRequest(session_id=sid, message=text, lang="ar"), "today": date.today()}
    return [node for step in graph.stream(start, stream_mode="updates") for node in step]


def test_the_graph_has_detect_one_node_per_agent_and_finish(graph):
    nodes = set(graph.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == {"detect", "finish", *AGENT_NODES}


def test_every_intent_has_a_branch():
    assert set(ENTRY) == set(get_args(Intent))
    assert set(ENTRY.values()) <= AGENT_NODES


def test_small_talk_is_routed_to_courtesy_whatever_the_intent():
    assert route({"small_talk": "greeting", "intent": None}) == "courtesy"


@pytest.mark.parametrize("intent,node", [
    ("location", "location"), ("list_tracks", "tracks"), ("complaint", "complaint"),
    ("prepare", "prepare"), ("list_available", "list_available"),
    ("recommend", "question"), ("question", "question"),
])
def test_each_intent_is_routed_to_its_agent(intent, node):
    assert route({"small_talk": None, "intent": intent}) == node


def test_prepare_hands_a_question_of_its_own_to_the_question_node():
    assert after_prepare({"to_question": True}) == "question"
    assert after_prepare({"to_question": False}) == "finish"


def test_a_greeting_visits_detect_courtesy_finish(graph):
    assert path(graph, "السلام عليكم") == ["detect", "courtesy", "finish"]


def test_a_where_question_visits_the_location_node(graph):
    assert path(graph, "فين مقر المعهد في العاصمة الادارية؟") == ["detect", "location", "finish"]


def test_a_plain_question_visits_the_question_node(graph):
    assert path(graph, "ايه شروط التقديم في دبلومة الذكاء الاصطناعي؟") == ["detect", "question", "finish"]


def test_an_unrelated_reply_while_preparing_goes_prepare_then_question(graph):
    path(graph, "عايز اقدم في هاير ريدي")
    assert path(graph, "هل في شهادة بعد التخرج؟") == ["detect", "prepare", "question", "finish"]


def test_finish_counts_the_message_in_the_session(graph, deps):
    path(graph, "ايه شروط التقديم في دبلومة الذكاء الاصطناعي؟")
    path(graph, "ايه شروط التقديم في دبلومة الذكاء الاصطناعي؟")
    assert deps.sessions.get("s1").messages == 2


def test_the_mermaid_diagram_shows_the_fallback_edge(graph):
    diagram = graph.get_graph().draw_mermaid()
    assert "prepare -.-> question" in diagram
