"""The nodes of the chat graph. Each takes the dependencies it was built with (`deps`, bound by
`build_graph`, never part of the state) and the state, and returns only the keys it changes. The
agents themselves are the functions of `app.agents.*`; a node only calls one."""

from dataclasses import dataclass

from app.agents import complaint as complaint_agent
from app.agents import courtesy as courtesy_agent
from app.agents import location as location_agent
from app.agents import programs as programs_agent
from app.agents import tracks as tracks_agent
from app.agents.base import Agent, AgentContext
from app.agents.graph.state import AgentState
from app.agents.llm_router import classify
from app.agents.session import SessionStore
from app.chat.intent import detect_courtesy, detect_intent, find_place


@dataclass
class GraphDeps:
    ctx: AgentContext  # the catalog, the places, the model and the two URLs
    question: Agent  # the RAG agent (the team's pipeline)
    sessions: SessionStore


def detect(deps: GraphDeps, state: AgentState) -> AgentState:
    """Small talk, else the visitor's session and the intent of the message. Small talk never
    creates or changes a session."""
    request = state["request"]
    kind = detect_courtesy(request.message)
    if kind is not None:
        return {"small_talk": kind, "intent": None, "session": None, "to_question": False}
    ctx, session = deps.ctx, deps.sessions.get(request.session_id)
    intent = detect_intent(request.message, ctx.programs, session.pending, places=ctx.locations,
                           topic=session.topic, last_place=session.last_place,
                           after_location=session.after_location)
    was_pending = session.pending is not None
    after_location_before = session.after_location
    session.after_location = False  # any reply but a location reply ends the follow-up
    session.pending = None if intent in ("question", "recommend") else intent
    named = find_place(request.message, ctx.locations)
    if named is not None:
        session.last_place = named.id
    return {"small_talk": None, "intent": intent, "session": session,
            "after_location_before": after_location_before, "was_pending": was_pending,
            "to_question": False}


def llm_route(deps: GraphDeps, state: AgentState) -> AgentState:
    """The rules found no intent: the model may move the message to another agent. The session's
    `pending` follows, as `detect` sets it for an intent the rules found."""
    request = state["request"]
    intent = classify(deps.ctx.llm, request.message, request.lang)
    if intent is None:
        return {}
    state["session"].pending = intent
    return {"intent": intent}


def courtesy(deps: GraphDeps, state: AgentState) -> AgentState:
    request = state["request"]
    peeked = deps.sessions.peek(request.session_id)
    given = peeked is not None and peeked.feedback_given
    return {"response": courtesy_agent.courtesy(state["small_talk"], request, given)}


def location(deps: GraphDeps, state: AgentState) -> AgentState:
    return {"response": location_agent.location(deps.ctx, state["request"], state["session"],
                                                state["after_location_before"])}


def tracks(deps: GraphDeps, state: AgentState) -> AgentState:
    return {"response": tracks_agent.tracks(deps.ctx, state["request"], state["session"])}


def complaint(deps: GraphDeps, state: AgentState) -> AgentState:
    return {"response": complaint_agent.complaint(deps.ctx, state["request"], state["session"])}


def prepare(deps: GraphDeps, state: AgentState) -> AgentState:
    """The application checklist, or `to_question` when the message is a question of its own."""
    response = programs_agent.prepare(deps.ctx, state["request"], state["session"], state["today"])
    return {"to_question": True} if response is None else {"response": response}


def list_available(deps: GraphDeps, state: AgentState) -> AgentState:
    return {"response": programs_agent.list_available(deps.ctx, state["request"],
                                                      state["session"], state["today"])}


def question(deps: GraphDeps, state: AgentState) -> AgentState:
    return {"response": deps.question(deps.ctx, state["request"], state["session"])}


def finish(deps: GraphDeps, state: AgentState) -> AgentState:
    """Count the message in the session: the branch that answered it (`question` when prepare
    handed it on). Small talk has no session and is not counted."""
    session = state.get("session")
    if session is not None:
        branch = "question" if state.get("to_question") else state["intent"]
        session.note_message(branch, state["response"].refused)
    return {}
