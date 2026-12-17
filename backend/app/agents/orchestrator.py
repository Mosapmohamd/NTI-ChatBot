"""Decide which agent answers a message, and keep the visitor's session between messages.

    message -> courtesy?  -> courtesy agent (no session is created)
            -> intent     -> complaint | tracks | location | prepare | list_available
                           | question (the RAG pipeline)

`recommend` has no agent yet: it goes to the question agent. `prepare` hands a message that turns
out to be a question of its own to the question agent."""

from datetime import date

from app.agents import complaint as complaint_agent
from app.agents import courtesy as courtesy_agent
from app.agents import location as location_agent
from app.agents import programs as programs_agent
from app.agents import tracks as tracks_agent
from app.agents.base import Agent, AgentContext
from app.agents.session import SessionStore
from app.chat.intent import detect_courtesy, detect_intent, find_place
from app.contract import ChatRequest, ChatResponse


class Orchestrator:
    def __init__(self, ctx: AgentContext, question: Agent, sessions: SessionStore | None = None):
        self.ctx = ctx
        self.question = question
        self.sessions = sessions or SessionStore()
        self.agents: dict[str, Agent] = {
            "complaint": complaint_agent.complaint,
            "list_tracks": tracks_agent.tracks,
        }

    def handle(self, request: ChatRequest) -> ChatResponse:
        kind = detect_courtesy(request.message)
        if kind is not None:  # small talk never creates or changes a session
            peeked = self.sessions.peek(request.session_id)
            return courtesy_agent.courtesy(kind, request, peeked is not None and peeked.feedback_given)
        session = self.sessions.get(request.session_id)
        where = {"places": self.ctx.locations, "topic": session.topic,
                 "last_place": session.last_place, "after_location": session.after_location}
        intent = detect_intent(request.message, self.ctx.programs, session.pending, **where)
        after_location_before = session.after_location
        session.after_location = False  # any reply but a location reply ends the follow-up
        session.pending = None if intent in ("question", "recommend") else intent
        named = find_place(request.message, self.ctx.locations)
        if named is not None:
            session.last_place = named.id
        today = date.today()
        response = None
        if intent == "location":
            response = location_agent.location(self.ctx, request, session, after_location_before)
        elif intent == "prepare":
            response = programs_agent.prepare(self.ctx, request, session, today)
        elif intent == "list_available":
            response = programs_agent.list_available(self.ctx, request, session, today)
        else:
            response = self.agents.get(intent, self.question)(self.ctx, request, session)
        if response is None:  # a question of its own
            intent, response = "question", self.question(self.ctx, request, session)
        session.note_message(intent, response.refused)
        return response
