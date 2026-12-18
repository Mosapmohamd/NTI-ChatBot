"""What the graph carries from node to node for one message.

The session is the visitor's (from `SessionStore`): the nodes change it in place, so what it holds
outlives the run. Everything else lives for this one message only."""

from datetime import date
from typing import TypedDict

from app.agents.session import SessionState
from app.chat.intent import Courtesy, Intent
from app.contract import ChatRequest, ChatResponse


class AgentState(TypedDict, total=False):
    request: ChatRequest  # the input
    today: date  # the input: open dates and ages are checked against it
    small_talk: Courtesy | None  # set by `detect`: the message is only a courtesy
    intent: Intent | None  # set by `detect` (None for small talk)
    session: SessionState | None  # set by `detect` (None for small talk: it creates none)
    after_location_before: bool  # set by `detect`: the last reply was a location reply
    was_pending: bool  # set by `detect`: the session was waiting for an answer to an ask
    to_question: bool  # set by `prepare`: the message is a question of its own
    response: ChatResponse  # set by the agent node that answered
