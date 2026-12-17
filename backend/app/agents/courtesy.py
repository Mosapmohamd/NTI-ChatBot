"""Small talk: a greeting, thanks, "who are you". A fixed reply, no retrieval and no model."""

from app.agents.base import reply
from app.chat import copy
from app.contract import ChatResponse, ChatRequest
from app.retrieval.normalize import normalize


def courtesy(kind: str, request: ChatRequest, feedback_given: bool) -> ChatResponse:
    if kind == "thanks":
        return reply(copy.thanks(request.lang), ask_feedback=not feedback_given, reply_kind="chat")
    variant = len(normalize(request.message)) % 2  # the same message always gets the same text
    return reply(copy.chat_reply(kind, request.lang, variant), reply_kind="chat")
