"""What every agent shares: the context it runs with and how it builds a reply."""

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from app.agents.session import SessionState
from app.contract import (
    ChatRequest,
    ChatResponse,
    Citation,
    ComplaintDraft,
    LLMClient,
    Location,
    Program,
    Track,
)


@dataclass
class AgentContext:
    """The read-only things the agents use: the approved catalog and the places, the model (for the
    few agents that write text), and the two URLs the replies point to."""

    programs: list[Program]
    tracks: list[Track]
    locations: list[Location]
    contact_us_url: str
    allowed_domain: str = "nti.sci.eg"
    llm: LLMClient | None = None
    llm_router: bool = False  # ask the model when the rules find no intent
    extras: dict = field(default_factory=dict)


Agent = Callable[[AgentContext, ChatRequest, SessionState], ChatResponse]


def reply(
    answer: str,
    *,
    refused: bool = False,
    citations: Sequence[Citation] = (),
    complaint: ComplaintDraft | None = None,
    ask_feedback: bool = False,
    reply_kind: Literal["chat"] | None = None,
) -> ChatResponse:
    return ChatResponse(
        message_id=str(uuid.uuid4()),
        answer=answer,
        citations=list(citations),
        refused=refused,
        complaint=complaint,
        ask_feedback=ask_feedback,
        reply_kind=reply_kind,
    )
