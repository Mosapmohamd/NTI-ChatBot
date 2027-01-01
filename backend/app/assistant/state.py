"""LangGraph state schema for the Main Assistant Agent with Temporary Per-Session Memory.

- ``messages`` holds ONLY the current turn's LangGraph tool-calling scratchpad
  (HumanMessage -> AIMessage(tool_calls) -> ToolMessage -> optional AIMessage).
  It resets cleanly on each new turn so intermediate tool payloads never pollute future turns.
- ``structured_state``, ``recent_messages``, ``pending_summary_messages``, and
  ``rolling_summary`` persist across turns within an active session via ``SqliteSaver``.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage

from app.assistant.complaint import ComplaintProgress
from app.assistant.interview_tool import InterviewProgress
from app.assistant.memory import ChatTurnMessage, StructuredMemory
from app.assistant.personalization import RecommendationProgress
from app.contract import ChatResponse, Lang

ToolSlot = Literal["personalization", "knowledge", "complaints", "interview"]
ExecutionStatus = Literal["executed", "not_implemented", "direct", "clarification"]


def _turn_messages_reducer(
    existing: list[AnyMessage] | None,
    update: list[AnyMessage] | None,
) -> list[AnyMessage]:
    """Reset the per-turn tool-calling scratchpad on a new HumanMessage; append within a turn."""
    if not update:
        return list(existing or [])
    if len(update) == 1 and isinstance(update[0], HumanMessage):
        return list(update)
    return [*list(existing or []), *list(update)]


class AssistantState(TypedDict, total=False):
    """State persisted per active session (thread_id == session_id) in LangGraph SQLite."""

    # Per-turn tool-calling message channel (reset at the start of each new user turn)
    messages: Annotated[list[AnyMessage], _turn_messages_reducer]

    # Current request inputs (original user message kept separate from rewritten_query)
    session_id: str
    message: str
    lang: Lang
    rewritten_query: str | None

    # Temporary per-session conversational memory (persisted only while session is active)
    structured_state: StructuredMemory
    recent_messages: list[ChatTurnMessage]
    pending_summary_messages: list[ChatTurnMessage]
    rolling_summary: str

    # A complaint being collected (problem, program, questions asked); None when there is none.
    # Persisted with the session, so the next turn continues it.
    complaint: ComplaintProgress | None

    # What the visitor told the recommendation so far (profile, questions asked); None when nothing.
    # Persisted with the session, so a later turn continues it instead of asking again.
    recommendation: RecommendationProgress | None

    # Active interview clarification/selection state (initiative, track, filters); None when idle.
    interview: InterviewProgress | None

    # Pending duplicate-name track disambiguation waiting for user's initiative choice.
    pending_track_disambiguation: dict | None

    # Most recent proactive follow-up suggestion shown to the user (used for contextual rewriting
    # on the next turn, then replaced with the new follow-up or cleared to None).
    last_followup: str | None

    # Observability metadata recorded for the current turn
    selected_tool: ToolSlot | None
    execution_status: ExecutionStatus

    # Final structured API response for the current turn
    response: ChatResponse | None