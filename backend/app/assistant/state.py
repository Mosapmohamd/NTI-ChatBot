"""LangGraph state schema for the LLM-driven Single Main Assistant Agent Node with Tool Calling.

Stateless across requests in this phase (no Session Memory, no Checkpointer) while using
LangGraph's standard ``messages`` channel for the Agent <-> ToolNode cycle and keeping
``session_id`` ready for a future Memory phase.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.contract import ChatResponse, Lang

ToolSlot = Literal["personalization", "knowledge", "complaints", "interview"]
ExecutionStatus = Literal["executed", "not_implemented", "direct"]


class AssistantState(TypedDict, total=False):
    """State passed between the single Main Assistant Agent Node and the shared ToolNode."""

    # Standard LangGraph tool-calling message channel (scoped to a single request; no persistence)
    messages: Annotated[list[AnyMessage], add_messages]

    # Request inputs (session_id preserved for API contract & future Memory phase)
    session_id: str
    message: str
    lang: Lang

    # Observability metadata recorded from the LLM's tool-calling decision
    selected_tool: ToolSlot | None
    execution_status: ExecutionStatus

    # Final structured API response
    response: ChatResponse | None
