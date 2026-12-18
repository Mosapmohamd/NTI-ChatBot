"""LangGraph Main Assistant Agent package — the sole orchestration layer for the NTI Chatbot.

- ONE Main Assistant Agent Node (``agent``) powered by native LLM tool calling + ONE shared
  LangGraph ``ToolNode`` (``tools``), compiled without a checkpointer (no Session Memory).
- Four callable tools registered in ``ToolRegistry``: ``knowledge`` (implemented via existing
  ``RagPipeline``) and three placeholders (``personalization``, ``complaints``, ``interview``).
"""

from app.assistant.graph import ASSISTANT_SYSTEM_PROMPT, MainAssistantAgent, build_main_assistant
from app.assistant.llm_adapter import (
    BoundToolCallingLLM,
    ProjectToolCallingLLM,
    ToolCallingLLM,
    make_tool_calling_llm,
)
from app.assistant.state import AssistantState, ExecutionStatus, ToolSlot
from app.assistant.tools import (
    AssistantToolInput,
    ToolRegistration,
    ToolRegistry,
    build_default_registry,
    make_knowledge_tool,
)

__all__ = [
    "ASSISTANT_SYSTEM_PROMPT",
    "AssistantState",
    "AssistantToolInput",
    "BoundToolCallingLLM",
    "ExecutionStatus",
    "MainAssistantAgent",
    "ProjectToolCallingLLM",
    "ToolCallingLLM",
    "ToolRegistration",
    "ToolRegistry",
    "ToolSlot",
    "build_default_registry",
    "build_main_assistant",
    "make_knowledge_tool",
    "make_tool_calling_llm",
]
