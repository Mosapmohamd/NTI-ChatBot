"""LangGraph Main Assistant Agent package — the sole orchestration layer for the NTI Chatbot.

- ONE Main Assistant Agent Node (``agent``) powered by native LLM tool calling + ONE shared
  LangGraph ``ToolNode`` (``tools``) + ONE lightweight ``update_memory`` node.
- Temporary per-session memory persisted in SQLite via ``SqliteSaver`` ONLY while a session
  is active (deleted immediately on termination or automatically on TTL expiration).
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
from app.assistant.memory import (
    ChatTurnMessage,
    RewriteResult,
    StructuredMemory,
    empty_structured_memory,
    rewrite_contextual_query,
    summarize_incrementally,
    update_conversation_memory,
    update_structured_state,
)
from app.assistant.session_store import (
    SessionExpiredError,
    SessionLifecycleError,
    SessionRecord,
    SessionStore,
    SessionTerminatedError,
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
    "ChatTurnMessage",
    "ExecutionStatus",
    "MainAssistantAgent",
    "ProjectToolCallingLLM",
    "RewriteResult",
    "SessionExpiredError",
    "SessionLifecycleError",
    "SessionRecord",
    "SessionStore",
    "SessionTerminatedError",
    "StructuredMemory",
    "ToolCallingLLM",
    "ToolRegistration",
    "ToolRegistry",
    "ToolSlot",
    "build_default_registry",
    "build_main_assistant",
    "empty_structured_memory",
    "make_knowledge_tool",
    "make_tool_calling_llm",
    "rewrite_contextual_query",
    "summarize_incrementally",
    "update_conversation_memory",
    "update_structured_state",
]
