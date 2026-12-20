"""Callable 4-tool architecture and registry for the LLM-driven LangGraph Main Assistant Agent.

Tools are registered as callable functions bound to the LLM and executed via LangGraph's
shared ``ToolNode`` (NOT as separate LangGraph graph nodes):

1. ``knowledge``       — IMPLEMENTED: wraps the existing production ``RagPipeline``.
2. ``personalization`` — PLACEHOLDER: profile analysis, eligibility checks, recommendations.
3. ``complaints``      — PLACEHOLDER: complaint classification and handling.
4. ``interview``       — PLACEHOLDER: interactive mock interview workflows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.assistant.state import ToolSlot
from app.chat.rag_pipeline import RagPipeline
from app.contract import ChatRequest, ChatResponse, Lang

ToolHandler = Callable[[ChatRequest], ChatResponse]


class AssistantToolInput(BaseModel):
    """Uniform input schema for all Main Assistant callable tools."""

    query: str = Field(description="The user's original question or request to handle.")
    lang: Lang = Field(default="ar", description="Requested response language: 'ar' or 'en'.")
    session_id: str = Field(default="default", description="Current session identifier.")


@dataclass(frozen=True)
class ToolRegistration:
    """Metadata, optional callable handler, and LangGraph tool builder for one tool."""

    name: ToolSlot
    implemented: bool
    description: str
    handler: ToolHandler | None = None
    future_integration_note: str = ""

    def execute(self, request: ChatRequest) -> ChatResponse:
        if not self.implemented or self.handler is None:
            raise NotImplementedError(
                f"Tool '{self.name}' is a placeholder and is not implemented in this phase."
            )
        return self.handler(request)

    def to_langchain_tool(self) -> StructuredTool:
        """Build a LangChain/LangGraph callable StructuredTool for LLM binding & ToolNode."""
        registration = self

        def _invoke(query: str, lang: Lang = "ar", session_id: str = "default") -> str:
            if not registration.implemented or registration.handler is None:
                return json.dumps(
                    {
                        "status": "not_implemented",
                        "tool": registration.name,
                        "message": (
                            f"The '{registration.name}' tool is registered as a placeholder "
                            "and is not yet implemented."
                        ),
                    },
                    ensure_ascii=False,
                )

            req = ChatRequest(session_id=session_id, message=query, lang=lang)
            resp = registration.handler(req)
            return json.dumps(
                {
                    "status": "executed",
                    "tool": registration.name,
                    "response": resp.model_dump(mode="json"),
                },
                ensure_ascii=False,
            )

        return StructuredTool.from_function(
            func=_invoke,
            name=self.name,
            description=self.description,
            args_schema=AssistantToolInput,
        )


class ToolRegistry:
    """Registry decoupling the Main Assistant Agent from concrete tool implementations."""

    def __init__(self) -> None:
        self._tools: dict[ToolSlot, ToolRegistration] = {}

    def register(self, registration: ToolRegistration) -> None:
        if registration.implemented and registration.handler is None:
            raise ValueError(f"Implemented tool '{registration.name}' must provide a handler.")
        if not registration.implemented and registration.handler is not None:
            raise ValueError(f"Placeholder tool '{registration.name}' must not provide a handler.")
        self._tools[registration.name] = registration

    def get(self, name: ToolSlot) -> ToolRegistration:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name!r}")
        return self._tools[name]

    def is_implemented(self, name: ToolSlot) -> bool:
        return name in self._tools and self._tools[name].implemented

    def list_slots(self) -> list[ToolRegistration]:
        return list(self._tools.values())

    def as_langchain_tools(self) -> list[StructuredTool]:
        """Return all registered tools as callable LangGraph StructuredTools."""
        return [reg.to_langchain_tool() for reg in self._tools.values()]


def make_knowledge_tool(pipeline: RagPipeline) -> ToolRegistration:
    """Wrap the existing production ``RagPipeline`` as the callable Knowledge Tool."""

    def _run_rag(request: ChatRequest) -> ChatResponse:
        return pipeline.answer(request.message, request.lang)

    return ToolRegistration(
        name="knowledge",
        implemented=True,
        description=(
            "Default fallback tool and official NTI knowledge base (existing RAG pipeline). "
            "Use for ALL factual NTI questions (programs such as DEY, HireReady, Upskilling, "
            "Creativa, Summer Training, Huawei ETA, ProGIG, 4-Month/9-Month Diplomas; tracks, "
            "courses, admission/eligibility rules, fees, allowances, schedules, admission "
            "interview facts, campuses/locations, labs, contact details) AND as the default "
            "fallback for any ambiguous or out-of-scope substantive question that does not "
            "clearly match personalization, complaints, or interview. Already implemented."
        ),
        handler=_run_rag,
    )


def build_default_registry(pipeline: RagPipeline) -> ToolRegistry:
    """Build the 4-tool registry with Knowledge and Personalization implemented."""
    registry = ToolRegistry()

    registry.register(make_knowledge_tool(pipeline))

    from app.assistant.personalization import build_personalization_service

    personalization = build_personalization_service(pipeline)

    registry.register(
        ToolRegistration(
            name="personalization",
            implemented=True,
            description=(
                "Use for personal application and eligibility requests: 'I want to apply', "
                "'عايز أقدم', 'عايزة أقدم', 'أقدر أقدم؟', 'check if I am eligible', "
                "'recommend a program or track for me', or answers containing the visitor's "
                "qualification, age, field of study, skills or goal. Do not use for general "
                "facts about eligibility rules or application steps."
            ),
            handler=personalization.handle,
        )
    )

    registry.register(
        ToolRegistration(
            name="complaints",
            implemented=False,
            description=(
                "Intended for complaint classification, formal complaint intake, and complaint "
                "handling when the user wants to file or report a complaint about NTI services, "
                "training, or administration. Placeholder only (not yet implemented)."
            ),
            handler=None,
            future_integration_note=(
                "Connect future complaints tool here "
                "(can reuse app.chat.complaint and app.privacy.scrub)."
            ),
        )
    )

    registry.register(
        ToolRegistration(
            name="interview",
            implemented=False,
            description=(
                "Intended for interactive mock interview workflows, admission interview "
                "simulations, and interview coaching (do NOT use for factual questions about "
                "whether an NTI program has an interview; use 'knowledge' for those). "
                "Placeholder only (not yet implemented)."
            ),
            handler=None,
            future_integration_note="Connect future interactive interview-prep tool here.",
        )
    )

    return registry
