"""Callable 4-tool architecture and registry for the LLM-driven LangGraph Main Assistant Agent.

Tools are registered as callable functions bound to the LLM and executed via LangGraph's
shared ``ToolNode`` (NOT as separate LangGraph graph nodes):

1. ``knowledge``       — IMPLEMENTED: wraps the existing production ``RagPipeline``.
2. ``personalization`` — IMPLEMENTED: profile analysis, eligibility checks, recommendations.
3. ``complaints``      — IMPLEMENTED: runs in the shared ToolNode with the graph state injected
                          (``InjectedState``) and saves its progress with ``Command(update=...)``,
                          so a complaint continues across turns (``app.assistant.complaint``).
4. ``interview``       — PLACEHOLDER: interactive mock interview workflows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import json
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, StructuredTool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel, Field

from app import config
from app.assistant.complaint import ComplaintContext, run_complaint
from app.assistant.interview_tool import InterviewAction, run_interview_turn
from app.assistant.observability import trace_semantic_cache
from app.assistant.personalization import PersonalizationService
from app.assistant.state import ToolSlot
from app.cache.semantic_cache import SemanticCache, build_semantic_cache
from app.catalog.loader import load_programs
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
    # A tool that needs the graph state builds its own LangGraph tool (see make_complaints_tool).
    graph_tool: Callable[[], BaseTool] | None = None

    def execute(self, request: ChatRequest) -> ChatResponse:
        if not self.implemented or self.handler is None:
            raise NotImplementedError(
                f"Tool '{self.name}' is a placeholder and is not implemented in this phase."
            )
        return self.handler(request)

    def to_langchain_tool(self) -> StructuredTool:
        """Build a LangChain/LangGraph callable StructuredTool for LLM binding & ToolNode."""
        if self.graph_tool is not None:
            return self.graph_tool()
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


def make_knowledge_tool(pipeline: RagPipeline, cache: SemanticCache | None = None) -> ToolRegistration:
    """Wrap the existing production ``RagPipeline`` as the callable Knowledge Tool.

    With a ``cache`` the finished answer of a question already answered (or a close paraphrase of
    it, see ``app.cache.semantic_cache``) is returned without retrieval or generation."""

    def _run_rag(request: ChatRequest) -> ChatResponse:
        with trace_semantic_cache() as record_cache:
            if cache is None:
                record_cache(
                    {
                        "cache_enabled": False,
                        "cache_status": "disabled",
                        "cache_hit": False,
                        "served_from_cache": False,
                    }
                )
                return pipeline.answer(request.message, request.lang)

            response, lookup = cache.get_or_compute(
                request.message, request.lang, lambda: pipeline.answer(request.message, request.lang)
            )
            record_cache(
                {
                    "cache_enabled": True,
                    "cache_status": lookup.status,
                    "cache_hit": lookup.hit,
                    "served_from_cache": lookup.hit and not cache.shadow,
                    "shadow": cache.shadow,
                    "lookup_ms": lookup.lookup_ms,
                    "similarity": lookup.similarity,
                    "guard_ok": lookup.guard_ok,
                    "store_attempted": lookup.store_attempted,
                    "stored": lookup.stored,
                    "shadow_answer_match": lookup.shadow_answer_match,
                    "shadow_citations_match": lookup.shadow_citations_match,
                    "shadow_agree": lookup.shadow_agree,
                }
            )
            return response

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


def default_complaint_context(text_llm=None) -> ComplaintContext:
    """The approved programs (names, pages, contact emails) and the Contact Us page."""
    return ComplaintContext(
        programs=load_programs(allowed_domain=config.ALLOWED_SOURCE_DOMAIN),
        contact_us_url=config.CONTACT_URL,
        text_llm=text_llm,
    )


class ComplaintToolInput(AssistantToolInput):
    """What the LLM fills in, plus what the ToolNode injects (hidden from the LLM)."""

    state: Annotated[dict, InjectedState]
    tool_call_id: Annotated[str, InjectedToolCallId]


def make_complaints_tool(ctx: ComplaintContext) -> ToolRegistration:
    """The complaints tool. In the ToolNode it reads the complaint collected so far from the graph
    state and saves the new progress and the response with ``Command(update=...)``; ``handler`` is
    the one-turn version (no progress) for ``execute``."""

    def _run(request: ChatRequest) -> ChatResponse:
        response, _progress = run_complaint(ctx, request, held=None)
        return response

    def _invoke(query: str, state: dict, tool_call_id: str, lang: Lang = "ar",
                session_id: str = "default") -> Command:
        # The visitor's own words (state["message"]), not the LLM's rewording of them.
        request = ChatRequest(session_id=state.get("session_id", session_id),
                              message=state.get("message") or query,
                              lang=state.get("lang", lang))
        memory: dict[str, Any] = state.get("structured_state") or {}
        response, progress = run_complaint(ctx, request, state.get("complaint"),
                                           current_program=memory.get("current_program"))
        payload = json.dumps({"status": "executed", "tool": "complaints",
                              "response": response.model_dump(mode="json")}, ensure_ascii=False)
        print(
            f"[Agent] session={request.session_id} | tool_used=complaints | status=executed | "
            f"drafted={response.complaint is not None} | in_progress={progress is not None}",
            flush=True,
        )
        return Command(update={
            "messages": [ToolMessage(content=payload, tool_call_id=tool_call_id, name="complaints")],
            "complaint": progress,
            "execution_status": "executed",
            "response": response,
        })

    description = (
            "Use when the user is unhappy with NTI, reports a problem with NTI services, training, "
            "staff, the website or administration, or wants to file a complaint. Also use for the "
            "user's answers while a complaint is in progress (what happened, which program) or to "
            "cancel it. It drafts a complaint email the user sends themselves; nothing is sent."
    )
    return ToolRegistration(
        name="complaints",
        implemented=True,
        description=description,
        handler=_run,
        graph_tool=lambda: StructuredTool.from_function(
            func=_invoke, name="complaints", description=description,
            args_schema=ComplaintToolInput,
        ),
    )


class PersonalizationToolInput(AssistantToolInput):
    """What the LLM fills in, plus what the ToolNode injects (hidden from the LLM)."""

    state: Annotated[dict, InjectedState]
    tool_call_id: Annotated[str, InjectedToolCallId]


def make_personalization_tool(service: PersonalizationService) -> ToolRegistration:
    """The recommendation tool. The LLM picks it like any other tool; in the ToolNode it reads what
    the visitor already told it from the graph state and saves the new profile with
    ``Command(update=...)``, so the next turn continues instead of asking again. ``handler`` is the
    one-turn version (nothing remembered) for ``execute``."""

    def _invoke(query: str, state: dict, tool_call_id: str, lang: Lang = "ar",
                session_id: str = "default") -> Command:
        # The visitor's own words (state["message"]), not the LLM's rewording of them: the profile
        # is read from what they said, and only what they said.
        request = ChatRequest(session_id=state.get("session_id", session_id),
                              message=state.get("message") or query,
                              lang=state.get("lang", lang))
        response, progress = service.run(request, state.get("recommendation"))
        payload = json.dumps({"status": "executed", "tool": "personalization",
                              "response": response.model_dump(mode="json")}, ensure_ascii=False)
        print(
            f"[Agent] session={request.session_id} | tool_used=personalization | status=executed | "
            f"kind={response.reply_kind} | asks={progress['asks']}",
            flush=True,
        )
        return Command(update={
            "messages": [ToolMessage(content=payload, tool_call_id=tool_call_id,
                                     name="personalization")],
            "recommendation": progress,
            "execution_status": "executed",
            "response": response,
        })

    description = (
        "Use for personal application and eligibility requests: 'I want to apply', "
        "'عايز أقدم', 'عايزة أقدم', 'أقدر أقدم؟', 'check if I am eligible', "
        "'recommend a program or track for me', or answers containing the visitor's "
        "qualification, age, field of study, skills or goal (including the answers to "
        "the questions this tool asked). Do not use for general "
        "facts about eligibility rules or application steps."
    )
    return ToolRegistration(
        name="personalization",
        implemented=True,
        description=description,
        handler=service.handle,
        graph_tool=lambda: StructuredTool.from_function(
            func=_invoke, name="personalization", description=description,
            args_schema=PersonalizationToolInput,
        ),
    )


class InterviewToolInput(AssistantToolInput):
    """Structured inputs for the SQLite Interview Practice Tool (plus injected LangGraph state)."""

    initiative: str | None = Field(
        default=None,
        description="Optional NTI initiative/program name mentioned by the user (e.g., HireReady, Creativa, Summer Training, Upskilling). Never invent an ID.",
    )
    track: str | None = Field(
        default=None,
        description="Optional NTI track or category mentioned by the user (e.g., Agentic AI, Computer Vision, AI, Cybersecurity). Never invent an ID.",
    )
    category: str | None = Field(
        default=None,
        description="Optional question category filter: Fundamentals, Technical, Practical, Problem Solving, or HR & Behavioral.",
    )
    difficulty: str | None = Field(
        default=None,
        description="Optional difficulty filter: Beginner, Intermediate, or Advanced.",
    )
    action: InterviewAction = Field(
        default="practice",
        description=(
            "Action to perform: 'practice' (default, start or resolve track/filter and get a balanced batch), "
            "'continue' (user agreed to get the next 6 questions for the active track), "
            "'stop' (user declined or wants to end practice politely), "
            "'clarify' (user response is ambiguous/unclear while awaiting continuation decision), "
            "or 'new_session' (user explicitly asked to start over / start a new practice session)."
        ),
    )
    state: Annotated[dict, InjectedState]
    tool_call_id: Annotated[str, InjectedToolCallId]


def make_interview_tool(db_path: str | None = None) -> ToolRegistration:
    """SQLite-backed Interview Practice Tool with multi-turn session clarification."""

    def _run(request: ChatRequest) -> ChatResponse:
        response, _progress = run_interview_turn(request, held=None, db_path=db_path)
        return response

    def _invoke(
        query: str,
        state: dict,
        tool_call_id: str,
        lang: Lang = "ar",
        session_id: str = "default",
        initiative: str | None = None,
        track: str | None = None,
        category: str | None = None,
        difficulty: str | None = None,
        action: InterviewAction = "practice",
    ) -> Command:
        request = ChatRequest(
            session_id=state.get("session_id", session_id),
            message=state.get("message") or query,
            lang=state.get("lang", lang),
        )
        memory: dict[str, Any] = state.get("structured_state") or {}
        response, progress = run_interview_turn(
            request,
            state.get("interview"),
            action=action,
            initiative_hint=initiative,
            track_hint=track,
            category_hint=category,
            difficulty_hint=difficulty,
            current_program=memory.get("current_program"),
            use_residual_fallback=False,
            db_path=db_path,
        )
        payload = json.dumps(
            {
                "status": "executed",
                "tool": "interview",
                "response": response.model_dump(mode="json"),
            },
            ensure_ascii=False,
        )
        q_count = response.interview_questions.total_questions if response.interview_questions else 0
        print(
            f"[Agent] session={request.session_id} | tool_used=interview | status=executed | "
            f"kind={response.reply_kind} | questions={q_count}",
            flush=True,
        )
        return Command(
            update={
                "messages": [ToolMessage(content=payload, tool_call_id=tool_call_id, name="interview")],
                "interview": progress,
                "execution_status": "executed",
                "response": response,
            }
        )

    description = (
        "Use whenever the user asks for interview preparation questions, practice interview questions, "
        "technical/HR/behavioral interview questions, or expected answers for an NTI initiative or track "
        "(e.g., 'عايز أسئلة انترفيو في AI في HireReady', 'interview questions for Computer Vision', "
        "'أسئلة مقابلة لتراك Cybersecurity'). Also use when an interview clarification is IN PROGRESS "
        "and the user specifies the initiative, track, category, or difficulty. For factual admission-process "
        "logistics (e.g., 'Does this program have an interview?', 'When is the interview?'), use `knowledge`."
    )
    return ToolRegistration(
        name="interview",
        implemented=True,
        description=description,
        handler=_run,
        graph_tool=lambda: StructuredTool.from_function(
            func=_invoke,
            name="interview",
            description=description,
            args_schema=InterviewToolInput,
        ),
    )


def build_default_registry(
    pipeline: RagPipeline,
    complaint_ctx: ComplaintContext | None = None,
    knowledge_cache: SemanticCache | None = None,
) -> ToolRegistry:
    """Build the 4-tool registry: Knowledge, Personalization and Complaints implemented.

    The knowledge answers go through the semantic cache when it is enabled (SEMANTIC_CACHE_ENABLED)
    or one is passed in."""
    registry = ToolRegistry()

    registry.register(
        make_knowledge_tool(
            pipeline, knowledge_cache if knowledge_cache is not None else build_semantic_cache(pipeline)
        )
    )

    from app.assistant.personalization import build_personalization_service

    personalization = build_personalization_service(pipeline)

    registry.register(make_personalization_tool(personalization))

    # The complaints tool looks for a documented solution in the same sources as `knowledge`.
    ctx = complaint_ctx or default_complaint_context()
    if ctx.find_solution is None:
        ctx = replace(ctx, find_solution=pipeline.answer)
    registry.register(make_complaints_tool(ctx))

    registry.register(make_interview_tool())

    return registry