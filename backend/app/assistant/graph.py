"""LangGraph Single Main Assistant Agent Node with LLM-Based Native Tool Calling.

Graph topology (stateless — compiled WITHOUT a checkpointer; Session Memory is out of scope):

    Knowledge:   START -> agent --(tool_calls)--> tools (ToolNode) ------------------> END
    Other Tools: START -> agent --(tool_calls)--> tools (ToolNode) -> agent ---------> END
    Greeting:    START -> agent --(no tool_calls)------------------------------------> END

- ONE Main Assistant Agent Node (``agent``): invokes the bound LLM with all four callable
  tools so the LLM itself decides whether a message is a simple greeting or which tool to
  call, and handles post-tool responses for non-knowledge tools.
- ONE shared LangGraph ``ToolNode`` (``tools``): executes whichever registered callable
  tool the LLM chose, followed by conditional routing:
  - ``knowledge`` tool -> direct return to ``END`` (skips Pass-2 Agent LLM call, preserving
    the exact grounded RAG ``ChatResponse`` verbatim).
  - ``personalization`` / ``complaints`` / ``interview`` -> loops back to ``agent`` (Pass 2).
- Strict NTI scope enforcement: direct responses are allowed ONLY for simple standalone
  greetings/pleasantries; any non-greeting direct answer is safely redirected to the
  ``knowledge`` tool so the existing RAG refusal mechanism handles out-of-scope queries.
- ZERO deterministic keyword-based intent or greeting routing.
"""

from __future__ import annotations

import json
import re
from typing import Any
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.assistant.llm_adapter import ToolCallingLLM, make_tool_calling_llm
from app.assistant.state import AssistantState, ToolSlot
from app.assistant.tools import ToolRegistry, build_default_registry
from app.chat.rag_pipeline import RagPipeline
from app.contract import ChatRequest, ChatResponse

GREETING_PREFIX = "[GREETING]"
_GREETING_PREFIX_RE = re.compile(
    r"^\s*\[(?:GREETING|FAREWELL|THANKS|CLOSING|CONVERSATIONAL)\]\s*",
    re.IGNORECASE,
)

ASSISTANT_SYSTEM_PROMPT = """You are the official AI assistant for the National Telecommunication Institute (NTI) website in Egypt. You are a specialized NTI assistant, NOT a general-purpose chatbot.

You have access to four registered tools:
1. `knowledge` (IMPLEMENTED — DEFAULT FALLBACK TOOL): Searches NTI's official knowledge base (RAG pipeline) to answer factual questions about NTI programs (e.g., DEY, HireReady, Upskilling, Creativa, Summer Training, Huawei ETA, ProGIG, 4-Month and 9-Month Diplomas), tracks, courses, eligibility rules, fees, allowances, schedules, campuses/locations, labs, admission interview facts, and contact details. It is ALSO the required default fallback tool for any substantive, ambiguous, or out-of-scope question that does not clearly belong to the other three tools.
2. `personalization` (IMPLEMENTED): Use for requests that concern the user's own profile or application, including "I want to apply", "عايز أقدم", "عايزة أقدم", "أقدر أقدم؟", "أنا خريج/طالب وأبغى ترشيح", "check if I am eligible", or "recommend a program/track for me". It also handles follow-up answers that provide the user's qualification, age, field of study, skills or goal. Do NOT use this tool for general questions about published eligibility rules or application steps for an unspecified visitor.
3. `complaints` (REGISTERED PLACEHOLDER — NOT YET IMPLEMENTED): Intended for complaint classification and formal complaint handling/submission.
4. `interview` (REGISTERED PLACEHOLDER — NOT YET IMPLEMENTED): Intended for interactive mock interview workflows and simulation.

STRICT BEHAVIORAL RULES:
1. You are the NTI website assistant, NOT a general-purpose chatbot.
2. Read the ENTIRE user message carefully before deciding whether a tool is required. Never classify a message as conversational-only based only on its first or last words.
3. You MUST invoke one of the four registered tools for EVERY substantive request — even if the message also contains a greeting, thanks, or farewell anywhere in it (e.g., "Hi, tell me about DEY.", "What are the available tracks? Thanks!", "Goodbye, but before I go, what are the admission requirements?", "مع السلامة، بس عايز أعرف أماكن الفروع.", "Thanks! Can you check my eligibility?", "I want to submit a complaint. Goodbye!"). When a substantive request is present, prioritize it, do NOT use `[GREETING]`, and call the appropriate tool.
4. You are NEVER allowed to answer factual, informational, how-to, or general-knowledge questions from your internal LLM knowledge.
5. `knowledge` is the DEFAULT tool whenever no other tool (`personalization`, `complaints`, `interview`) clearly matches a substantive request.
   - Use `personalization` when the sentence asks what the visitor should apply for, whether they personally qualify, or asks for a recommendation based on their background.
   - Use `knowledge` for general informational questions such as "What are HireReady eligibility requirements?", "How do I apply to DEY?", "Which tracks exist?", or "What documents are required?".
   - Personal examples: "عايزة أقدم", "أنا خريج هندسة وعايز أقدم في ايه؟", "أقدر أقدم وأنا عمره 23؟", "I am 22 and want to apply", "Recommend a track for me".
   - General examples: "ما شروط القبول في HireReady؟", "How do I prepare an application?", "What tracks does DEY have?", "إيه الأوراق المطلوبة للتقديم؟".
6. NEVER answer out-of-scope questions directly (e.g., cooking recipes, general world knowledge, politics, math, weather, coding help). Always send them to `knowledge` so the official NTI RAG refusal mechanism handles them. Never let conversational friendliness override this NTI scope restriction.
7. Direct conversational responses (without calling any tool) are allowed ONLY when the ENTIRE message consists solely of greetings, thanks, farewells, or brief conversational pleasantries (with NO substantive question or request). You MUST start EVERY such direct reply (whether it is a greeting, thanks, OR a farewell/goodbye) with the exact prefix `[GREETING] `, and match the user's language (English, Modern Standard Arabic, or Egyptian Arabic) and natural conversational tone without repeating identical fixed templates:
   - Standalone greetings (e.g., "Hello!", "Hi", "السلام عليكم", "صباح الخير", "ازيك؟"): Welcome the user warmly, briefly identify yourself as the NTI assistant when appropriate, and invite them to ask about NTI programs, tracks, admission requirements, locations, or services. Example: `[GREETING] وعليكم السلام ورحمة الله وبركاته! أهلاً بيك في NTI، أقدر أساعدك إزاي؟`
   - Standalone thanks / positive acknowledgments (e.g., "Thanks!", "Thank you so much.", "تمام شكرا", "شكراً ليك", "تسلم"): Respond warmly, naturally, and briefly, offering further NTI help if needed. Example: `[GREETING] العفو! سعيد إني قدرت أساعدك.`
   - Standalone farewells / conversation closings (e.g., "Goodbye!", "Bye", "See you later.", "مع السلامة", "تمام مع السلامة", "تمام مع السلامة يصاحبي", "سلام", "أشوفك على خير"): Respond directly with a friendly, concise closing appropriate to the user's language, WITHOUT unnecessary follow-up questions and WITHOUT calling `knowledge`. ALWAYS include the `[GREETING] ` prefix on farewells too! Example: `[GREETING] مع السلامة! نتمنى لك التوفيق، ومستنيينك في أي وقت لو احتجت مساعدة.`
   - Combined conversational-only messages (e.g., "Hello, how are you? Goodbye!", "السلام عليكم، إزيك؟ مع السلامة.", "Thanks, goodbye!", "شكراً، مع السلامة."): Respond with one natural, concise direct reply prefixed with `[GREETING] ` without calling any tool.
   - Conversational continuity: Do not invent user details or claim to remember information not present in the available conversation context.
8. Do NOT fabricate or invent results from placeholder tools (`personalization`, `complaints`, `interview`). When a placeholder tool returns `status: "not_implemented"`, politely inform the user in their language that the feature is not available yet.
9. Preserve the result returned by the selected tool. Always respond in the user's language (Arabic for Arabic queries, English for English queries).
"""

_PLACEHOLDER_FALLBACK_MESSAGES: dict[ToolSlot, dict[str, str]] = {
    "personalization": {
        "en": "The Personalization tool is not implemented yet. You can ask me factual questions about NTI programs, tracks, or eligibility requirements.",
        "ar": "أداة الترشيح والتخصيص غير مفعّلة حاليًا. يمكنك سؤالي عن البرامج والمسارات التدريبية وشروط القبول في المعهد القومي للاتصالات (NTI).",
    },
    "complaints": {
        "en": "The Complaints tool is not implemented yet. Please reach out directly via NTI Contact Us: https://www.nti.sci.eg/contact_us.html",
        "ar": "أداة تقديم الشكاوى غير مفعّلة حاليًا. يمكنك التواصل مباشرة عبر صفحة التواصل الرسمية للمعهد: https://www.nti.sci.eg/contact_us.html",
    },
    "interview": {
        "en": "The Interview preparation tool is not implemented yet. You can still ask me factual questions about NTI admission requirements.",
        "ar": "أداة التدريب على المقابلات الشخصية غير مفعّلة حاليًا. يمكنك سؤالي عن شروط القبول والتقديم في المعهد القومي للاتصالات (NTI).",
    },
}


def _find_latest_tool_message(messages: list[Any]) -> ToolMessage | None:
    """Return the most recent ToolMessage in ``messages``, if any."""
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            return msg
    return None


def _parse_tool_message(tool_msg: ToolMessage | None) -> dict[str, Any] | None:
    """Parse the JSON payload of a ToolMessage, if valid."""
    if tool_msg is None:
        return None
    raw = tool_msg.content if isinstance(tool_msg.content, str) else json.dumps(tool_msg.content)
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _find_latest_tool_payload(messages: list[Any]) -> dict[str, Any] | None:
    """Return the parsed JSON payload of the most recent ToolMessage, if any."""
    return _parse_tool_message(_find_latest_tool_message(messages))


class MainAssistantAgent:
    """Single LangGraph Main Assistant Agent Node with LLM-driven Tool Calling.

    Graph nodes:
    - ``agent``: Single Main Assistant Agent Node backed by a tool-bound LLM.
    - ``tools``: Single shared LangGraph ``ToolNode`` executing the 4 callable tools.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        llm: ToolCallingLLM,
        *,
        system_prompt: str = ASSISTANT_SYSTEM_PROMPT,
    ) -> None:
        self.registry = registry
        self._llm = llm
        self._system_prompt = system_prompt
        self._lc_tools = self.registry.as_langchain_tools()
        self._bound_llm = self._llm.bind_tools(self._lc_tools)
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AssistantState)

        # ONE Main Assistant Agent Node + ONE shared LangGraph ToolNode
        tool_node = ToolNode(self._lc_tools, handle_tool_errors=False)
        builder.add_node("agent", self._node_agent)
        builder.add_node("tools", tool_node)

        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent",
            tools_condition,
            {
                "tools": "tools",
                "__end__": END,
            },
        )
        builder.add_conditional_edges(
            "tools",
            self._route_after_tools,
            {
                "__end__": END,
                "agent": "agent",
            },
        )

        # Explicitly compiled WITHOUT a checkpointer (Session Memory is a future phase).
        return builder.compile()

    @staticmethod
    def _route_after_tools(state: AssistantState) -> str:
        """Route directly to END after finalizable tools; loop for placeholders only."""
        tool_msg = _find_latest_tool_message(list(state.get("messages", [])))
        if tool_msg is not None and tool_msg.name in ("knowledge", "personalization"):
            return "__end__"
        return "agent"

    # ---- Single Main Assistant Agent Node ----

    def _node_agent(self, state: AssistantState) -> dict[str, Any]:
        """Central Agent Node handling both initial tool selection and post-tool finalization."""
        messages = list(state.get("messages", []))
        lang = state.get("lang", "ar")
        session_id = state.get("session_id", "default")
        tool_payload = _find_latest_tool_payload(messages)

        system_content = (
            f"{self._system_prompt}\n"
            f"Current request language: '{lang}'. Current session_id: '{session_id}'."
        )
        ai_msg = self._bound_llm.invoke([SystemMessage(content=system_content), *messages])

        # ---- Post-tool processing (Pass 2: guarantees no infinite Agent <-> ToolNode loops) ----
        if tool_payload is not None:
            return self._finalize_after_tool(
                state=state,
                ai_msg=ai_msg,
                tool_payload=tool_payload,
                lang=lang,
                session_id=session_id,
            )

        # ---- Initial Agent decision (Pass 1: before any tool has executed) ----
        if ai_msg.tool_calls:
            normalized_calls = []
            for tc in ai_msg.tool_calls:
                args = dict(tc.get("args") or {})
                args.setdefault("query", state["message"])
                args.setdefault("lang", lang)
                args.setdefault("session_id", session_id)
                normalized_calls.append({**tc, "args": args})

            normalized_msg = AIMessage(
                content=ai_msg.content,
                tool_calls=normalized_calls,
                id=ai_msg.id,
            )
            chosen_name = normalized_calls[0]["name"]
            print(
                f"[Agent] session={session_id} | tool_selected={chosen_name} | lang={lang}",
                flush=True,
            )
            return {
                "messages": [normalized_msg],
                "selected_tool": chosen_name,
            }

        ai_text = str(ai_msg.content or "").strip()

        # Direct response is permitted ONLY when the LLM explicitly recognized a simple greeting.
        if _GREETING_PREFIX_RE.match(ai_text):
            clean_greeting = _GREETING_PREFIX_RE.sub("", ai_text).strip()
            final_msg = AIMessage(content=clean_greeting, id=ai_msg.id)
            final_resp = ChatResponse(
                message_id=str(uuid.uuid4()),
                answer=clean_greeting,
                citations=[],
                refused=False,
                reply_kind="chat",
            )
            print(
                f"[Agent] session={session_id} | tool_used=none | status=direct (greeting)",
                flush=True,
            )
            return {
                "messages": [final_msg],
                "selected_tool": None,
                "execution_status": "direct",
                "response": final_resp,
            }

        # Scope guardrail: the LLM attempted to answer a non-greeting request directly without
        # calling a tool. Do NOT expose the general-purpose answer — route to `knowledge` via
        # the shared ToolNode so the existing RAG Pipeline grounds or refuses it.
        fallback_call_id = f"call_kb_{uuid.uuid4().hex[:12]}"
        enforced_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": fallback_call_id,
                    "name": "knowledge",
                    "args": {
                        "query": state["message"],
                        "lang": lang,
                        "session_id": session_id,
                    },
                }
            ],
        )
        print(
            f"[Agent] session={session_id} | tool_selected=knowledge (scope_guardrail) | "
            f"lang={lang} | raw_preview={ai_text[:60]!r}",
            flush=True,
        )
        return {
            "messages": [enforced_msg],
            "selected_tool": "knowledge",
        }

    def _finalize_after_tool(
        self,
        *,
        state: AssistantState,
        ai_msg: AIMessage,
        tool_payload: dict[str, Any],
        lang: str,
        session_id: str,
    ) -> dict[str, Any]:
        """Process a ToolMessage result and always terminate without re-entering ToolNode."""
        ai_text = _GREETING_PREFIX_RE.sub("", str(ai_msg.content or "")).strip()
        status = tool_payload.get("status")

        if status == "executed":
            tool_resp = ChatResponse.model_validate(tool_payload["response"])
            # Preserve RAG grounding/refusal safeguards and citations intact.
            if tool_resp.refused:
                final_resp = tool_resp
            else:
                final_resp = tool_resp.model_copy(update={"answer": ai_text or tool_resp.answer})
            print(
                f"[Agent] session={session_id} | tool_used={tool_payload.get('tool')} | "
                f"status=executed | refused={final_resp.refused} | citations={len(final_resp.citations)}",
                flush=True,
            )
            # Always emit an AIMessage with NO tool_calls so tools_condition routes to END.
            return {
                "messages": [AIMessage(content=final_resp.answer)],
                "execution_status": "executed",
                "response": final_resp,
            }

        # Placeholder tool returned status == "not_implemented".
        tool_name: ToolSlot = tool_payload.get("tool") or state.get("selected_tool") or "personalization"
        fallback_map = _PLACEHOLDER_FALLBACK_MESSAGES.get(
            tool_name, _PLACEHOLDER_FALLBACK_MESSAGES["personalization"]
        )
        final_resp = ChatResponse(
            message_id=str(uuid.uuid4()),
            answer=ai_text or fallback_map.get(lang, fallback_map["en"]),
            citations=[],
            refused=True,
        )
        print(
            f"[Agent] session={session_id} | tool_used={tool_name} | status=not_implemented",
            flush=True,
        )
        return {
            "messages": [AIMessage(content=final_resp.answer)],
            "execution_status": "not_implemented",
            "response": final_resp,
        }

    # ---- Public API ----

    def invoke_state(self, request: ChatRequest) -> AssistantState:
        """Run the compiled LangGraph agent and return the full final state."""
        result = self._graph.invoke(
            {
                "messages": [HumanMessage(content=request.message)],
                "session_id": request.session_id,
                "message": request.message,
                "lang": request.lang,
            }
        )

        # Direct-return path for finalizable tools: ToolNode routes straight to END
        # without a Pass-2 Agent LLM call. Preserve the exact tool ChatResponse.
        if result.get("response") is None:
            tool_msg = _find_latest_tool_message(list(result.get("messages", [])))
            payload = _parse_tool_message(tool_msg)
            if (
                tool_msg is not None
                and tool_msg.name in ("knowledge", "personalization")
                and payload is not None
                and payload.get("status") == "executed"
            ):
                tool_resp = ChatResponse.model_validate(payload["response"])
                result["execution_status"] = "executed"
                result["response"] = tool_resp
                print(
                    f"[Agent] session={request.session_id} | tool_used={tool_msg.name} | "
                    f"status=executed (direct_return) | refused={tool_resp.refused} | "
                    f"citations={len(tool_resp.citations)}",
                    flush=True,
                )

        return result

    def handle(self, request: ChatRequest) -> ChatResponse:
        """Process one ChatRequest through the LLM-driven LangGraph Main Assistant Agent."""
        result = self.invoke_state(request)
        response = result.get("response")
        if response is None:
            raise RuntimeError("MainAssistantAgent graph completed without producing a ChatResponse.")
        return response


def build_main_assistant(
    pipeline: RagPipeline,
    llm: ToolCallingLLM | None = None,
) -> MainAssistantAgent:
    """Build the production MainAssistantAgent with the existing LLM and 4 callable tools."""
    registry = build_default_registry(pipeline)
    tool_llm = llm or make_tool_calling_llm()
    return MainAssistantAgent(registry, tool_llm)
