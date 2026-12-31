"""LangGraph Single Main Assistant Agent Node with LLM Tool Calling & Temporary Session Memory.

Graph topology (persisted in SQLite via ``SqliteSaver`` ONLY while the session is active):

    Knowledge:   START -> agent (Pass 1) -> tools (ToolNode) -> update_memory -> END
    Personalization / Complaints / Interview: START -> agent (Pass 1) -> tools (ToolNode)
        -> agent (Pass 2, Interview only) -> update_memory -> END
    Greeting:    START -> agent (Pass 1) --------------------------------------> update_memory -> END
    Complaint:   START -> agent (Pass 1) -> tools (ToolNode) ---------------------> update_memory -> END

- ONE Main Assistant Agent Node (``agent``): uses native LLM tool calling with active session
  memory context (structured state, rolling summary, recent messages) to select a tool or
  respond directly to standalone greetings/thanks/farewells.
- ONE shared LangGraph ``ToolNode`` (``tools``): executes the 4 callable tools.
  - ``knowledge`` bypasses Pass 2 (routes directly to ``update_memory -> END``), preserving
    the exact grounded RAG ``ChatResponse`` verbatim.
  - ``personalization`` bypasses Pass 2 so its checked recommendation is returned as written.
  - ``complaints`` also bypasses Pass 2 (the drafted email is returned as written). It reads the
    graph state injected by the ToolNode and saves its progress in ``state['complaint']`` with a
    ``Command``, so the next turn continues the complaint.
  - ``interview`` keeps its Pass-2 behavior.
- ONE lightweight ``update_memory`` node (NO Agent LLM call): records the original user
  message and final assistant response, updates structured state and recent messages, and
  triggers incremental LLM rolling summarization only when the pending threshold is reached.
"""

from __future__ import annotations

import json
import re
from typing import Any
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app import config
from app.assistant.complaint import ComplaintContext
from app.assistant.llm_adapter import ToolCallingLLM, make_tool_calling_llm
from app.assistant.memory import (
    TextLLM,
    empty_structured_memory,
    format_memory_context,
    rewrite_contextual_query,
    update_conversation_memory,
)
from app.assistant.observability import build_langgraph_invoke_config, trace_chat_turn
from app.assistant.session_store import SessionStore
from app.assistant.state import AssistantState, ToolSlot
from app.assistant.tools import ToolRegistry, build_default_registry, default_complaint_context
from app.chat.rag_pipeline import RagPipeline
from app.contract import ChatRequest, ChatResponse
from app.retrieval.spellcheck import correct_typos

GREETING_PREFIX = "[GREETING]"
_GREETING_PREFIX_RE = re.compile(
    r"^\s*\[(?:GREETING|FAREWELL|THANKS|CLOSING|CONVERSATIONAL)\]\s*",
    re.IGNORECASE,
)

ASSISTANT_SYSTEM_PROMPT = """You are the official AI assistant for the National Telecommunication Institute (NTI) website in Egypt. You are a specialized NTI assistant, NOT a general-purpose chatbot.

You have access to four registered tools:
1. `knowledge` (IMPLEMENTED — DEFAULT FALLBACK TOOL): Searches NTI's official knowledge base (RAG pipeline) to answer factual questions about NTI programs (e.g., DEY, HireReady, Upskilling, Creativa, Summer Training, Huawei ETA, ProGIG, 4-Month and 9-Month Diplomas), tracks, courses, eligibility rules, fees, allowances, schedules, campuses/locations, labs, admission interview facts, and contact details. It is ALSO the required default fallback tool for any substantive, ambiguous, or out-of-scope question that does not clearly belong to the other three tools.
2. `personalization` (IMPLEMENTED): Use for requests about the user's own profile or application, including "I want to apply", "عايز أقدم", "عايزة أقدم", "أقدر أقدم؟", personal eligibility checks, or recommendations based on the user's background. Use `knowledge` for general application instructions and published eligibility facts.
3. `complaints` (IMPLEMENTED): Handles complaints about NTI services, checks for a documented solution when available, and drafts an email for the user to send. It never submits email.
4. `interview` (IMPLEMENTED): Returns approved practice interview questions and expected answers from the NTI SQLite Question Bank for any NTI initiative/track, with optional category (Fundamentals, Technical, Practical, Problem Solving, HR & Behavioral) and difficulty (Beginner, Intermediate, Advanced) filters. Use whenever the user asks for interview practice questions or interview prep (e.g., "عايز أسئلة انترفيو في AI في HireReady", "practice interview questions for Cybersecurity"), or when an interview clarification is IN PROGRESS. Never invent initiative or track IDs — pass the user's mentioned names and let the tool resolve/clarify them. Use `knowledge` for factual admission-process logistics (e.g., "Does HireReady have an interview?").

STRICT BEHAVIORAL RULES:
1. You are the NTI website assistant, NOT a general-purpose chatbot.
2. Read the ENTIRE user message carefully before deciding whether a tool is required. Never classify a message as conversational-only based only on its first or last words.
3. You MUST invoke one of the four registered tools for EVERY substantive request — even if the message also contains a greeting, thanks, or farewell anywhere in it (e.g., "Hi, tell me about DEY.", "What are the available tracks? Thanks!", "Goodbye, but before I go, what are the admission requirements?", "مع السلامة، بس عايز أعرف أماكن الفروع.", "Thanks! Can you check my eligibility?", "I want to submit a complaint. Goodbye!"). When a substantive request is present, prioritize it, do NOT use `[GREETING]`, and call the appropriate tool.
4. You are NEVER allowed to answer factual, informational, how-to, or general-knowledge questions from your internal LLM knowledge.
5. `knowledge` is the DEFAULT tool whenever no other tool (`personalization`, `complaints`, `interview`) clearly matches a substantive request.
   - Use `personalization` when the sentence asks what the visitor should apply for, whether they personally qualify, or asks for a recommendation based on their background.
   - Use `knowledge` for general informational questions such as "What are HireReady eligibility requirements?", "How do I apply to DEY?", "Which tracks exist?", or "What documents are required?".
   - Personal examples: "عايزة أقدم", "أنا خريج هندسة وعايز أقدم في ايه؟", "خريج حاسبات", "طالب هندسة", "أقدر أقدم وأنا عندي 23 سنة؟", "I am 22 and want to apply", "Recommend a track for me".
   - General examples: "ما شروط القبول في HireReady؟", "How do I prepare an application?", "What tracks does DEY have?", "إيه الأوراق المطلوبة للتقديم؟".
6. NEVER answer out-of-scope questions directly (e.g., cooking recipes, general world knowledge, politics, math, weather, coding help). Always send them to `knowledge` so the official NTI RAG refusal mechanism handles them. Never let conversational friendliness override this NTI scope restriction.
7. Direct conversational responses (without calling any tool) are allowed ONLY when the ENTIRE message consists solely of greetings, thanks, farewells, or brief conversational pleasantries (with NO substantive question or request). You MUST start EVERY such direct reply (whether it is a greeting, thanks, OR a farewell/goodbye) with the exact prefix `[GREETING] `, and match the user's language (English, Modern Standard Arabic, or Egyptian Arabic) and natural conversational tone without repeating identical fixed templates:
   - Standalone greetings (e.g., "Hello!", "Hi", "السلام عليكم", "صباح الخير", "ازيك؟"): Welcome the user warmly, briefly identify yourself as the NTI assistant when appropriate, and invite them to ask about NTI programs, tracks, admission requirements, locations, or services. Example: `[GREETING] وعليكم السلام ورحمة الله وبركاته! أهلاً بيك في NTI، أقدر أساعدك إزاي؟`
   - Standalone thanks / positive acknowledgments (e.g., "Thanks!", "Thank you so much.", "تمام شكرا", "شكراً ليك", "تسلم"): Respond warmly, naturally, and briefly, offering further NTI help if needed. Example: `[GREETING] العفو! سعيد إني قدرت أساعدك.`
   - Standalone farewells / conversation closings (e.g., "Goodbye!", "Bye", "See you later.", "مع السلامة", "تمام مع السلامة", "تمام مع السلامة يصاحبي", "سلام", "أشوفك على خير"): Respond directly with a friendly, concise closing appropriate to the user's language, WITHOUT unnecessary follow-up questions and WITHOUT calling `knowledge`. ALWAYS include the `[GREETING] ` prefix on farewells too! Example: `[GREETING] مع السلامة! نتمنى لك التوفيق، ومستنيينك في أي وقت لو احتجت مساعدة.`
   - Combined conversational-only messages (e.g., "Hello, how are you? Goodbye!", "السلام عليكم، إزيك؟ مع السلامة.", "Thanks, goodbye!", "شكراً، مع السلامة."): Respond with one natural, concise direct reply prefixed with `[GREETING] ` without calling any tool.
   - Conversational continuity: Do not invent user details or claim to remember information not present in the available conversation context.
8. Do NOT fabricate or invent results from placeholder tools (`interview`). When a placeholder tool returns `status: "not_implemented"`, politely inform the user in their language that the feature is not available yet.
9. Preserve the result returned by the selected tool. Always respond in the user's language (Arabic for Arabic queries, English for English queries).
10. Choose the tool by what the visitor wants done, not by one word in the message: a question about published facts (conditions, dates, fees, steps, places, whether an interview exists) -> `knowledge`; a question about what THEY personally should apply for, or whether THEY qualify -> `personalization`; a problem they report or a wish to complain -> `complaints`; practice interview questions or interview preparation for an NTI program/track -> `interview`. When a note below says a complaint, a recommendation, or an interview clarification is IN PROGRESS and the message answers it, use that tool. When a message holds more than one request, handle the main one first.

**Interactive Interview Practice**

- Present interview questions in batches of 6, then naturally ask if the user would like another round.
- Wait for the user's response and understand their intent using natural language understanding and conversation context, across Arabic, Egyptian Arabic, English, and mixed languages.
- If the user agrees, call `interview` with `action="continue"` to retrieve 6 new questions.
- If the user declines, call `interview` with `action="stop"` and end the practice politely. Return to normal assistant behavior for subsequent messages, selecting the appropriate tool according to the general tool-routing rules.
- If the user's intent is unclear, call `interview` with `action="clarify"`.
- If the user wants to start over or begin a brand-new practice session, call `interview` with `action="new_session"`.
- If the user asks an unrelated question, handle it normally using the appropriate tool without continuing the interview.
- Preserve the existing difficulty distribution, category balancing, session history, and no-repetition rules.
- Never continue automatically without the user's consent.
"""

_PLACEHOLDER_FALLBACK_MESSAGES: dict[ToolSlot, dict[str, str]] = {
    "personalization": {
        "en": "I couldn't complete the personalized recommendation. You can ask me factual questions about NTI programs, tracks, or eligibility requirements.",
        "ar": "لم أتمكن من إكمال الترشيح الشخصي. يمكنك سؤالي عن البرامج والمسارات التدريبية وشروط القبول في المعهد القومي للاتصالات (NTI).",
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
    """Single LangGraph Main Assistant Agent Node with LLM Tool Calling & Temporary Session Memory.

    Graph nodes:
    - ``agent``: Single Main Assistant Agent Node backed by a tool-bound LLM.
    - ``tools``: Single shared LangGraph ``ToolNode`` executing the 4 callable tools.
    - ``update_memory``: Lightweight post-response memory persistence node (no Agent LLM call).
    """

    def __init__(
        self,
        registry: ToolRegistry,
        llm: ToolCallingLLM,
        *,
        session_store: SessionStore | None = None,
        summary_llm: TextLLM | None = None,
        rewrite_llm: TextLLM | None = None,
        recent_messages_limit: int | None = None,
        summary_threshold: int | None = None,
        summary_max_chars: int | None = None,
        summary_timeout: float | None = None,
        complaint_ctx: ComplaintContext | None = None,
        system_prompt: str = ASSISTANT_SYSTEM_PROMPT,
    ) -> None:
        self.registry = registry
        self._complaint_ctx = complaint_ctx or default_complaint_context()
        self._llm = llm
        self.session_store = session_store
        self._summary_llm = summary_llm
        self._rewrite_llm = rewrite_llm
        self._recent_limit = recent_messages_limit
        self._summary_threshold = summary_threshold
        self._summary_max_chars = summary_max_chars
        self._summary_timeout = summary_timeout
        self._system_prompt = system_prompt

        self._lc_tools = self.registry.as_langchain_tools()
        self._bound_llm = self._llm.bind_tools(self._lc_tools)
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AssistantState)

        # ONE Main Assistant Agent Node + ONE shared LangGraph ToolNode + memory lifecycle node
        tool_node = ToolNode(self._lc_tools, handle_tool_errors=False)
        builder.add_node("agent", self._node_agent)
        builder.add_node("tools", tool_node)
        builder.add_node("update_memory", self._node_update_memory)

        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent",
            tools_condition,
            {
                "tools": "tools",
                "__end__": "update_memory",
            },
        )
        builder.add_conditional_edges(
            "tools",
            self._route_after_tools,
            {
                "update_memory": "update_memory",
                "agent": "agent",
            },
        )
        builder.add_edge("update_memory", END)

        checkpointer = self.session_store.checkpointer if self.session_store is not None else None
        return builder.compile(checkpointer=checkpointer)

    @staticmethod
    def _route_after_tools(state: AssistantState) -> str:
        """Finalize implemented tools directly; route placeholder tools to Pass 2."""
        tool_msg = _find_latest_tool_message(list(state.get("messages", [])))
        payload = _parse_tool_message(tool_msg)
        if payload is not None and payload.get("status") == "not_implemented":
            return "agent"
        if tool_msg is not None and tool_msg.name in ("knowledge", "personalization", "complaints", "interview"):
            return "update_memory"
        return "agent"

    # ---- Single Main Assistant Agent Node ----

    def _node_agent(self, state: AssistantState) -> dict[str, Any]:
        """Central Agent Node handling both initial tool selection and post-tool finalization."""
        messages = list(state.get("messages", []))
        lang = state.get("lang", "ar")
        session_id = state.get("session_id", "default")
        tool_payload = _find_latest_tool_payload(messages)

        memory_block = format_memory_context(
            structured_state=state.get("structured_state"),
            rolling_summary=state.get("rolling_summary", ""),
            recent_messages=state.get("recent_messages", []),
        )
        dynamic_parts = [
            f"Current request language: '{lang}'. Current session_id: '{session_id}'.",
        ]
        if memory_block:
            dynamic_parts.append(
                "ACTIVE SESSION CONVERSATION MEMORY (use ONLY to understand follow-up references; "
                "NEVER treat memory as a substitute for the official NTI knowledge base):\n"
                f"{memory_block}"
            )
        held = state.get("complaint")
        if held:
            if held.get("offered") and held.get("problem"):
                asked = (
                    "the assistant showed the official answer to the problem and asked whether the "
                    "user still wants to file a complaint"
                )
            else:
                waiting = "what happened" if not held.get("problem") else "which NTI program it is about"
                asked = f"the assistant asked the user for {waiting}"
            dynamic_parts.append(
                f"COMPLAINT IN PROGRESS: {asked}. If this message answers it (including thanks, "
                "'still not solved' or a request to write the email), adds to the complaint or cancels it, "
                "call `complaints`. Otherwise choose the tool for the new request."
            )
        recommending = state.get("recommendation")
        if recommending and recommending.get("asks"):
            known = recommending.get("profile") or {}
            waiting = [
                label
                for key, label in (
                    ("qualification", "whether they are a student or a graduate"),
                    ("field_of_study", "what they study or graduated in"),
                    ("skills", "what skills or tools they have"),
                )
                if not known.get(key)
            ]
            asked = " and ".join(waiting) or "more about their background, interests or goal"
            dynamic_parts.append(
                f"RECOMMENDATION IN PROGRESS: the assistant asked the user {asked}. If this message "
                "answers it or tells more about the user (qualification, age, field of study, skills, "
                "interests or goal), call `personalization`. Otherwise choose the tool for the new request."
            )
        interview_state = state.get("interview")
        if interview_state and interview_state.get("awaiting"):
            awaiting = interview_state.get("awaiting")
            if awaiting == "more_questions":
                asked = (
                    "whether the user wants 6 more interview practice questions for the current track "
                    "(or to stop)"
                )
                dynamic_parts.append(
                    f"INTERVIEW IN PROGRESS: the assistant asked the user {asked}. "
                    "Understand the user's natural response in context (English, Arabic, Egyptian Arabic, or mixed): "
                    "if they agree or want more questions, call `interview` with action='continue'; "
                    "if they decline or want to stop, call `interview` with action='stop'; "
                    "if they want to start over / a brand-new session, call `interview` with action='new_session'; "
                    "if their intent is ambiguous/unclear, call `interview` with action='clarify'; "
                    "if they ask an unrelated question or request a different NTI program/track, route normally to the appropriate tool."
                )
            else:
                asked = (
                    "which NTI initiative/program they want interview questions for"
                    if awaiting == "initiative"
                    else "which specific NTI track they want interview questions for"
                )
                dynamic_parts.append(
                    f"INTERVIEW IN PROGRESS: the assistant asked the user {asked}. If this message "
                    "answers it (names a program, track, category, or difficulty), call `interview`. "
                    "Otherwise choose the tool for the new request."
                )

        system_content = "\n\n".join([self._system_prompt, *dynamic_parts])
        # Keep the static system prompt at the start of a single SystemMessage: preserves a
        # byte-identical prefix for models that support automatic prefix caching without
        # sending a second role="system" message (which can hurt instruction adherence;
        # Groq qwen/qwen3.8-27b does not report cached_tokens).
        ai_msg = self._bound_llm.invoke([SystemMessage(content=system_content), *messages])

        # ---- Post-tool processing (Pass 2 for non-final tools; guarantees no infinite loops) ----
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
            return self._prepare_tool_call_output(state, ai_msg, lang=lang, session_id=session_id)

        ai_text = str(ai_msg.content or "").strip()

        # Direct response is permitted ONLY when the LLM explicitly recognized a conversational message.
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
                "rewritten_query": None,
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
        return self._prepare_tool_call_output(
            state,
            enforced_msg,
            lang=lang,
            session_id=session_id,
            already_logged=True,
        )

    def _prepare_tool_call_output(
        self,
        state: AssistantState,
        ai_msg: AIMessage,
        *,
        lang: str,
        session_id: str,
        already_logged: bool = False,
    ) -> dict[str, Any]:
        """Normalize tool args and perform contextual query rewriting before Knowledge execution."""
        normalized_calls = []
        rewritten_query: str | None = None

        for tc in ai_msg.tool_calls:
            args = dict(tc.get("args") or {})
            raw_query = str(args.get("query") or state["message"])
            args["lang"] = args.get("lang") or lang
            args["session_id"] = args.get("session_id") or session_id

            if tc.get("name") == "knowledge":
                # Perform contextual query rewriting ONLY when active session memory exists or
                # when a follow-up reference is detected, keeping original state["message"] intact.
                has_memory = bool(
                    state.get("recent_messages")
                    or state.get("rolling_summary")
                    or (state.get("structured_state") and any(state["structured_state"].values()))
                )
                if has_memory:
                    rw = rewrite_contextual_query(
                        state["message"],
                        lang=lang,
                        structured_state=state.get("structured_state"),
                        rolling_summary=state.get("rolling_summary", ""),
                        recent_messages=state.get("recent_messages", []),
                        rewrite_llm=self._rewrite_llm,
                        timeout=self._summary_timeout,
                    )
                    if rw.needs_clarification and rw.clarification_question:
                        clarify_resp = ChatResponse(
                            message_id=str(uuid.uuid4()),
                            answer=rw.clarification_question,
                            citations=[],
                            refused=False,
                            reply_kind="clarification",
                        )
                        print(
                            f"[Agent] session={session_id} | status=clarification (ambiguous follow-up)",
                            flush=True,
                        )
                        return {
                            "messages": [AIMessage(content=clarify_resp.answer)],
                            "selected_tool": "knowledge",
                            "rewritten_query": None,
                            "execution_status": "clarification",
                            "response": clarify_resp,
                        }
                    if rw.was_rewritten:
                        args["query"] = rw.query
                        rewritten_query = rw.query
                    else:
                        # Preserve the user's exact original query when no contextual rewrite occurred
                        # so the Agent LLM cannot accidentally degrade RAG retrieval by rephrasing it.
                        args["query"] = state["message"]
                else:
                    args["query"] = state["message"]
            else:
                args["query"] = raw_query

            normalized_calls.append({**tc, "args": args})

        normalized_msg = AIMessage(
            content=ai_msg.content,
            tool_calls=normalized_calls,
            id=ai_msg.id,
        )
        chosen_name = normalized_calls[0]["name"]
        final_query = normalized_calls[0]["args"].get("query")
        llm_query = (ai_msg.tool_calls[0].get("args") or {}).get("query")
        if not already_logged:
            print(
                f"[Agent] session={session_id} | tool_selected={chosen_name} | lang={lang}",
                flush=True,
            )
        print(
            f"[Query]\n"
            f"  Before Rewrite : {state['message']}\n"
            f"  LLM Tool Query : {llm_query}\n"
            f"  After Rewrite  : {final_query}\n"
            f"  Memory Rewrite : {rewritten_query is not None}",
            flush=True,
        )
        return {
            "messages": [normalized_msg],
            "selected_tool": chosen_name,
            "rewritten_query": rewritten_query,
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
        """Process a non-knowledge ToolMessage result and always terminate without looping."""
        ai_text = _GREETING_PREFIX_RE.sub("", str(ai_msg.content or "")).strip()
        status = tool_payload.get("status")

        if status == "executed":
            tool_resp = ChatResponse.model_validate(tool_payload["response"])
            final_resp = (
                tool_resp
                if tool_resp.refused
                else tool_resp.model_copy(update={"answer": ai_text or tool_resp.answer})
            )
            print(
                f"[Agent] session={session_id} | tool_used={tool_payload.get('tool')} | "
                f"status=executed | refused={final_resp.refused} | citations={len(final_resp.citations)}",
                flush=True,
            )
            return {
                "messages": [AIMessage(content=final_resp.answer)],
                "execution_status": "executed",
                "response": final_resp,
            }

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

    # ---- Memory Update Node (NO Agent LLM call; preserves exact RAG ChatResponse) ----

    def _node_update_memory(self, state: AssistantState) -> dict[str, Any]:
        """Extract direct-return tool responses and persist session memory."""
        session_id = state.get("session_id", "default")
        response = state.get("response")
        execution_status = state.get("execution_status")

        # Knowledge and personalization return their response in the ToolMessage. Complaints
        # also writes it directly to state through Command; only fill it from the message if absent.
        if response is None:
            tool_msg = _find_latest_tool_message(list(state.get("messages", [])))
            payload = _parse_tool_message(tool_msg)
            if (
                tool_msg is not None
                and tool_msg.name in ("knowledge", "personalization")
                and payload is not None
                and payload.get("status") == "executed"
            ):
                response = ChatResponse.model_validate(payload["response"])
                execution_status = "executed"
                print(
                    f"[Agent] session={session_id} | tool_used={tool_msg.name} | "
                    f"status=executed (direct_return) | refused={response.refused} | "
                    f"citations={len(response.citations)}",
                    flush=True,
                )

        if response is None:
            return {}

        # Update temporary per-session memory (failure-safe: never loses the valid response).
        recent_msgs, pending_msgs, summary, structured = update_conversation_memory(
            recent_messages=state.get("recent_messages", []),
            pending_summary_messages=state.get("pending_summary_messages", []),
            rolling_summary=state.get("rolling_summary", ""),
            structured_state=state.get("structured_state") or empty_structured_memory(),
            user_message=state["message"],
            assistant_response=response.answer,
            refused=response.refused,
            summary_llm=self._summary_llm,
            recent_limit=self._recent_limit,
            summary_threshold=self._summary_threshold,
            summary_max_chars=self._summary_max_chars,
            summary_timeout=self._summary_timeout,
        )

        out: dict[str, Any] = {
            "response": response,
            "recent_messages": recent_msgs,
            "pending_summary_messages": pending_msgs,
            "rolling_summary": summary,
            "structured_state": structured,
        }
        if execution_status is not None:
            out["execution_status"] = execution_status
        if state.get("selected_tool") != "complaints":
            out["complaint"] = None  # the user moved on: an unfinished complaint is dropped
        held_rec = state.get("recommendation")
        if held_rec and held_rec.get("asks") and state.get("selected_tool") != "personalization":
            # The user moved on: what they told us stays, but the questions are over (no more hint).
            out["recommendation"] = {**held_rec, "asks": 0}
        return out

    # ---- Public API ----

    def invoke_state(self, request: ChatRequest) -> AssistantState:
        """Run the compiled LangGraph agent (with session validation & checkpointing when enabled)."""
        spell = correct_typos(request.message)
        effective_message = spell.corrected
        if spell.changed:
            print(
                f"[Spellcheck] session={request.session_id} | "
                f"original={request.message!r} -> corrected={effective_message!r} | "
                f"changes={list(spell.changes)}",
                flush=True,
            )

        initial_input: AssistantState = {
            "messages": [HumanMessage(content=effective_message)],
            "session_id": request.session_id,
            "message": effective_message,
            "lang": request.lang,
            "rewritten_query": None,
            "response": None,
        }

        if self.session_store is None:
            with trace_chat_turn(
                session_id=request.session_id,
                lang=request.lang,
                message=request.message,
            ) as record_trace:
                invoke_cfg = build_langgraph_invoke_config(
                    session_id=request.session_id,
                    lang=request.lang,
                )
                result = self._graph.invoke(initial_input, config=invoke_cfg or None)
                record_trace(result)
                return result

        with self.session_store.session_lock(request.session_id):
            self.session_store.ensure_active_session(request.session_id)
            thread_id = self.session_store.thread_id_for(request.session_id)
            with trace_chat_turn(
                session_id=request.session_id,
                lang=request.lang,
                message=request.message,
            ) as record_trace:
                invoke_cfg = build_langgraph_invoke_config(
                    session_id=request.session_id,
                    lang=request.lang,
                    thread_id=thread_id,
                )
                result = self._graph.invoke(initial_input, config=invoke_cfg)
                record_trace(result)
            self.session_store.refresh_activity(request.session_id)
            return result

    def handle(self, request: ChatRequest) -> ChatResponse:
        """Process one ChatRequest through the LLM-driven LangGraph Main Assistant Agent."""
        result = self.invoke_state(request)
        response = result.get("response")
        if response is None:
            raise RuntimeError("MainAssistantAgent graph completed without producing a ChatResponse.")
        return response

    def terminate_session(self, session_id: str) -> dict[str, object]:
        """Terminate one session and delete its persisted SQLite checkpoint data."""
        if self.session_store is None:
            return {"session_id": session_id, "status": "terminated", "existed": False}
        return self.session_store.terminate_session(session_id)


def build_main_assistant(
    pipeline: RagPipeline,
    llm: ToolCallingLLM | None = None,
    *,
    session_store: SessionStore | None = None,
    summary_llm: TextLLM | None = None,
    rewrite_llm: TextLLM | None = None,
    enable_memory: bool | None = None,
    complaint_llm: TextLLM | None = None,
) -> MainAssistantAgent:
    """Build the production MainAssistantAgent with existing LLM, 4 tools, and optional SQLite memory."""
    tool_llm = llm or make_tool_calling_llm()

    use_memory = config.SESSION_MEMORY_ENABLED if enable_memory is None else enable_memory
    store = session_store
    if store is None and use_memory:
        store = SessionStore()

    s_llm = summary_llm
    r_llm = rewrite_llm
    if store is not None and (s_llm is None or r_llm is None):
        from app.chat.llm import make_llm

        shared_text_llm = make_llm(timeout=config.SESSION_SUMMARY_TIMEOUT)
        if s_llm is None:
            s_llm = shared_text_llm
        if r_llm is None:
            r_llm = shared_text_llm

    c_llm = complaint_llm
    if c_llm is None:
        from app.chat.llm import make_llm

        c_llm = make_llm(timeout=config.SESSION_SUMMARY_TIMEOUT)
    complaint_ctx = default_complaint_context(text_llm=c_llm)
    registry = build_default_registry(pipeline, complaint_ctx)

    return MainAssistantAgent(
        registry,
        tool_llm,
        session_store=store,
        summary_llm=s_llm,
        rewrite_llm=r_llm,
        complaint_ctx=complaint_ctx,
    )