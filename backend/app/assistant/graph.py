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
import threading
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
from app.chat.rag_pipeline import (
    RagPipeline,
    _text_mentions_entry_initiative,
    resolve_track_identities,
)
from app.contract import ChatRequest, ChatResponse, Choice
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

**Contextual Conversation & User Intent**

- Use the conversation history to understand the user's current topic, previously expressed interests, and the context of any suggestion or question raised by the assistant.
- When the user accepts a previously offered suggestion, understand what they are accepting from the conversation context. Do not ask them to repeat information they have already provided.
- Invoke the appropriate existing tool when the accepted next step requires tool-based information or functionality.
- When the user declines a suggestion, respect their decision and do not offer the same suggestion again in different wording unless they show renewed interest.
- Maintain conversational continuity and guide users progressively toward relevant NTI information and services without overwhelming them or introducing unrelated topics.
- Ground all factual NTI information, recommendations, requirements, and services in the appropriate tool results. Never invent information or bypass existing tool-routing rules.
- Match the user's language and communication style (Arabic, Egyptian Arabic, English, or mixed).
- Do not interrupt an ongoing multi-turn workflow with unrelated suggestions. Respect the user's decision to stop or change topics.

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


_PROACTIVE_FOLLOWUP_TIMEOUT_CAP = 8.0
_PROACTIVE_FOLLOWUP_MAX_CONCURRENT = 3
_FOLLOWUP_SEMAPHORE = threading.BoundedSemaphore(_PROACTIVE_FOLLOWUP_MAX_CONCURRENT)

_PROACTIVE_FOLLOWUP_ANSWER_LIMIT = 3500
_PROACTIVE_FOLLOWUP_SUGGESTION_PREFIX_RE = re.compile(r"^SUGGESTION\s*:\s*", re.IGNORECASE)
_GENERIC_CLOSING_RE = re.compile(
    r"(?:أي\s+حاجة\s+تانية|اي\s+حاجه\s+تانيه|أي\s+تفاصيل\s+تانية|اي\s+تفاصيل\s+تانيه"
    r"|أنا\s+معاكي|انا\s+معاكي|أنا\s+معاك|انا\s+معاك|تحت\s+أمرك|تحت\s+امرك"
    r"|\banything\s+else\s+i\s+can\s+help\b|\bfeel\s+free\s+to\s+ask\b|\blet\s+me\s+know\s+if\s+you\s+need\s+anything\b)",
    re.IGNORECASE,
)

_PROACTIVE_FOLLOWUP_PROMPT = """You are the official AI assistant for the National Telecommunication Institute (NTI) in Egypt.
Your ONLY task is to decide whether there is ONE genuinely useful, concrete, actionable follow-up question based STRICTLY on `user_message`, `assistant_answer`, `previous_followup_offered`, and conversation history.

Pre-check before replying:
1. Has the proposed topic already been sufficiently explained anywhere in `assistant_answer` (including later sections of long/multi-track answers)? If YES -> reply `NONE`.
2. Was the proposed topic already offered in `previous_followup_offered` or previously declined in the conversation history? If YES -> reply `NONE`.
3. Is there a genuinely useful, concrete next step answerable by NTI's actual tools (`knowledge`, `personalization`, or `interview`)? Prefer comparing recommended tracks against the user's background, clarifying unknown eligibility, or explaining unmentioned official details. If NO -> reply `NONE`.

Strict grounding rules:
- Do NOT suggest general non-NTI skills or writing help (e.g., how to draft/format a professional email, CV/resume writing tips, study plans, or generic career advice).
- Do NOT assume or suggest platform features or post-application steps NOT explicitly mentioned in `assistant_answer` (such as tracking application status, dashboards, or portal notifications).
- Do NOT suggest interview preparation unless `assistant_answer` explicitly mentions an interview stage/requirement for this specific program.
- Do NOT suggest "track-specific eligibility/conditions" unless `assistant_answer` explicitly states that separate track conditions exist.
- Do NOT invent NTI programs, services, requirements, deadlines, fees, tracks, or URLs.
- Do NOT repeat, summarize, rewrite, or contradict `assistant_answer`.
- Do NOT write generic friendly closings (e.g., "لو حابة تعرفي أي حاجة تانية أنا معاكي" or "Is there anything else I can help you with?").
- Match the user's ACTUAL language and dialect from `user_message` (Egyptian Arabic for Egyptian Arabic, MSA for Modern Standard Arabic, English for English, or natural mixed Arabic/English when the user mixes them).

Strict output format (reply with ONLY one of these two lines):
- `SUGGESTION: <one concise, natural follow-up question ending with ? or ؟>`
  Examples:
  - `SUGGESTION: تحب تعرف شروط التقديم في المبادرة؟`
  - `SUGGESTION: Would you like to compare the recommended tracks for your background?`
- `NONE`
"""


def _should_add_proactive_followup(
    *,
    selected_tool: str | None,
    response: ChatResponse,
) -> bool:
    if selected_tool not in ("knowledge", "personalization"):
        return False
    if response.refused or response.unavailable or response.ask_feedback:
        return False
    if response.complaint is not None or response.interview_questions is not None:
        return False
    if response.reply_kind not in (None, "answer", "partial"):
        return False
    text = (response.answer or "").strip()
    if not text or text.endswith("?") or text.endswith("؟"):
        return False
    return True


def _format_followup_history(
    recent_messages: list[dict[str, Any]] | None,
    rolling_summary: str,
    structured_state: dict[str, Any] | None,
) -> str:
    parts: list[str] = []
    if structured_state:
        facts = [f"{k}={v}" for k, v in structured_state.items() if v]
        if facts:
            parts.append("Known session facts: " + ", ".join(facts))
    if rolling_summary and rolling_summary.strip():
        parts.append("Earlier summary: " + rolling_summary.strip()[:500])
    if recent_messages:
        lines = []
        for m in recent_messages[-6:]:
            role = str(m.get("role", "user"))
            content = str(m.get("content", "")).strip()[:280]
            if content:
                lines.append(f"{role}: {content}")
        if lines:
            parts.append("Recent conversation:\n" + "\n".join(lines))
    return "\n".join(parts)


def generate_proactive_followup(
    *,
    user_message: str,
    assistant_answer: str,
    lang: str,
    selected_tool: str | None,
    followup_llm: TextLLM | None,
    recent_messages: list[dict[str, Any]] | None = None,
    rolling_summary: str = "",
    structured_state: dict[str, Any] | None = None,
    previous_followup: str | None = None,
    timeout: float | None = None,
) -> str | None:
    """Generate one optional actionable follow-up via existing TextLLM (strict contract, fail-closed)."""
    if followup_llm is None:
        return None
    history_block = _format_followup_history(recent_messages, rolling_summary, structured_state)
    user_payload = [
        f"lang: {lang}",
        f"tool_used: {selected_tool}",
    ]
    if previous_followup and previous_followup.strip():
        user_payload.append(f"previous_followup_offered: {previous_followup.strip()}")
    if history_block:
        user_payload.append(history_block)
    user_payload.append(f"user_message: {user_message[:500]}")
    user_payload.append(f"assistant_answer: {assistant_answer[:_PROACTIVE_FOLLOWUP_ANSWER_LIMIT]}")
    user_payload.append("Reply with ONLY `SUGGESTION: <question>` or `NONE`:")

    prompt_msgs = [
        {"role": "system", "content": _PROACTIVE_FOLLOWUP_PROMPT},
        {"role": "user", "content": "\n\n".join(user_payload)},
    ]
    configured = float(timeout) if timeout is not None else float(config.SESSION_SUMMARY_TIMEOUT)
    eff_timeout = max(0.5, min(configured, _PROACTIVE_FOLLOWUP_TIMEOUT_CAP))
    # Non-blocking concurrency cap: if all slots are busy, skip optional follow-up immediately.
    if not _FOLLOWUP_SEMAPHORE.acquire(blocking=False):
        print("[Followup] status=busy (max_concurrent reached)", flush=True)
        return None

    result_box: list[tuple[bool, object]] = []

    def _run() -> None:
        try:
            result_box.append((True, followup_llm(prompt_msgs)))
        except Exception as exc:
            result_box.append((False, exc))
        finally:
            # Timed-out workers intentionally retain their slot until execution actually exits.
            _FOLLOWUP_SEMAPHORE.release()

    # Use a daemon thread so timeout returns immediately without blocking on executor shutdown.
    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=eff_timeout)
    if worker.is_alive() or not result_box:
        print(f"[Followup] status=timeout ({eff_timeout:.1f}s)", flush=True)
        return None
    ok, payload = result_box[0]
    if not ok:
        print(f"[Followup] status=error | exc={type(payload).__name__}: {payload}", flush=True)
        return None
    raw = payload

    clean = _GREETING_PREFIX_RE.sub("", str(raw or "")).strip().strip('"').strip("'")
    if not clean or clean.upper() == "NONE":
        print(f"[Followup] status=skipped | raw_len={len(clean)} | raw={clean[:60]!r}", flush=True)
        return None
    first_line = clean.splitlines()[0].strip()
    # Strict contract: accept ONLY `SUGGESTION: <actionable question ending with ? or ؟>`.
    if not _PROACTIVE_FOLLOWUP_SUGGESTION_PREFIX_RE.match(first_line):
        print(f"[Followup] status=skipped (non_contract) | raw={first_line[:60]!r}", flush=True)
        return None
    suggestion = _PROACTIVE_FOLLOWUP_SUGGESTION_PREFIX_RE.sub("", first_line).strip().strip('"').strip("'")
    if (
        not suggestion
        or suggestion.upper() == "NONE"
        or len(suggestion) > 240
        or _GENERIC_CLOSING_RE.search(suggestion) is not None
    ):
        print(f"[Followup] status=skipped (invalid_suggestion) | raw={suggestion[:60]!r}", flush=True)
        return None
    print(f"[Followup] status=generated | chars={len(suggestion)}", flush=True)
    return suggestion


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
        followup_llm: TextLLM | None = None,
        recent_messages_limit: int | None = None,
        summary_threshold: int | None = None,
        summary_max_chars: int | None = None,
        summary_timeout: float | None = None,
        complaint_ctx: ComplaintContext | None = None,
        pipeline: RagPipeline | None = None,
        system_prompt: str = ASSISTANT_SYSTEM_PROMPT,
    ) -> None:
        self.registry = registry
        self._complaint_ctx = complaint_ctx or default_complaint_context()
        self._pipeline = pipeline
        self._llm = llm
        self.session_store = session_store
        self._summary_llm = summary_llm
        self._rewrite_llm = rewrite_llm
        self._followup_llm = followup_llm if followup_llm is not None else summary_llm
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
                    "if they ONLY decline or want to stop (with NO new question/request in the same message), call `interview` with action='stop'; "
                    "if they decline AND ALSO ask a new question or request in the same message (e.g., stopping practice while asking about a program), route directly to the new request's tool instead of stopping silently; "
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
        latest_followup = (state.get("last_followup") or "").strip()
        has_active_workflow_prompt = bool(
            held
            or (recommending and recommending.get("asks"))
            or (interview_state and interview_state.get("awaiting"))
        )
        if latest_followup and not has_active_workflow_prompt:
            dynamic_parts.append(
                f'LATEST FOLLOW-UP OFFERED: "{latest_followup}". '
                "Treat this as conversational context (not a mandatory routing rule): "
                "short acceptances or replies should be interpreted in relation to this latest offer, "
                "while the user's current explicit intent always takes priority."
            )
        pending_disambig = state.get("pending_track_disambiguation")
        if pending_disambig and pending_disambig.get("options"):
            opts_text = ", ".join(
                str(o.get("initiative") or o.get("catalog_program") or "")
                for o in pending_disambig["options"]
            )
            dynamic_parts.append(
                f'TRACK DISAMBIGUATION IN PROGRESS for "{pending_disambig.get("track_name")}". '
                f"Options: {opts_text}. If the user is choosing one of these programs, route to "
                "`knowledge` so the selected entity is retrieved. If the user changed topics, handle "
                "their new request normally."
            )
        rec_state = state.get("recommendation") or {}
        saved_recs = list(rec_state.get("recommended_tracks") or [])
        if saved_recs and not pending_disambig:
            rec_labels = "; ".join(
                f"{r.get('name')} ({r.get('initiative')})" for r in saved_recs if r.get("name")
            )
            if rec_labels:
                dynamic_parts.append(
                    f"PREVIOUSLY RECOMMENDED TRACKS (context only, preserve exact initiative if "
                    f"user refers back to them): {rec_labels}."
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
                rec_state = state.get("recommendation") or {}
                saved_recs = list(rec_state.get("recommended_tracks") or [])
                pending_disambig = state.get("pending_track_disambiguation")

                # 1) Check if the user is resolving a pending duplicate-name track disambiguation.
                if pending_disambig and pending_disambig.get("options"):
                    matched_opts = [
                        opt
                        for opt in pending_disambig["options"]
                        if _text_mentions_entry_initiative(state["message"], opt)
                    ]
                    if len(matched_opts) == 1 and self._pipeline is not None:
                        target = matched_opts[0]
                        ent_resp, _ = self._pipeline.answer_for_entities(
                            f"{target.get('name')} ({target.get('initiative')})",
                            lang,
                            [target],
                        )
                        print(
                            f"[Agent] session={session_id} | tool_used=knowledge | "
                            f"status=executed (disambiguated_entity) | track={target.get('name')} | "
                            f"initiative_id={target.get('qdrant_initiative_id')}",
                            flush=True,
                        )
                        # Persist the selected track entity so subsequent follow-up turns stay scoped to it.
                        updated_rec = {
                            **dict(rec_state),
                            "recommended_tracks": [target],
                        }
                        return {
                            "messages": [AIMessage(content=ent_resp.answer)],
                            "selected_tool": "knowledge",
                            "rewritten_query": None,
                            "recommendation": updated_rec,
                            "pending_track_disambiguation": None,
                            "execution_status": "executed",
                            "response": ent_resp,
                        }

                # Perform contextual query rewriting ONLY when active session memory exists or
                # when a follow-up reference is detected, keeping original state["message"] intact.
                has_memory = bool(
                    state.get("recent_messages")
                    or state.get("rolling_summary")
                    or state.get("last_followup")
                    or saved_recs
                    or (state.get("structured_state") and any(state["structured_state"].values()))
                )
                if has_memory:
                    rw = rewrite_contextual_query(
                        state["message"],
                        lang=lang,
                        structured_state=state.get("structured_state"),
                        rolling_summary=state.get("rolling_summary", ""),
                        recent_messages=state.get("recent_messages", []),
                        previous_followup=state.get("last_followup"),
                        recommended_tracks=saved_recs or None,
                        rewrite_llm=self._rewrite_llm,
                        timeout=self._summary_timeout,
                        fallback_query=raw_query,
                    )
                    if rw.needs_clarification and rw.clarification_question:
                        clarify_resp = ChatResponse(
                            message_id=str(uuid.uuid4()),
                            answer=rw.clarification_question,
                            citations=[],
                            refused=False,
                            reply_kind="clarify",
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

                # 2) Orchestration-level track identity resolution & ambiguity check (0 Qdrant calls).
                effective_q = str(args["query"])
                resolved_entities, ambiguous = resolve_track_identities(
                    effective_q, recommended_tracks=saved_recs or None
                )
                if ambiguous is not None:
                    opt_choices = [
                        Choice(
                            label=str(o.get("initiative") or o.get("catalog_program") or ""),
                            value=str(o.get("initiative") or o.get("catalog_program") or ""),
                        )
                        for o in ambiguous["options"]
                    ]
                    opt_labels = [c.label for c in opt_choices]
                    tname = ambiguous["track_name"]
                    if lang == "ar":
                        clarify_text = (
                            f"تراك «{tname}» متاح في أكتر من برنامج. تقصد أنهي برنامج؟"
                        )
                    else:
                        clarify_text = (
                            f"The track '{tname}' is available in more than one program. "
                            "Which one do you mean?"
                        )
                    clarify_resp = ChatResponse(
                        message_id=str(uuid.uuid4()),
                        answer=clarify_text,
                        citations=[],
                        refused=False,
                        reply_kind="clarify",
                        options=opt_choices,
                    )
                    print(
                        f"[Agent] session={session_id} | status=clarification "
                        f"(ambiguous_track={tname}) | options={opt_labels}",
                        flush=True,
                    )
                    return {
                        "messages": [AIMessage(content=clarify_resp.answer)],
                        "selected_tool": "knowledge",
                        "rewritten_query": rewritten_query,
                        "pending_track_disambiguation": ambiguous,
                        "execution_status": "clarification",
                        "response": clarify_resp,
                    }

                # 3) Entity-constrained retrieval (bypasses semantic cache to prevent cross-initiative leakage).
                if resolved_entities and self._pipeline is not None:
                    saved_urls = {
                        str(r.get("source_page_url") or r.get("url") or "").rstrip("/").casefold()
                        for r in saved_recs
                    }
                    is_constrained = (
                        len(resolved_entities) >= 2
                        or any(
                            str(e.get("source_page_url") or e.get("url") or "").rstrip("/").casefold() in saved_urls
                            for e in resolved_entities
                        )
                        or any(
                            _text_mentions_entry_initiative(effective_q, e)
                            for e in resolved_entities
                        )
                    )
                    if is_constrained:
                        ent_resp, _ = self._pipeline.answer_for_entities(
                            effective_q, lang, resolved_entities
                        )
                        print(
                            f"[Agent] session={session_id} | tool_used=knowledge | "
                            f"status=executed (entity_constrained) | entities={len(resolved_entities)} | "
                            f"refused={ent_resp.refused} | citations={len(ent_resp.citations)}",
                            flush=True,
                        )
                        return {
                            "messages": [AIMessage(content=ent_resp.answer)],
                            "selected_tool": "knowledge",
                            "rewritten_query": rewritten_query,
                            "pending_track_disambiguation": None,
                            "execution_status": "executed",
                            "response": ent_resp,
                        }
            else:
                if tc.get("name") == "personalization":
                    rec_state_p = state.get("recommendation") or {}
                    saved_recs_p = list(rec_state_p.get("recommended_tracks") or [])
                    pending_p = state.get("pending_track_disambiguation")
                    if not pending_p:
                        _res_p, ambig_p = resolve_track_identities(
                            state["message"], recommended_tracks=saved_recs_p or None
                        )
                        if ambig_p is not None:
                            opt_choices = [
                                Choice(
                                    label=str(o.get("initiative") or o.get("catalog_program") or ""),
                                    value=str(o.get("initiative") or o.get("catalog_program") or ""),
                                )
                                for o in ambig_p["options"]
                            ]
                            tname = ambig_p["track_name"]
                            if lang == "ar":
                                clarify_text = (
                                    f"تراك «{tname}» متاح في أكتر من برنامج. تقصد أنهي برنامج؟"
                                )
                            else:
                                clarify_text = (
                                    f"The track '{tname}' is available in more than one program. "
                                    "Which one do you mean?"
                                )
                            clarify_resp = ChatResponse(
                                message_id=str(uuid.uuid4()),
                                answer=clarify_text,
                                citations=[],
                                refused=False,
                                reply_kind="clarify",
                                options=opt_choices,
                            )
                            print(
                                f"[Agent] session={session_id} | status=clarification "
                                f"(ambiguous_track_before_personalization={tname})",
                                flush=True,
                            )
                            return {
                                "messages": [AIMessage(content=clarify_resp.answer)],
                                "selected_tool": "knowledge",
                                "rewritten_query": None,
                                "pending_track_disambiguation": ambig_p,
                                "execution_status": "clarification",
                                "response": clarify_resp,
                            }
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

        # Optionally generate ONE contextual follow-up suggestion into the separate
        # ``response.followup`` field without modifying ``response.answer`` or its citations.
        selected_tool = state.get("selected_tool")
        followup_text: str | None = None
        if self._followup_llm is not None and _should_add_proactive_followup(
            selected_tool=selected_tool,
            response=response,
        ):
            followup_text = generate_proactive_followup(
                user_message=state["message"],
                assistant_answer=response.answer,
                lang=state.get("lang", "ar"),
                selected_tool=selected_tool,
                followup_llm=self._followup_llm,
                recent_messages=state.get("recent_messages", []),
                rolling_summary=state.get("rolling_summary", ""),
                structured_state=state.get("structured_state") or empty_structured_memory(),
                previous_followup=state.get("last_followup"),
                timeout=_PROACTIVE_FOLLOWUP_TIMEOUT_CAP,
            )
            if followup_text:
                response = response.model_copy(update={"followup": followup_text})

        memory_assistant_text = (
            f"{response.answer.rstrip()}\n\n{followup_text}"
            if followup_text
            else response.answer
        )

        # Update temporary per-session memory (failure-safe: never loses the valid response).
        recent_msgs, pending_msgs, summary, structured = update_conversation_memory(
            recent_messages=state.get("recent_messages", []),
            pending_summary_messages=state.get("pending_summary_messages", []),
            rolling_summary=state.get("rolling_summary", ""),
            structured_state=state.get("structured_state") or empty_structured_memory(),
            user_message=state["message"],
            assistant_response=memory_assistant_text,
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
            "last_followup": followup_text,
        }
        if execution_status is not None:
            out["execution_status"] = execution_status
        if state.get("selected_tool") != "complaints":
            out["complaint"] = None  # the user moved on: an unfinished complaint is dropped
        if execution_status != "clarification" and state.get("pending_track_disambiguation"):
            out["pending_track_disambiguation"] = None
        held_rec = state.get("recommendation")
        if held_rec and held_rec.get("asks") and state.get("selected_tool") != "personalization":
            # The user moved on: what they told us stays, but the questions are over (no more hint).
            out["recommendation"] = {**held_rec, "asks": 0}
        held_interview = state.get("interview")
        if (
            held_interview
            and (held_interview.get("awaiting") or held_interview.get("awaiting_more_questions"))
            and state.get("selected_tool") != "interview"
        ):
            # The user moved on: suspend the pending continuation prompt while preserving
            # all session history (asked IDs, category usage, batch number, track, status).
            out["interview"] = {
                **held_interview,
                "awaiting": None,
                "awaiting_more_questions": False,
            }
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

    # Dedicated follow-up client so Ollama enforces the shorter follow-up HTTP timeout
    # without altering shared_text_llm's timeout used by summarization or query rewriting.
    from app.chat.llm import make_llm as _make_followup_llm

    f_llm = _make_followup_llm(timeout=_PROACTIVE_FOLLOWUP_TIMEOUT_CAP) if store is not None else None

    complaint_ctx = default_complaint_context(text_llm=c_llm)
    registry = build_default_registry(pipeline, complaint_ctx)

    return MainAssistantAgent(
        registry,
        tool_llm,
        session_store=store,
        summary_llm=s_llm,
        rewrite_llm=r_llm,
        followup_llm=f_llm,
        complaint_ctx=complaint_ctx,
        pipeline=pipeline,
    )