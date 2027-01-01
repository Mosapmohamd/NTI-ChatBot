"""Temporary per-session memory components: Structured State, Recent Messages, Rolling Summary,
and Contextual Query Rewriting.

Design principles:
- Zero extra LLM calls on normal turns for structured state extraction or standalone queries.
- LLM-based incremental summarization runs ONLY when ``pending_summary_messages`` reaches
  ``SESSION_SUMMARY_THRESHOLD``; failures retain the previous summary and pending messages.
- Contextual query rewriting runs ONLY when a Knowledge query depends on prior session context,
  keeping the original user message separate from the rewritten RAG retrieval query.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import logging
import re
from typing import TypedDict

from app import config

logger = logging.getLogger(__name__)

TextLLM = Callable[[list[dict[str, str]]], str]


class StructuredMemory(TypedDict):
    """Structured conversational facts explicitly supported by the current session."""

    current_program: str | None
    current_track: str | None
    current_topic: str | None
    current_location: str | None


class ChatTurnMessage(TypedDict):
    role: str  # "user" | "assistant"
    content: str


def empty_structured_memory() -> StructuredMemory:
    return {
        "current_program": None,
        "current_track": None,
        "current_topic": None,
        "current_location": None,
    }


# ---- 1. Structured State Extraction (explicitly supported NTI entities only) ----

_PROGRAM_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:hire\s*ready|hireready)\b|هاير\s*ريدي|هير\s*ريدي", re.I), "HireReady"),
    (re.compile(r"\bupskilling\b|ابسكيلنج|أبسكيلنج", re.I), "Upskilling"),
    (re.compile(r"\bcreativa\b|كرياتيفا|كريتيفا|مراكز\s+إبداع", re.I), "Creativa"),
    (re.compile(r"\b(?:dey|digital\s+egypt\s+youth)\b|شباب\s+مصر\s+الرقمية", re.I), "DEY"),
    (re.compile(r"\bsummer\s+(?:training|internship)\b|التدريب\s+الصيفي|تدريب\s+صيفي", re.I), "Summer Training"),
    (re.compile(r"\b(?:huawei|eta)\b|هواوي|أكاديمية\s+المواهب", re.I), "Huawei ETA"),
    (re.compile(r"\bprogig\b|بروجيج|برو\s*جيج", re.I), "ProGIG"),
    (re.compile(r"\b4[\s-]*month\b|دبلومة\s*(?:ال)?4\s*شهور|أربعة\s*شهور", re.I), "4-Month Diploma"),
    (re.compile(r"\b9[\s-]*month\b|دبلومة\s*(?:ال)?9\s*شهور|تسعة\s*شهور", re.I), "9-Month Diploma"),
]

_TRACK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bagentic\s+ai(?:\s+developer)?\b", re.I), "Agentic AI Developer"),
    (re.compile(r"\baiops(?:\s+engineer)?\b", re.I), "AIOps Engineer"),
    (re.compile(r"\bai\s+in\s+data\s+analysis\b", re.I), "AI in Data Analysis"),
    (re.compile(r"\bcomputer\s+vision(?:\s+and\s+llm\s+engineering)?\b", re.I), "Computer Vision and LLM Engineering"),
    (re.compile(r"\bai[-\s]?powered\s+mobile\s+networks\b", re.I), "AI-Powered Mobile Networks"),
    (re.compile(r"\bdigital[-\s]?twin\s+engineering\b", re.I), "Digital-Twin Engineering"),
    (re.compile(r"\bcyber\s*security\b|الأمن\s+السيبراني|أمن\s+سيبراني", re.I), "Cybersecurity"),
    (re.compile(r"\bdevops\b", re.I), "DevOps"),
    (re.compile(r"\bdata\s+science\b|علوم\s+البيانات|تحليل\s+البيانات", re.I), "Data Science / Data Analysis"),
    (re.compile(r"\bembedded\s+systems\b|الأنظمة\s+المدمجة", re.I), "Embedded Systems"),
    (re.compile(r"\bsoftware\s+engineering\b|هندسة\s+البرمجيات", re.I), "Software Engineering"),
    (re.compile(r"\bcloud\s+computing\b|الحوسبة\s+السحابية", re.I), "Cloud Computing"),
    (re.compile(r"\b2d\s+motion\s+graphics\b|موشن\s+جرافيك", re.I), "2D Motion Graphics"),
    (re.compile(r"\bhcia[-\s]?security\b", re.I), "HCIA-Security"),
    (re.compile(r"\bpcb\b", re.I), "PCB Design & Fabrication"),
    (re.compile(r"\b(?:artificial\s+intelligence|ai\s+track|ai\s+courses)\b|الذكاء\s+الاصطناعي", re.I), "Artificial Intelligence"),
]

_LOCATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bsmart\s+village\b|القرية\s+الذكية", re.I), "Smart Village"),
    (re.compile(r"\bnasr\s+city\b|مدينة\s+نصر", re.I), "Nasr City"),
    (re.compile(r"\bnew\s+(?:administrative\s+)?capital\b|العاصمة\s+الإدارية|العاصمة\s+الادارية", re.I), "New Administrative Capital"),
    (re.compile(r"\balexandria\b|الإسكندرية|الاسكندرية|اسكندرية", re.I), "Alexandria"),
    (re.compile(r"\bmansoura\b|المنصورة|منصورة", re.I), "Mansoura"),
    (re.compile(r"\bassiut\b|\basyut\b|أسيوط|اسيوط", re.I), "Assiut"),
    (re.compile(r"\bgiza\b|الجيزة|جيزة", re.I), "Giza"),
    (re.compile(r"\bcairo\b|القاهرة|قاهرة", re.I), "Cairo"),
    (re.compile(r"\bsuez\b|السويس", re.I), "Suez"),
    (re.compile(r"\bismailia\b|الإسماعيلية|الاسماعيلية", re.I), "Ismailia"),
    (re.compile(r"\btanta\b|طنطا", re.I), "Tanta"),
    (re.compile(r"\bqena\b|قنا", re.I), "Qena"),
    (re.compile(r"\bsohag\b|سوهاج", re.I), "Sohag"),
    (re.compile(r"\bminya\b|المنيا|منيا", re.I), "Minya"),
    (re.compile(r"\baswan\b|أسوان|اسوان", re.I), "Aswan"),
]

_TOPIC_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:eligib|require|qualif|who\s+can\s+apply|condition)\w*\b|شروط|التقديم|القبول|مؤهل", re.I), "admission requirements"),
    (re.compile(r"\b(?:allowance|stipend|fee|cost|free|tuition|salary|financial)\w*\b|مكافأة|دعم\s+مالي|مصاريف|مجاني|تكلفة", re.I), "fees and financial allowance"),
    (re.compile(r"\b(?:duration|hours|weeks|months|schedule|attendance|online|offline)\b|مدة|ساعات|حضور|أونلاين|اونلاين", re.I), "duration and schedule"),
    (re.compile(r"\b(?:interview|exam|test|assessment)\b|انترفيو|مقابلة|اختبار|امتحان", re.I), "admission exam and interview"),
    (re.compile(r"\b(?:track|course|module|specialization|syllabus)\w*\b|تراك|تراكات|مسار|مسارات|كورس|كورسات", re.I), "tracks and courses"),
    (re.compile(r"\b(?:branch|location|address|campus|where)\w*\b|فرع|فروع|مقر|مقرات|عنوان|فين|مكان", re.I), "locations and branches"),
    (re.compile(r"\b(?:register|apply|contact|email|phone|deadline)\w*\b|تسجيل|تواصل|إيميل|ايميل|رقم", re.I), "registration and contact"),
]


def _match_first(patterns: Sequence[tuple[re.Pattern[str], str]], text: str) -> str | None:
    for pattern, canonical in patterns:
        if pattern.search(text):
            return canonical
    return None


def update_structured_state(
    current: StructuredMemory | None,
    user_message: str,
    assistant_response: str = "",
    *,
    refused: bool = False,
) -> StructuredMemory:
    """Update structured state from the user message (and verified non-refused assistant answer).

    - Preserves previously confirmed values when no new value is mentioned.
    - Updates values when the user explicitly switches or corrects them.
    - Never overwrites valid values with ``None`` and never invents unsupported values.
    """
    state: StructuredMemory = dict(empty_structured_memory())  # type: ignore[assignment]
    if current:
        for key in ("current_program", "current_track", "current_topic", "current_location"):
            if current.get(key):
                state[key] = current[key]

    # User message always has priority (supports explicit topic/program/location corrections).
    prog = _match_first(_PROGRAM_PATTERNS, user_message)
    track = _match_first(_TRACK_PATTERNS, user_message)
    loc = _match_first(_LOCATION_PATTERNS, user_message)
    topic = _match_first(_TOPIC_PATTERNS, user_message)

    if prog:
        if state["current_program"] and state["current_program"] != prog and not track:
            # Explicit program switch clears stale track from the previous program.
            state["current_track"] = None
        state["current_program"] = prog
    if track:
        state["current_track"] = track
    if loc:
        state["current_location"] = loc
    if topic:
        state["current_topic"] = topic
    elif prog and not state["current_topic"]:
        state["current_topic"] = "program information"

    # Extract location/program from verified tool answer ONLY if not already set in user message
    # and the tool did NOT refuse (prevents polluting state with Contact Us refusal text).
    if not refused and assistant_response:
        if not state["current_program"]:
            ans_prog = _match_first(_PROGRAM_PATTERNS, assistant_response)
            if ans_prog:
                state["current_program"] = ans_prog
        if not state["current_location"]:
            ans_loc = _match_first(_LOCATION_PATTERNS, assistant_response)
            if ans_loc:
                state["current_location"] = ans_loc

    return state


# ---- 2. Recent Messages & Incremental Rolling Summary ----

_SUMMARY_SYSTEM_PROMPT = """You maintain a compact rolling summary of an active NTI (National Telecommunication Institute) chatbot conversation.

Rules:
- Summarize ONLY facts explicitly present in the previous summary and the new messages.
- Preserve discussed NTI programs, tracks, locations, user preferences/constraints, corrections, and clarifications needed to resolve future follow-up questions.
- Respect user corrections: if the user changed or corrected an earlier program, track, or preference, keep the corrected information.
- Do NOT invent facts, answer questions, or add external knowledge.
- Support Arabic, English, and mixed Arabic-English conversations naturally.
- Return ONLY the plain-text summary (no Markdown headers, no preamble, no explanations).
"""


def _invoke_with_timeout(fn: TextLLM, messages: list[dict[str, str]], timeout: float) -> str:
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn, messages)
        return future.result(timeout=timeout)


def summarize_incrementally(
    previous_summary: str,
    new_messages: Sequence[ChatTurnMessage],
    llm: TextLLM,
    *,
    max_chars: int | None = None,
    timeout: float | None = None,
) -> tuple[str, bool]:
    """Incrementally update the rolling summary using only previous_summary + new_messages.

    Returns ``(updated_summary, succeeded)``. On timeout, exception, or empty/invalid output,
    returns ``(previous_summary, False)`` so the caller retains ``new_messages`` for retry.
    """
    limit = config.SESSION_SUMMARY_MAX_CHARS if max_chars is None else max_chars
    wait_s = config.SESSION_SUMMARY_TIMEOUT if timeout is None else timeout

    formatted_lines = [f"{m['role'].upper()}: {m['content']}" for m in new_messages]
    user_prompt = (
        f"Previous summary:\n{previous_summary.strip() or '(none)'}\n\n"
        f"New messages to incorporate:\n" + "\n".join(formatted_lines) + "\n\n"
        f"Write an updated concise summary under {limit} characters."
    )
    prompt_messages = [
        {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        raw = _invoke_with_timeout(llm, prompt_messages, wait_s)
    except FuturesTimeoutError:
        logger.warning("Incremental session summarization timed out after %.1fs.", wait_s)
        return previous_summary, False
    except Exception:
        logger.warning("Incremental session summarization failed; preserving previous summary.", exc_info=True)
        return previous_summary, False

    if not isinstance(raw, str):
        return previous_summary, False
    cleaned = raw.strip()
    if not cleaned:
        return previous_summary, False

    if len(cleaned) > limit:
        cleaned = cleaned[:limit].rstrip()
    return cleaned, True


def update_conversation_memory(
    *,
    recent_messages: Sequence[ChatTurnMessage],
    pending_summary_messages: Sequence[ChatTurnMessage],
    rolling_summary: str,
    structured_state: StructuredMemory | None,
    user_message: str,
    assistant_response: str,
    refused: bool = False,
    summary_llm: TextLLM | None = None,
    recent_limit: int | None = None,
    summary_threshold: int | None = None,
    summary_max_chars: int | None = None,
    summary_timeout: float | None = None,
) -> tuple[list[ChatTurnMessage], list[ChatTurnMessage], str, StructuredMemory]:
    """Append the latest (user, assistant) exchange and update sliding window, summary, and state."""
    r_limit = max(2, config.SESSION_RECENT_MESSAGES_LIMIT if recent_limit is None else recent_limit)
    s_thresh = max(2, config.SESSION_SUMMARY_THRESHOLD if summary_threshold is None else summary_threshold)

    updated_recent: list[ChatTurnMessage] = list(recent_messages)
    updated_pending: list[ChatTurnMessage] = list(pending_summary_messages)

    # Append original user message and final assistant response (never ToolMessages).
    updated_recent.append({"role": "user", "content": user_message})
    updated_recent.append({"role": "assistant", "content": assistant_response})

    # Overflow messages beyond the recent window move to the pending summarization buffer.
    if len(updated_recent) > r_limit:
        overflow_count = len(updated_recent) - r_limit
        updated_pending.extend(updated_recent[:overflow_count])
        updated_recent = updated_recent[overflow_count:]

    # Update structured state deterministically (zero extra LLM calls).
    new_structured = update_structured_state(
        structured_state,
        user_message,
        assistant_response,
        refused=refused,
    )

    # Trigger incremental LLM summarization ONLY when pending messages reach the threshold.
    new_summary = rolling_summary
    if summary_llm is not None and len(updated_pending) >= s_thresh:
        candidate_summary, ok = summarize_incrementally(
            rolling_summary,
            updated_pending,
            summary_llm,
            max_chars=summary_max_chars,
            timeout=summary_timeout,
        )
        if ok:
            new_summary = candidate_summary
            updated_pending = []
        # On failure, keep previous rolling_summary AND keep updated_pending intact for retry.

    return updated_recent, updated_pending, new_summary, new_structured


# ---- 3. Contextual Query Rewriting ----

_CONTEXT_DEPENDENCY_RE = re.compile(
    r"(?:\b(?:it|its|they|them|their|this|that|these|those|there|same|above|"
    r"first\s+one|second\s+one|third\s+one|last\s+one|that\s+one|this\s+one|"
    r"what\s+about|how\s+about|and\s+its|more\s+about\s+(?:it|that|the\s+first|the\s+second)|"
    r"the\s+rest|remaining\s+details|more\s+details|other\s+details)\b"
    r"|(?:شروطها|شروطه|مدتها|مدته|مصاريفها|مصاريفه|تكلفتها|تكلفته|تفاصيلها|تفاصيله|"
    r"باقي\s+التفاصيل|بقية\s+التفاصيل|تفاصيل\s+تانية|تفاصيل\s+تانيه|تفاصيل\s+أخرى|تفاصيل\s+اخرى|"
    r"فيها|فيه|عنها|عنه|منها|منه|ليها|ليه|لها|له|هناك|دي|ده|دول|"
    r"أول\s+واحد|اول\s+واحد|تاني\s+واحد|ثاني\s+واحد|الأول|الاول|التاني|الثاني|"
    r"نفس\s+البرنامج|نفس\s+المسار|طب\s+و|طيب\s+و|وماذا\s+عن|وإيه\s+عن|وايه\s+عن))",
    re.IGNORECASE,
)

_AMBIGUOUS_ONLY_RE = re.compile(
    r"^\s*(?:tell\s+me\s+more|more\s+details|what\s+about\s+(?:it|that|this)|"
    r"details|requirements\??|how\s+long\??|where\??|"
    r"التفاصيل\??|تفاصيل\s+أكتر\??|تفاصيل\s+اكتر\??|إيه\s+الشروط\??|ايه\s+الشروط\??|"
    r"مدته\s+قد\s+إيه\??|مدته\s+قد\s+ايه\??|كام\s+ساعة\??)\s*$",
    re.IGNORECASE,
)

_REWRITE_SYSTEM_PROMPT = """You rewrite follow-up questions into standalone search queries for the NTI (National Telecommunication Institute) knowledge base.

Rules:
- Use ONLY information explicitly present in the conversation summary, structured state, and recent messages.
- If the user's latest message is already an independent, self-contained question (even when prior conversation context exists), return the EXACT original query unchanged. Never force unrelated older topics into it.
- Resolve pronouns ("it", "its", "there", "the first one", "شروطها", "مدته", "هناك", "أول واحد") into the exact program, track, or location from context.
- If the previous assistant message ended with a follow-up question or suggestion and the user's latest message accepts it or asks to elaborate (in Arabic, Egyptian Arabic, English, or mixed language), turn it into a clear standalone search query for the exact program, track, or topic offered in that suggestion.
- Keep the rewritten query in the SAME language as the user's latest message (Arabic stays Arabic, English stays English, mixed stays natural).
- Preserve all constraints from the user's question. Do NOT answer the question and do NOT invent facts or unsupported details.
- If the reference is genuinely ambiguous and cannot be resolved confidently from the provided context, respond with EXACTLY: CLARIFY: <short polite clarification question ADDRESSED TO THE USER (second-person, e.g. "هل تقصد...؟" / "Which program do you mean?") — NEVER put a restated first-person user question or search query after CLARIFY:>
- Otherwise, respond with ONLY the standalone rewritten query text (no quotes, no explanation).
"""

_FIRST_PERSON_SEARCH_QUERY_RE = re.compile(
    r"(?:عشان\s+(?:أقدر|اقدر)\s+(?:أقدم|اقدم)|(?:إيه|ايه)\s+الشروط\s+المطلوب[ةه]|(?:ما\s+هي)\s+شروط"
    r"|\bhow\s+(?:can|do)\s+i\s+apply\b|\bwhat\s+are\s+the\s+requirements\b)",
    re.IGNORECASE,
)

_SHORT_ACK_RE = re.compile(
    r"^\s*(?:ياريت|يا\s*ريت|آه|اه|أيوة|ايوه|أيوه|ايوة|تمام|ماشي|موافق|موافقة|"
    r"أكيد|اكيد|طبعا|طبعاً|قولي|قولّي|عرفني|وضّح|وضح|نعم|"
    r"yes|yeah|yep|yup|sure|ok|okay|please|go\s+ahead|tell\s+me)\s*[!.؟?]*\s*$",
    re.IGNORECASE,
)


def _is_valid_fallback_query(original_query: str, fallback_query: str | None) -> str | None:
    """Return a cleaned fallback tool query only when non-empty, meaningful, and not an ack."""
    if not isinstance(fallback_query, str):
        return None
    cand = fallback_query.strip()
    if not cand or len(cand) > 500 or len(cand.split()) < 2:
        return None
    if "\n" in cand or cand.upper().startswith("CLARIFY:"):
        return None
    if _SHORT_ACK_RE.match(cand):
        return None
    if cand.casefold() == (original_query or "").strip().casefold():
        return None
    return cand


@dataclass(frozen=True)
class RewriteResult:
    query: str
    was_rewritten: bool
    needs_clarification: bool = False
    clarification_question: str | None = None


def needs_contextual_rewrite(query: str) -> bool:
    """Return True if the query appears to depend on prior conversational context."""
    stripped = query.strip()
    if not stripped:
        return False
    # If the query already explicitly names an NTI program AND doesn't use anaphoric references
    # like "the first one" / "there", treat it as standalone to avoid unnecessary LLM calls.
    has_explicit_prog = _match_first(_PROGRAM_PATTERNS, stripped) is not None
    has_explicit_loc = _match_first(_LOCATION_PATTERNS, stripped) is not None
    has_context_cue = bool(_CONTEXT_DEPENDENCY_RE.search(stripped) or _AMBIGUOUS_ONLY_RE.match(stripped))
    if not has_context_cue:
        return False
    # Still rewrite if it has explicit context cues like "there" or "the first one" even with a program
    if has_explicit_prog and has_explicit_loc and not re.search(r"first\s+one|second\s+one|أول\s+واحد|تاني\s+واحد", stripped, re.I):
        return False
    return True


def _should_rewrite_for_followup(
    query: str,
    previous_followup: str | None,
) -> bool:
    """Return True when an explicit previous proactive follow-up exists and the message
    does not already name an explicit NTI program or location (no word-count cap)."""
    stripped = (query or "").strip()
    if not stripped or not (previous_followup or "").strip():
        return False
    # Clear, standalone questions that already specify a program or location should skip rewriting.
    if _match_first(_PROGRAM_PATTERNS, stripped) is not None:
        return False
    if _match_first(_LOCATION_PATTERNS, stripped) is not None:
        return False
    return True


def format_memory_context(
    *,
    structured_state: StructuredMemory | None,
    rolling_summary: str,
    recent_messages: Sequence[ChatTurnMessage],
) -> str:
    """Format active session memory into a compact context block for the Agent or Rewriter."""
    parts: list[str] = []
    if structured_state:
        active_fields = {k: v for k, v in structured_state.items() if v}
        if active_fields:
            kv = ", ".join(f"{k}={v}" for k, v in active_fields.items())
            parts.append(f"Structured session context: {kv}")
    if rolling_summary.strip():
        parts.append(f"Earlier conversation summary:\n{rolling_summary.strip()}")
    if recent_messages:
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in recent_messages]
        parts.append("Recent conversation messages:\n" + "\n".join(lines))
    return "\n\n".join(parts)


def _should_rewrite_with_active_context(
    query: str,
    *,
    structured_state: StructuredMemory | None,
    rolling_summary: str,
    recent_messages: Sequence[ChatTurnMessage],
) -> bool:
    """General structural check (no phrase list, no word-count cap): when the session already
    has context and the query does not explicitly name any NTI program or location, let
    ``rewrite_llm`` resolve any implicit reference or return an independent query unchanged."""
    stripped = (query or "").strip()
    if not stripped:
        return False
    has_active_context = bool(
        rolling_summary.strip()
        or recent_messages
        or (structured_state and any(structured_state.values()))
    )
    if not has_active_context:
        return False
    if _match_first(_PROGRAM_PATTERNS, stripped) is not None:
        return False
    if _match_first(_LOCATION_PATTERNS, stripped) is not None:
        return False
    return True


def rewrite_contextual_query(
    query: str,
    *,
    lang: str,
    structured_state: StructuredMemory | None,
    rolling_summary: str,
    recent_messages: Sequence[ChatTurnMessage],
    previous_followup: str | None = None,
    recommended_tracks: Sequence[dict] | None = None,
    rewrite_llm: TextLLM | None = None,
    timeout: float | None = None,
    fallback_query: str | None = None,
) -> RewriteResult:
    """Rewrite a context-dependent follow-up into a standalone query before RAG retrieval.

    - Standalone queries are returned unchanged with zero LLM calls.
    - Never fabricates facts; returns ``needs_clarification=True`` if genuinely unresolvable.
    """
    has_standard_cue = needs_contextual_rewrite(query)
    has_followup_cue = not has_standard_cue and (
        _should_rewrite_for_followup(query, previous_followup)
        or (
            rewrite_llm is not None
            and _should_rewrite_with_active_context(
                query,
                structured_state=structured_state,
                rolling_summary=rolling_summary,
                recent_messages=recent_messages,
            )
        )
    )
    if not has_standard_cue and not has_followup_cue:
        return RewriteResult(query=query, was_rewritten=False)

    context_block = format_memory_context(
        structured_state=structured_state,
        rolling_summary=rolling_summary,
        recent_messages=recent_messages,
    )
    if previous_followup and previous_followup.strip():
        followup_note = f"Previous proactive follow-up suggestion:\n{previous_followup.strip()}"
        context_block = f"{context_block}\n\n{followup_note}" if context_block else followup_note
    if recommended_tracks:
        lines = []
        for ref in recommended_tracks:
            rname = str(ref.get("name") or "").strip()
            rinit = str(ref.get("initiative") or "").strip()
            if rname:
                lines.append(f"- {rname} ({rinit})" if rinit else f"- {rname}")
        if lines:
            rec_note = (
                "Previously recommended tracks (preserve BOTH track name and initiative when "
                "resolving references like 'it', 'them', 'all of them', or 'their requirements'):\n"
                + "\n".join(lines)
            )
            context_block = f"{context_block}\n\n{rec_note}" if context_block else rec_note
    if not context_block:
        # Context-dependent follow-up with zero prior context -> ask for clarification rather than guessing.
        clarify = (
            "ممكن توضح تقصد أي برنامج أو مسار في المعهد القومي للاتصالات (NTI)؟"
            if lang == "ar"
            else "Could you clarify which NTI program, track, or branch you are referring to?"
        )
        return RewriteResult(
            query=query,
            was_rewritten=False,
            needs_clarification=True,
            clarification_question=clarify,
        )

    if rewrite_llm is not None:
        wait_s = config.SESSION_SUMMARY_TIMEOUT if timeout is None else timeout
        prompt_messages = [
            {"role": "system", "content": _REWRITE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{context_block}\n\n"
                    f"Latest user message (lang={lang}): {query}\n"
                    "Standalone query:"
                ),
            },
        ]
        try:
            raw = _invoke_with_timeout(rewrite_llm, prompt_messages, wait_s).strip()
            if raw.upper().startswith("CLARIFY:"):
                clarify_q = raw.split(":", 1)[1].strip()
                # Never expose a restated user search query as a bot clarification question.
                if clarify_q and _FIRST_PERSON_SEARCH_QUERY_RE.search(clarify_q):
                    return RewriteResult(query=clarify_q, was_rewritten=(clarify_q != query))
                if not clarify_q:
                    return RewriteResult(query=query, was_rewritten=False)
                return RewriteResult(
                    query=query,
                    was_rewritten=False,
                    needs_clarification=True,
                    clarification_question=clarify_q,
                )
            if raw and len(raw) <= 500:
                return RewriteResult(query=raw, was_rewritten=(raw != query))
        except Exception:
            logger.warning("Contextual query rewrite LLM failed; using structured fallback.", exc_info=True)
            if _SHORT_ACK_RE.match((query or "").strip()):
                safe_fallback = _is_valid_fallback_query(query, fallback_query)
                if safe_fallback is not None:
                    return RewriteResult(query=safe_fallback, was_rewritten=True)

    # If triggered purely by a previous follow-up suggestion and the LLM failed/timed out,
    # fall back safely to the original query without appending speculative hints.
    if has_followup_cue:
        return RewriteResult(query=query, was_rewritten=False)

    # Lightweight structured fallback when no rewrite LLM is available or it failed.
    hints: list[str] = []
    if structured_state:
        if structured_state.get("current_track"):
            hints.append(str(structured_state["current_track"]))
        if structured_state.get("current_program"):
            hints.append(str(structured_state["current_program"]))
        if structured_state.get("current_location") and re.search(r"\bthere\b|هناك|الفرع|المقر", query, re.I):
            hints.append(str(structured_state["current_location"]))
    if hints:
        context_suffix = " - ".join(hints)
        rewritten = f"{query} ({context_suffix})"
        return RewriteResult(query=rewritten, was_rewritten=True)

    return RewriteResult(query=query, was_rewritten=False)
