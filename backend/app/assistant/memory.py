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


def _match_program(text: str) -> str | None:
    """Resolve an explicit official NTI program via the Shared Program Resolver.

    Returns the canonical short name ONLY when a single program is unambiguously resolved
    (never silently picks a child program for ambiguous umbrella terms like ``DEY`` or ``دبلومة``;
    for the DEY umbrella itself, preserves the umbrella label ``"DEY"`` so session memory tracks
    the discussed initiative while downstream tools still treat ``"DEY"`` as ambiguous).
    """
    from app.catalog.program_resolver import resolve_program as shared_resolve_program

    res = shared_resolve_program(text)
    if res.status == "resolved" and res.match is not None:
        return res.match.short_name
    if res.status == "ambiguous" and res.ambiguous_term in ("dey", "digital egypt youth", "شباب مصر الرقميه", "مبادره شباب مصر الرقميه"):
        return "DEY"
    return None


def _match_track(text: str) -> str | None:
    """Match an explicit NTI track name using patterns and the chunk-derived track catalog.

    Also resolves unambiguous 3-letter official parenthetical acronyms from the chunk catalog
    (e.g., ``NLP`` from ``Natural Language Processing (NLP)``, ``GRC``, ``SOC``) when they
    appear as standalone tokens and map uniquely to a single official track name.
    """
    direct = _match_first(_TRACK_PATTERNS, text)
    if direct is not None:
        return direct
    try:
        from app.interview_search.track_catalog import load_chunk_track_catalog

        catalog = load_chunk_track_catalog()
        hit = catalog.match_in_text(text)
        if hit is not None:
            return hit.official_name

        # Fallback: unambiguous 3-letter official parenthetical acronyms (e.g. NLP, GRC, SOC)
        # derived strictly from the chunk catalog's official track names.
        cleaned = re.sub(r"(?:^|\s)(?:وال|بال|كال|فال|لل|ال)([A-Za-z])", r" \1", text or "")
        acronym_to_tracks: dict[str, set[str]] = {}
        for entry in catalog.tracks:
            for acr in re.findall(r"\(([A-Za-z][A-Za-z0-9]{2})\)", entry.official_name):
                acronym_to_tracks.setdefault(acr.upper(), set()).add(entry.official_name)
        for acr, official_names in acronym_to_tracks.items():
            if len(official_names) != 1:
                continue
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(acr)}(?![A-Za-z0-9])", cleaned, re.IGNORECASE):
                return next(iter(official_names))
    except Exception:
        pass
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
    prog = _match_program(user_message)
    track = _match_track(user_message)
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
            ans_prog = _match_program(assistant_response)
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
    r"what\s+about|how\s+about|and\s+its|more\s+about\s+(?:it|that|the\s+first|the\s+second))\b"
    r"|(?:شروطها|شروطه|مدتها|مدته|مصاريفها|مصاريفه|تكلفتها|تكلفته|تفاصيلها|تفاصيله|"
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

_REWRITE_SYSTEM_PROMPT = """You analyze whether the user's latest message semantically depends on the active NTI conversation context, and if so, rewrite it into a standalone search query for the NTI knowledge base.

Decide among EXACTLY three outcomes:
1. INDEPENDENT — Return the single word `INDEPENDENT` if the latest message is a self-contained, independent question that does NOT depend on the previous program, track, topic, or location (for example: general technical concepts like "What is the difference between SQL and NoSQL?", a brand-new unrelated NTI topic like contact info/headquarters, or a question that already names its own program/track and does not need prior entities). NEVER force prior program/track context onto an independent question.
2. CLARIFY: <short polite question> — Return `CLARIFY: ...` (in the user's language) ONLY if the message depends on prior context AND multiple active programs/tracks/entities in the conversation make it genuinely ambiguous which one the user means.
3. REWRITE: <standalone query> — Return `REWRITE: ...` if the latest message semantically continues or depends on the active program, track, topic, or location — EVEN IF it contains no explicit pronouns.

CRITICAL DISTINCTION FOR PROGRAM SCOPE (Arabic, Egyptian Arabic, English, and mixed):
- (A) Program-scoped follow-up (e.g. after discussing Summer Training or Creativa, user asks "ايه التراكات المتاحة؟" or "شروط التقديم؟" or "What are the requirements?"): RETAIN the active `current_program` -> e.g. `REWRITE: ايه التراكات المتاحة في Summer Training؟`.
- (B) Explicitly scoped question (e.g. "هل NLP موجود في Creativa؟" or "Does Creativa have NLP?"): KEEP the explicitly named program (`INDEPENDENT` if already self-contained, or `REWRITE` keeping ONLY that program).
- (C) Cross-program existence / discovery question (the user asks whether a track/topic exists in ANY of NTI's programs/scholarships, e.g. "التراك ده موجود في منحة من المنح اللي بيقدمها المعهد؟", "التراك NLP ده موجود في أي منحة من منح المعهد؟", "Which NTI programs offer this track?", "Is this track available in any NTI scholarship?"):
  * Resolve the referenced track/topic from memory if needed (e.g. "التراك ده" -> "تراك Natural Language Processing (NLP)").
  * NEVER inject or restrict the rewritten query to `current_program` (even if `current_program` is set in structured memory from a prior turn). Keep the scope open across ALL NTI programs/scholarships -> e.g. `REWRITE: هل تراك Natural Language Processing (NLP) موجود في أي من برامج أو منح المعهد (NTI)؟` (or `INDEPENDENT` if the track is already explicitly named and no prior entity is needed).

Strict rules:
- Use ONLY entities and facts explicitly present in the provided structured context, rolling summary, or recent messages.
- Keep the rewritten query in the SAME language as the user's latest message (Arabic stays Arabic, English stays English, mixed stays natural).
- Preserve the user's original intent and constraints. Do NOT answer the question and do NOT invent facts.
- Output ONLY one of: `INDEPENDENT`, `CLARIFY: <question>`, or `REWRITE: <standalone query>` (no quotes, no explanation).
"""


@dataclass(frozen=True)
class RewriteResult:
    query: str
    was_rewritten: bool
    needs_clarification: bool = False
    clarification_question: str | None = None


def needs_contextual_rewrite(query: str) -> bool:
    """Return True if the query has explicit anaphoric/elliptical dependency cues."""
    stripped = query.strip()
    if not stripped:
        return False
    # If the query already explicitly names an NTI program AND doesn't use anaphoric references
    # like "the first one" / "there", treat it as standalone to avoid unnecessary LLM calls.
    has_explicit_prog = _match_program(stripped) is not None
    has_explicit_loc = _match_first(_LOCATION_PATTERNS, stripped) is not None
    has_context_cue = bool(_CONTEXT_DEPENDENCY_RE.search(stripped) or _AMBIGUOUS_ONLY_RE.match(stripped))
    if not has_context_cue:
        return False
    # Still rewrite if it has explicit context cues like "there" or "the first one" even with a program
    if has_explicit_prog and has_explicit_loc and not re.search(r"first\s+one|second\s+one|أول\s+واحد|تاني\s+واحد", stripped, re.I):
        return False
    return True


def _should_check_semantic_context(query: str, *, semantic_enabled: bool) -> bool:
    """Fast-path filter deciding whether a query with active session memory needs semantic
    context-dependency evaluation (avoids LLM calls when an explicit program/track is already named)."""
    stripped = query.strip()
    if not stripped:
        return False
    if needs_contextual_rewrite(stripped):
        return True
    if not semantic_enabled:
        return False
    # If the user explicitly names a program or track (e.g., context switch to HireReady or a
    # standalone question naming Summer Training), no contextual rewrite is needed.
    if _match_program(stripped) is not None:
        return False
    if _match_track(stripped) is not None:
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


def rewrite_contextual_query(
    query: str,
    *,
    lang: str,
    structured_state: StructuredMemory | None,
    rolling_summary: str,
    recent_messages: Sequence[ChatTurnMessage],
    rewrite_llm: TextLLM | None = None,
    timeout: float | None = None,
    semantic_enabled: bool | None = None,
) -> RewriteResult:
    """Semantically evaluate context dependency and rewrite follow-ups into standalone queries.

    - Zero LLM calls when session memory is empty or when the query already names a program/track.
    - When active session memory exists and no explicit program/track is named, uses a single
      unified semantic decision (``INDEPENDENT`` | ``CLARIFY: ...`` | ``REWRITE: ...``) so
      pronoun-free follow-ups (e.g. "ايه التراكات المتاحة؟" after Summer Training) are resolved
      while truly independent questions (e.g. "إيه الفرق بين SQL و NoSQL؟") stay untouched.
    """
    stripped = (query or "").strip()
    if not stripped:
        return RewriteResult(query=query, was_rewritten=False)

    has_explicit_cue = needs_contextual_rewrite(stripped)
    context_block = format_memory_context(
        structured_state=structured_state,
        rolling_summary=rolling_summary,
        recent_messages=recent_messages,
    )

    if not context_block:
        if has_explicit_cue:
            # Explicit anaphoric follow-up with zero prior context -> ask for clarification.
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
        return RewriteResult(query=query, was_rewritten=False)

    use_semantic = (
        config.SESSION_SEMANTIC_REWRITE_ENABLED
        if semantic_enabled is None
        else semantic_enabled
    )
    if not _should_check_semantic_context(stripped, semantic_enabled=use_semantic):
        return RewriteResult(query=query, was_rewritten=False)

    if rewrite_llm is not None:
        wait_s = config.SESSION_SUMMARY_TIMEOUT if timeout is None else timeout
        prompt_messages = [
            {"role": "system", "content": _REWRITE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{context_block}\n\n"
                    f"Latest user message (lang={lang}): {query}\n"
                    "Decision:"
                ),
            },
        ]
        try:
            raw = _invoke_with_timeout(rewrite_llm, prompt_messages, wait_s).strip()
            upper = raw.upper()
            if upper == "INDEPENDENT" or upper.startswith("INDEPENDENT:") or upper.startswith("INDEPENDENT\n"):
                return RewriteResult(query=query, was_rewritten=False)
            if upper.startswith("CLARIFY:"):
                clarify_q = raw.split(":", 1)[1].strip()
                return RewriteResult(
                    query=query,
                    was_rewritten=False,
                    needs_clarification=True,
                    clarification_question=clarify_q or query,
                )
            if upper.startswith("REWRITE:"):
                rewritten_text = raw.split(":", 1)[1].strip()
                if rewritten_text and len(rewritten_text) <= 500:
                    return RewriteResult(query=rewritten_text, was_rewritten=(rewritten_text != query))
            elif raw and len(raw) <= 500:
                # Backward-compatible plain standalone query output.
                return RewriteResult(query=raw, was_rewritten=(raw != query))
        except Exception:
            logger.warning("Contextual query rewrite LLM failed; using structured fallback.", exc_info=True)

    # Lightweight structured fallback ONLY when explicit reference cues exist (never pollute
    # potentially independent pronoun-free questions when no rewrite LLM is available).
    if has_explicit_cue:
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
