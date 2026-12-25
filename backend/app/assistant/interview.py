"""Adapter wiring the isolated ``app.interview_search`` module into the LangGraph assistant.

Design principles:
- Reuses ``InterviewSearchService`` and ``load_catalog_programs()`` directly (no duplicated logic).
- Zero network requests at import or startup time (lazy service creation).
- Preserves exact evidence separation and priority ordering:
  1. Actual interview questions (``actual_interview``) — **أسئلة من تجارب مقابلات فعلية**
  2. Common track-specific questions (``common_interview_question``) — **أسئلة شائعة مرتبطة بالتراك**
- Distinguishes success, empty, unsupported_program, clarification_required, configuration_error,
  rate_limited, timeout, and provider_error cleanly without exposing secrets or tracebacks.
"""

from __future__ import annotations

from collections.abc import Callable
import re
from typing import Any
import uuid

from app.contract import ChatRequest, ChatResponse, Citation, Lang
from app.interview_search.models import InterviewQuestionResult, InterviewSearchResponse
from app.interview_search.query_builder import load_catalog_programs, resolve_program
from app.interview_search.service import InterviewSearchService
from app.interview_search.track_catalog import load_chunk_track_catalog

InterviewServiceFactory = Callable[[], InterviewSearchService]

# Explicit track keyword detection (matches only unambiguous user/memory mentions).
_TRACK_MENTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdata\s+science\b|علوم\s+البيانات|تحليل\s+البيانات|\bdata\s+analysis\b", re.I), "Data Science"),
    (re.compile(r"\bcyber\s*security\b|الأمن\s+السيبراني|أمن\s+سيبراني", re.I), "Cybersecurity"),
    (re.compile(r"\bdevops\b", re.I), "DevOps"),
    (re.compile(r"\bcloud(?:\s+computing)?\b|الحوسبة\s+السحابية", re.I), "Cloud Computing"),
    (re.compile(r"\bembedded(?:\s+systems)?\b|الأنظمة\s+المدمجة", re.I), "Embedded Systems"),
    (re.compile(r"\bsoftware\s+engineering\b|هندسة\s+البرمجيات", re.I), "Software Engineering"),
    (re.compile(r"\b(?:networking|networks|network\s+infrastructure|ccna)\b|شبكات", re.I), "Networks"),
    (re.compile(r"\b(?:artificial\s+intelligence|machine\s+learning|deep\s+learning|ai\s+track|ai)\b|الذكاء\s+الاصطناعي", re.I), "AI"),
)

_INTERVIEW_TYPE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\btechnical\b|تقني|تكنيكال", re.I), "technical"),
    (re.compile(r"\benglish\b|انجليزي|إنجليزي|إنقلش", re.I), "english"),
    (re.compile(r"\bhr\b|behavioral", re.I), "hr"),
    (re.compile(r"\bpersonal\b|شخصي", re.I), "personal"),
)

# Umbrella/ambiguous tokens checked explicitly when no official program matches.
_AMBIGUOUS_UMBRELLA_RE = re.compile(r"\b(?:dey|digital\s+egypt\s+youth|diploma)\b|شباب\s+مصر\s+الرقمية|دبلومة", re.I)


def extract_interview_params(
    message: str,
    *,
    program_name: str | None = None,
    track_name: str | None = None,
    interview_type: str | None = None,
    structured_state: dict[str, Any] | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Resolve ``(program_name, track_name, interview_type)`` strictly from explicit inputs and memory.

    Catalog-driven parameter classification:
    - Case A: Valid explicit ``program_name`` (via Shared Program Resolver) is preserved and takes
      priority over session memory.
    - Case B: If ``program_name`` does NOT resolve to an official program, check the chunk-derived
      Track Catalog; if it matches a recognized official track/alias, reclassify it into
      ``track_name`` (without overwriting an already supplied valid ``track_name``) and resolve
      the program from the message, valid session ``current_program``, or unambiguous single-program
      catalog ownership (Case D).
    - Case C: If ``program_name`` matches neither an official program nor a recognized track, keep
      it as-is so downstream validation asks for clarification (never silently falls back to memory).
    """
    from app.catalog.program_resolver import resolve_program as shared_resolve_program

    mem = structured_state or {}
    text = (message or "").strip()
    catalog = load_catalog_programs()
    chunk_catalog = load_chunk_track_catalog()

    raw_prog = (program_name or "").strip() or None
    resolved_track = (track_name or "").strip() or None

    # Resolve valid session memory program (if any) without mutating memory.
    mem_prog_raw = str(mem.get("current_program") or "").strip() or None
    mem_prog_res = shared_resolve_program(mem_prog_raw) if mem_prog_raw else None
    mem_prog_id = (
        mem_prog_res.program_id
        if (mem_prog_res and mem_prog_res.status == "resolved" and mem_prog_res.program_id in catalog)
        else None
    )

    resolved_prog: str | None = None
    reclassified_track_official: str | None = None

    if raw_prog:
        prog_check = shared_resolve_program(raw_prog)
        if prog_check.status == "resolved" and prog_check.program_id in catalog:
            # Case A: valid explicit program takes priority over memory (preserve supplied form).
            resolved_prog = raw_prog
        elif prog_check.status in ("ambiguous", "multiple"):
            # Preserve umbrella/multi-program input for downstream clarification.
            resolved_prog = raw_prog
        else:
            # Case B vs Case C: check whether raw_prog is actually a recognized official track.
            misclassified = chunk_catalog.resolve_track(raw_prog, program_id=mem_prog_id)
            if misclassified is not None:
                # Case B: move recognized track out of program_name into track_name.
                reclassified_track_official = misclassified.official_name
                if not resolved_track:
                    resolved_track = misclassified.official_name
                resolved_prog = None
            else:
                # Case C: unknown program AND not a recognized track -> keep for clarification.
                resolved_prog = raw_prog

    # 1. Program resolution when no explicit program was retained above:
    #    explicit mention in user message > valid session memory > unambiguous single-program track owner (Case D).
    if not resolved_prog:
        msg_prog_res = shared_resolve_program(text)
        if msg_prog_res.status == "resolved" and msg_prog_res.program_id in catalog:
            resolved_prog = catalog[msg_prog_res.program_id].canonical_name
        elif msg_prog_res.status == "ambiguous" and msg_prog_res.ambiguous_term:
            resolved_prog = msg_prog_res.ambiguous_term
        elif mem_prog_id is not None:
            resolved_prog = catalog[mem_prog_id].canonical_name
        elif mem_prog_raw and mem_prog_res and mem_prog_res.status == "ambiguous":
            resolved_prog = mem_prog_raw
        elif reclassified_track_official is not None:
            # Case D: track without any current program -> resolve ONLY if catalog shows
            # exactly one unambiguous owning program; otherwise leave None for clarification.
            owning_pids = {
                entry.program_id
                for entry in chunk_catalog.tracks
                if entry.official_name == reclassified_track_official
                and entry.program_id in catalog
            }
            if len(owning_pids) == 1:
                resolved_prog = catalog[next(iter(owning_pids))].canonical_name

    # 2. Track: explicit/reclassified track > official chunk-catalog track mention in text >
    #    broad track keyword pattern > active session memory (only if program not switched).
    if not resolved_track:
        prog_id: str | None = None
        if resolved_prog:
            prog_res = resolve_program(resolved_prog)
            prog_id = prog_res.program_id if prog_res.ok else None
        chunk_match = chunk_catalog.match_in_text(text, program_id=prog_id)
        if chunk_match is not None:
            resolved_track = chunk_match.official_name
    if not resolved_track:
        for pat, canonical_track in _TRACK_MENTION_PATTERNS:
            if pat.search(text):
                resolved_track = canonical_track
                break
    if not resolved_track and mem.get("current_track"):
        mem_prog = str(mem.get("current_program") or "").strip().lower()
        cur_prog = (resolved_prog or "").strip().lower()
        if not mem_prog or not cur_prog or mem_prog == cur_prog:
            resolved_track = str(mem["current_track"]).strip() or None

    # 3. Interview type: explicit tool arg > explicit mention in user message.
    resolved_type = (interview_type or "").strip().lower() or None
    if not resolved_type:
        for pat, canonical_type in _INTERVIEW_TYPE_PATTERNS:
            if pat.search(text):
                resolved_type = canonical_type
                break

    return resolved_prog, resolved_track, resolved_type


_AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_EN_WORD_RE = re.compile(r"\b[a-zA-Z]{2,}\b")


def _detect_response_style(lang: Lang, user_message: str | None = None) -> str:
    """Return ``'ar'``, ``'en'``, or ``'mixed'`` for presentation framing.

    Only returns ``'mixed'`` when the user message contains both Arabic script and
    at least one meaningful English word; otherwise honors ``lang``.
    """
    if user_message and _AR_CHAR_RE.search(user_message) and _EN_WORD_RE.search(user_message):
        return "mixed"
    return "ar" if lang == "ar" else "en"


def _verification_badge(item: InterviewQuestionResult, style: str) -> str:
    if item.source.page_verified and item.verification_status == "verified":
        if style == "ar":
            return "تم التحقق من الصفحة"
        if style == "mixed":
            return "Page Verified / تم التحقق من الصفحة"
        return "Page Verified"
    if item.verification_status == "snippet_only" or not item.source.page_verified:
        if style == "ar":
            return "مقتطف فقط"
        if style == "mixed":
            return "Snippet Only / مقتطف فقط"
        return "Snippet Only"
    if style == "ar":
        return "تم التحقق جزئياً"
    if style == "mixed":
        return "Partially Verified / تحقق جزئي"
    return "Partially Verified"


def _format_question_lines(items: list[InterviewQuestionResult], style: str) -> list[str]:
    lines: list[str] = []
    source_word = "المصدر" if style == "ar" else ("Source / المصدر" if style == "mixed" else "Source")
    for idx, item in enumerate(items, start=1):
        q_text = (item.original_question_text or item.question).strip()
        # Escape brackets inside link text so generated Markdown links stay valid.
        safe_q_text = q_text.replace("[", r"\[").replace("]", r"\]")
        badge = _verification_badge(item, style)
        source_name = item.source.platform or item.source.domain
        url = (item.source.url or "").strip()
        if url:
            question_line = f"{idx}. [{safe_q_text}]({url}) [↗]({url})"
        else:
            question_line = f"{idx}. {q_text}"
        lines.append(f"{question_line}\n   {source_word}: {source_name} · {badge}")
    return lines


def format_interview_response(
    resp: InterviewSearchResponse,
    lang: Lang,
    *,
    user_message: str | None = None,
) -> ChatResponse:
    """Convert structured ``InterviewSearchResponse`` into a verbatim ``ChatResponse``."""
    msg_id = str(uuid.uuid4())
    style = _detect_response_style(lang, user_message)

    if resp.status == "clarification_required":
        fallback = (
            "من فضلك حدد اسم البرنامج الرسمي في NTI (مثل HireReady أو Creativa أو دبلومة الـ 4 شهور أو التدريب الصيفي) "
            "عشان أقدر أبحث لك عن أسئلة وتجارب المقابلات."
            if lang == "ar"
            else (resp.clarification_message or "Please specify the exact NTI program name so I can search for interview questions.")
        )
        return ChatResponse(
            message_id=msg_id,
            answer=fallback,
            citations=[],
            refused=False,
            reply_kind="clarify",
        )

    if resp.status == "unsupported_program":
        answer = (
            f"البرنامج «{resp.program}» غير موجود ضمن برامج NTI الرسمية المعتمدة. "
            "من فضلك حدد برنامجاً رسمياً مثل HireReady أو Creativa أو Career Launch أو Upskilling أو Summer Training."
            if lang == "ar"
            else (resp.clarification_message or f"'{resp.program}' is not a recognized official NTI program.")
        )
        return ChatResponse(
            message_id=msg_id,
            answer=answer,
            citations=[],
            refused=True,
            reply_kind="off_topic",
        )

    if resp.status == "error":
        if resp.error_code == "configuration_error":
            answer = (
                "خدمة البحث عن تجارب المقابلات غير مفعّلة حالياً بسبب عدم إعداد مفتاح البحث. "
                "يمكنك المحاولة لاحقاً أو طرح أسئلة عامة عن شروط القبول في NTI."
                if lang == "ar"
                else "The interview experience search service is currently unavailable due to missing search configuration."
            )
            return ChatResponse(
                message_id=msg_id,
                answer=answer,
                citations=[],
                refused=True,
                unavailable=True,
            )
        if resp.error_code == "rate_limited":
            answer = (
                "تم تجاوز حد الطلبات المؤقت لخدمة البحث عن المقابلات. من فضلك حاول مرة أخرى بعد قليل."
                if lang == "ar"
                else "The interview search provider is temporarily rate-limited. Please try again shortly."
            )
        elif resp.error_code == "timeout":
            answer = (
                "انتهت مهلة الاتصال بخدمة البحث عن المقابلات. من فضلك حاول مرة أخرى."
                if lang == "ar"
                else "The interview search request timed out. Please try again."
            )
        else:
            answer = (
                "تعذر إتمام البحث عن تجارب المقابلات في الوقت الحالي. من فضلك حاول مرة أخرى لاحقاً."
                if lang == "ar"
                else "Unable to complete the interview experience search right now. Please try again later."
            )
        return ChatResponse(
            message_id=msg_id,
            answer=answer,
            citations=[],
            refused=True,
            unavailable=True,
        )

    # Separate Actual sub-buckets strictly and keep Common completely separate.
    exact_actual: list[InterviewQuestionResult] = [
        item for item in resp.results if item.question_type != "common_interview_question"
    ]
    prog_level_actual: list[InterviewQuestionResult] = [
        item for item in resp.program_level_results if item.question_type != "common_interview_question"
    ]
    diff_track_actual: list[InterviewQuestionResult] = [
        item for item in resp.different_track_results if item.question_type != "common_interview_question"
    ]
    nti_related_actual: list[InterviewQuestionResult] = [
        item for item in resp.nti_related_results if item.question_type != "common_interview_question"
    ]
    all_actual: list[InterviewQuestionResult] = [
        *exact_actual,
        *prog_level_actual,
        *diff_track_actual,
        *nti_related_actual,
    ]
    actual_norms = {item.normalized_question for item in all_actual}
    common_items: list[InterviewQuestionResult] = [
        item
        for item in resp.common_interview_questions
        if item.question_type == "common_interview_question" and item.normalized_question not in actual_norms
    ]

    if not all_actual and not common_items:
        target = f"{resp.program or 'NTI'}" + (f" ({resp.track})" if resp.track else "")
        answer = (
            f"لم أجد أسئلة مقابلات موثّقة أو أسئلة شائعة مرتبطة حالياً ببرنامج {target}. "
            "يمكنك تحديد تراك أو برنامج مختلف، أو السؤال عن شروط القبول الرسمية."
            if lang == "ar"
            else f"No verified interview questions or common track-specific questions were found for {target}."
        )
        return ChatResponse(
            message_id=msg_id,
            answer=answer,
            citations=[],
            refused=True,
            reply_kind="not_found",
        )

    sections: list[str] = []
    target_label = f"{resp.program or 'NTI'}" + (f" — {resp.track}" if resp.track else "")

    if resp.status == "partial" and resp.warnings:
        sections.append(
            "ملاحظة: تعذر تحديث البحث المباشر بالكامل؛ النتائج المعروضة جزئية أو من السجل الموثّق."
            if style == "ar"
            else (
                "Note: Live search was partially unavailable / تعذر تحديث البحث المباشر بالكامل."
                if style == "mixed"
                else "Note: Live search was partially unavailable; showing available verified/historical results."
            )
        )

    if exact_actual:
        header = (
            f"**أسئلة من تجارب مقابلات فعلية — نفس التراك** ({target_label}):"
            if style == "ar"
            else (
                f"**Actual Interview Questions — Exact Track / أسئلة من تجارب مقابلات فعلية — نفس التراك** ({target_label}):"
                if style == "mixed"
                else f"**Actual Interview Questions — Exact Track** ({target_label}):"
            )
        )
        sections.append("\n".join([header, *_format_question_lines(exact_actual, style)]))

    if prog_level_actual:
        header = (
            f"**أسئلة من تجارب مقابلات فعلية — مستوى البرنامج** ({resp.program or 'NTI'}):"
            if style == "ar"
            else (
                f"**Actual Interview Questions — Program Level / أسئلة فعلية على مستوى البرنامج** ({resp.program or 'NTI'}):"
                if style == "mixed"
                else f"**Actual Interview Questions — Program Level** ({resp.program or 'NTI'}):"
            )
        )
        sections.append("\n".join([header, *_format_question_lines(prog_level_actual, style)]))

    if diff_track_actual:
        header = (
            f"**أسئلة من تجارب مقابلات فعلية — تراك مختلف** ({resp.program or 'NTI'}):"
            if style == "ar"
            else (
                f"**Actual Interview Questions — Different Track / أسئلة فعلية لتراك مختلف** ({resp.program or 'NTI'}):"
                if style == "mixed"
                else f"**Actual Interview Questions — Different Track** ({resp.program or 'NTI'}):"
            )
        )
        sections.append("\n".join([header, *_format_question_lines(diff_track_actual, style)]))

    if nti_related_actual:
        header = (
            "**أسئلة من تجارب مقابلات مرتبطة بـ NTI (برنامج غير محدد):**"
            if style == "ar"
            else (
                "**Actual Interview Questions — NTI Related / أسئلة مرتبطة بـ NTI:**"
                if style == "mixed"
                else "**Actual Interview Questions — NTI Related (Unspecified Program):**"
            )
        )
        sections.append("\n".join([header, *_format_question_lines(nti_related_actual, style)]))

    if common_items:
        header = (
            f"**أسئلة شائعة مرتبطة بالتراك** ({target_label}):"
            if style == "ar"
            else (
                f"**Common Track-Specific Interview Questions / أسئلة شائعة مرتبطة بالتراك** ({target_label}):"
                if style == "mixed"
                else f"**Common Track-Specific Interview Questions** ({target_label}):"
            )
        )
        note = (
            "_هذه الأسئلة شائعة للاستعداد في التراك وليست دليلاً على أنها طُرحت فعلياً في مقابلة NTI._"
            if style == "ar"
            else (
                "_These are common preparation questions for the track, not evidence that NTI asked them / أسئلة شائعة للاستعداد وليست دليلاً على طرحها في NTI._"
                if style == "mixed"
                else "_These are common preparation questions for the track, not evidence that NTI interviewers actually asked them._"
            )
        )
        sections.append("\n".join([header, note, *_format_question_lines(common_items, style)]))

    # Deduplicate citations preserving exact original URLs.
    citations: list[Citation] = []
    seen_urls: set[str] = set()
    for item in [*all_actual, *common_items]:
        url = item.source.url
        if url and url not in seen_urls:
            seen_urls.add(url)
            citations.append(Citation(title=item.source.title or item.source.platform, url=url))

    return ChatResponse(
        message_id=msg_id,
        answer="\n\n".join(sections),
        citations=citations,
        refused=False,
        reply_kind="partial" if resp.status == "partial" else "answer",
    )


def run_interview_search(
    request: ChatRequest,
    *,
    program_name: str | None = None,
    track_name: str | None = None,
    interview_type: str | None = None,
    structured_state: dict[str, Any] | None = None,
    service: InterviewSearchService | None = None,
    service_factory: InterviewServiceFactory | None = None,
) -> ChatResponse:
    """Execute one interview-search turn with safe lazy initialization and error handling."""
    prog, track, itype = extract_interview_params(
        request.message,
        program_name=program_name,
        track_name=track_name,
        interview_type=interview_type,
        structured_state=structured_state,
    )

    # Missing program -> concise clarification without calling search provider.
    if not prog:
        clarify = (
            "من فضلك حدد اسم برنامج NTI (والتراك إن وجد) الذي تريد الاستعداد لمقابلته، "
            "مثل: HireReady AI أو Creativa أو دبلومة الـ 4 شهور أو التدريب الصيفي."
            if request.lang == "ar"
            else "Please specify which NTI program (and track, if any) you want to prepare for, e.g., HireReady AI, Creativa, 4-Month Diploma, or Summer Training."
        )
        return ChatResponse(
            message_id=str(uuid.uuid4()),
            answer=clarify,
            citations=[],
            refused=False,
            reply_kind="clarify",
        )

    # Validate program before instantiating provider/store.
    resolution = resolve_program(prog, track_name=track, interview_type=itype)
    if not resolution.ok:
        status = "unsupported_program" if resolution.resolution_status == "unsupported_program" else "clarification_required"
        return format_interview_response(
            InterviewSearchResponse(
                status=status,
                program=prog,
                track=track,
                interview_type=itype,
                language=request.lang,
                clarification_message=resolution.clarification_message,
            ),
            request.lang,
        )

    owns_service = False
    svc = service
    try:
        if svc is None:
            svc = service_factory() if service_factory is not None else InterviewSearchService()
            owns_service = service_factory is None
        resp = svc.search_interview_experiences(
            program_name=prog,
            track_name=track,
            interview_type=itype,
            language=request.lang,
        )
        return format_interview_response(resp, request.lang, user_message=request.message)
    except Exception:
        answer = (
            "تعذر إتمام البحث عن تجارب المقابلات في الوقت الحالي. من فضلك حاول مرة أخرى لاحقاً."
            if request.lang == "ar"
            else "Unable to complete the interview experience search right now. Please try again later."
        )
        return ChatResponse(
            message_id=str(uuid.uuid4()),
            answer=answer,
            citations=[],
            refused=True,
            unavailable=True,
        )
    finally:
        if owns_service and svc is not None:
            svc.close()
