"""SQLite-backed Interview Practice Tool with multi-turn session clarification.

Runtime guarantees:
- Pure Python + parameterized SQLite queries ONLY.
- NEVER calls an LLM, NEVER generates questions at runtime, NEVER calls Tavily/web search.
- Returns structured ``InterviewQuestionSet`` inside ``ChatResponse.interview_questions``
  (reusable for both interactive frontend question cards and future PDF export).
- Preserves resolved initiative/track/filter context across clarification turns via
  ``InterviewProgress`` stored in LangGraph ``AssistantState['interview']``.
"""

from __future__ import annotations

from pathlib import Path
from typing import NotRequired, TypedDict
import uuid

from app.contract import (
    ChatRequest,
    ChatResponse,
    Choice,
    InterviewQuestionItem,
    InterviewQuestionSet,
    Lang,
)
from app.interview_bank.db import (
    DEFAULT_DB_PATH,
    InitiativeRecord,
    TrackRecord,
    query_approved_questions,
)
from app.interview_bank.resolver import (
    resolve_category_filter,
    resolve_difficulty_filter,
    resolve_initiative_and_track,
)


class InterviewProgress(TypedDict):
    """Multi-turn clarification state persisted in LangGraph ``AssistantState['interview']``."""

    initiative_id: str | None
    track_id: str | None
    category: str | None
    difficulty: str | None
    awaiting: NotRequired[str | None]  # "initiative" | "track" | None
    candidate_track_ids: NotRequired[list[str]]


def _initiative_display(prog: InitiativeRecord, lang: Lang) -> str:
    return prog.name_ar if (lang == "ar" and prog.name_ar) else prog.name_en


def _disclaimer(lang: Lang) -> str:
    if lang == "ar":
        return "هذه أسئلة تدريبية مُعدّة بالذكاء الاصطناعي للمراجعة وليست أسئلة مقابلات رسمية أو فعلية من المعهد."
    return "These are AI-generated practice questions for preparation, not verified actual NTI interview questions."


def _clarify_initiatives(
    candidates: tuple[InitiativeRecord, ...],
    lang: Lang,
    *,
    track_hint: str | None = None,
) -> ChatResponse:
    names = [_initiative_display(p, lang) for p in candidates[:8]]
    options = [Choice(label=_initiative_display(p, lang), value=p.name_en) for p in candidates[:8]]
    if lang == "ar":
        if track_hint:
            msg = f"تراك **{track_hint}** متاح في أكتر من برنامج. تقصد أنهي مبادرة أو برنامج؟"
        elif names:
            msg = "تقصد أنهي مبادرة أو برنامج في NTI؟ اختار من البرامج المتاحة:"
        else:
            msg = "من فضلك حدد اسم المبادرة أو البرنامج في NTI (مثل HireReady أو Creativa أو التدريب الصيفي)."
    else:
        if track_hint:
            msg = f"The **{track_hint}** track is offered in multiple initiatives. Which initiative do you mean?"
        elif names:
            msg = "Which NTI initiative or program are you preparing for? Please choose one:"
        else:
            msg = "Please specify the NTI initiative or program (e.g., HireReady, Creativa, Summer Training, or Upskilling)."
    return ChatResponse(
        message_id=str(uuid.uuid4()),
        answer=msg,
        citations=[],
        refused=False,
        reply_kind="clarify",
        options=options,
    )


def _clarify_tracks(
    initiative: InitiativeRecord | None,
    candidates: tuple[TrackRecord, ...],
    lang: Lang,
    *,
    is_ambiguous: bool,
) -> ChatResponse:
    # Defense-in-depth: never display candidates belonging to another initiative.
    scoped = (
        tuple(t for t in candidates if t.initiative_id == initiative.id)
        if initiative is not None
        else candidates
    )
    shown = scoped[:10]
    options = [Choice(label=t.name, value=t.name) for t in shown]
    init_label = _initiative_display(initiative, lang) if initiative else "NTI"
    listed = scoped[:6]
    track_list_str = " ، ".join(t.name for t in listed) if lang == "ar" else ", ".join(t.name for t in listed)
    remaining = len(scoped) - len(listed)
    extra = (
        f" (وغيرها — إجمالي {len(scoped)} تراك)"
        if (lang == "ar" and remaining > 0)
        else (f" (and {remaining} more)" if remaining > 0 else "")
    )
    if lang == "ar":
        if is_ambiguous:
            msg = f"تقصد أنهي تراك في **{init_label}**؟ التراكات المطابقة: {track_list_str}{extra}"
        else:
            msg = f"حدد اسم التراك اللي عايز أسئلة تدريبية له في **{init_label}** (مثلاً: {track_list_str}{extra})."
    else:
        if is_ambiguous:
            msg = f"Which track in **{init_label}** do you mean? Matching tracks: {track_list_str}{extra}"
        else:
            msg = f"Which track in **{init_label}** would you like practice questions for? (e.g., {track_list_str}{extra})"
    return ChatResponse(
        message_id=str(uuid.uuid4()),
        answer=msg,
        citations=[],
        refused=False,
        reply_kind="clarify",
        options=options,
    )


def run_interview_turn(
    request: ChatRequest,
    held: InterviewProgress | None = None,
    *,
    initiative_hint: str | None = None,
    track_hint: str | None = None,
    category_hint: str | None = None,
    difficulty_hint: str | None = None,
    current_program: str | None = None,
    db_path: Path | str | None = None,
) -> tuple[ChatResponse, InterviewProgress | None]:
    """Execute one Interview Tool turn using deterministic catalog resolution + SQLite only."""
    lang = request.lang
    message = request.message
    prev = held or {}

    # Preserve previously requested filters during clarification follow-ups unless overridden.
    category = resolve_category_filter(category_hint) or resolve_category_filter(message) or prev.get("category")
    difficulty = resolve_difficulty_filter(difficulty_hint) or resolve_difficulty_filter(message) or prev.get("difficulty")

    resolved_db_path = db_path if db_path is not None else DEFAULT_DB_PATH
    res = resolve_initiative_and_track(
        message=message,
        initiative_hint=initiative_hint,
        track_hint=track_hint,
        held_initiative_id=prev.get("initiative_id"),
        held_track_id=prev.get("track_id"),
        held_candidate_track_ids=tuple(prev.get("candidate_track_ids") or ()),
        memory_program=current_program,
        db_path=resolved_db_path,
    )

    if res.status in ("need_initiative", "ambiguous_initiative"):
        # Preserve a unique track hint if the track matched multiple initiatives
        track_names = {t.name for t in res.candidate_tracks}
        single_track_name = next(iter(track_names)) if len(track_names) == 1 else None
        progress: InterviewProgress = {
            "initiative_id": None,
            "track_id": None,
            "category": category,
            "difficulty": difficulty,
            "awaiting": "initiative",
            "candidate_track_ids": [t.id for t in res.candidate_tracks],
        }
        return _clarify_initiatives(res.candidate_initiatives, lang, track_hint=single_track_name), progress

    if res.status in ("need_track", "ambiguous_track"):
        scoped_cands = (
            tuple(t for t in res.candidate_tracks if t.initiative_id == res.initiative.id)
            if res.initiative is not None
            else res.candidate_tracks
        )
        progress = {
            "initiative_id": res.initiative.id if res.initiative else None,
            "track_id": None,
            "category": category,
            "difficulty": difficulty,
            "awaiting": "track",
            "candidate_track_ids": [t.id for t in scoped_cands],
        }
        return (
            _clarify_tracks(
                res.initiative,
                scoped_cands,
                lang,
                is_ambiguous=(res.status == "ambiguous_track"),
            ),
            progress,
        )

    if res.status == "unknown_track":
        init_label = _initiative_display(res.initiative, lang) if res.initiative else "NTI"
        bad = res.unrecognized_track_text or message
        scoped_valid = (
            tuple(t for t in res.candidate_tracks if t.initiative_id == res.initiative.id)
            if res.initiative is not None
            else ()
        )
        options = [Choice(label=t.name, value=t.name) for t in scoped_valid[:10]]
        if lang == "ar":
            msg = f"لم أجد تراك باسم '{bad}' ضمن تراكات **{init_label}**."
            if options:
                msg += " يمكنك اختيار أحد التراكات المتاحة في هذا البرنامج:"
            else:
                msg += " من فضلك اكتب اسم التراك الصحيح."
        else:
            msg = f"I couldn't find a track named '{bad}' under **{init_label}**."
            if options:
                msg += " Please choose one of the valid tracks in this initiative:"
            else:
                msg += " Please specify an official track name."
        progress = {
            "initiative_id": res.initiative.id if res.initiative else None,
            "track_id": None,
            "category": category,
            "difficulty": difficulty,
            "awaiting": "track",
            "candidate_track_ids": [t.id for t in scoped_valid],
        }
        return (
            ChatResponse(
                message_id=str(uuid.uuid4()),
                answer=msg,
                citations=[],
                refused=False,
                reply_kind="not_found",
                options=options,
            ),
            progress,
        )

    # Resolved (initiative + track): dynamically query SQLite for approved questions.
    assert res.initiative is not None and res.track is not None
    records = query_approved_questions(
        track_id=res.track.id,
        initiative_id=res.initiative.id,
        category=category,
        difficulty=difficulty,
        statuses=("approved",),
        db_path=resolved_db_path,
    )

    items = [
        InterviewQuestionItem(
            id=rec.id,
            number=idx,
            question=rec.question,
            expected_answer=rec.expected_answer,
            category=rec.category,
            difficulty=rec.difficulty,
            topic=rec.topic,
            language=rec.language,
            source_type=rec.source_type,
        )
        for idx, rec in enumerate(records, start=1)
    ]

    qset = InterviewQuestionSet(
        initiative_id=res.initiative.id,
        initiative_name_en=res.initiative.name_en,
        initiative_name_ar=res.initiative.name_ar,
        track_id=res.track.id,
        track_name=res.track.name,
        total_questions=len(items),
        category_filter=category,
        difficulty_filter=difficulty,
        disclaimer=_disclaimer(lang),
        questions=items,
    )

    init_label = _initiative_display(res.initiative, lang)
    if not items:
        filter_desc = " / ".join(f for f in (category, difficulty) if f)
        if lang == "ar":
            answer = (
                f"لا توجد حالياً أسئلة تدريبية معتمدة لتراك **{res.track.name}** في **{init_label}**"
                + (f" مطابقة للفلتر ({filter_desc})." if filter_desc else ".")
            )
        else:
            answer = (
                f"No approved practice interview questions are currently available for **{res.track.name}** "
                f"in **{init_label}**" + (f" matching filter ({filter_desc})." if filter_desc else ".")
            )
        reply_kind = "not_found"
    else:
        if lang == "ar":
            answer = (
                f"إليك {len(items)} أسئلة تدريبية للمقابلة في تراك **{res.track.name}** "
                f"ضمن **{init_label}**."
            )
        else:
            answer = (
                f"Here are {len(items)} practice interview questions for **{res.track.name}** "
                f"in **{init_label}**."
            )
        reply_kind = "answer"

    # Keep resolved initiative/track in state (with awaiting=None) so follow-up filter requests
    # (e.g., "هاتلي أسئلة Advanced") reuse the track cleanly without forcing clarification.
    done_progress: InterviewProgress = {
        "initiative_id": res.initiative.id,
        "track_id": res.track.id,
        "category": None,
        "difficulty": None,
        "awaiting": None,
        "candidate_track_ids": [],
    }
    return (
        ChatResponse(
            message_id=str(uuid.uuid4()),
            answer=answer,
            citations=[],
            refused=False,
            reply_kind=reply_kind,
            interview_questions=qset,
        ),
        done_progress,
    )
