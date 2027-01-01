"""SQLite-backed Interview Practice Tool with balanced 6-question batches and session state.

Runtime guarantees:
- Pure Python + parameterized SQLite queries ONLY (``status = 'approved'`` strictly).
- NEVER calls an LLM, NEVER generates questions at runtime, NEVER calls Tavily/web search.
- Returns structured ``InterviewQuestionSet`` inside ``ChatResponse.interview_questions``.
- Persists resolved initiative/track, asked question IDs, batch number, continuation flag,
  practice status, and cumulative category usage inside ``InterviewProgress`` in LangGraph
  ``AssistantState['interview']`` (using existing SQLite session persistence).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
from typing import Literal, NotRequired, TypedDict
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
    VALID_CATEGORIES,
    VALID_DIFFICULTIES,
    InitiativeRecord,
    QuestionRecord,
    TrackRecord,
    list_initiatives_from_db,
    list_tracks_from_db,
    query_approved_questions,
)
from app.interview_bank.resolver import (
    resolve_category_filter,
    resolve_difficulty_filter,
    resolve_initiative_and_track,
)

BATCH_SIZE = 6
DIFFICULTY_QUOTA: dict[str, int] = {
    "Beginner": 2,
    "Intermediate": 2,
    "Advanced": 2,
}
_DIFFICULTY_ORDER: dict[str, int] = {
    "Beginner": 1,
    "Intermediate": 2,
    "Advanced": 3,
}

CONTINUATION_PROMPTS_EN: tuple[str, ...] = (
    "Great! Those are your first 6 questions. Would you like to try another round?",
    "How did you find these questions? Want me to get you 6 more?",
    "Ready for another round of 6 practice questions?",
    "Nice work so far! Would you like to continue with 6 more questions?",
)
CONTINUATION_PROMPTS_AR: tuple[str, ...] = (
    "حلو! تحب نكمل بـ 6 أسئلة كمان؟",
    "إيه رأيك في الأسئلة؟ نجرّب مجموعة جديدة؟",
    "ممتاز لحد دلوقتي! جاهز لجولة جديدة من 6 أسئلة؟",
    "هل ترغب في الحصول على 6 أسئلة أخرى للتدريب؟",
)

CONTINUATION_PROMPT_EN = CONTINUATION_PROMPTS_EN[0]
CONTINUATION_PROMPT_AR = CONTINUATION_PROMPTS_AR[0]

COMPLETION_MSG_EN = (
    "You've completed all available interview questions for this track! "
    "Great work. There are currently no new approved questions remaining."
)
COMPLETION_MSG_AR = (
    "ممتاز! لقد أكملت جميع أسئلة التدريب المتاحة لهذا التراك. "
    "لا توجد أسئلة جديدة متاحة حاليًا."
)

InterviewAction = Literal["practice", "continue", "stop", "clarify", "new_session"]
PracticeStatus = Literal["idle", "clarifying", "in_progress", "completed", "stopped"]


class InterviewProgress(TypedDict):
    """Multi-turn clarification & batch-practice state persisted in ``AssistantState['interview']``."""

    initiative_id: str | None
    track_id: str | None
    category: str | None
    difficulty: str | None
    awaiting: NotRequired[str | None]  # "initiative" | "track" | "more_questions" | None
    candidate_track_ids: NotRequired[list[str]]
    asked_question_ids: NotRequired[list[int]]
    current_batch_number: NotRequired[int]
    awaiting_more_questions: NotRequired[bool]
    practice_status: NotRequired[str]  # "idle" | "clarifying" | "in_progress" | "completed" | "stopped"
    category_usage: NotRequired[dict[str, int]]
    last_repeated_category: NotRequired[str | None]


# ---- Balanced 6-Question Batch Selection Algorithm ----

def select_balanced_batch(
    eligible: list[QuestionRecord],
    *,
    batch_size: int = BATCH_SIZE,
    category_usage: dict[str, int] | None = None,
    last_repeated_category: str | None = None,
    category_filter: str | None = None,
    difficulty_filter: str | None = None,
    rng: random.Random | None = None,
) -> tuple[list[QuestionRecord], str | None]:
    """Select up to ``batch_size`` unique questions balancing difficulty and categories.

    Guarantees:
    - Never duplicates a question ID.
    - When unfiltered and enough eligible questions exist, returns EXACTLY 2 Beginner,
      2 Intermediate, and 2 Advanced questions covering all 5 categories, with ONE repeated
      category chosen dynamically from the lowest cumulative ``category_usage`` (avoiding
      ``last_repeated_category`` whenever possible).
    - Prefers different categories for the two questions at the same difficulty level.
    - Gracefully relaxes constraints if the remaining pool has gaps, always picking the most
      balanced valid batch possible without ever recycling excluded IDs.
    """
    if not eligible:
        return [], None

    chooser = rng if rng is not None else random.Random()
    usage = {cat: int((category_usage or {}).get(cat, 0)) for cat in VALID_CATEGORIES}

    # Deduplicate defensive copy
    seen_pool: set[int] = set()
    pool: list[QuestionRecord] = []
    for rec in eligible:
        if rec.id not in seen_pool:
            seen_pool.add(rec.id)
            pool.append(rec)

    # Filtered queries: return up to batch_size balanced across the unfiltered dimension.
    if category_filter or difficulty_filter:
        return _select_filtered_batch(pool, batch_size=batch_size, usage=usage, chooser=chooser), None

    # If pool size <= batch_size, return every remaining eligible question sorted by difficulty.
    if len(pool) <= batch_size:
        ordered = sorted(pool, key=lambda r: (_DIFFICULTY_ORDER.get(r.difficulty, 9), r.id))
        counts = Counter(r.category for r in ordered)
        rep = next((c for c, n in counts.most_common() if n > 1), None)
        return ordered, rep

    # Group eligible questions by (difficulty, category), shuffling inside each bucket for variety.
    by_diff_cat: dict[tuple[str, str], list[QuestionRecord]] = {}
    for rec in pool:
        by_diff_cat.setdefault((rec.difficulty, rec.category), []).append(rec)
    for bucket in by_diff_cat.values():
        chooser.shuffle(bucket)

    # Determine candidate order for the repeated category (lowest cumulative usage first,
    # avoiding last_repeated_category when possible, random tie-break).
    tie_rank = {cat: chooser.random() for cat in VALID_CATEGORIES}
    repeat_candidates = sorted(
        VALID_CATEGORIES,
        key=lambda c: (
            usage.get(c, 0),
            1 if (last_repeated_category and c == last_repeated_category) else 0,
            tie_rank[c],
        ),
    )

    # Ideal exact assignment via bounded backtracking:
    # 2 Beginner + 2 Intermediate + 2 Advanced, all 5 categories, 1 repeated category (on 2 distinct diffs).
    for rep_cat in repeat_candidates:
        # Check whether rep_cat can appear on at least 2 distinct difficulties.
        rep_diffs = [d for d in VALID_DIFFICULTIES if by_diff_cat.get((d, rep_cat))]
        if len(rep_diffs) < 2:
            continue
        chooser.shuffle(rep_diffs)
        for d1_idx in range(len(rep_diffs)):
            for d2_idx in range(d1_idx + 1, len(rep_diffs)):
                d1, d2 = rep_diffs[d1_idx], rep_diffs[d2_idx]
                remaining_cats = [c for c in VALID_CATEGORIES if c != rep_cat]
                # Require each remaining difficulty slot to be filled by a distinct remaining category.
                diff_slots: list[str] = []
                for d in VALID_DIFFICULTIES:
                    needed = 2 - (1 if d in (d1, d2) else 0)
                    diff_slots.extend([d] * needed)
                assignment = _assign_categories_to_slots(
                    diff_slots=diff_slots,
                    remaining_cats=remaining_cats,
                    by_diff_cat=by_diff_cat,
                    rep_diffs=(d1, d2),
                    rep_cat=rep_cat,
                    chooser=chooser,
                )
                if assignment is not None:
                    chosen: list[QuestionRecord] = []
                    used_counts: dict[tuple[str, str], int] = Counter()
                    for d, c in assignment:
                        idx = used_counts[(d, c)]
                        chosen.append(by_diff_cat[(d, c)][idx])
                        used_counts[(d, c)] += 1
                    chosen.sort(key=lambda r: (_DIFFICULTY_ORDER.get(r.difficulty, 9), r.id))
                    return chosen, rep_cat

    # Fallback relaxation: prioritize 2 Beg / 2 Int / 2 Adv + max distinct categories + min usage.
    return _select_relaxed_batch(
        pool=pool,
        batch_size=batch_size,
        usage=usage,
        last_repeated_category=last_repeated_category,
        chooser=chooser,
    )


def _assign_categories_to_slots(
    *,
    diff_slots: list[str],
    remaining_cats: list[str],
    by_diff_cat: dict[tuple[str, str], list[QuestionRecord]],
    rep_diffs: tuple[str, str],
    rep_cat: str,
    chooser: random.Random,
) -> list[tuple[str, str]] | None:
    """Backtrack over the 4 remaining slots so every category appears exactly once."""
    cats_shuffled = list(remaining_cats)
    chooser.shuffle(cats_shuffled)
    result: list[tuple[str, str]] = [(rep_diffs[0], rep_cat), (rep_diffs[1], rep_cat)]

    def _bt(slot_idx: int, unused: list[str]) -> bool:
        if slot_idx == len(diff_slots):
            return True
        d = diff_slots[slot_idx]
        for i, c in enumerate(unused):
            if not by_diff_cat.get((d, c)):
                continue
            result.append((d, c))
            if _bt(slot_idx + 1, unused[:i] + unused[i + 1 :]):
                return True
            result.pop()
        return False

    if _bt(0, cats_shuffled):
        return result
    return None


def _select_filtered_batch(
    pool: list[QuestionRecord],
    *,
    batch_size: int,
    usage: dict[str, int],
    chooser: random.Random,
) -> list[QuestionRecord]:
    if len(pool) <= batch_size:
        return sorted(pool, key=lambda r: (_DIFFICULTY_ORDER.get(r.difficulty, 9), r.id))
    chosen: list[QuestionRecord] = []
    batch_cat: Counter[str] = Counter()
    batch_diff: Counter[str] = Counter()
    remaining = list(pool)
    chooser.shuffle(remaining)
    while remaining and len(chosen) < batch_size:
        remaining.sort(
            key=lambda r: (
                batch_diff[r.difficulty],
                batch_cat[r.category],
                usage.get(r.category, 0),
                _DIFFICULTY_ORDER.get(r.difficulty, 9),
            )
        )
        pick = remaining.pop(0)
        chosen.append(pick)
        batch_cat[pick.category] += 1
        batch_diff[pick.difficulty] += 1
    return sorted(chosen, key=lambda r: (_DIFFICULTY_ORDER.get(r.difficulty, 9), r.id))


def _select_relaxed_batch(
    *,
    pool: list[QuestionRecord],
    batch_size: int,
    usage: dict[str, int],
    last_repeated_category: str | None,
    chooser: random.Random,
) -> tuple[list[QuestionRecord], str | None]:
    remaining = list(pool)
    chooser.shuffle(remaining)
    chosen: list[QuestionRecord] = []
    batch_cat: Counter[str] = Counter()
    batch_diff: Counter[str] = Counter()
    batch_pair: Counter[tuple[str, str]] = Counter()

    def _pick_key(r: QuestionRecord) -> tuple[int, int, int, int, int]:
        return (
            batch_cat[r.category],
            batch_pair[(r.difficulty, r.category)],
            usage.get(r.category, 0),
            1 if (last_repeated_category and r.category == last_repeated_category and batch_cat[r.category] >= 1) else 0,
            _DIFFICULTY_ORDER.get(r.difficulty, 9),
        )

    # First pass: try to fill the 2 Beginner, 2 Intermediate, 2 Advanced quota.
    for diff in VALID_DIFFICULTIES:
        quota = DIFFICULTY_QUOTA[diff]
        while batch_diff[diff] < quota and len(chosen) < batch_size:
            candidates = [r for r in remaining if r.difficulty == diff]
            if not candidates:
                break
            candidates.sort(key=_pick_key)
            pick = candidates[0]
            remaining.remove(pick)
            chosen.append(pick)
            batch_cat[pick.category] += 1
            batch_diff[pick.difficulty] += 1
            batch_pair[(pick.difficulty, pick.category)] += 1

    # Second pass: fill any leftover slots up to batch_size from remaining pool.
    while remaining and len(chosen) < batch_size:
        remaining.sort(key=_pick_key)
        pick = remaining.pop(0)
        chosen.append(pick)
        batch_cat[pick.category] += 1
        batch_diff[pick.difficulty] += 1
        batch_pair[(pick.difficulty, pick.category)] += 1

    chosen.sort(key=lambda r: (_DIFFICULTY_ORDER.get(r.difficulty, 9), r.id))
    rep = next((c for c, n in batch_cat.most_common() if n > 1), None)
    return chosen, rep


# ---- Display Helpers ----

def _initiative_display(prog: InitiativeRecord, lang: Lang) -> str:
    return prog.name_ar if (lang == "ar" and prog.name_ar) else prog.name_en


def _disclaimer(lang: Lang) -> str:
    if lang == "ar":
        return "هذه أسئلة تدريبية مُعدّة بالذكاء الاصطناعي للمراجعة وليست أسئلة مقابلات رسمية أو فعلية من المعهد."
    return "These are AI-generated practice questions for preparation, not verified actual NTI interview questions."


def _continuation_prompt(lang: Lang, batch_number: int = 1) -> str:
    prompts = CONTINUATION_PROMPTS_AR if lang == "ar" else CONTINUATION_PROMPTS_EN
    idx = max(0, batch_number - 1) % len(prompts)
    return prompts[idx]


def _completion_message(lang: Lang) -> str:
    return COMPLETION_MSG_AR if lang == "ar" else COMPLETION_MSG_EN


def _clarify_initiatives(
    candidates: tuple[InitiativeRecord, ...],
    lang: Lang,
    *,
    track_hint: str | None = None,
) -> ChatResponse:
    names = [p.name_en for p in candidates]
    options = [Choice(label=p.name_en, value=p.name_en) for p in candidates]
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
    scoped = (
        tuple(t for t in candidates if t.initiative_id == initiative.id)
        if initiative is not None
        else candidates
    )
    options = [Choice(label=t.name, value=t.name) for t in scoped]
    init_label = _initiative_display(initiative, lang) if initiative else "NTI"
    if lang == "ar":
        if is_ambiguous:
            msg = f"تقصد أنهي تراك في **{init_label}**؟ اختر من التراكات المطابقة ({len(scoped)}):"
        else:
            msg = f"حدد التراك اللي عايز أسئلة تدريبية له في **{init_label}** ({len(scoped)} تراك متاح):"
    else:
        if is_ambiguous:
            msg = f"Which track in **{init_label}** do you mean? Choose from all {len(scoped)} matching tracks:"
        else:
            msg = f"Which track in **{init_label}** would you like practice questions for? ({len(scoped)} tracks available):"
    return ChatResponse(
        message_id=str(uuid.uuid4()),
        answer=msg,
        citations=[],
        refused=False,
        reply_kind="clarify",
        options=options,
    )


def _lookup_initiative(initiative_id: str, db_path: Path | str) -> InitiativeRecord | None:
    for init in list_initiatives_from_db(db_path):
        if init.id == initiative_id:
            return init
    return None


def _lookup_track(track_id: str, initiative_id: str | None, db_path: Path | str) -> TrackRecord | None:
    for tr in list_tracks_from_db(db_path, eligible_only=False, initiative_id=initiative_id):
        if tr.id == track_id:
            return tr
    return None


def _deliver_batch(
    *,
    initiative: InitiativeRecord,
    track: TrackRecord,
    lang: Lang,
    category: str | None,
    difficulty: str | None,
    asked_ids: list[int],
    batch_number: int,
    category_usage: dict[str, int],
    last_repeated_category: str | None,
    db_path: Path | str,
    rng: random.Random | None = None,
) -> tuple[ChatResponse, InterviewProgress]:
    """Fetch remaining approved questions, select a balanced batch, and update session state."""
    remaining_records = query_approved_questions(
        track_id=track.id,
        initiative_id=initiative.id,
        category=category,
        difficulty=difficulty,
        statuses=("approved",),
        exclude_ids=asked_ids,
        db_path=db_path,
    )

    init_label = _initiative_display(initiative, lang)

    if not remaining_records:
        # Either the track has zero approved questions at all, or the session exhausted them.
        if asked_ids:
            answer = _completion_message(lang)
            progress: InterviewProgress = {
                "initiative_id": initiative.id,
                "track_id": track.id,
                "category": None,
                "difficulty": None,
                "awaiting": None,
                "candidate_track_ids": [],
                "asked_question_ids": list(asked_ids),
                "current_batch_number": batch_number,
                "awaiting_more_questions": False,
                "practice_status": "completed",
                "category_usage": dict(category_usage),
                "last_repeated_category": last_repeated_category,
            }
            return (
                ChatResponse(
                    message_id=str(uuid.uuid4()),
                    answer=answer,
                    citations=[],
                    refused=False,
                    reply_kind="answer",
                    interview_questions=None,
                ),
                progress,
            )

        filter_desc = " / ".join(f for f in (category, difficulty) if f)
        if lang == "ar":
            answer = (
                f"لا توجد حالياً أسئلة تدريبية معتمدة لتراك **{track.name}** في **{init_label}**"
                + (f" مطابقة للفلتر ({filter_desc})." if filter_desc else ".")
            )
        else:
            answer = (
                f"No approved practice interview questions are currently available for **{track.name}** "
                f"in **{init_label}**" + (f" matching filter ({filter_desc})." if filter_desc else ".")
            )
        qset = InterviewQuestionSet(
            initiative_id=initiative.id,
            initiative_name_en=initiative.name_en,
            initiative_name_ar=initiative.name_ar,
            track_id=track.id,
            track_name=track.name,
            total_questions=0,
            category_filter=category,
            difficulty_filter=difficulty,
            disclaimer=_disclaimer(lang),
            questions=[],
        )
        progress = {
            "initiative_id": initiative.id,
            "track_id": track.id,
            "category": None,
            "difficulty": None,
            "awaiting": None,
            "candidate_track_ids": [],
            "asked_question_ids": [],
            "current_batch_number": 0,
            "awaiting_more_questions": False,
            "practice_status": "completed",
            "category_usage": {},
            "last_repeated_category": None,
        }
        return (
            ChatResponse(
                message_id=str(uuid.uuid4()),
                answer=answer,
                citations=[],
                refused=False,
                reply_kind="not_found",
                interview_questions=qset,
            ),
            progress,
        )

    selected, repeated_cat = select_balanced_batch(
        remaining_records,
        batch_size=BATCH_SIZE,
        category_usage=category_usage,
        last_repeated_category=last_repeated_category,
        category_filter=category,
        difficulty_filter=difficulty,
        rng=rng,
    )

    new_asked_ids = [*asked_ids, *(rec.id for rec in selected)]
    new_usage = dict(category_usage)
    for rec in selected:
        new_usage[rec.category] = int(new_usage.get(rec.category, 0)) + 1

    new_batch_number = batch_number + 1
    remaining_after = len(remaining_records) - len(selected)
    has_more = remaining_after > 0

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
        for idx, rec in enumerate(selected, start=1)
    ]

    qset = InterviewQuestionSet(
        initiative_id=initiative.id,
        initiative_name_en=initiative.name_en,
        initiative_name_ar=initiative.name_ar,
        track_id=track.id,
        track_name=track.name,
        total_questions=len(items),
        category_filter=category,
        difficulty_filter=difficulty,
        disclaimer=_disclaimer(lang),
        questions=items,
    )

    if has_more:
        answer = _continuation_prompt(lang, new_batch_number)
        practice_status: PracticeStatus = "in_progress"
        awaiting: str | None = "more_questions"
    else:
        if len(items) < BATCH_SIZE and asked_ids:
            # Final partial batch after earlier batches.
            if lang == "ar":
                answer = (
                    f"هذه هي آخر {len(items)} أسئلة متاحة لهذا التراك.\n\n"
                    f"{_completion_message(lang)}"
                )
            else:
                answer = (
                    f"These are the final {len(items)} available question"
                    f"{'' if len(items) == 1 else 's'} for this track.\n\n"
                    f"{_completion_message(lang)}"
                )
        elif len(items) < BATCH_SIZE:
            if lang == "ar":
                answer = (
                    f"المتاح حالياً لهذا التراك هو {len(items)} أسئلة معتمدة فقط.\n\n"
                    f"{_completion_message(lang)}"
                )
            else:
                answer = (
                    f"Only {len(items)} approved question"
                    f"{'' if len(items) == 1 else 's'} are currently available for this track.\n\n"
                    f"{_completion_message(lang)}"
                )
        else:
            answer = _completion_message(lang)
        practice_status = "completed"
        awaiting = None

    progress = {
        "initiative_id": initiative.id,
        "track_id": track.id,
        "category": None,
        "difficulty": None,
        "awaiting": awaiting,
        "candidate_track_ids": [],
        "asked_question_ids": new_asked_ids,
        "current_batch_number": new_batch_number,
        "awaiting_more_questions": has_more,
        "practice_status": practice_status,
        "category_usage": new_usage,
        "last_repeated_category": repeated_cat if repeated_cat is not None else last_repeated_category,
    }
    return (
        ChatResponse(
            message_id=str(uuid.uuid4()),
            answer=answer,
            citations=[],
            refused=False,
            reply_kind="answer",
            interview_questions=qset,
        ),
        progress,
    )


def run_interview_turn(
    request: ChatRequest,
    held: InterviewProgress | None = None,
    *,
    action: InterviewAction = "practice",
    initiative_hint: str | None = None,
    track_hint: str | None = None,
    category_hint: str | None = None,
    difficulty_hint: str | None = None,
    current_program: str | None = None,
    use_residual_fallback: bool = True,
    db_path: Path | str | None = None,
    rng: random.Random | None = None,
) -> tuple[ChatResponse, InterviewProgress | None]:
    """Execute one Interview Tool turn using LLM-selected ``action`` + deterministic SQLite batches.

    The LLM Agent interprets the user's natural-language intent and selects ``action``:
    - ``"practice"``    (default): resolve initiative/track (or clarify) and serve the next batch.
    - ``"continue"``    : serve the next balanced batch of 6 new questions for the active track.
    - ``"stop"``        : end the current practice session politely without retrieving more questions.
    - ``"clarify"``     : ask for clarification while keeping the pending practice state intact.
    - ``"new_session"`` : reset asked question history and start fresh at Batch 1.
    """
    lang = request.lang
    message = request.message
    prev: dict = dict(held or {})
    resolved_db_path = db_path if db_path is not None else DEFAULT_DB_PATH

    prev_init_id = prev.get("initiative_id")
    prev_track_id = prev.get("track_id")

    # 1. Handle explicit LLM-decided continuation actions on the active track.
    if action == "stop":
        answer = (
            "تمام، بالتوفيق في المقابلة! لو احتجت تتدرب تاني في أي وقت قولّي."
            if lang == "ar"
            else "No problem — good luck with your interview! Let me know anytime you'd like to practice again."
        )
        stopped_progress: InterviewProgress = {
            "initiative_id": str(prev_init_id) if prev_init_id else None,
            "track_id": str(prev_track_id) if prev_track_id else None,
            "category": None,
            "difficulty": None,
            "awaiting": None,
            "candidate_track_ids": [],
            "asked_question_ids": list(prev.get("asked_question_ids") or []),
            "current_batch_number": int(prev.get("current_batch_number") or 0),
            "awaiting_more_questions": False,
            "practice_status": "stopped",
            "category_usage": dict(prev.get("category_usage") or {}),
            "last_repeated_category": prev.get("last_repeated_category"),
        }
        return (
            ChatResponse(
                message_id=str(uuid.uuid4()),
                answer=answer,
                citations=[],
                refused=False,
                reply_kind="chat",
            ),
            stopped_progress,
        )

    if action == "clarify":
        clarify_msg = (
            "هل تقصد أنك تريد 6 أسئلة أخرى للتدريب على هذا التراك، أم تفضل التوقف الآن؟"
            if lang == "ar"
            else "Do you mean you'd like 6 more interview questions for this track, or would you like to stop here?"
        )
        keep_progress: InterviewProgress = {
            **prev,  # type: ignore[typeddict-item]
            "awaiting": "more_questions",
            "awaiting_more_questions": True,
            "practice_status": "in_progress",
        }
        return (
            ChatResponse(
                message_id=str(uuid.uuid4()),
                answer=clarify_msg,
                citations=[],
                refused=False,
                reply_kind="clarify",
            ),
            keep_progress,
        )

    if action == "continue" and prev_init_id and prev_track_id and not track_hint and not initiative_hint:
        init_rec = _lookup_initiative(str(prev_init_id), resolved_db_path)
        track_rec = _lookup_track(str(prev_track_id), str(prev_init_id), resolved_db_path)
        if init_rec is not None and track_rec is not None:
            return _deliver_batch(
                initiative=init_rec,
                track=track_rec,
                lang=lang,
                category=prev.get("category"),
                difficulty=prev.get("difficulty"),
                asked_ids=list(prev.get("asked_question_ids") or []),
                batch_number=int(prev.get("current_batch_number") or 0),
                category_usage=dict(prev.get("category_usage") or {}),
                last_repeated_category=prev.get("last_repeated_category"),
                db_path=resolved_db_path,
                rng=rng,
            )

    starting_new_session = action == "new_session"

    # Preserve previously requested filters during clarification follow-ups unless overridden.
    category = resolve_category_filter(category_hint) or resolve_category_filter(message) or prev.get("category")
    difficulty = resolve_difficulty_filter(difficulty_hint) or resolve_difficulty_filter(message) or prev.get("difficulty")

    # If the Agent requests a new session on the already-resolved track with no new hints,
    # reset history and immediately serve Batch 1 for that same track.
    if starting_new_session and prev_init_id and prev_track_id and not track_hint and not initiative_hint:
        init_rec = _lookup_initiative(str(prev_init_id), resolved_db_path)
        track_rec = _lookup_track(str(prev_track_id), str(prev_init_id), resolved_db_path)
        if init_rec is not None and track_rec is not None:
            return _deliver_batch(
                initiative=init_rec,
                track=track_rec,
                lang=lang,
                category=category,
                difficulty=difficulty,
                asked_ids=[],
                batch_number=0,
                category_usage={},
                last_repeated_category=None,
                db_path=resolved_db_path,
                rng=rng,
            )

    res = resolve_initiative_and_track(
        message=message,
        initiative_hint=initiative_hint,
        track_hint=track_hint,
        held_initiative_id=prev_init_id,
        held_track_id=prev_track_id,
        held_candidate_track_ids=tuple(prev.get("candidate_track_ids") or ()),
        memory_program=current_program,
        use_residual_fallback=use_residual_fallback,
        db_path=resolved_db_path,
    )

    if res.status in ("need_initiative", "ambiguous_initiative"):
        track_names = {t.name for t in res.candidate_tracks}
        single_track_name = next(iter(track_names)) if len(track_names) == 1 else None
        progress: InterviewProgress = {
            "initiative_id": None,
            "track_id": None,
            "category": category,
            "difficulty": difficulty,
            "awaiting": "initiative",
            "candidate_track_ids": [t.id for t in res.candidate_tracks],
            "asked_question_ids": [],
            "current_batch_number": 0,
            "awaiting_more_questions": False,
            "practice_status": "clarifying",
            "category_usage": {},
            "last_repeated_category": None,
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
            "asked_question_ids": [],
            "current_batch_number": 0,
            "awaiting_more_questions": False,
            "practice_status": "clarifying",
            "category_usage": {},
            "last_repeated_category": None,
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
        options = [Choice(label=t.name, value=t.name) for t in scoped_valid]
        if lang == "ar":
            msg = f"لم أجد تراك باسم '{bad}' ضمن تراكات **{init_label}**."
            msg += " يمكنك اختيار أحد التراكات المتاحة في هذا البرنامج:" if options else " من فضلك اكتب اسم التراك الصحيح."
        else:
            msg = f"I couldn't find a track named '{bad}' under **{init_label}**."
            msg += " Please choose one of the valid tracks in this initiative:" if options else " Please specify an official track name."
        progress = {
            "initiative_id": res.initiative.id if res.initiative else None,
            "track_id": None,
            "category": category,
            "difficulty": difficulty,
            "awaiting": "track",
            "candidate_track_ids": [t.id for t in scoped_valid],
            "asked_question_ids": [],
            "current_batch_number": 0,
            "awaiting_more_questions": False,
            "practice_status": "clarifying",
            "category_usage": {},
            "last_repeated_category": None,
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

    # 3. Resolved (initiative + track).
    assert res.initiative is not None and res.track is not None
    same_track = (res.track.id == prev_track_id) and (res.initiative.id == prev_init_id)
    explicit_filter_view = bool(
        resolve_category_filter(category_hint)
        or resolve_category_filter(message)
        or resolve_difficulty_filter(difficulty_hint)
        or resolve_difficulty_filter(message)
    )

    # Reset history whenever the track changes OR the user explicitly asks for a new session.
    # For explicit targeted filter views (e.g. "هاتلي أسئلة Advanced"), query the requested
    # filtered slice without being blocked by prior unfiltered batch history.
    if not same_track or starting_new_session or explicit_filter_view:
        asked_ids: list[int] = []
        batch_number = 0
        cat_usage: dict[str, int] = {}
        last_rep: str | None = None
    else:
        asked_ids = list(prev.get("asked_question_ids") or [])
        batch_number = int(prev.get("current_batch_number") or 0)
        cat_usage = dict(prev.get("category_usage") or {})
        last_rep = prev.get("last_repeated_category")

    return _deliver_batch(
        initiative=res.initiative,
        track=res.track,
        lang=lang,
        category=category,
        difficulty=difficulty,
        asked_ids=asked_ids,
        batch_number=batch_number,
        category_usage=cat_usage,
        last_repeated_category=last_rep,
        db_path=resolved_db_path,
        rng=rng,
    )
