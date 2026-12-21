"""The complaint node's work: collect the problem and the program (at most `MAX_ASKS` questions),
then draft the email the visitor sends themselves. The bot never sends anything.

The rules are `app.chat.complaint`; personal data is scrubbed (`app.privacy.scrub`) before the model
sees the problem; the model only writes the subject and the body, which must pass
`check_draft`, else a fixed template is used. What has been collected so far (`ComplaintProgress`)
lives in the graph state, so the session checkpoint carries it to the next turn."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import uuid
from typing import NotRequired, TypedDict

from app.assistant.memory import TextLLM
from app.chat import complaint as rules
from app.chat import copy
from app.chat.intent import asks_to_cancel, complaint_problem, solved_my_problem
from app.chat.prompts import build_complaint_input, build_complaint_system
from app.contract import ChatRequest, ChatResponse, Citation, ComplaintDraft, Lang, Program
from app.privacy.scrub import scrub


class ComplaintProgress(TypedDict):
    program_id: str | None
    problem: str  # scrubbed
    asks: int  # questions asked so far
    checked: NotRequired[bool]  # the documented-solution lookup has run (once per complaint)
    offered: NotRequired[bool]  # ...and it found one, which the visitor has been shown


@dataclass(frozen=True)
class ComplaintContext:
    programs: Sequence[Program]  # the approved catalog: names, pages and contact emails
    contact_us_url: str
    text_llm: TextLLM | None = None  # writes the draft; None or a failure -> the template
    # (scrubbed problem, lang) -> the sources' answer to it, or None. None here: no lookup.
    find_solution: Callable[[str, Lang], ChatResponse | None] | None = None


def _reply(answer: str, *, citations: Sequence[Citation] = (),
           complaint: ComplaintDraft | None = None) -> ChatResponse:
    return ChatResponse(message_id=str(uuid.uuid4()), answer=answer, citations=list(citations),
                        refused=False, complaint=complaint)


def _program_of_conversation(name: str | None, programs: Sequence[Program]) -> Program | None:
    if not name:
        return None
    return rules.program_of_topic(name, programs) or rules.program_named(name, programs)


def run_complaint(
    ctx: ComplaintContext,
    request: ChatRequest,
    held: ComplaintProgress | None,
    current_program: str | None = None,
) -> tuple[ChatResponse, ComplaintProgress | None]:
    """One turn of a complaint: the reply and what to keep for the next turn (None: finished or
    cancelled). `current_program` is the program the conversation is about, from session memory."""
    lang, message = request.lang, request.message
    if held is not None and asks_to_cancel(message):
        return _reply(copy.complaint_cancelled(lang)), None
    held = held or {"program_id": None, "problem": "", "asks": 0}
    checked = bool(held.get("checked"))
    offered = bool(held.get("offered"))
    if offered and solved_my_problem(message):
        return _reply(copy.complaint_solved(lang)), None
    problem = held["problem"]
    if not rules.problem_is_enough(problem):
        piece = scrub(complaint_problem(message))
        problem = " ".join(part for part in (problem, piece) if part)
    program = rules.program_named(message, ctx.programs)
    if program is None and held["program_id"] is None:
        program = _program_of_conversation(current_program, ctx.programs)
    program_id = program.id if program is not None else held["program_id"]
    if rules.problem_is_enough(problem) and not checked:
        # The sources may already answer it: show that first and let the visitor decide.
        found = _documented_solution(ctx, lang, problem)
        if found is not None:
            keep: ComplaintProgress = {"program_id": program_id, "problem": problem,
                                       "asks": held["asks"], "checked": True, "offered": True}
            return _reply(f"{found.answer}\n\n{copy.complaint_solution_followup(lang)}",
                          citations=found.citations), keep
        checked = True
    need = None
    if not rules.problem_is_enough(problem):
        need = "problem"
    elif program_id is None:
        need = "program"
    asks = held["asks"]
    if need is not None and asks >= rules.MAX_ASKS:
        need = None  # asked enough: draft with what there is
    elif need is not None:
        asks += 1
    progress: ComplaintProgress = {"program_id": program_id, "problem": problem, "asks": asks}
    if checked:
        progress["checked"] = True
    if offered:
        progress["offered"] = True
    if need == "problem":
        return _reply(copy.complaint_ask_problem(lang)), progress
    if need == "program":
        names = [copy.program_name(lang, p) for p in ctx.programs]
        return _reply(copy.complaint_ask_program(lang, names)), progress
    return _draft(ctx, lang, progress), None


def _documented_solution(ctx: ComplaintContext, lang: Lang, problem: str) -> ChatResponse | None:
    """The sources' own answer to the problem, only when they really give one: not a refusal, not a
    "could not reach the model", not a clarifying question, and with a source to cite."""
    if ctx.find_solution is None:
        return None
    try:
        found = ctx.find_solution(scrub(problem), lang)
    except Exception:  # a lookup that fails must never block the complaint
        return None
    if (found is None or found.refused or found.unavailable or found.options
            or not found.citations or not found.answer.strip()):
        return None
    return found


def _draft(ctx: ComplaintContext, lang: Lang, progress: ComplaintProgress) -> ChatResponse:
    program = next((p for p in ctx.programs if p.id == progress["program_id"]), None)
    name = copy.program_name(lang, program) if program is not None else None
    problem = scrub(progress["problem"])
    to = program.contact_email if program is not None else None
    subject, body = _write(ctx, lang, name, problem) or copy.complaint_template(lang, name, problem)
    has_page = program is not None and to is not None
    source_url = program.source_url if has_page else ctx.contact_us_url
    title = copy.program_name(lang, program) if has_page else copy.contact_title(lang)
    draft = ComplaintDraft(
        to=to, subject=subject,
        body=f"{body}\n\n{copy.complaint_placeholders(name)}",
        program_id=program.id if program is not None else None, source_url=source_url)
    return _reply(copy.complaint_ready(lang, to is not None, ctx.contact_us_url),
                  citations=[Citation(title=title, url=source_url)], complaint=draft)


def _write(ctx: ComplaintContext, lang: Lang, name: str | None, problem: str):
    """(subject, body) from the model, or None: no problem, no model, an error or a failed check."""
    if not problem or ctx.text_llm is None:
        return None
    try:
        raw = ctx.text_llm([
            {"role": "system", "content": build_complaint_system(lang)},
            {"role": "user", "content": build_complaint_input(name, problem)},
        ])
    except Exception:  # timeout, network, an empty reply: the template is used
        return None
    written, _failure = rules.check_draft(raw or "", problem)
    return written
