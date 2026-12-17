"""A complaint: collect the problem and the program (at most two questions), then draft the email
the visitor sends themselves. The bot never sends anything."""

from app.agents.base import AgentContext, reply
from app.agents.session import SessionState
from app.chat import complaint as rules
from app.chat import copy
from app.chat.intent import asks_to_cancel, complaint_problem
from app.chat.llm_support import LLMError, traced_complete
from app.chat.prompts import COMPLAINT_SCHEMA, build_complaint_input, build_complaint_system
from app.contract import ChatRequest, ChatResponse, Citation, ComplaintDraft, Lang, Message
from app.privacy.scrub import scrub


def complaint(ctx: AgentContext, request: ChatRequest, session: SessionState) -> ChatResponse:
    lang, message = request.lang, request.message
    held = session.complaint
    if held is not None and asks_to_cancel(message):
        session.complaint, session.pending = None, None
        return reply(copy.complaint_cancelled(lang))
    held = held or {"program_id": None, "problem": "", "asks": 0}
    problem = held["problem"]
    if not rules.problem_is_enough(problem):
        piece = scrub(complaint_problem(message))
        problem = " ".join(part for part in (problem, piece) if part)
    program = rules.program_named(message, ctx.programs)
    if program is None and held["program_id"] is None:
        program = rules.program_of_topic(session.topic, ctx.programs)
    program_id = program.id if program is not None else held["program_id"]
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
    session.complaint = {"program_id": program_id, "problem": problem, "asks": asks}
    session.pending = "complaint"
    if need == "problem":
        return reply(copy.complaint_ask_problem(lang))
    if need == "program":
        return reply(copy.complaint_ask_program(
            lang, [copy.program_name(lang, p) for p in ctx.programs]))
    return _draft(ctx, request, session)


def _draft(ctx: AgentContext, request: ChatRequest, session: SessionState) -> ChatResponse:
    lang = request.lang
    held = session.complaint or {"program_id": None, "problem": "", "asks": 0}
    program = next((p for p in ctx.programs if p.id == held["program_id"]), None)
    name = copy.program_name(lang, program) if program is not None else None
    problem = scrub(held["problem"])
    to = program.contact_email if program is not None else None
    written = _write(ctx, lang, name, problem)
    subject, body = written or copy.complaint_template(lang, name, problem)
    session.complaint, session.pending = None, None
    has_page = program is not None and to is not None
    source_url = program.source_url if has_page else ctx.contact_us_url
    title = copy.program_name(lang, program) if has_page else copy.contact_title(lang)
    draft = ComplaintDraft(
        to=to, subject=subject,
        body=f"{body}\n\n{copy.complaint_placeholders(name)}",
        program_id=program.id if program is not None else None, source_url=source_url)
    return reply(copy.complaint_ready(lang, to is not None, ctx.contact_us_url),
                 citations=[Citation(title=title, url=source_url)], complaint=draft)


def _write(ctx: AgentContext, lang: Lang, name: str | None, problem: str):
    """(subject, body) from the model, or None: no problem, no model, an error or a failed check."""
    if not problem or ctx.llm is None:
        return None
    try:
        raw = traced_complete(
            ctx.llm, build_complaint_system(lang),
            [Message(role="user", content=build_complaint_input(name, problem))],
            COMPLAINT_SCHEMA, schema_name="complaint")
    except LLMError:
        return None
    written, _failure = rules.check_draft(raw, problem)
    return written
