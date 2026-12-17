"""The program agents: prepare an application and list what is open.

The rules decide (eligibility and open dates); the model only reads the profile out of the
visitor's words. When a message turns out to be a question of its own, prepare returns None and
the orchestrator hands it to the question agent."""

from collections.abc import Sequence
from datetime import date

from app.agents.base import AgentContext, reply
from app.agents.session import SessionState
from app.catalog import rules as catalog_rules
from app.chat import copy
from app.chat.intent import detect_kind, find_program
from app.chat.llm_support import LLMError
from app.chat.profile import extract_profile_checked
from app.contract import ChatRequest, ChatResponse, Citation, Lang, Message, Profile, Program


class _NoLLM:
    """Stands in when no model is wired: the profile is then read by the rules alone."""

    def complete(self, system: str, messages: list[Message], json_schema: dict | None = None) -> str:
        raise LLMError("no model")


def _extract(ctx: AgentContext, message: str, before: Profile) -> Profile:
    after, _dropped = extract_profile_checked(message, before, ctx.llm or _NoLLM())
    return after


def _citations(lang: Lang, programs: Sequence[Program]) -> list[Citation]:
    cited: dict[str, Citation] = {}
    for p in programs:
        cited.setdefault(p.source_url, Citation(title=copy.program_name(lang, p), url=p.source_url))
    return list(cited.values())


def prepare(ctx: AgentContext, request: ChatRequest, session: SessionState,
            today: date) -> ChatResponse | None:
    named = find_program(request.message, ctx.programs)
    program = named or next((p for p in ctx.programs if p.id == session.program_id), None)
    if program is None:
        session.pending = None
        return None
    session.program_id = program.id
    before = session.profile
    session.profile = _extract(ctx, request.message, session.profile)
    if named is None and session.profile == before:
        session.pending = None
        return None
    prep = catalog_rules.prepare_application(session.profile, program, today)
    still_needed = [i for i in prep.missing_info if i != copy.CLOSED_MARKER]
    session.pending = "prepare" if still_needed else None
    response = reply(copy.prepare_text(request.lang, program, prep),
                     citations=_citations(request.lang, [program]))
    response.cards = [program]
    return response


def list_available(ctx: AgentContext, request: ChatRequest, session: SessionState,
                   today: date) -> ChatResponse:
    session.pending = None
    programs = catalog_rules.list_available(ctx.programs, detect_kind(request.message), today)
    if not programs:
        return reply(copy.nothing_open(request.lang, ctx.contact_us_url), refused=True)
    response = reply(copy.list_lines(request.lang, programs),
                     citations=_citations(request.lang, programs))
    response.cards = programs
    return response
