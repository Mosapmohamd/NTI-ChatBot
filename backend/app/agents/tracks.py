"""Which tracks does a program (or a Creativa hub) have: a list from the approved tracks catalog."""

from app.agents.base import AgentContext, reply
from app.agents.session import SessionState
from app.chat import copy
from app.chat.intent import find_place
from app.chat.track_list import (
    CREATIVA,
    MAX_TRACK_LINES,
    PROGRAM_BY_TOPIC,
    place_tracks,
    select_tracks,
    track_keyword,
    track_program,
)
from app.contract import ChatRequest, ChatResponse, Citation


def tracks(ctx: AgentContext, request: ChatRequest, session: SessionState) -> ChatResponse:
    session.pending = None  # a list is a complete answer
    lang, message = request.lang, request.message
    program_id = track_program(message, ctx.programs)
    keyword = track_keyword(message)
    place = find_place(message, ctx.locations)
    if place is not None and not (place.creativa_tracks and program_id in (None, CREATIVA)):
        place = None
    unlisted: list[str] = []
    if place is not None:
        program_id = CREATIVA
        found, unlisted = place_tracks(place, ctx.tracks, ctx.programs, keyword=keyword,
                                       allowed_domain=ctx.allowed_domain)
    else:
        found = select_tracks(ctx.tracks, ctx.programs, program_id=program_id, keyword=keyword,
                              first_program_id=PROGRAM_BY_TOPIC.get(session.topic or ""),
                              allowed_domain=ctx.allowed_domain)
    by_id = {p.id: p for p in ctx.programs}
    if not found and not unlisted:
        named = by_id.get(program_id) if program_id is not None else None
        return reply(copy.no_tracks(lang, named.source_url if named else None, ctx.contact_us_url),
                     refused=True)
    shown = found[:MAX_TRACK_LINES]
    groups = [(by_id[pid], [t for t in shown if t.program == pid])
              for pid in dict.fromkeys(t.program for t in shown)]
    left_out = {t.program for t in found[MAX_TRACK_LINES:]}
    more_pages = [(copy.program_name(lang, p), p.source_url) for p in ctx.programs
                  if p.id in left_out]
    citations: dict[str, Citation] = {}
    for t in shown:
        citations.setdefault(t.url, Citation(title=t.name, url=t.url))
    answer = copy.track_list(lang, groups, keyword=keyword, total=len(found),
                             more_pages=more_pages,
                             place=copy.place_name(lang, place) if place else None,
                             unlisted=unlisted)
    return reply(answer, citations=list(citations.values()))
