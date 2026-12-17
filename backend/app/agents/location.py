"""Where is NTI / where is a Creativa hub: fixed text from the approved places catalog."""

from app.agents.base import AgentContext, reply
from app.agents.session import SessionState
from app.chat import copy
from app.chat.intent import LocationAsk, locate
from app.chat.track_list import place_tracks
from app.contract import ChatRequest, ChatResponse, Citation


def location(ctx: AgentContext, request: ChatRequest, session: SessionState,
             after_location_before: bool = False) -> ChatResponse:
    session.pending = None  # a place is a complete answer
    session.after_location = True  # a message that is only a place may follow
    lang, contact = request.lang, ctx.contact_us_url
    ask = locate(request.message, ctx.locations, topic=session.topic,
                 last_place=session.last_place, after_location=after_location_before
                 ) or LocationAsk(None)
    place = ask.place
    contact_cite = [Citation(title=copy.contact_title(lang), url=contact)]
    if place is None and not ask.other:
        return reply(copy.ask_governorate(lang))
    if place is None:
        names = [copy.place_name(lang, known) for known in ctx.locations
                 if known.address is not None and known.approved and not known.needs_review]
        return reply(copy.places_with_address(lang, names, contact), citations=contact_cite)
    if place.address is not None:
        return reply(copy.place_address(lang, place, contact), citations=contact_cite)
    tracks, unlisted = place_tracks(place, ctx.tracks, ctx.programs, keyword=None,
                                    allowed_domain=ctx.allowed_domain)
    answer = copy.place_without_address(lang, place, tracks, unlisted, contact)
    cited = {t.url: Citation(title=t.name, url=t.url) for t in tracks}
    return reply(answer, citations=[*cited.values(), *contact_cite])
