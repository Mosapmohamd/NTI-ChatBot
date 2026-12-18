"""Put the agents together from the team's pieces."""

from app import config
from app.agents.base import AgentContext
from app.agents.orchestrator import Orchestrator
from app.agents.question import make_question_agent
from app.catalog.loader import load_programs
from app.catalog.locations import load_locations
from app.catalog.tracks import load_tracks
from app.chat.rag_pipeline import RagPipeline
from app.contract import Message


class CallableLLM:
    """The ported agents call `complete(system, messages, json_schema)`; the team's generator uses a
    callable `llm(messages: list[dict])`. This lets one model serve both. The schema is a hint the
    team's clients do not take, so it is ignored: the agents check what comes back."""

    def __init__(self, llm):
        self.llm = llm

    def complete(self, system: str, messages: list[Message], json_schema: dict | None = None) -> str:
        chat = [{"role": "system", "content": system}] + [m.model_dump() for m in messages]
        return self.llm(chat)


def build_orchestrator(pipeline: RagPipeline) -> Orchestrator:
    domain = config.ALLOWED_SOURCE_DOMAIN
    ctx = AgentContext(
        programs=load_programs(allowed_domain=domain),
        tracks=load_tracks(allowed_domain=domain),
        locations=load_locations(allowed_domain=domain),
        contact_us_url=config.CONTACT_URL,
        allowed_domain=domain,
        llm=CallableLLM(pipeline.llm),
        llm_router=config.LLM_ROUTER,
    )
    return Orchestrator(ctx, make_question_agent(pipeline))
