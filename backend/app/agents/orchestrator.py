"""Decide which agent answers a message, and keep the visitor's session between messages.

The decision is the LangGraph graph of `app.agents.graph.build` (one node per agent):

    START -> detect -> (courtesy | location | tracks | complaint | prepare | list_available
                        | question)
    prepare ---- a question of its own ----> question
    every agent node -> finish -> END

`recommend` has no agent yet: it goes to the question agent."""

from datetime import date

from langgraph.graph.state import CompiledStateGraph

from app.agents.base import Agent, AgentContext
from app.agents.graph.build import build_graph
from app.agents.graph.nodes import GraphDeps
from app.agents.session import SessionStore
from app.contract import ChatRequest, ChatResponse


class Orchestrator:
    def __init__(self, ctx: AgentContext, question: Agent, sessions: SessionStore | None = None):
        self.ctx = ctx
        self.question = question
        self.sessions = sessions or SessionStore()
        self.graph: CompiledStateGraph = build_graph(
            GraphDeps(ctx=ctx, question=question, sessions=self.sessions))

    def handle(self, request: ChatRequest) -> ChatResponse:
        return self.graph.invoke({"request": request, "today": date.today()})["response"]
