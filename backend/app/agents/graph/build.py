"""build_graph: the chat graph, compiled once per Orchestrator.

    START -> detect -> (courtesy | location | tracks | complaint | prepare | list_available
                        | question | llm_route)
    llm_route -> (location | tracks | complaint | prepare | list_available | question)
    prepare ---- a question of its own ----> question
    every agent node -> finish -> END

To add an agent: write its function in `app.agents`, its node in `nodes`, add its intent to
`app.chat.intent.Intent` and to `ENTRY` here (the assert below fails until it has a branch)."""

from functools import partial
from typing import Literal, get_args

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.graph import nodes
from app.agents.graph.nodes import GraphDeps
from app.agents.graph.state import AgentState
from app.chat.intent import Intent

Entry = Literal["courtesy", "location", "tracks", "complaint", "prepare", "list_available",
                "question"]  # the agent nodes

# The agent node of each intent. `recommend` has no agent yet: the RAG answers it.
ENTRY: dict[Intent, Entry] = {
    "location": "location",
    "list_tracks": "tracks",
    "complaint": "complaint",
    "prepare": "prepare",
    "list_available": "list_available",
    "recommend": "question",
    "question": "question",
}
assert set(ENTRY) == set(get_args(Intent))  # a new intent needs a branch

AGENTS: tuple[Entry, ...] = get_args(Entry)

__all__ = ["ENTRY", "GraphDeps", "after_detect", "after_prepare", "build_graph", "route"]


def route(state: AgentState) -> Entry:
    """The agent node for the message: courtesy for small talk, else the one of the intent."""
    if state.get("small_talk") is not None:
        return "courtesy"
    return ENTRY[state["intent"]]


def after_detect(state: AgentState, llm_router: bool) -> Entry | Literal["llm_route"]:
    """`route`, except that a message the rules found no intent for (a plain question, nothing
    pending) goes to `llm_route` first when the model router is on."""
    if llm_router and state.get("intent") == "question" and not state.get("was_pending"):
        return "llm_route"
    return route(state)


def after_prepare(state: AgentState) -> Literal["question", "finish"]:
    """prepare ends the message, unless it is a question of its own."""
    return "question" if state.get("to_question") else "finish"


def build_graph(deps: GraphDeps) -> CompiledStateGraph:
    """The compiled graph. `deps` is bound to the nodes here, not put in the state. Sessions stay
    in `deps.sessions` (no checkpointer: the store keeps them, ids hashed, at most MAX_SESSIONS)."""
    graph = StateGraph(AgentState)
    router = deps.ctx.llm_router and deps.ctx.llm is not None
    names = ("detect", *AGENTS, "finish", *(("llm_route",) if router else ()))
    for name in names:
        graph.add_node(name, partial(getattr(nodes, name), deps))
    graph.add_edge(START, "detect")
    if router:
        graph.add_conditional_edges("detect", partial(after_detect, llm_router=True),
                                    [*AGENTS, "llm_route"])
        graph.add_conditional_edges("llm_route", route, [a for a in AGENTS if a != "courtesy"])
    else:
        graph.add_conditional_edges("detect", route, list(AGENTS))
    graph.add_conditional_edges("prepare", after_prepare, ["question", "finish"])
    for name in AGENTS:
        if name != "prepare":
            graph.add_edge(name, "finish")
    graph.add_edge("finish", END)
    return graph.compile()
