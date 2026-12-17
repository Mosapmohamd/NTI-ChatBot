"""One agent per kind of message. `orchestrator.Orchestrator` picks the agent; each agent is a
function `(ctx, request, session) -> ChatResponse` and knows nothing about the others."""
