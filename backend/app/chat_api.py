"""POST /chat: one visitor message in, one ChatResponse out."""

from collections.abc import Callable

from fastapi import APIRouter, HTTPException

from app.agents.orchestrator import Orchestrator
from app.contract import ChatRequest, ChatResponse


def create_router(get_orchestrator: Callable[[], Orchestrator]) -> APIRouter:
    router = APIRouter()

    @router.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        try:
            return get_orchestrator().handle(req)
        except Exception as exc:  # Qdrant or the model is down: say so, don't crash
            raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")

    return router


_orchestrator: Orchestrator | None = None


def build_orchestrator() -> Orchestrator:
    """Built on the first request: the hybrid retriever needs Qdrant and the model."""
    global _orchestrator
    if _orchestrator is None:
        from app.agents.wiring import build_orchestrator as build
        from app.debug_ui import build_pipeline
        _orchestrator = build(build_pipeline())
    return _orchestrator
