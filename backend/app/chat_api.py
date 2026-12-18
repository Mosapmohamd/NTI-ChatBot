"""POST /chat: routes every request directly to the LangGraph Main Assistant Agent."""

from collections.abc import Callable
from typing import Protocol

from fastapi import APIRouter, HTTPException

from app.assistant.graph import MainAssistantAgent
from app.contract import ChatRequest, ChatResponse


class AssistantHandler(Protocol):
    def handle(self, request: ChatRequest) -> ChatResponse: ...


def create_router(get_assistant: Callable[[], AssistantHandler]) -> APIRouter:
    router = APIRouter()

    @router.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        message = req.message.strip()
        if not message:
            raise HTTPException(status_code=422, detail="message must not be blank")
        cleaned = req.model_copy(update={"message": message})
        try:
            return get_assistant().handle(cleaned)
        except Exception as exc:  # Qdrant or the model is down: say so, don't crash
            raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")

    return router


_assistant: MainAssistantAgent | None = None


def build_assistant() -> MainAssistantAgent:
    """Built on the first request: LangGraph Main Assistant Agent with Knowledge Tool (RAG)."""
    global _assistant
    if _assistant is None:
        from app.assistant.graph import build_main_assistant
        from app.debug_ui import build_pipeline
        _assistant = build_main_assistant(build_pipeline())
    return _assistant
