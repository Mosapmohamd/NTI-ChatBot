"""Public chat API router connecting the NTI RAG pipeline to the frontend widget."""

from collections.abc import Callable

from fastapi import APIRouter, HTTPException

from app.chat.rag_pipeline import RagPipeline
from app.contract import ChatRequest, ChatResponse


def create_chat_router(get_pipeline: Callable[[], RagPipeline]) -> APIRouter:
    router = APIRouter()

    @router.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        message = req.message.strip()
        if not message:
            raise HTTPException(status_code=422, detail="message must not be blank")
        try:
            pipeline = get_pipeline()
            return pipeline.answer(message, req.lang)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")

    return router
