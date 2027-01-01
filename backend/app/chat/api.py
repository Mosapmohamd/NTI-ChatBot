"""Public chat API router connecting the NTI RAG pipeline to the frontend widget."""

from collections.abc import Callable
import logging

from fastapi import APIRouter, HTTPException

from app.chat.rag_pipeline import RagPipeline
from app.contract import ChatRequest, ChatResponse
from app.public_errors import GENERIC_DETAIL, PublicHTTPException

logger = logging.getLogger(__name__)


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
        except Exception:
            logger.exception("POST /chat (legacy router) failed")
            raise PublicHTTPException(status_code=502, detail=GENERIC_DETAIL) from None

    return router
