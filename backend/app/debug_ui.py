"""Internal test UI: /debug/chat shows what the model saw. Mounted only when DEBUG_UI=1."""

import time
from collections.abc import Callable
from typing import Literal

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, field_validator

from app import config
from app.chat.demo import detect_lang
from app.chat.generator import filter_usable_chunks
from app.chat.rag_pipeline import RagPipeline
from app.public_errors import PublicHTTPException

_PAGE = Path(__file__).parent / "static" / "test.html"


class DebugChatRequest(BaseModel):
    message: str
    lang: Literal["ar", "en"] | None = None

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("message must not be blank")
        return v.strip()


def create_router(get_pipeline: Callable[[], RagPipeline]) -> APIRouter:
    router = APIRouter()

    @router.get("/test", response_class=HTMLResponse)
    def test_page() -> str:
        return _PAGE.read_text(encoding="utf-8")

    @router.post("/debug/chat")
    def debug_chat(req: DebugChatRequest) -> dict:
        lang = req.lang or detect_lang(req.message)
        start = time.perf_counter()
        try:
            pipeline = get_pipeline()
            llm = getattr(pipeline, "llm", None)
            if hasattr(llm, "last_reply"):
                llm.last_reply = None  # stays None if the gate refuses before calling the model
            response, chunks = pipeline.answer_with_trace(req.message, lang)
        except Exception as exc:  # Ollama/Qdrant down, etc.: show it, don't crash
            raise PublicHTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}")
        usable_ids = {id(c) for c in filter_usable_chunks(req.message, chunks)}
        return {
            "response": response.model_dump(),
            "chunks": [{"title": c.title, "url": c.url, "score": c.score, "text": c.text,
                        "passed_gate": id(c) in usable_ids} for c in chunks],
            "raw_reply": getattr(llm, "last_reply", None),
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "model": getattr(llm, "model", None) or config.LLM_MODEL,
            "min_score": config.MIN_SCORE,
        }

    return router


class RecordingLLM:
    """Wraps an LLM callable and remembers its last raw reply, for the test UI."""

    def __init__(self, llm):
        self.llm, self.last_reply = llm, None

    @property
    def model(self):
        return getattr(self.llm, "model", None)

    def __call__(self, messages: list[dict]) -> str:
        self.last_reply = self.llm(messages)
        return self.last_reply


_pipeline: RagPipeline | None = None


def build_pipeline() -> RagPipeline:
    """Hybrid retriever + Ollama, built on first request (needs Qdrant and Ollama running)."""
    global _pipeline
    if _pipeline is None:
        from app.chat.demo import make_retriever
        from app.chat.llm import make_llm
        _pipeline = RagPipeline(make_retriever("hybrid"), RecordingLLM(make_llm()))
    return _pipeline
