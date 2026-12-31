"""POST /chat and session termination endpoints for the LangGraph Main Assistant Agent."""

from collections.abc import Callable
import logging
from typing import Protocol

from fastapi import APIRouter, HTTPException
import httpx

from app import config
from app.assistant.graph import MainAssistantAgent
from app.assistant.session_store import (
    SessionExpiredError,
    SessionLifecycleError,
    SessionStore,
    SessionTerminatedError,
)
from app.contract import ChatRequest, ChatResponse
from app.feedback.prompt import should_ask
from app.feedback.store import FeedbackStore
from app.public_errors import PublicHTTPException

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_STATUS = frozenset({429, 502, 503, 504})


def _is_busy_error(exc: Exception) -> bool:
    if isinstance(exc, httpx.TimeoutException):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        return exc.response.status_code in _TRANSIENT_HTTP_STATUS
    return False


def _chat_error_message(lang: str, *, busy: bool = False) -> str:
    if lang == "ar":
        if busy:
            return "الخدمة مشغولة حاليًا. يرجى المحاولة مرة أخرى بعد قليل."
        return "عذرًا، حدث خطأ مؤقت أثناء معالجة طلبك. يرجى المحاولة مرة أخرى بعد قليل."
    if busy:
        return "The service is temporarily busy. Please try again in a moment."
    return "Sorry, something went wrong while processing your request. Please try again shortly."


def _session_expired_message(lang: str) -> str:
    if lang == "ar":
        return "انتهت صلاحية هذه المحادثة. يرجى بدء محادثة جديدة."
    return "This chat session has expired. Please start a new conversation."


class AssistantHandler(Protocol):
    def handle(self, request: ChatRequest) -> ChatResponse: ...


def _validate_session_id(session_id: str) -> str:
    cleaned = session_id.strip()
    if not cleaned or len(cleaned) > 128:
        raise HTTPException(status_code=422, detail="session_id must be 1..128 non-blank characters")
    return cleaned


def create_router(
    get_assistant: Callable[[], AssistantHandler],
    *,
    get_session_store: Callable[[], SessionStore | None] | None = None,
    feedback_store: FeedbackStore | None = None,
    feedback_secret: str = "",
) -> APIRouter:
    router = APIRouter()

    @router.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        message = req.message.strip()
        if not message:
            raise PublicHTTPException(
                status_code=422,
                detail="يرجى كتابة رسالة." if req.lang == "ar" else "Please type a message.",
            )
        session_id = _validate_session_id(req.session_id)
        cleaned = req.model_copy(update={"message": message, "session_id": session_id})
        try:
            response = get_assistant().handle(cleaned)
        except (SessionTerminatedError, SessionExpiredError, SessionLifecycleError) as exc:
            logger.warning("POST /chat session lifecycle error (session_id=%s): %s", session_id, type(exc).__name__)
            raise PublicHTTPException(status_code=410, detail=_session_expired_message(cleaned.lang)) from None
        except Exception as exc:  # Qdrant or the model is down: log details, show a friendly message
            logger.exception("POST /chat failed (session_id=%s, lang=%s)", session_id, cleaned.lang)
            busy = _is_busy_error(exc)
            raise PublicHTTPException(
                status_code=503 if busy else 502,
                detail=_chat_error_message(cleaned.lang, busy=busy),
            ) from None
        if feedback_store is not None and should_ask(feedback_store, feedback_secret, session_id, message):
            return response.model_copy(update={"ask_feedback": True})
        return response

    def _terminate(session_id: str) -> dict[str, object]:
        sid = _validate_session_id(session_id)
        store = get_session_store() if get_session_store is not None else None
        if store is not None:
            return store.terminate_session(sid)
        assistant = get_assistant()
        terminate_fn = getattr(assistant, "terminate_session", None)
        if callable(terminate_fn):
            return terminate_fn(sid)
        return {"session_id": sid, "status": "terminated", "existed": False}

    @router.delete("/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, object]:
        """Explicitly terminate a chat session and delete its persisted SQLite memory."""
        return _terminate(session_id)

    @router.post("/sessions/{session_id}/terminate")
    def terminate_session_beacon(session_id: str) -> dict[str, object]:
        """Beacon-compatible POST termination endpoint for browser pagehide events."""
        return _terminate(session_id)

    return router


_session_store: SessionStore | None = None
_assistant: MainAssistantAgent | None = None


def get_default_session_store() -> SessionStore | None:
    """Return the shared SessionStore singleton when SESSION_MEMORY_ENABLED is true."""
    global _session_store
    if not config.SESSION_MEMORY_ENABLED:
        return None
    if _session_store is None:
        _session_store = SessionStore()
    return _session_store


def build_assistant() -> MainAssistantAgent:
    """Built on the first request: LangGraph Main Assistant Agent with Knowledge Tool & SQLite memory."""
    global _assistant
    if _assistant is None:
        from app.assistant.graph import build_main_assistant
        from app.debug_ui import build_pipeline

        store = get_default_session_store()
        _assistant = build_main_assistant(build_pipeline(), session_store=store)
    return _assistant


def shutdown_default_session_store() -> None:
    """Stop TTL cleanup and close the shared SQLite session store on app shutdown."""
    global _session_store, _assistant
    if _session_store is not None:
        _session_store.close()
        _session_store = None
    _assistant = None
