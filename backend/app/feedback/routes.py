"""POST /feedback: a visitor's star rating (or skip) of a chat."""

import logging

from fastapi import APIRouter

from app.contract import FeedbackRequest, FeedbackResponse
from app.feedback.store import DuplicateFeedback, FeedbackEntry, FeedbackStore, hash_session
from app.privacy.scrub import scrub
from app.public_errors import PublicHTTPException

log = logging.getLogger(__name__)


def create_router(store: FeedbackStore, *, secret: str, app_version: str) -> APIRouter:
    router = APIRouter()

    @router.post("/feedback", response_model=FeedbackResponse)
    def feedback(req: FeedbackRequest) -> FeedbackResponse:
        """Store one row per chat. A sync handler, like /chat (SQLite blocks).

        The raw session id is never stored or logged, and the comment is stored only after its
        phone numbers, emails and national IDs were replaced. A second post for a chat is 409."""
        entry = FeedbackEntry(
            session_hash=hash_session(req.session_id.strip(), secret),
            outcome=req.outcome,
            stars=req.stars,
            comment=scrub(req.comment or "").strip() or None,
            trigger=req.trigger,
            app_version=app_version,
        )
        try:
            store.add(entry)
        except DuplicateFeedback:
            raise PublicHTTPException(status_code=409, detail="Thanks, your rating was already recorded.") from None
        except Exception as exc:  # noqa: BLE001 - any failure is a 503, never a stack trace
            # Only the error type is logged: messages can carry the visitor's text.
            log.error("feedback request failed (%s)", type(exc).__name__)
            raise PublicHTTPException(
                status_code=503, detail="Your rating could not be saved right now. Please try again later."
            ) from None
        return FeedbackResponse(ok=True)

    return router
