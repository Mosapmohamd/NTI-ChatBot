"""is_thanks(message): a short "thank you" is the moment to ask the visitor for a rating.

Deliberately narrow: a question, a long message, or a thanks followed by a "but" is not one."""

import re

from app.feedback.store import hash_session

_THANKS = re.compile(r"شكر|متشكر|مشكور|ميرسي|تسلم|thank|thx|\bty\b|مرسي")
_NOT_JUST_THANKS = re.compile(r"[?؟]|\bبس\b|لكن|\bbut\b|however")
_MAX_CHARS = 40


def is_thanks(message: str) -> bool:
    text = (message or "").strip().lower()
    if not text or len(text) > _MAX_CHARS:
        return False
    return bool(_THANKS.search(text)) and not _NOT_JUST_THANKS.search(text)


def should_ask(store, secret: str, session_id: str, message: str) -> bool:
    """True for a thanks in a chat that has not given its feedback yet.

    The chat must never fail because feedback did: any store error means "do not ask"."""
    if not is_thanks(message):
        return False
    try:
        return not store.has(hash_session(session_id, secret))
    except Exception:  # noqa: BLE001
        return False
