"""The pure parts of a complaint (C2): which program it is about, whether the problem is enough, and
the checks every model draft must pass before the visitor sees it.

The model words the email; code decides what may stand in it. A draft that fails a check, is not the
JSON asked for, or never arrives is replaced by the fixed template of `copy`."""

import json
import re
from collections.abc import Sequence

from app.chat.intent import find_program
from app.chat.prompts import MAX_COMPLAINT_BODY, MAX_COMPLAINT_SUBJECT
from app.chat.track_list import PROGRAM_BY_TOPIC, track_program
from app.contract import Program
from app.retrieval.normalize import latin_digits

MIN_PROBLEM_WORDS = 4  # a problem of fewer words is asked for again
MAX_ASKS = 2  # questions the bot asks before it drafts with what it has

_DIGITS = re.compile(r"[0-9٠-٩۰-۹]+")
# A scheme, "www.", or a site name ending in a common top-level domain (nti.sci.eg, example.com).
_URL = re.compile(
    r"https?[:/]|www\.|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|eg|gov|edu|io|info|co)\b",
    re.IGNORECASE,
)


def problem_is_enough(problem: str) -> bool:
    return len(problem.split()) >= MIN_PROBLEM_WORDS


def program_named(message: str, programs: Sequence[Program]) -> Program | None:
    """The catalog program the message names, resolved via the Shared Program Resolver."""
    from app.catalog.program_resolver import resolve_program as shared_resolve_program

    res = shared_resolve_program(message)
    if res.status == "resolved" and res.program_id:
        matched = next((p for p in programs if p.id == res.program_id), None)
        if matched is not None:
            return matched
    elif res.status == "ambiguous":
        return None

    # Fallback for synthetic/test-fixture programs not present in programs.yaml
    program_id = track_program(message, programs)
    named = next((p for p in programs if p.id == program_id), None)
    return named or find_program(message, programs)


def program_of_topic(topic: str | None, programs: Sequence[Program]) -> Program | None:
    """The catalog program the session's topic/current_program stands for."""
    if topic is None:
        return None
    from app.catalog.program_resolver import resolve_program as shared_resolve_program

    res = shared_resolve_program(topic)
    if res.status == "resolved" and res.program_id:
        matched = next((p for p in programs if p.id == res.program_id), None)
        if matched is not None:
            return matched
    program_id = PROGRAM_BY_TOPIC.get(topic)
    if program_id is not None:
        return next((p for p in programs if p.id == program_id), None)
    return find_program(topic, programs)


def digit_runs(text: str) -> set[str]:
    """The runs of digits in the text, Arabic-Indic and Persian digits written as 0-9."""
    return set(_DIGITS.findall(latin_digits(text)))


def check_draft(raw: str, problem: str) -> tuple[tuple[str, str] | None, str | None]:
    """((subject, body), None) when the model's text passes every check, else (None, the name of the
    first check it failed): invalid_json, empty_subject, empty_body, too_long, url, email, digits,
    brackets. `problem` is what the model was given (already scrubbed): a digit the visitor did
    not write is a digit the model made up."""
    try:
        data = json.loads(raw)
        subject, body = data["subject"], data["body"]
    except (TypeError, ValueError, KeyError, RecursionError):
        return None, "invalid_json"
    if not isinstance(subject, str) or not isinstance(body, str):
        return None, "invalid_json"
    subject, body = subject.strip(), body.strip()
    if not subject:
        return None, "empty_subject"
    if not body:
        return None, "empty_body"
    if len(subject) > MAX_COMPLAINT_SUBJECT or len(body) > MAX_COMPLAINT_BODY:
        return None, "too_long"
    text = f"{subject}\n{body}"
    if _URL.search(text):
        return None, "url"
    if "@" in text:
        return None, "email"
    if not digit_runs(text) <= digit_runs(problem):
        return None, "digits"
    if "[" in text or "]" in text:
        return None, "brackets"
    return (subject, body), None
