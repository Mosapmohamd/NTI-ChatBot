"""The model's pick of at most 3 tracks among the candidates the rules allow (quality-14).

The rules decide who may be offered what (`track_candidates`); the model only chooses among those
tracks and words a reason. Everything it returns is checked here. A failure of any kind is a reason
(a short text for the trace) and the caller gives the fixed quality-13 list: no retry."""

import json
import re
from collections.abc import Sequence

from app.chat import copy
from app.chat.llm_support import LLMError, traced_complete
from app.chat.prompts import (
    MAX_PICKS,
    MAX_REASON,
    build_track_picks_input,
    build_track_picks_system,
    track_picks_schema,
)
from app.contract import LLMClient, Message, Profile, Program, Track
from app.retrieval.normalize import normalize

# What a reason must never say: it would claim something about the visitor's eligibility.
BANNED_WORDS = (
    "eligible",
    "qualify",
    "accepted",
    "admission",
    "مؤهل",
    "تقدر تقدم",
    "هتتقبل",
    "مقبول",
)
_BANNED = tuple(dict.fromkeys(normalize(word) for word in BANNED_WORDS))
_URL = re.compile(r"(?i)https?:|www\.|://|\b[a-z0-9-]+\.(?:com|net|org|eg|edu|gov|io|html?)\b")


class PicksRejected(Exception):
    """The model's pick cannot be used; the message says why (for the trace)."""


def parse_picks(raw: str, candidates: Sequence[Track]) -> list[tuple[Track, str]]:
    """The picked (track, reason) pairs, in the model's order. Raises PicksRejected."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError, RecursionError) as exc:
        raise PicksRejected("invalid json") from exc
    items = data.get("picks") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise PicksRejected("bad shape: no picks list")
    if not items:
        raise PicksRejected("no pick")
    if len(items) > MAX_PICKS:
        raise PicksRejected(f"too many picks ({len(items)})")
    by_id = {track.id: track for track in candidates}
    chosen: list[tuple[Track, str]] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise PicksRejected("bad shape: a pick without an id")
        if not isinstance(item.get("reason"), str):
            raise PicksRejected("bad shape: a pick without a reason")
        track = by_id.get(item["id"])
        if track is None:
            raise PicksRejected(f"unknown id {item['id'][:60]!r}")
        if any(track is already for already, _ in chosen):
            raise PicksRejected(f"duplicate id {track.id}")
        chosen.append((track, _checked_reason(item["reason"], track)))
    return chosen


_EDGE = " \t\n.,;:!?()[]{}\"'«»“”‘’،؛؟"


def _words(text: str) -> set[str]:
    """The words of the text, lower case, without punctuation at their edges; a word with a hyphen
    or a slash in it also counts by its parts ("HCIA-5G" gives "hcia-5g", "hcia" and "5g")."""
    found: set[str] = set()
    for raw in text.split():
        word = raw.strip(_EDGE).casefold()
        if word:
            found.add(word)
            found.update(part for part in re.split(r"[-/]", word) if part)
    return found


def _digit_words(text: str) -> list[str]:
    return [
        word
        for word in (raw.strip(_EDGE).casefold() for raw in text.split())
        if any(char.isdigit() for char in word)
    ]


def _checked_reason(reason: str, track: Track) -> str:
    text = reason.strip()
    if not text:
        raise PicksRejected("empty reason")
    if len(text) > MAX_REASON:
        raise PicksRejected(f"reason too long ({len(text)} characters)")
    # A digit only inside a word the track itself has in its name or categories ("5G", "HCIA-5G"):
    # a number of hours, a price or a date is a fact the model could invent.
    own = _words(" ".join([track.name, *track.categories]))
    if any(word not in own for word in _digit_words(text)):
        raise PicksRejected("reason has a digit")
    if _URL.search(text):
        raise PicksRejected("reason has a url")
    normalized = normalize(text)
    for word in _BANNED:
        if word and word in normalized:
            raise PicksRejected(f"reason has a banned word ({word})")
    return text


def pick_tracks(
    llm: LLMClient,
    lang: str,
    message: str,
    profile: Profile,
    candidates: Sequence[Track],
    programs: dict[str, Program],
) -> list[tuple[Track, str]]:
    """One call to the model. Returns the checked picks; raises PicksRejected for any failure,
    including an LLMError (the fixed list is still a useful answer, so it is not "unavailable")."""
    lines = [
        (track.id, track.name, track.categories, copy.program_name(lang, programs[track.program]))
        for track in candidates
    ]
    try:
        raw = traced_complete(
            llm,
            build_track_picks_system(lang),
            [Message(role="user", content=build_track_picks_input(message, profile, lines))],
            track_picks_schema([track.id for track in candidates]),
            schema_name="track_picks",
        )
    except LLMError as exc:
        raise PicksRejected("llm error") from exc
    return parse_picks(raw, candidates)
