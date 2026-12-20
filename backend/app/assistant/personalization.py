"""The ``personalization`` tool: recommend NTI programs and tracks to a visitor.

Who decides what (the same rule the rest of the project follows):

* the visitor's answers are read into a ``Profile`` (``app.chat.profile``: the model proposes, the
  code checks the evidence);
* **eligibility** comes only from the rules over the reviewed catalog (``app.catalog.rules``): a track
  is offered only if its program is open today, its registration is not closed and the visitor is not
  known to be ineligible. A missing answer never excludes anything;
* **relevance** (what fits what the visitor wants) comes from the vector database: the visitor's
  interests and goal are embedded and compared with the track chunks, and the best score of each
  track ranks it. If Qdrant or the embedder is unavailable the ranking falls back to the catalog's
  words and the dialog still works;
* the **model** only picks at most 3 of the best candidates and words a reason
  (``app.chat.track_picks``), which the code checks. Names, links and conditions in the reply are
  written by the code.

The dialog is stateless for this integration: each request is analyzed on its own, so no profile or
session history is retained. Session memory can be added later.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Callable, Sequence
from datetime import date
from typing import Any, Protocol

from app.catalog.rules import evaluate_eligibility, is_open, recommend
from app.chat import copy
from app.chat.intent import asks_for_recommendation, program_topic
from app.chat.llm_support import LLMError
from app.chat.profile import extract_profile, missing_for_recommendation
from app.chat.track_list import (
    MAX_CANDIDATES,
    MIN_PICK_CANDIDATES,
    PROGRAM_BY_TOPIC,
    match_count,
    matched_words,
    profile_keyword,
    profile_words,
)
from app.chat.track_picks import PicksRejected, pick_tracks
from app.config import CONTACT_URL
from app.contract import (
    ChatRequest,
    ChatResponse,
    Citation,
    LLMClient,
    Message,
    Profile,
    Program,
    Track,
)
from app.privacy.scrub import scrub
from app.retrieval.normalize import normalize

MAX_ASKS = 2  # the first ask lists what is missing, the second repeats only the required fields
MAX_ROWS = 3  # tracks in one reply (the model may pick at most this many)
MAX_EXTRA_PROGRAMS = 2  # programs without tracks in the catalog that match what the visitor said
SEMANTIC_TOP_K = 100  # chunks fetched from Qdrant to rank the tracks

# Ranking: the best dense score of a track's chunks (about 0.3-0.8 for BGE-M3) plus small tie-breakers.
# A track counts as relevant to what the visitor said when its best dense score reaches this (or one
# of the visitor's words is a word of its name or categories). Tune it against the real index: BGE-M3
# scores of related text are usually well above those of unrelated text.
MIN_RELEVANCE = float(os.environ.get("PERSONALIZATION_MIN_SCORE", "0.45"))
MAX_CLOSED_MENTIONS = 3  # closed tracks that fit, named when nothing open does

LEXICAL_WEIGHT = 0.05  # per word of the visitor that is a word of the track's name or categories
OPEN_BONUS = 0.02  # a track the page says is open ranks above one whose status is unknown

_RESET = re.compile(r"(?<!\w)(?:ابدا من جديد|من الاول|start over|reset)(?!\w)")
_QUESTION_WORDS = frozenset(
    normalize(w)
    for w in (
        "ايه إيه ازاي إزاي فين امتى إمتى مين هل كام ليه ما ماذا كيف متى أين لماذا "
        "what how where when who why which is are can does do"
    ).split()
)

_FIELD_QUERY = {
    "engineering": "engineering",
    "computer_science": "computer science software",
    "science": "science",
    "commerce": "business",
}

_COPY = {
    "reset": {
        "ar": "تمام، بدأنا من جديد. قولّي إنت طالب ولا خريج، وبتدرس إيه، وإيه اللي مهتم بيه؟",
        "en": "Okay, let's start over. Tell me if you are a student or a graduate, what you study and what you are interested in.",
    },
    "none_open": {
        "ar": "مفيش تراك مفتوح للتقديم دلوقتي يطابق اللي قلته.",
        "en": "No track that is open for applications right now matches what you said.",
    },
    "closed_fit": {
        "ar": "فيه تراكات بتناسب اهتمامك بس التسجيل فيها مقفول حالياً (تابع الصفحة لو اتفتح تاني):",
        "en": "These tracks fit your interest but their registration is closed for now (check the page in case it reopens):",
    },
    "extras": {
        "ar": "وفيه كمان برامج مفتوحة ممكن تناسب اللي قلته:",
        "en": "Other open programs that may fit what you said:",
    },
}


class TrackRanker(Protocol):
    """Scores tracks by how well they fit what the visitor said. A higher score fits better; a track
    that is not in the result has no semantic signal."""

    def scores(self, profile: Profile, message: str, tracks: Sequence[Track]) -> dict[str, float]: ...


# --- the LLM: the project's chat callables behind the `LLMClient.complete` interface ---------------

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _json_text(raw: str) -> str:
    """The JSON object inside a model reply: without code fences or text around it."""
    text = _FENCE.sub("", raw.strip()).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


class CallableLLMClient:
    """`LLMClient` over the callables of ``app.chat.llm`` (``llm(messages: list[dict]) -> str``).

    The callables have no structured output, so a schema is added to the system prompt and the reply
    is cleaned to the bare JSON object. Anything the call raises becomes an ``LLMError``, which is
    what ``extract_profile`` and ``pick_tracks`` know how to survive. What goes to the model is
    scrubbed of emails, national IDs and phone numbers."""

    def __init__(self, llm: Callable[[list[dict]], str], *, scrub_text: bool = True) -> None:
        self._llm = llm
        self._scrub = scrub if scrub_text else (lambda text: text)

    def complete(
        self, system: str, messages: list[Message], json_schema: dict | None = None
    ) -> str:
        if json_schema is not None:
            system = (
                f"{system}\n\nReply with ONLY one JSON object (no code fences, no other text) "
                f"that matches this JSON schema:\n{json.dumps(json_schema, ensure_ascii=False)}"
            )
        wire = [{"role": "system", "content": system}]
        wire += [{"role": m.role, "content": self._scrub(m.content)} for m in messages]
        try:
            raw = self._llm(wire)
        except Exception as exc:  # network, timeout, HTTP error: never crash the chat
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        return _json_text(raw) if json_schema is not None else raw


# --- semantic ranking over Qdrant ------------------------------------------------------------------


def build_query(profile: Profile, message: str) -> str:
    """What the visitor wants, as one text to embed: the goal, interests and skills. Only when they
    said none of these is the field of study (or, last, the message itself) used."""
    wanted = " ".join(
        part.strip() for part in (profile.goal or "", *profile.interests, *profile.skills) if part.strip()
    )
    if wanted:
        return wanted
    field = _FIELD_QUERY.get(profile.field_of_study or "")
    return field or message.strip()


class QdrantTrackRanker:
    """Ranks catalog tracks by the best dense score of their chunks in the vector store.

    ``get_embedder`` and ``get_store`` are providers, called on first use, so building the service
    never loads the embedding model. A hit is matched to a catalog track by its ``track_name`` (and
    narrowed to its program when the hit's initiative names one) or by ``track_code``."""

    def __init__(
        self,
        get_embedder: Callable[[], Any],
        get_store: Callable[[], Any],
        top_k: int = SEMANTIC_TOP_K,
    ) -> None:
        self._get_embedder = get_embedder
        self._get_store = get_store
        self._top_k = top_k

    def scores(self, profile: Profile, message: str, tracks: Sequence[Track]) -> dict[str, float]:
        query = build_query(profile, message)
        if not query or not tracks:
            return {}
        vector = self._get_embedder().embed_query(query)
        hits = self._get_store().search(vector, top_k=self._top_k)
        return scores_from_hits(hits, tracks)


def scores_from_hits(hits: Sequence[dict], tracks: Sequence[Track]) -> dict[str, float]:
    """The best score per track id among the hits that belong to one of `tracks`."""
    by_name: dict[str, list[Track]] = {}
    by_code: dict[str, list[Track]] = {}
    for track in tracks:
        by_name.setdefault(normalize(track.name), []).append(track)
        if track.code:
            by_code.setdefault(normalize(track.code), []).append(track)

    best: dict[str, float] = {}
    for hit in hits:
        score = float(hit.get("score") or 0.0)
        name, code = hit.get("track_name"), hit.get("track_code")
        matches = (by_code.get(normalize(str(code))) if code else None) or (
            by_name.get(normalize(str(name))) if name else None
        )
        if not matches:
            continue
        program = PROGRAM_BY_TOPIC.get(
            program_topic(str(hit.get("initiative") or hit.get("title") or "")) or ""
        )
        if program is not None:
            matches = [t for t in matches if t.program == program] or matches
        for track in matches:
            if score > best.get(track.id, 0.0):
                best[track.id] = score
    return best


# --- the service -------------------------------------------------------------------------------


def _looks_like_question(message: str) -> bool:
    if "?" in message or "؟" in message:
        return True
    words = normalize(message).split()
    return bool(words) and (words[0] in _QUESTION_WORDS or len(words) > 25)


class PersonalizationService:
    def __init__(
        self,
        llm: LLMClient,
        *,
        programs: Sequence[Program],
        tracks: Sequence[Track],
        ranker: TrackRanker | None = None,
        today: Callable[[], date] = date.today,
        contact_url: str = CONTACT_URL,
        max_asks: int = MAX_ASKS,
    ) -> None:
        self._llm = llm
        self._programs = list(programs)
        self._tracks = list(tracks)
        self._by_id = {program.id: program for program in self._programs}
        self._ranker = ranker
        self._today = today
        self._contact_url = contact_url
        self._max_asks = max_asks

    # ---- routing ----

    def wants(self, request: ChatRequest) -> bool:
        """True when this message clearly asks for a recommendation."""
        return asks_for_recommendation(request.message)

    # ---- the dialog ----

    def handle(self, request: ChatRequest) -> ChatResponse:
        lang = request.lang
        if _RESET.search(normalize(request.message)):
            return self._reply(_COPY["reset"][lang], reply_kind="chat")

        profile = extract_profile(request.message, Profile(), self._llm)
        today = self._today()
        gaps = missing_for_recommendation(profile, self._programs, today)

        if gaps.required:
            return self._reply(
                copy.ask_first(lang, gaps.required, gaps.optional),
                reply_kind="clarify",
                profile_missing=list(gaps.required),
            )

        return self._recommend(request, profile, today, incomplete=bool(gaps.required))

    # ---- the recommendation ----

    def _not_ineligible_tracks(self, profile: Profile, today: date) -> list[Track]:
        """The reviewed tracks of programs the visitor is not known to be ineligible for (a missing
        answer never excludes), open or not."""
        return [
            track
            for track in self._tracks
            if track.program in self._by_id
            and evaluate_eligibility(profile, self._by_id[track.program], today).status
            != "not_eligible"
        ]

    def _is_open_track(self, track: Track, today: date) -> bool:
        return track.registration != "closed" and is_open(self._by_id[track.program], today)

    def _semantic_scores(
        self, profile: Profile, message: str, tracks: Sequence[Track]
    ) -> dict[str, float]:
        if self._ranker is None or not tracks:
            return {}
        try:
            return self._ranker.scores(profile, message, tracks)
        except Exception as exc:  # Qdrant or the embedder is down: rank by the catalog's words
            print(f"[Personalization] semantic ranking unavailable: {type(exc).__name__}: {exc}", flush=True)
            return {}

    def _rank(
        self, tracks: Sequence[Track], profile: Profile, scores: dict[str, float], keyword: str | None
    ) -> list[Track]:
        order = {program.id: index for index, program in enumerate(self._programs)}

        def total(track: Track) -> float:
            return (
                scores.get(track.id, 0.0)
                + LEXICAL_WEIGHT * match_count(track, profile, keyword)
                + (OPEN_BONUS if track.registration == "open" else 0.0)
            )

        return sorted(tracks, key=lambda t: (-total(t), order[t.program], t.name.casefold()))

    def _extra_programs(self, profile: Profile, today: date) -> list[Program]:
        """Open programs that have no track in the catalog and match something the visitor said."""
        with_tracks = {track.program for track in self._tracks}
        pool = [p for p in self._programs if p.id not in with_tracks]
        picked: list[Program] = []
        for rec in recommend(profile, pool, today, limit=len(pool)):
            if any(reason.startswith(("interest:", "skill:")) for reason in rec.reasons):
                picked.append(self._by_id[rec.program_id])
        return picked[:MAX_EXTRA_PROGRAMS]

    def _rows(
        self,
        request: ChatRequest,
        profile: Profile,
        candidates: Sequence[Track],
        keyword: str | None,
    ) -> list[tuple[Track, str]]:
        """At most MAX_ROWS (track, reason): the model's checked pick, else the code's own."""
        lang = request.lang
        if len(candidates) >= MIN_PICK_CANDIDATES:
            try:
                return pick_tracks(
                    self._llm, lang, request.message, profile, candidates, self._by_id
                )
            except PicksRejected as exc:
                print(f"[Personalization] pick rejected, using the ranked list: {exc}", flush=True)
        return [
            (track, copy.fallback_reason(lang, matched_words(track, profile, keyword), track))
            for track in candidates[:MAX_ROWS]
        ]

    def _recommend(
        self, request: ChatRequest, profile: Profile, today: date, *, incomplete: bool
    ) -> ChatResponse:
        lang = request.lang
        keyword = profile_keyword(profile)
        pool = self._not_ineligible_tracks(profile, today)
        scores = self._semantic_scores(profile, request.message, pool)
        # What the visitor wants (interests, goal, skills). The field of study says who they are, not
        # what they want, so its words never make a track relevant ("engineer" is in many names).
        wanted = profile.model_copy(update={"field_of_study": None})
        said_something = bool(profile_words(wanted))

        def relevant(track: Track) -> bool:
            # Nothing said about what they want: nothing to be relevant to, every track may be offered.
            return (
                not said_something
                or scores.get(track.id, 0.0) >= MIN_RELEVANCE
                or match_count(track, wanted, keyword) > 0
            )

        open_tracks = [t for t in pool if self._is_open_track(t, today) and relevant(t)]
        closed_fit = (
            [t for t in pool if not self._is_open_track(t, today) and relevant(t)]
            if said_something
            else []
        )
        candidates = self._rank(open_tracks, profile, scores, keyword)[:MAX_CANDIDATES]
        extras = self._extra_programs(profile, today)

        parts: list[str] = []
        cards: list[Program] = []
        citations: list[Citation] = []
        if candidates:
            rows = self._rows(request, profile, candidates, keyword)
            statuses = [
                (self._by_id[t.program], evaluate_eligibility(profile, self._by_id[t.program], today))
                for t, _ in rows
            ]
            listed = [(track, self._by_id[track.program], reason) for track, reason in rows]
            parts.append(copy.track_recommendation(lang, listed, statuses, incomplete=incomplete))
            cards += [program for program, _ in statuses]
            citations += [Citation(title=t.name, url=t.url) for t, _ in rows]
        elif said_something and not extras:
            parts.append(_COPY["none_open"][lang])
        if extras:
            parts.append(f"{_COPY['extras'][lang]}\n{copy.list_lines(lang, extras)}")
            cards += extras
        if closed_fit and not candidates:
            ranked_closed = self._rank(closed_fit, profile, scores, keyword)[:MAX_CLOSED_MENTIONS]
            lines = "\n".join(
                f"- [{t.name}]({t.url}) — {copy.program_name(lang, self._by_id[t.program])}"
                for t in ranked_closed
            )
            parts.append(f"{_COPY['closed_fit'][lang]}\n{lines}")
            citations += [Citation(title=t.name, url=t.url) for t in ranked_closed]

        if not parts or (not candidates and not extras and not closed_fit):
            return self._reply(
                copy.no_match(lang, self._contact_url), reply_kind="not_found", refused=True
            )

        unique_cards = list({program.id: program for program in cards}.values())
        return self._reply(
            "\n\n".join(parts),
            reply_kind="answer" if (candidates or extras) else "not_found",
            cards=unique_cards,
            citations=citations,
        )

    # ---- helpers ----

    @staticmethod
    def _reply(
        answer: str,
        *,
        reply_kind: str,
        refused: bool = False,
        cards: list[Program] | None = None,
        citations: list[Citation] | None = None,
        profile_missing: list[str] | None = None,
    ) -> ChatResponse:
        return ChatResponse(
            message_id=str(uuid.uuid4()),
            answer=answer,
            citations=citations or [],
            refused=refused,
            cards=cards or [],
            profile_missing=profile_missing or [],
            reply_kind=reply_kind,  # type: ignore[arg-type]
        )


# --- production wiring ---------------------------------------------------------------------------


def build_personalization_service(pipeline: Any) -> PersonalizationService:
    """The service over the production catalog, the pipeline's LLM and its Qdrant/BGE-M3 handles.

    The embedder and the vector store are taken from the pipeline's hybrid retriever when it has
    them (so BGE-M3 is loaded once); without them the ranking uses the catalog's words only."""
    from app.catalog.loader import load_programs
    from app.catalog.tracks import load_tracks

    programs = load_programs()
    tracks = load_tracks()
    pipeline_llm = getattr(pipeline, "llm", None)
    if pipeline_llm is None:
        def unavailable_llm(_messages: list[dict]) -> str:
            raise LLMError("LLM is unavailable")

        pipeline_llm = unavailable_llm
    client = CallableLLMClient(pipeline_llm)

    ranker: QdrantTrackRanker | None = None
    inner = getattr(getattr(pipeline, "retriever", None), "retriever", None)
    if inner is not None and hasattr(inner, "get_embedder") and hasattr(inner, "get_vector_store"):
        ranker = QdrantTrackRanker(inner.get_embedder, inner.get_vector_store)
    return PersonalizationService(
        client,
        programs=programs,
        tracks=tracks,
        ranker=ranker,
        contact_url=CONTACT_URL,
    )


__all__ = [
    "CallableLLMClient",
    "PersonalizationService",
    "QdrantTrackRanker",
    "TrackRanker",
    "build_personalization_service",
    "build_query",
    "scores_from_hits",
]