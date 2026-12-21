"""Recommend NTI tracks from the current Qdrant index.

The visitor profile is extracted and checked with the shared profile helpers. Track names,
registration status and source links come from indexed NTI records; this tool does not use the
packaged program or track catalogs as a source of current facts.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal, Protocol, TypedDict

from app.chat import copy
from app.chat.llm_support import LLMError
from app.chat.profile import extract_profile, missing_for_recommendation
from app.config import ALLOWED_SOURCE_DOMAIN, CONTACT_URL
from app.contract import ChatRequest, ChatResponse, Citation, LLMClient, Message, Profile
from app.privacy.scrub import scrub
from app.retrieval.normalize import normalize
from app.urls import host_allowed

MAX_ASKS = 2
MAX_ROWS = 3
SEMANTIC_TOP_K = 100
MIN_RELEVANCE = float(os.environ.get("PERSONALIZATION_MIN_SCORE", "0.45"))

_FIELD_QUERY = {
    "engineering": "engineering",
    "computer_science": "computer science software",
    "science": "science",
    "commerce": "business",
}

_COPY = {
    "unavailable": {
        "ar": "مش قادر أوصل لبيانات البرامج الحالية دلوقتي، فمش هقدر أأكد حالة التقديم. راجعي المصادر الرسمية: {url}",
        "en": "I can't access the current program index right now, so I can't verify application status. Check NTI's official sources: {url}",
    },
    "no_match": {
        "ar": "ملقتش تراكات مناسبة في نتائج الفهرس الحالية. ده مش تأكيد إن مفيش تقديم؛ راجعي المصادر الرسمية أو تواصلي مع المعهد: {url}",
        "en": "I couldn't find suitable tracks in the current index. That doesn't confirm that applications are closed; check NTI's official sources or contact the institute: {url}",
    },
    "recommendations": {
        "ar": "دي تراكات قريبة من بياناتك في صفحات المعهد المفهرسة:",
        "en": "These tracks are relevant to your details in the indexed NTI pages:",
    },
    "open": {"ar": "التسجيل ظاهر كمفتوح", "en": "registration is listed as open"},
    "unknown": {
        "ar": "حالة التسجيل غير مؤكدة في البيانات الحالية",
        "en": "registration status is not confirmed in the current data",
    },
    "closed": {"ar": "التسجيل ظاهر كمغلق", "en": "registration is listed as closed"},
    "eligibility": {
        "ar": "راجعي شروط كل صفحة قبل التقديم؛ الترشيح لا يؤكد الأهلية أو القبول.",
        "en": "Check each page's conditions before applying; a recommendation does not confirm eligibility or admission.",
    },
    "incomplete": {
        "ar": "ملاحظة: بياناتك لسه ناقصة، فراجعي الشروط بنفسك قبل التقديم.",
        "en": "Note: your profile is incomplete, so check the conditions yourself before applying.",
    },
    "snapshot": {"ar": "آخر تحديث للمصدر: {date}", "en": "Source last indexed: {date}"},
}


@dataclass(frozen=True)
class RecommendationCandidate:
    """A track candidate assembled only from a retrieved Qdrant payload."""

    id: str
    name: str
    initiative: str
    url: str
    status: Literal["open", "closed", "unknown"]
    score: float
    apply_url: str | None = None
    scraped_at: str | None = None


class CandidateRanker(Protocol):
    def candidates(self, profile: Profile, message: str) -> list[RecommendationCandidate]: ...


class CallableLLMClient:
    """`LLMClient` over the project's chat callable, which returns plain text."""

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
        except Exception as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        if json_schema is None:
            return raw
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE).strip()
        start, end = text.find("{"), text.rfind("}")
        return text[start : end + 1] if 0 <= start < end else text


def build_query(profile: Profile, message: str) -> str:
    """Embed the visitor's goal and interests, falling back to their field or message."""
    field = _FIELD_QUERY.get(profile.field_of_study or "")
    wanted = " ".join(
        part.strip()
        for part in (profile.goal or "", *profile.interests, *profile.skills, field or "")
        if part.strip()
    )
    if wanted:
        return wanted
    return message.strip()


def candidates_from_hits(
    hits: Sequence[dict], *, allowed_domain: str = ALLOWED_SOURCE_DOMAIN
) -> list[RecommendationCandidate]:
    """Deduplicate track chunks and retain status from the newest indexed track records."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for hit in hits:
        if hit.get("record_type") != "track":
            continue
        name = str(hit.get("track_name") or "").strip()
        initiative = str(hit.get("initiative") or hit.get("initiative_id") or "").strip()
        if not name or not initiative:
            continue
        identity = hit.get("track_code") or normalize(name)
        key = f"{hit.get('initiative_id') or initiative}|{identity}"
        grouped[key].append(hit)

    candidates: list[RecommendationCandidate] = []
    for key, records in grouped.items():
        latest_date = max((str(hit.get("scraped_at") or "") for hit in records), default="")
        latest = [hit for hit in records if str(hit.get("scraped_at") or "") == latest_date]
        latest_statuses = {
            hit.get("registration_status")
            or (hit.get("metadata") or {}).get("registration_status")
            for hit in latest
        }
        latest_status = next(iter(latest_statuses), None)
        status = (
            latest_status
            if len(latest_statuses) == 1 and latest_status in {"open", "closed", "unknown"}
            else "unknown"
        )
        best_hit = max(records, key=lambda hit: float(hit.get("score") or 0.0))
        current_hit = max(latest, key=lambda hit: float(hit.get("score") or 0.0))

        def official_url(hit: dict, *fields: str) -> str | None:
            for field in fields:
                url = hit.get(field)
                if isinstance(url, str) and host_allowed(url, allowed_domain):
                    return url
            return None

        source_url = (
            official_url(current_hit, "source_page_url", "recommendation_url", "page_url", "url", "source_url")
            or official_url(best_hit, "source_page_url", "recommendation_url", "page_url", "url", "source_url")
        )
        if source_url is None:
            continue
        apply_url = official_url(current_hit, "apply_url") or official_url(best_hit, "apply_url")
        candidates.append(
            RecommendationCandidate(
                id=key,
                name=str(current_hit.get("track_name") or best_hit.get("track_name")).strip(),
                initiative=str(current_hit.get("initiative") or best_hit.get("initiative") or "").strip(),
                url=source_url,
                status=status,
                score=max(float(hit.get("score") or 0.0) for hit in records),
                apply_url=apply_url,
                scraped_at=latest_date or None,
            )
        )
    return sorted(candidates, key=lambda candidate: (-candidate.score, candidate.name.casefold()))


class QdrantCandidateRanker:
    """Retrieves track records directly; no catalog is used to define candidate availability."""

    def __init__(
        self,
        get_embedder: Callable[[], Any],
        get_store: Callable[[], Any],
        top_k: int = SEMANTIC_TOP_K,
    ) -> None:
        self._get_embedder = get_embedder
        self._get_store = get_store
        self._top_k = top_k

    def candidates(self, profile: Profile, message: str) -> list[RecommendationCandidate]:
        query = build_query(profile, message)
        if not query:
            return []
        audience = (
            "students" if profile.qualification == "undergraduate"
            else "graduates" if profile.qualification in {"bachelor", "master", "phd"}
            else None
        )
        vector = self._get_embedder().embed_query(query)
        hits = self._get_store().search(
            vector, top_k=self._top_k, record_type="track", audience=audience
        )
        return candidates_from_hits(hits)


class RecommendationProgress(TypedDict):
    """What the recommendation keeps between turns in graph state."""

    profile: dict
    asks: int


class PersonalizationService:
    def __init__(
        self,
        llm: LLMClient,
        *,
        ranker: CandidateRanker | None,
        contact_url: str = CONTACT_URL,
        max_asks: int = MAX_ASKS,
    ) -> None:
        self._llm = llm
        self._ranker = ranker
        self._contact_url = contact_url
        self._max_asks = max_asks

    def handle(self, request: ChatRequest) -> ChatResponse:
        """One turn with no conversation state."""
        return self.run(request, None)[0]

    def run(
        self, request: ChatRequest, held: RecommendationProgress | None
    ) -> tuple[ChatResponse, RecommendationProgress]:
        """Merge the user's profile, ask for essential details, then retrieve current candidates."""
        profile = Profile.model_validate(held["profile"]) if held else Profile()
        asks = held["asks"] if held else 0
        profile = extract_profile(request.message, profile, self._llm)
        # Ask only for profile details; availability and eligibility are read from indexed sources.
        gaps = missing_for_recommendation(profile, [], date.today())

        if gaps.required and asks < self._max_asks:
            text = (
                copy.ask_first(request.lang, gaps.required, gaps.optional)
                if asks == 0
                else copy.ask_again(request.lang, gaps.required)
            )
            response = self._reply(
                text, reply_kind="clarify", profile_missing=list(gaps.required)
            )
            return response, {"profile": profile.model_dump(mode="json"), "asks": asks + 1}

        response = self._recommend(request, profile, incomplete=bool(gaps.required))
        return response, {"profile": profile.model_dump(mode="json"), "asks": 0}

    def _recommend(
        self, request: ChatRequest, profile: Profile, *, incomplete: bool
    ) -> ChatResponse:
        if self._ranker is None:
            return self._unavailable(request.lang)
        candidates = self._ranker.candidates(profile, request.message)

        wanted = " ".join((profile.goal or "", *profile.interests, *profile.skills))
        if wanted.strip():
            wanted_words = normalize(wanted).split()
            candidates = [
                candidate
                for candidate in candidates
                if candidate.score >= MIN_RELEVANCE
                or any(word in normalize(candidate.name) for word in wanted_words if len(word) > 2)
            ]
        if not candidates:
            return self._reply(
                _COPY["no_match"][request.lang].format(url=self._contact_url),
                reply_kind="not_found",
            )

        selected = [
            candidate for candidate in candidates if candidate.status == "open"
        ] + [candidate for candidate in candidates if candidate.status == "unknown"]
        selected = selected[:MAX_ROWS]
        if not selected:
            selected = [candidate for candidate in candidates if candidate.status == "closed"][:MAX_ROWS]

        lines: list[str] = []
        citations: list[Citation] = []
        if selected and all(candidate.status == "closed" for candidate in selected):
            lines.append(
                "التراكات الأقرب لبياناتك، لكن التسجيل ظاهر كمغلق:"
                if request.lang == "ar"
                else "The closest tracks to your details, but registration is listed as closed:"
            )
        else:
            lines.append(_COPY["recommendations"][request.lang])
        for candidate in selected:
            status = _COPY[candidate.status][request.lang]
            line = f"- [{candidate.name}]({candidate.url}) — {candidate.initiative}; {status}"
            snapshot = _snapshot_date(candidate.scraped_at)
            if snapshot:
                line += f" ({_COPY['snapshot'][request.lang].format(date=snapshot)})"
            lines.append(line)
            citations.append(Citation(title=candidate.name, url=candidate.url))
            if candidate.status == "open" and candidate.apply_url:
                citations.append(Citation(title=f"Apply: {candidate.name}", url=candidate.apply_url))

        answer = "\n".join([*lines, "", _COPY["eligibility"][request.lang]])
        if incomplete:
            answer += "\n" + _COPY["incomplete"][request.lang]
        return self._reply(
            answer,
            reply_kind="answer",
            citations=_unique_citations(citations),
        )

    def _unavailable(self, lang: str) -> ChatResponse:
        return self._reply(
            _COPY["unavailable"][lang].format(url=self._contact_url),
            reply_kind="partial",
            citations=[Citation(title="NTI", url=self._contact_url)],
        )

    @staticmethod
    def _reply(
        answer: str,
        *,
        reply_kind: str,
        citations: list[Citation] | None = None,
        profile_missing: list[str] | None = None,
    ) -> ChatResponse:
        return ChatResponse(
            message_id=str(uuid.uuid4()),
            answer=answer,
            citations=citations or [],
            refused=False,
            profile_missing=profile_missing or [],
            reply_kind=reply_kind,  # type: ignore[arg-type]
        )


def _snapshot_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except ValueError:
        return None


def _unique_citations(citations: Sequence[Citation]) -> list[Citation]:
    seen: set[str] = set()
    result: list[Citation] = []
    for citation in citations:
        if citation.url not in seen:
            seen.add(citation.url)
            result.append(citation)
    return result


def build_personalization_service(pipeline: Any) -> PersonalizationService:
    """Wire profile extraction to the pipeline's existing Qdrant and embedding providers."""
    pipeline_llm = getattr(pipeline, "llm", None)
    if pipeline_llm is None:
        def unavailable_llm(_messages: list[dict]) -> str:
            raise LLMError("LLM is unavailable")

        pipeline_llm = unavailable_llm
    client = CallableLLMClient(pipeline_llm)

    ranker: QdrantCandidateRanker | None = None
    inner = getattr(getattr(pipeline, "retriever", None), "retriever", None)
    if inner is not None and hasattr(inner, "get_embedder") and hasattr(inner, "get_vector_store"):
        ranker = QdrantCandidateRanker(inner.get_embedder, inner.get_vector_store)
    return PersonalizationService(client, ranker=ranker, contact_url=CONTACT_URL)


__all__ = [
    "CallableLLMClient",
    "CandidateRanker",
    "PersonalizationService",
    "QdrantCandidateRanker",
    "RecommendationCandidate",
    "RecommendationProgress",
    "build_personalization_service",
    "build_query",
    "candidates_from_hits",
]
