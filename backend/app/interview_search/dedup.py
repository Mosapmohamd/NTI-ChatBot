"""Deduplication preserving all independent source attributions.

Deduplicates across:
- Multiple live queries.
- Repeated posts referencing the same URL.
- Previously stored historical records.
- Lightly rephrased versions of the same question (high token-overlap threshold so
  distinct questions on the same topic are NEVER merged).
"""

from __future__ import annotations

import re

from app.interview_search.models import (
    EvidenceLevel,
    InterviewQuestionResult,
    SourceAttribution,
    VerificationStatus,
)
from app.interview_search.url_utils import normalize_url

_EVIDENCE_STRENGTH: dict[EvidenceLevel, int] = {
    "exact_program_evidence": 4,
    "program_related_evidence": 3,
    "nti_related_evidence": 2,
    "general_practice_question": 1,
}

_VERIFICATION_STRENGTH: dict[VerificationStatus, int] = {
    "verified": 4,
    "partially_verified": 3,
    "snippet_only": 2,
    "unverified": 1,
    "rejected": 0,
}

_STOP_WORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "of", "to",
        "for", "and", "or", "with", "that", "this", "it", "be", "can", "you", "me",
        "my", "your", "please", "briefly", "about",
    }
)


def _content_tokens(normalized_question: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-zA-Z0-9\u0600-\u06FF]+", normalized_question.lower())
        if len(tok) > 1 and tok not in _STOP_WORDS
    }


def is_duplicate_question(q1_norm: str, q2_norm: str, *, jaccard_threshold: float = 0.82) -> bool:
    """Return True if two normalized questions are exact or near-identical rephrasings.

    Uses a strict Jaccard threshold (>= 0.82) so distinct questions that merely share
    a topic (e.g., "What is overfitting?" vs "How do you prevent overfitting?") are NOT merged.
    """
    if not q1_norm or not q2_norm:
        return False
    if q1_norm == q2_norm:
        return True
    t1 = _content_tokens(q1_norm)
    t2 = _content_tokens(q2_norm)
    if not t1 or not t2 or len(t1) < 3 or len(t2) < 3:
        return False
    intersection = len(t1 & t2)
    union = len(t1 | t2)
    if union == 0:
        return False
    return (intersection / union) >= jaccard_threshold


def _merge_sources(
    primary: SourceAttribution,
    others: list[SourceAttribution],
) -> tuple[SourceAttribution, list[SourceAttribution]]:
    """Keep the strongest source as primary and preserve all unique independent sources."""
    all_sources = [primary, *others]
    by_norm_url: dict[str, SourceAttribution] = {}
    for src in all_sources:
        norm = normalize_url(src.url)
        existing = by_norm_url.get(norm)
        if existing is None:
            by_norm_url[norm] = src
        else:
            # Prefer verified/page-verified source over weaker snippet for the SAME URL.
            existing_rank = (
                int(existing.page_verified),
                _VERIFICATION_STRENGTH.get(existing.verification_status, 0),
                len(existing.evidence_excerpt or ""),
            )
            new_rank = (
                int(src.page_verified),
                _VERIFICATION_STRENGTH.get(src.verification_status, 0),
                len(src.evidence_excerpt or ""),
            )
            if new_rank > existing_rank:
                by_norm_url[norm] = src

    ordered = sorted(
        by_norm_url.values(),
        key=lambda s: (
            int(s.page_verified),
            _VERIFICATION_STRENGTH.get(s.verification_status, 0),
            bool(s.published_at),
        ),
        reverse=True,
    )
    return ordered[0], ordered[1:]


def _item_strength(item: InterviewQuestionResult) -> tuple[int, int, int, int]:
    return (
        _EVIDENCE_STRENGTH.get(item.evidence_level, 0),
        int(item.source.page_verified),
        _VERIFICATION_STRENGTH.get(item.verification_status, 0),
        int(bool(item.track_name)),
    )


def deduplicate_results(
    items: list[InterviewQuestionResult],
    *,
    jaccard_threshold: float = 0.82,
) -> list[InterviewQuestionResult]:
    """Deduplicate questions while preserving all unique independent source references."""
    clusters: list[InterviewQuestionResult] = []

    for item in items:
        matched_idx: int | None = None
        for idx, existing in enumerate(clusters):
            if existing.evidence_level == "general_practice_question" or item.evidence_level == "general_practice_question":
                continue
            if is_duplicate_question(
                existing.normalized_question,
                item.normalized_question,
                jaccard_threshold=jaccard_threshold,
            ):
                matched_idx = idx
                break

        if matched_idx is None:
            clusters.append(item)
            continue

        existing = clusters[matched_idx]
        # Preserve strongest evidence record as the base.
        winner, loser = (item, existing) if _item_strength(item) > _item_strength(existing) else (existing, item)
        primary_src, additional_srcs = _merge_sources(
            winner.source,
            [*winner.additional_sources, loser.source, *loser.additional_sources],
        )

        # Keep earliest first_seen_at, latest last_verified_at, and preserve published_at if known.
        earliest_seen = min(filter(None, (winner.first_seen_at, loser.first_seen_at)))
        latest_verified = max(filter(None, (winner.last_verified_at, loser.last_verified_at)))
        published = winner.published_at or loser.published_at
        # If either record was already historical (is_new=False), the merged item is NOT brand-new.
        is_new = winner.is_new and loser.is_new

        clusters[matched_idx] = winner.model_copy(
            update={
                "source": primary_src,
                "additional_sources": additional_srcs,
                "first_seen_at": earliest_seen,
                "last_verified_at": latest_verified,
                "published_at": published,
                "is_new": is_new,
                "track_name": winner.track_name or loser.track_name,
            }
        )

    return clusters
