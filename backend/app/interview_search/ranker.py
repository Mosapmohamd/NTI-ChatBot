"""Ranking, freshness prioritization, and strict track-match partitioning.

Priority order:
1. Newly discovered, verified, exact-program + exact-track questions.
2. Previously stored, verified, exact-program + exact-track questions.
3. Program-related questions (with disclosed evidence limitations).
4. Program-level experiences without specified track (separate list).
5. Different-track experiences under same program (separate list — never mixed into exact matches).
6. NTI-related questions (separate list).
7. General practice questions (separate list).

Never ranks by publication date alone.
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.interview_search.models import EvidenceLevel, InterviewQuestionResult, VerificationStatus

_EVIDENCE_WEIGHT: dict[EvidenceLevel, float] = {
    "exact_program_evidence": 100.0,
    "program_related_evidence": 60.0,
    "nti_related_evidence": 30.0,
    "general_practice_question": 5.0,
}

_VERIFICATION_WEIGHT: dict[VerificationStatus, float] = {
    "verified": 25.0,
    "partially_verified": 15.0,
    "snippet_only": 8.0,
    "unverified": 2.0,
    "rejected": -100.0,
}


def _parse_iso_ts(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


def score_result(
    item: InterviewQuestionResult,
    *,
    requested_program: str | None = None,
    requested_track: str | None = None,
    requested_interview_type: str | None = None,
) -> float:
    score = _EVIDENCE_WEIGHT.get(item.evidence_level, 0.0)
    score += _VERIFICATION_WEIGHT.get(item.verification_status, 0.0)

    if item.source.page_verified:
        score += 12.0

    if requested_program and item.program_name and item.program_name.lower() == requested_program.lower():
        score += 15.0

    if item.track_match_status == "exact_track_match":
        score += 16.0
    elif requested_track and item.track_name and item.track_name.lower() == requested_track.lower():
        score += 14.0

    if requested_interview_type and item.interview_type == requested_interview_type:
        score += 10.0

    if item.additional_sources:
        score += min(8.0, 4.0 * len(item.additional_sources))

    if item.is_new and item.evidence_level == "exact_program_evidence" and item.verification_status == "verified":
        score += 9.0
    elif item.is_new:
        score += 3.0

    pub_ts = _parse_iso_ts(item.published_at)
    if pub_ts > 0:
        base_2020 = 1577836800.0
        span_10y = 315360000.0
        score += max(0.0, min(5.0, ((pub_ts - base_2020) / span_10y) * 5.0))

    return round(score, 3)


def diversify_by_domain(
    items: list[InterviewQuestionResult],
    limit: int,
) -> list[InterviewQuestionResult]:
    """Select up to ``limit`` items using round-robin across distinct source domains.

    Preserves verification quality tiers strictly: page-verified items are diversified
    among themselves first, followed by partially-verified and snippet-only items if
    slots remain. If only one domain has results, all of its items are kept up to ``limit``.
    """
    cap = max(0, int(limit))
    if cap == 0 or len(items) <= 1:
        return list(items[:cap])

    # Partition by quality tier so weaker snippet-only items never jump ahead of verified ones.
    tiers: dict[tuple[int, int], list[InterviewQuestionResult]] = {}
    tier_order: list[tuple[int, int]] = []
    for item in items:
        key = (
            int(item.source.page_verified),
            int(_VERIFICATION_WEIGHT.get(item.verification_status, 0)),
        )
        if key not in tiers:
            tiers[key] = []
            tier_order.append(key)
        tiers[key].append(item)

    tier_order.sort(reverse=True)
    selected: list[InterviewQuestionResult] = []

    for tier_key in tier_order:
        if len(selected) >= cap:
            break
        tier_items = tiers[tier_key]
        by_domain: dict[str, list[InterviewQuestionResult]] = {}
        domain_order: list[str] = []
        for item in tier_items:
            dom = (item.source.domain or item.source.url or "").strip().lower()
            if dom not in by_domain:
                by_domain[dom] = []
                domain_order.append(dom)
            by_domain[dom].append(item)

        # Round-robin across domains in order of each domain's highest-ranked item.
        idx = 0
        while len(selected) < cap:
            added_any = False
            for dom in domain_order:
                bucket = by_domain[dom]
                if idx < len(bucket):
                    selected.append(bucket[idx])
                    added_any = True
                    if len(selected) >= cap:
                        break
            if not added_any:
                break
            idx += 1

    return selected


def rank_and_partition_strict(
    items: list[InterviewQuestionResult],
    *,
    requested_program: str | None = None,
    requested_track: str | None = None,
    requested_interview_type: str | None = None,
    max_results: int = 10,
) -> tuple[
    list[InterviewQuestionResult],
    list[InterviewQuestionResult],
    list[InterviewQuestionResult],
    list[InterviewQuestionResult],
    list[InterviewQuestionResult],
]:
    """Score, rank, and partition into:
    ``(primary_results, program_level_results, different_track_results, nti_related, general_practice)``.
    """
    scored: list[InterviewQuestionResult] = [
        item.model_copy(
            update={
                "relevance_score": score_result(
                    item,
                    requested_program=requested_program,
                    requested_track=requested_track,
                    requested_interview_type=requested_interview_type,
                )
            }
        )
        for item in items
    ]
    scored.sort(
        key=lambda x: (
            x.relevance_score,
            _parse_iso_ts(x.published_at),
            _parse_iso_ts(x.last_verified_at),
        ),
        reverse=True,
    )

    primary: list[InterviewQuestionResult] = []
    program_level: list[InterviewQuestionResult] = []
    different_track: list[InterviewQuestionResult] = []
    nti_related: list[InterviewQuestionResult] = []
    general_practice: list[InterviewQuestionResult] = []

    for item in scored:
        if item.evidence_level == "general_practice_question":
            general_practice.append(item)
        elif item.evidence_level == "nti_related_evidence":
            nti_related.append(item)
        elif requested_track and item.track_match_status == "different_track":
            different_track.append(item)
        elif requested_track and item.track_match_status == "program_level_match":
            program_level.append(item)
        else:
            primary.append(item)

    limit = max(1, max_results)
    return (
        diversify_by_domain(primary, limit),
        diversify_by_domain(program_level, limit),
        diversify_by_domain(different_track, limit),
        diversify_by_domain(nti_related, limit),
        general_practice[:limit],
    )


def rank_and_partition(
    items: list[InterviewQuestionResult],
    *,
    requested_program: str | None = None,
    requested_track: str | None = None,
    requested_interview_type: str | None = None,
    max_results: int = 10,
) -> tuple[list[InterviewQuestionResult], list[InterviewQuestionResult], list[InterviewQuestionResult]]:
    """Backward-compatible 3-tuple wrapper returning ``(program_results, nti_related, general_practice)``."""
    primary, program_level, _different, nti_related, general_practice = rank_and_partition_strict(
        items,
        requested_program=requested_program,
        requested_track=requested_track,
        requested_interview_type=requested_interview_type,
        max_results=max_results,
    )
    return [*primary, *program_level][: max(1, max_results)], nti_related, general_practice
