"""Main orchestrator for the isolated Interview Experience Search Tool.

Workflow on EVERY request (live search is NEVER replaced by the historical store):
1. Validate & resolve program, track, interview type, and bounds.
   Return ``clarification_required`` if program name is ambiguous.
2. Build multiple targeted search queries.
3. Execute live web searches via the configured ``SearchProvider``.
4. Retrieve previously stored historical experiences from SQLite.
5. Extract full page content for newly discovered accessible URLs.
6. Verify evidence, classify level, and enforce source URL integrity.
7. Merge new and historical records safely (never overwrite verified with weaker snippets).
8. Deduplicate across queries and historical records while preserving ALL source attributions.
9. Rank and return structured ``InterviewSearchResponse``.
"""

from __future__ import annotations

import re
import time

from app.interview_search.config import InterviewSearchConfig
from app.interview_search.dedup import deduplicate_results
from app.interview_search.models import (
    InterviewQuestionResult,
    InterviewSearchResponse,
    LiveSearchStatus,
    SearchQualityMetrics,
    SourceAttribution,
    StoredExperienceRecord,
)
from app.interview_search.providers.base import (
    ConfigurationError,
    ProviderError,
    RateLimitError,
    SearchHit,
    SearchProvider,
    SearchTimeoutError,
)
from app.interview_search.providers.tavily import TavilyProvider
from app.interview_search.query_builder import allocate_dual_path_queries, resolve_program
from app.interview_search.ranker import diversify_by_domain, rank_and_partition_strict
from app.interview_search.store import InterviewExperienceStore
from app.interview_search.url_utils import (
    extract_domain,
    is_search_result_url,
    normalize_url,
    validate_public_url,
)
from app.interview_search.verifier import (
    ExtractorLLM,
    content_hash_for,
    record_id_for,
    source_id_for,
    utc_now_iso,
    verify_and_extract_with_metrics,
)

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")

# Synthetic bucket name for NTI-related experiences whose specific program is unknown.
_UNSPECIFIED_NTI_PROGRAM = "NTI (Unspecified Program)"

# Business priority target: aim for 6 verified Actual questions before falling back to Common.
_ACTUAL_TARGET_COUNT = 6

# Adaptive Actual-first extraction & deterministic yield-stall policy (Phase 3.1.3):
# - Extract Actual URLs in sequential batches of 2, verifying after each batch.
# - Stop Actual extraction immediately once 6 unique page-verified Actual questions are found.
# - Switch to Common fallback only after BOTH:
#     (a) at least 4 Actual URLs have been attempted, AND
#     (b) 2 consecutive Actual batches produced 0 new unique page-verified Actual questions.
# - A batch with >= 1 new verified Actual question resets the consecutive-stall counter to 0.
# - Extraction ProviderErrors are tracked separately from verification stalls:
#   after 2 consecutive extraction errors, stop issuing further extraction calls in this
#   request (including Common extraction) and allow snippet-only fallback verification.
_ACTUAL_EXTRACT_BATCH_SIZE = 2
_MIN_ACTUAL_URLS_BEFORE_FALLBACK = 4
_MAX_CONSECUTIVE_STALLED_BATCHES = 2
_MAX_CONSECUTIVE_EXTRACT_ERRORS = 2

_COMMON_VERIFICATION_RANK: dict[str, int] = {
    "verified": 4,
    "partially_verified": 3,
    "snippet_only": 2,
    "unverified": 1,
    "rejected": 0,
}


_LOW_YIELD_COMMON_DOMAINS: frozenset[str] = frozenset({
    "quora.com", "linkedin.com", "facebook.com", "fb.com", "medium.com", "x.com", "twitter.com",
})
_COMMON_QA_HINT_RE = re.compile(
    r"interview[-_\s]+questions?|أسئلة\s+(?:مقابلة|مقابلات|انترفيو)",
    re.IGNORECASE,
)


def _order_common_hits_for_diverse_extraction(
    hits: dict[str, SearchHit],
) -> dict[str, SearchHit]:
    """Order Stage B Common hits so extraction covers as many distinct accessible domains as possible.

    1. Ranks accessible Q&A guide pages ahead of login-walled/anti-bot domains (e.g., Quora, LinkedIn).
    2. Round-robins across distinct domains so a single site with multiple URLs never consumes
       extraction slots needed by other unique websites.
    """
    if len(hits) <= 1:
        return hits

    def _hit_priority(item: tuple[str, SearchHit]) -> tuple[int, int]:
        _norm_u, hit = item
        dom = (extract_domain(hit.url) or "").lower()
        is_blocked_prone = any(dom == d or dom.endswith("." + d) for d in _LOW_YIELD_COMMON_DOMAINS)
        has_qa_hint = bool(_COMMON_QA_HINT_RE.search(f"{hit.url} {hit.title or ''}"))
        return (0 if is_blocked_prone else 1, 1 if has_qa_hint else 0)

    prioritized = sorted(hits.items(), key=_hit_priority, reverse=True)
    by_domain: dict[str, list[tuple[str, SearchHit]]] = {}
    for norm_u, hit in prioritized:
        dom = (extract_domain(hit.url) or norm_u).lower()
        by_domain.setdefault(dom, []).append((norm_u, hit))

    ordered: dict[str, SearchHit] = {}
    while by_domain:
        for dom in list(by_domain.keys()):
            norm_u, hit = by_domain[dom].pop(0)
            ordered[norm_u] = hit
            if not by_domain[dom]:
                del by_domain[dom]
    return ordered


def _stored_to_result(rec: StoredExperienceRecord) -> InterviewQuestionResult:
    primary_source = SourceAttribution(
        url=rec.source_url,
        title=rec.source_title,
        platform=rec.source_platform,
        domain=rec.source_domain,
        published_at=rec.published_at,
        evidence_excerpt=rec.evidence_excerpt,
        page_verified=rec.page_verified,
        verification_status=rec.verification_status,
        source_id=rec.source_id,
    )
    return InterviewQuestionResult(
        question=rec.question_text,
        original_question_text=rec.original_question_text or rec.question_text,
        normalized_question=rec.normalized_question,
        supporting_sentence=rec.supporting_sentence,
        extraction_type=rec.extraction_type,
        question_type=rec.question_type,
        interview_type=rec.interview_type,
        evidence_level=rec.evidence_level,
        track_match_status=rec.track_match_status,
        is_new=False,
        published_at=rec.published_at,
        first_seen_at=rec.first_seen_at,
        last_verified_at=rec.last_verified_at,
        verification_status=rec.verification_status,
        program_name=None if rec.program_name == _UNSPECIFIED_NTI_PROGRAM else rec.program_name,
        track_name=rec.track_name,
        source=primary_source,
        additional_sources=list(rec.additional_sources),
        evidence_note=(
            "Source page could not be fully accessed; evidence comes from the public search snippet only."
            if not rec.page_verified
            else None
        ),
    )


class InterviewSearchService:
    """Self-contained service encapsulating live search, extraction, verification, and storage."""

    def __init__(
        self,
        *,
        config: InterviewSearchConfig | None = None,
        provider: SearchProvider | None = None,
        store: InterviewExperienceStore | None = None,
        extractor_llm: ExtractorLLM | None = None,
    ) -> None:
        self.config = config or InterviewSearchConfig.from_env()
        self._provider = provider
        self._store = store
        self._owns_store = False
        self._extractor_llm = extractor_llm

    def _get_provider(self) -> SearchProvider:
        if self._provider is None:
            self._provider = TavilyProvider(self.config)
        return self._provider

    def _get_store(self) -> InterviewExperienceStore:
        if self._store is None:
            self._store = InterviewExperienceStore(self.config.db_path)
            self._owns_store = True
        return self._store

    def close(self) -> None:
        if self._owns_store and self._store is not None:
            self._store.close()
            self._store = None

    def search_interview_experiences(
        self,
        program_name: str,
        track_name: str | None = None,
        interview_type: str | None = None,
        language: str | None = None,
        max_results: int = 10,
    ) -> InterviewSearchResponse:
        """Search publicly shared real interview experiences for an NTI program/track."""
        bounded_max = max(1, min(self.config.max_results_cap, int(max_results)))
        resolution = resolve_program(program_name, track_name=track_name, interview_type=interview_type)

        if not resolution.ok or not resolution.canonical_program:
            resp_status = (
                "unsupported_program"
                if resolution.resolution_status == "unsupported_program"
                else "clarification_required"
            )
            return InterviewSearchResponse(
                status=resp_status,
                program=program_name,
                track=track_name,
                interview_type=interview_type,
                language=language,
                live_search_performed=False,
                live_search_status="not_attempted",
                clarification_message=resolution.clarification_message,
            )

        canonical_program = resolution.canonical_program
        store = self._get_store()
        actual_queries, common_queries = allocate_dual_path_queries(
            resolution,
            language=language,
            max_queries=self.config.max_queries_per_request,
        )

        # Always fetch historical records as supplementary context (never replacing live search).
        historical_records = store.fetch_for_program(
            canonical_program,
            track_name=resolution.normalized_track,
            interview_type=resolution.interview_type,
            include_nti_related=True,
        )
        historical_items = [_stored_to_result(rec) for rec in historical_records]
        historical_norms = {item.normalized_question for item in historical_items}

        warnings: list[str] = []
        live_search_performed = False
        live_search_status: LiveSearchStatus = "not_attempted"
        error_code: str | None = None
        error_message: str | None = None

        provider = self._get_provider()
        hits_by_norm_url: dict[str, SearchHit] = {}
        actual_hits_by_norm_url: dict[str, SearchHit] = {}
        common_hits_by_norm_url: dict[str, SearchHit] = {}
        query_errors = 0
        raw_search_hits = 0
        executed_queries: list[str] = []
        stop_search = False
        extraction_provider_error = False
        consecutive_extract_errors = 0
        search_latency_ms = 0.0
        extract_latency_ms = 0.0
        remaining_extract_budget = max(0, int(self.config.max_extract_urls))
        extracted_by_norm_url = {}
        extracted_urls_attempted: set[str] = set()
        now_iso = utc_now_iso()
        new_items: list[InterviewQuestionResult] = []
        rejection_counts: dict[str, int] = {}
        relevant_sources: set[str] = set()

        def _run_search_queries(batch_queries: list[str], path_hits: dict[str, SearchHit]) -> None:
            nonlocal live_search_performed, live_search_status, error_code, error_message
            nonlocal query_errors, raw_search_hits, stop_search, search_latency_ms
            t_start = time.monotonic()
            for q in batch_queries:
                if stop_search:
                    break
                try:
                    hits = provider.search(
                        q,
                        max_results=self.config.max_results_per_query,
                        include_domains=self.config.preferred_domains or None,
                        exclude_domains=self.config.excluded_domains or None,
                    )
                    live_search_performed = True
                    executed_queries.append(q)
                    raw_search_hits += len(hits)
                    for hit in hits:
                        if not validate_public_url(hit.url) or is_search_result_url(hit.url):
                            warnings.append("Skipped invalid or search-result listing URL.")
                            continue
                        norm_u = normalize_url(hit.url)
                        existing_path = path_hits.get(norm_u)
                        if existing_path is None or hit.score > existing_path.score:
                            path_hits[norm_u] = hit
                        existing_all = hits_by_norm_url.get(norm_u)
                        if existing_all is None or hit.score > existing_all.score:
                            hits_by_norm_url[norm_u] = hit
                except ConfigurationError as exc:
                    live_search_status = "configuration_error"
                    error_code = exc.code
                    error_message = str(exc)
                    warnings.append(error_message)
                    stop_search = True
                    break
                except RateLimitError as exc:
                    query_errors += 1
                    live_search_status = "rate_limited"
                    error_code = exc.code
                    error_message = str(exc)
                    warnings.append(error_message)
                    stop_search = True
                    break
                except SearchTimeoutError as exc:
                    query_errors += 1
                    live_search_status = "timeout"
                    error_code = exc.code
                    error_message = str(exc)
                    warnings.append(error_message)
                    continue
                except ProviderError as exc:
                    query_errors += 1
                    live_search_status = "provider_error"
                    error_code = exc.code
                    error_message = str(exc)
                    warnings.append(error_message)
                    continue
            search_latency_ms = round(search_latency_ms + (time.monotonic() - t_start) * 1000.0, 2)

        def _extract_batch(path_hits: dict[str, SearchHit]) -> bool:
            """Extract unattempted URLs up to remaining global budget.

            Returns ``True`` when the provider call succeeded, or ``False`` on ``ProviderError``.
            Returns ``True`` as a no-op when there are no unattempted URLs or no remaining budget.
            """
            nonlocal remaining_extract_budget, extract_latency_ms
            nonlocal extraction_provider_error, consecutive_extract_errors
            if remaining_extract_budget <= 0 or not path_hits:
                return True
            candidate_urls: list[str] = []
            for norm_u, hit in path_hits.items():
                if norm_u in extracted_urls_attempted:
                    continue
                candidate_urls.append(hit.url)
                extracted_urls_attempted.add(norm_u)
                if len(candidate_urls) >= remaining_extract_budget:
                    break
            if not candidate_urls:
                return True
            # Consume budget strictly before calling provider so failed extractions
            # never cause total calls to exceed max_extract_urls.
            remaining_extract_budget -= len(candidate_urls)
            t_start = time.monotonic()
            succeeded = False
            try:
                # Omit Tavily's chunk-filtering ``query`` parameter so /extract returns the full
                # article markdown (including deeper technical question lists) within the exact
                # same single call and credit budget.
                ext_result = provider.extract(candidate_urls, query=None)
                succeeded = True
                consecutive_extract_errors = 0
                for raw_ext_url, ext_page in ext_result.pages.items():
                    if validate_public_url(raw_ext_url):
                        extracted_by_norm_url[normalize_url(raw_ext_url)] = ext_page
                for failed_url, reason in ext_result.failed.items():
                    warnings.append(f"Could not access original page ({failed_url}): {reason}")
            except ProviderError as exc:
                extraction_provider_error = True
                consecutive_extract_errors += 1
                warnings.append(f"Page extraction failed; falling back to snippet-only evidence: {exc}")
            extract_latency_ms = round(extract_latency_ms + (time.monotonic() - t_start) * 1000.0, 2)
            return succeeded

        def _verify_hits(path_hits: dict[str, SearchHit]) -> list[InterviewQuestionResult]:
            batch_items: list[InterviewQuestionResult] = []
            for norm_u, hit in path_hits.items():
                ext_page = extracted_by_norm_url.get(norm_u)
                candidates, hit_warnings, hit_rejections = verify_and_extract_with_metrics(
                    hit,
                    ext_page,
                    resolution,
                    extractor_llm=self._extractor_llm,
                    now_iso=now_iso,
                )
                warnings.extend(hit_warnings)
                for reason, count in hit_rejections.items():
                    rejection_counts[reason] = rejection_counts.get(reason, 0) + count
                if candidates:
                    relevant_sources.add(norm_u)
                for cand in candidates:
                    is_truly_new = cand.normalized_question not in historical_norms
                    batch_items.append(
                        InterviewQuestionResult(
                            question=cand.question,
                            original_question_text=cand.original_question_text,
                            normalized_question=cand.normalized_question,
                            supporting_sentence=cand.supporting_sentence,
                            extraction_type=cand.extraction_type,
                            question_type=cand.question_type,
                            interview_type=cand.interview_type,
                            evidence_level=cand.evidence_level,
                            track_match_status=cand.track_match_status,
                            evidence_audit=cand.evidence_audit,
                            is_new=is_truly_new,
                            published_at=cand.source.published_at,
                            first_seen_at=cand.first_seen_at,
                            last_verified_at=cand.last_verified_at,
                            verification_status=cand.verification_status,
                            program_name=cand.program_name,
                            track_name=cand.track_name,
                            source=cand.source,
                            evidence_note=cand.evidence_note,
                        )
                    )
            return batch_items

        # Stage A — Adaptive Actual-first batched search, extraction, and verification.
        _run_search_queries(actual_queries, actual_hits_by_norm_url)
        actual_stage_items: list[InterviewQuestionResult] = []
        verified_actual_norm_qs: set[str] = set()
        verified_actual_urls: set[str] = set()
        actual_attempted = 0
        consecutive_stalled_batches = 0
        actual_stalled_for_fallback = False

        actual_entries = list(actual_hits_by_norm_url.items())
        for idx in range(0, len(actual_entries), _ACTUAL_EXTRACT_BATCH_SIZE):
            if remaining_extract_budget <= 0:
                break
            if len(verified_actual_norm_qs) >= _ACTUAL_TARGET_COUNT:
                break
            chunk_entries = actual_entries[idx : idx + _ACTUAL_EXTRACT_BATCH_SIZE]
            # Limit chunk to remaining global extraction budget without overshooting.
            chunk_hits: dict[str, SearchHit] = {}
            for norm_u, hit in chunk_entries:
                if norm_u in extracted_urls_attempted:
                    continue
                chunk_hits[norm_u] = hit
                if len(chunk_hits) >= remaining_extract_budget:
                    break
            if not chunk_hits:
                continue

            actual_attempted += len(chunk_hits)
            extract_ok = _extract_batch(chunk_hits)
            batch_items = _verify_hits(chunk_hits)
            actual_stage_items.extend(batch_items)
            verified_actual_urls.update(chunk_hits.keys())

            new_verified = {
                item.normalized_question
                for item in batch_items
                if item.question_type == "actual_interview"
                and item.verification_status == "verified"
                and item.source.page_verified
            } - verified_actual_norm_qs
            verified_actual_norm_qs.update(new_verified)

            if len(verified_actual_norm_qs) >= _ACTUAL_TARGET_COUNT:
                break

            if not extract_ok:
                # Track provider/network extraction failures separately from verification stalls.
                if consecutive_extract_errors >= _MAX_CONSECUTIVE_EXTRACT_ERRORS:
                    warnings.append(
                        f"Stopped further page extraction after {consecutive_extract_errors} consecutive "
                        "extraction provider failures; using snippet-only fallback."
                    )
                    break
                continue

            if new_verified:
                consecutive_stalled_batches = 0
            else:
                consecutive_stalled_batches += 1

            has_more_actual = (idx + _ACTUAL_EXTRACT_BATCH_SIZE) < len(actual_entries)
            if (
                actual_attempted >= _MIN_ACTUAL_URLS_BEFORE_FALLBACK
                and consecutive_stalled_batches >= _MAX_CONSECUTIVE_STALLED_BATCHES
            ):
                actual_stalled_for_fallback = True
                if has_more_actual and common_queries and not stop_search:
                    warnings.append(
                        f"Switched to Common fallback after {actual_attempted} Actual URLs and "
                        f"{consecutive_stalled_batches} consecutive batches without new verified Actual questions."
                    )
                break

        # Verify any remaining unextracted Actual hits as snippet-only (zero extra extract calls).
        remaining_actual_hits = {
            norm_u: hit
            for norm_u, hit in actual_hits_by_norm_url.items()
            if norm_u not in verified_actual_urls
        }
        if remaining_actual_hits:
            actual_stage_items.extend(_verify_hits(remaining_actual_hits))

        new_items.extend(actual_stage_items)
        common_needed = max(0, _ACTUAL_TARGET_COUNT - len(verified_actual_norm_qs))

        # Stage B — Conditional Common Search fallback (only when < 6 verified Actual questions).
        if common_needed > 0 and common_queries and not stop_search:
            _run_search_queries(common_queries, common_hits_by_norm_url)
            # Exclude URLs already handled in Stage A so shared URLs are never extracted/verified twice.
            unique_common_hits = {
                norm_u: hit
                for norm_u, hit in common_hits_by_norm_url.items()
                if norm_u not in actual_hits_by_norm_url
            }
            if remaining_extract_budget > 0 and consecutive_extract_errors < _MAX_CONSECUTIVE_EXTRACT_ERRORS:
                _extract_batch(_order_common_hits_for_diverse_extraction(unique_common_hits))
            new_items.extend(_verify_hits(unique_common_hits))
        elif actual_stalled_for_fallback and common_needed > 0 and not common_queries:
            warnings.append("Actual extraction stalled, but no track-specific Common queries were available.")

        # Determine accurate live_search_status.
        if error_code == "configuration_error":
            live_search_status = "configuration_error"
        elif query_errors > 0 and hits_by_norm_url:
            live_search_status = "partial"
            warnings.append("Some live search queries failed; returning partial fresh results.")
        elif query_errors > 0 and not hits_by_norm_url:
            if live_search_status not in ("rate_limited", "timeout", "provider_error"):
                live_search_status = "provider_error"
        elif not hits_by_norm_url:
            live_search_status = "empty"
        elif extraction_provider_error:
            live_search_status = "partial"
        else:
            live_search_status = "success"

        # Step 6: Deduplicate across new live results + historical records while preserving all sources.
        merged_items = deduplicate_results([*new_items, *historical_items])

        # Step 7: Persist newly discovered / re-verified items safely (never downgrading verified records).
        new_count = 0
        for item in merged_items:
            if not item.source.url or not validate_public_url(item.source.url):
                continue
            if item.evidence_level == "general_practice_question":
                continue
            store_prog = item.program_name or (
                _UNSPECIFIED_NTI_PROGRAM
                if item.evidence_level == "nti_related_evidence"
                else canonical_program
            )
            norm_u = normalize_url(item.source.url)
            sid = item.source.source_id or source_id_for(norm_u)
            rid = record_id_for(store_prog, item.normalized_question)
            chash = content_hash_for(item.normalized_question, store_prog, norm_u)
            rec = StoredExperienceRecord(
                record_id=rid,
                program_name=store_prog,
                track_name=item.track_name,
                track_match_status=item.track_match_status,
                interview_type=item.interview_type,
                question_text=item.question,
                original_question_text=item.original_question_text or item.question,
                normalized_question=item.normalized_question,
                supporting_sentence=item.supporting_sentence,
                extraction_type=item.extraction_type,
                question_type=item.question_type,
                source_id=sid,
                source_platform=item.source.platform,
                source_url=item.source.url,
                source_title=item.source.title,
                source_domain=item.source.domain,
                published_at=item.published_at,
                first_seen_at=item.first_seen_at,
                last_verified_at=item.last_verified_at,
                evidence_excerpt=item.source.evidence_excerpt,
                evidence_level=item.evidence_level,
                verification_status=item.verification_status,
                page_verified=item.source.page_verified,
                content_hash=chash,
                additional_sources=list(item.additional_sources),
            )
            inserted, _updated = store.upsert_experience(rec, item.source, item.additional_sources)
            if inserted:
                new_count += 1

        # Step 8: Rank and partition into separate evidence, track-match, and dual-path buckets.
        actual_pool = [item for item in merged_items if item.question_type != "common_interview_question"]
        common_pool = [item for item in merged_items if item.question_type == "common_interview_question"]
        program_results, program_level_results, different_track_results, nti_related, general_practice = (
            rank_and_partition_strict(
                actual_pool,
                requested_program=canonical_program,
                requested_track=resolution.normalized_track,
                requested_interview_type=resolution.interview_type,
                max_results=bounded_max,
            )
        )
        # If the same normalized question has actual-interview evidence, keep the stronger
        # actual_interview record and avoid returning a redundant common_interview_question copy.
        actual_norm_qs = {
            item.normalized_question
            for item in [*program_results, *program_level_results, *different_track_results, *nti_related]
        }
        common_deduped: list[InterviewQuestionResult] = []
        seen_common_qs: set[str] = set()
        for item in common_pool:
            if item.normalized_question in actual_norm_qs or item.normalized_question in seen_common_qs:
                continue
            seen_common_qs.add(item.normalized_question)
            common_deduped.append(item)
        # Rank page-verified Common questions strictly ahead of snippet-only results (stable tie-breaker).
        common_deduped.sort(
            key=lambda x: (
                int(x.source.page_verified),
                _COMMON_VERIFICATION_RANK.get(x.verification_status, 0),
            ),
            reverse=True,
        )
        common_limit = min(bounded_max, common_needed)
        common_results = diversify_by_domain(common_deduped, common_limit) if common_limit > 0 else []

        # Strip internal warning duplicates while keeping order.
        deduped_warnings = list(dict.fromkeys(warnings))
        all_real = [*program_results, *program_level_results, *different_track_results, *nti_related]
        has_any_output = bool(all_real or common_results)
        historical_count = sum(1 for item in all_real if not item.is_new)

        # Step 9: Compute accurate overall status (never claim success when live search failed).
        if live_search_status == "success":
            overall_status = "success" if has_any_output else "empty"
        elif live_search_status == "empty":
            overall_status = "partial" if has_any_output else "empty"
        elif live_search_status == "partial":
            overall_status = "partial"
        elif has_any_output:
            deduped_warnings.insert(
                0,
                "Fresh live search was unsuccessful; returning previously stored historical records only.",
            )
            overall_status = "partial"
        else:
            overall_status = "error"

        metrics = SearchQualityMetrics(
            raw_search_hits=raw_search_hits,
            relevant_sources_count=len(relevant_sources),
            extracted_questions_count=len(new_items),
            exact_program_verified_count=sum(
                1
                for item in program_results
                if item.evidence_level == "exact_program_evidence" and item.verification_status == "verified"
            ),
            program_level_uncertain_count=sum(
                1
                for item in [*program_results, *program_level_results]
                if item.evidence_level == "program_related_evidence"
            ),
            different_track_count=len(different_track_results),
            common_interview_questions_count=len(common_results),
            snippet_only_count=sum(1 for item in [*all_real, *common_results] if item.verification_status == "snippet_only"),
            rejected_noise_counts=rejection_counts,
            arabic_query_executed=any(bool(_ARABIC_CHAR_RE.search(q)) for q in executed_queries),
            search_latency_ms=search_latency_ms,
            extract_latency_ms=extract_latency_ms,
        )

        return InterviewSearchResponse(
            status=overall_status,
            program=canonical_program,
            track=resolution.normalized_track,
            interview_type=resolution.interview_type,
            language=language,
            live_search_performed=live_search_performed,
            live_search_status=live_search_status,
            new_questions_count=new_count,
            historical_questions_count=historical_count,
            queries_executed=executed_queries if live_search_performed else [],
            results=program_results,
            program_level_results=program_level_results,
            different_track_results=different_track_results,
            nti_related_results=nti_related,
            common_interview_questions=common_results,
            general_practice_questions=general_practice,
            warnings=deduped_warnings,
            error_code=error_code,
            error_message=error_message,
            metrics=metrics,
        )


def search_interview_experiences(
    program_name: str,
    track_name: str | None = None,
    interview_type: str | None = None,
    language: str | None = None,
    max_results: int = 10,
    *,
    service: InterviewSearchService | None = None,
) -> dict:
    """Public tool entry point returning a JSON-serializable structured dict.

    Suggested contract:
        ``search_interview_experiences(program_name, track_name=None, interview_type=None, language=None, max_results=10)``
    """
    owns_service = service is None
    svc = service or InterviewSearchService()
    try:
        response = svc.search_interview_experiences(
            program_name=program_name,
            track_name=track_name,
            interview_type=interview_type,
            language=language,
            max_results=max_results,
        )
        return response.model_dump(mode="json")
    finally:
        if owns_service:
            svc.close()
