"""retrieve -> (optional rerank) -> generate. Components are injected so the
real retriever/reranker from the other members drop in without code changes."""

from collections.abc import Callable, Sequence
from functools import lru_cache
import inspect
import json
from pathlib import Path
import re
from typing import Any, Protocol
from urllib.parse import urldefrag

from app.chat.generator import (
    LLM,
    build_clarification_response,
    build_degraded_response,
    filter_usable_chunks,
    generate_answer,
    try_handle_non_factual_query,
)
from app.contract import ChatResponse, RetrievedChunk

_MAX_MULTI_TRACKS = 5
_MAX_MERGED_CHUNKS = 12
_DEFAULT_CHUNKS_PATH = Path(__file__).resolve().parents[3] / "data" / "chunked" / "chunks.jsonl"
_HEADER_PROGRAM_TRACK_RE = re.compile(
    r"^\[Program:\s*(?P<program>[^|\]]+?)\s*\|(?:\s*Track:\s*(?P<track>[^|\]]+?)\s*(?:\||\]))"
)

# Explicit verified mapping from catalog track.program tokens to natural-language cues for
# disambiguating user text (used only when matching an explicitly stated initiative).
_PROGRAM_TEXT_CUES: dict[str, tuple[str, ...]] = {
    "creativa": ("creativa", "كرياتيفا", "كريتيفا", "مراكز إبداع", "مراكز ابداع"),
    "summer-training": ("summer training", "summer", "التدريب الصيفي", "تدريب صيفي", "الصيفي"),
    "upskilling": ("upskilling", "ابسكيلنج", "أبسكيلنج", "رفع الكفاءة", "رفع الكفاءه"),
    "hireready": ("hireready", "hire ready", "هاير ريدي", "هير ريدي"),
    "career-launch": ("career launch", "كارير لانش"),
    "huawei-eta": ("huawei", "eta", "هواوي", "أكاديمية المواهب", "اكاديمية المواهب"),
    "progig": ("progig", "بروجيج", "برو جيج"),
}


def _norm_url(url: str | None) -> str:
    if not url:
        return ""
    base, _ = urldefrag(str(url).strip())
    return base.rstrip("/").casefold()


def _norm_label(text: str | None) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).casefold()


@lru_cache(maxsize=1)
def _load_chunks_identity_by_url() -> dict[str, dict[str, str | None]]:
    """Index verified Qdrant-namespace identity fields from chunks.jsonl by exact source_page_url."""
    if not _DEFAULT_CHUNKS_PATH.is_file():
        return {}
    mapping: dict[str, dict[str, str | None]] = {}
    try:
        with _DEFAULT_CHUNKS_PATH.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("record_type") != "track":
                    continue
                src_url = _norm_url(rec.get("source_page_url"))
                if not src_url or src_url in mapping:
                    continue
                mapping[src_url] = {
                    "qdrant_initiative_id": (rec.get("initiative_id") or "").strip() or None,
                    "initiative": (rec.get("initiative") or "").strip() or None,
                    "qdrant_track_id": (rec.get("track_id") or "").strip() or None,
                    "track_code": (rec.get("track_code") or "").strip() or None,
                }
    except Exception:
        return {}
    return mapping


@lru_cache(maxsize=1)
def _load_catalog_track_entries() -> tuple[dict[str, Any], ...]:
    """Load approved catalog tracks enriched with verified Qdrant namespace IDs via exact URL join."""
    try:
        from app.catalog.tracks import load_tracks

        by_url = _load_chunks_identity_by_url()
        entries: list[dict[str, Any]] = []
        for track in load_tracks(approved_only=True):
            name = (track.name or "").strip()
            if len(name) < 3:
                continue
            norm_src = _norm_url(track.url)
            q_info = by_url.get(norm_src, {})
            entries.append(
                {
                    "catalog_track_id": track.id,
                    "catalog_program": track.program,
                    "name": name,
                    "initiative": q_info.get("initiative") or track.program,
                    "qdrant_initiative_id": q_info.get("qdrant_initiative_id"),
                    "qdrant_track_id": q_info.get("qdrant_track_id"),
                    "track_code": track.code or q_info.get("track_code"),
                    "source_page_url": track.url,
                    "url": track.url,
                }
            )
        return tuple(entries)
    except Exception:
        return ()


@lru_cache(maxsize=1)
def _load_catalog_track_names() -> tuple[str, ...]:
    """Load unique approved catalog track names sorted longest-first for span matching."""
    seen: set[str] = set()
    names: list[str] = []
    for entry in _load_catalog_track_entries():
        name = entry["name"]
        key = name.casefold()
        if key not in seen:
            seen.add(key)
            names.append(name)
    names.sort(key=len, reverse=True)
    return tuple(names)


@lru_cache(maxsize=1)
def _catalog_entries_by_name() -> dict[str, tuple[dict[str, Any], ...]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in _load_catalog_track_entries():
        grouped.setdefault(entry["name"].casefold(), []).append(entry)
    return {k: tuple(v) for k, v in grouped.items()}


def _text_mentions_entry_initiative(text: str, entry: dict[str, Any]) -> bool:
    """Return True if ``text`` explicitly names the entry's initiative/program."""
    low = _norm_label(text)
    prog = (entry.get("catalog_program") or "").casefold()
    cues = _PROGRAM_TEXT_CUES.get(prog, (prog,) if prog else ())
    if any(cue and _norm_label(cue) in low for cue in cues):
        return True
    init_display = _norm_label(entry.get("initiative"))
    if init_display and len(init_display) >= 6 and init_display in low:
        return True
    return False


def resolve_track_identities(
    query: str,
    *,
    recommended_tracks: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Pure read-only identity resolver (no Qdrant calls, no ChatResponse).

    Returns ``(resolved_entities, ambiguous_info)``:
    - If a mentioned duplicate-name track matches an explicit initiative cue in ``query``,
      resolves to that exact catalog entity.
    - Else if it matches a saved entity in ``recommended_tracks``, resolves to that exact entity.
    - Else if it exists under >= 2 distinct ``catalog_program`` values in ``tracks.yaml``,
      returns ``([], {"track_name": name, "options": list(options)})`` so orchestration clarifies
      before retrieval.
    """
    mentioned_names = extract_mentioned_tracks(query)
    if not mentioned_names:
        return [], None

    by_name = _catalog_entries_by_name()
    rec_by_name: dict[str, list[dict[str, Any]]] = {}
    for ref in recommended_tracks or ():
        rname = str(ref.get("name") or "").strip().casefold()
        if rname:
            rec_by_name.setdefault(rname, []).append(dict(ref))

    resolved: list[dict[str, Any]] = []
    for name in mentioned_names:
        key = name.casefold()
        options = by_name.get(key, ())
        distinct_programs = {e.get("catalog_program") for e in options if e.get("catalog_program")}

        if len(distinct_programs) <= 1:
            if options:
                resolved.append(dict(options[0]))
            continue

        # Multiple distinct programs share this track name.
        explicit = [e for e in options if _text_mentions_entry_initiative(query, e)]
        if len(explicit) == 1:
            resolved.append(dict(explicit[0]))
            continue

        saved = rec_by_name.get(key, [])
        if len(saved) == 1:
            resolved.append(dict(saved[0]))
            continue

        return [], {"track_name": name, "options": [dict(e) for e in options]}

    return resolved, None


def _chunk_matches_entity(
    chunk: RetrievedChunk,
    detail: dict[str, Any] | None,
    entity: dict[str, Any],
) -> bool:
    """Fail-closed entity identity validation using separate namespaces.

    - With structured ``hit_details``: reject on ANY explicit conflict, then require at least
      one positive exact match across verified same-namespace fields.
    - Without ``hit_details`` (e.g. reranker created new chunk objects): require exact anchored
      ``[Program: <human-readable initiative> | Track: <track_name>]`` header match OR exact
      ``source_page_url`` equality (ignoring ``#fragment`` only). Loose URL substrings never pass.
    """
    if detail is not None:
        ent_init_id = (entity.get("qdrant_initiative_id") or "").strip()
        det_init_id = (detail.get("initiative_id") or "").strip()
        ent_tid = (entity.get("qdrant_track_id") or "").strip()
        det_tid = (detail.get("track_id") or "").strip()
        ent_code = (entity.get("track_code") or "").strip().upper()
        det_code = (detail.get("track_code") or "").strip().upper()
        ent_src = _norm_url(entity.get("source_page_url"))
        det_src = _norm_url(detail.get("source_page_url"))

        # Conflict checks (fail fast)
        if ent_init_id and det_init_id and ent_init_id.casefold() != det_init_id.casefold():
            return False
        if ent_tid and det_tid and ent_tid != det_tid:
            return False
        if ent_code and det_code and ent_code != det_code:
            return False
        if ent_src and det_src and ent_src != det_src:
            return False

        # Positive exact identity match checks
        if ent_tid and det_tid and ent_tid == det_tid:
            return True
        if ent_src and det_src and ent_src == det_src:
            return True
        if ent_init_id and det_init_id and ent_code and det_code:
            if ent_init_id.casefold() == det_init_id.casefold() and ent_code == det_code:
                return True
        ent_name = _norm_label(entity.get("name"))
        det_name = _norm_label(detail.get("track_name"))
        if ent_init_id and det_init_id and ent_name and det_name:
            if ent_init_id.casefold() == det_init_id.casefold() and ent_name == det_name:
                return True
        return False

    # Fallback when hit_details is unavailable: strictly compare human-readable initiative name.
    ent_init_display = _norm_label(entity.get("initiative"))
    ent_name = _norm_label(entity.get("name"))
    first_line = (chunk.text or "").splitlines()[0].strip() if chunk.text else ""
    m = _HEADER_PROGRAM_TRACK_RE.match(first_line)
    if m and ent_init_display and ent_name:
        hdr_prog = _norm_label(m.group("program"))
        hdr_track = _norm_label(m.group("track"))
        if hdr_prog == ent_init_display and hdr_track == ent_name:
            return True
        # Header explicitly present and disagrees -> fail closed immediately.
        return False

    ent_src = _norm_url(entity.get("source_page_url"))
    chunk_url = _norm_url(chunk.url)
    if ent_src and chunk_url and ent_src == chunk_url:
        return True
    return False


def _entity_display_label(entity: dict[str, Any], duplicate_names: set[str]) -> str:
    name = str(entity.get("name") or "").strip()
    initiative = str(entity.get("initiative") or "").strip()
    if name.casefold() in duplicate_names and initiative:
        return f"{name} ({initiative})"
    return name or initiative


def extract_mentioned_tracks(
    question: str,
    track_names: Sequence[str] | None = None,
) -> list[str]:
    """Return distinct catalog track names explicitly mentioned in ``question``, in order.

    Matches longest names first and skips overlapping spans so a shorter track name inside
    a longer one is never double-counted.
    """
    text = (question or "").strip()
    if not text:
        return []
    candidates = tuple(track_names) if track_names is not None else _load_catalog_track_names()
    if not candidates:
        return []

    matches: list[tuple[int, int, str]] = []
    occupied: list[tuple[int, int]] = []
    for name in sorted((n.strip() for n in candidates if len((n or "").strip()) >= 3), key=len, reverse=True):
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", re.IGNORECASE)
        for m in pattern.finditer(text):
            start, end = m.span()
            if any(start < oe and end > os for os, oe in occupied):
                continue
            occupied.append((start, end))
            matches.append((start, end, name))
            break  # count each distinct track name at most once

    matches.sort(key=lambda item: item[0])
    return [name for _, _, name in matches[:_MAX_MULTI_TRACKS]]


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int = 6) -> list[RetrievedChunk]: ...


Reranker = Callable[[str, list[RetrievedChunk]], list[RetrievedChunk]]


class RagPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, reranker: Reranker | None = None,
                 top_k: int = 6):
        self.retriever, self.llm, self.reranker, self.top_k = retriever, llm, reranker, top_k

    def _retrieve_for_query(
        self,
        query: str,
        top_k: int,
        *,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any] | None]:
        retrieval_context: dict[str, Any] | None = None
        if hasattr(self.retriever, "retrieve_with_context"):
            supports_filters = False
            try:
                sig = inspect.signature(self.retriever.retrieve_with_context)
                supports_filters = "filters" in sig.parameters
            except (TypeError, ValueError):
                supports_filters = False
            if filters and supports_filters:
                chunks, retrieval_context = self.retriever.retrieve_with_context(
                    query, top_k=top_k, filters=filters
                )
            else:
                chunks, retrieval_context = self.retriever.retrieve_with_context(query, top_k=top_k)
        else:
            chunks = self.retriever.retrieve(query, top_k)

        if chunks and self.reranker:
            old_details = (retrieval_context or {}).get("hit_details")
            detail_by_id = (
                {id(c): d for c, d in zip(chunks, old_details)}
                if old_details and len(old_details) == len(chunks)
                else None
            )
            chunks = self.reranker(query, chunks)
            if retrieval_context is not None:
                if detail_by_id is not None and all(id(c) in detail_by_id for c in chunks):
                    # Preserve aligned structured hit_details when the reranker reorders originals.
                    retrieval_context = {
                        **retrieval_context,
                        "hit_details": [detail_by_id[id(c)] for c in chunks],
                    }
                else:
                    retrieval_context = {**retrieval_context, "hit_details": None}
        return chunks, retrieval_context

    def _build_multi_track_coverage_note(
        self,
        lang: str,
        missing_tracks: Sequence[str],
        degraded_tracks: Sequence[str],
    ) -> str:
        """Build a cautious coverage note without claiming missing data does not exist."""
        notes: list[str] = []
        if missing_tracks:
            names = ", ".join(missing_tracks)
            if lang == "ar":
                notes.append(
                    f"ملاحظة: تعذّر استرجاع معلومات داعمة كافية للمسارات التالية: {names}."
                )
            else:
                notes.append(
                    f"Note: Sufficient supporting information could not be retrieved for: {names}."
                )
        if degraded_tracks:
            names = ", ".join(degraded_tracks)
            if lang == "ar":
                notes.append(
                    f"ملاحظة: تم استرجاع معلومات داعمة محدودة للمسارات التالية: {names}، وقد لا تكون التغطية كاملة."
                )
            else:
                notes.append(
                    f"Note: Limited supporting information was retrieved for: {names}; coverage may be incomplete."
                )
        return "\n".join(notes)

    def _answer_for_targets(
        self,
        question: str,
        lang: str,
        target_labels: Sequence[str],
        *,
        entities: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[ChatResponse, list[RetrievedChunk]]:
        track_count = len(entities) if entities is not None else len(target_labels)
        fetch_k = max(2, min(self.top_k, (_MAX_MERGED_CHUNKS // track_count) + 1))
        min_expected = max(1, min(2, _MAX_MERGED_CHUNKS // track_count))

        name_counts: dict[str, int] = {}
        if entities is not None:
            for ent in entities:
                key = str(ent.get("name") or "").strip().casefold()
                if key:
                    name_counts[key] = name_counts.get(key, 0) + 1
        dup_names = {k for k, v in name_counts.items() if v > 1}
        by_name = _catalog_entries_by_name()
        for k in list(name_counts):
            if len({e.get("catalog_program") for e in by_name.get(k, ()) if e.get("catalog_program")}) > 1:
                dup_names.add(k)

        per_track_candidates: list[list[tuple[RetrievedChunk, dict[str, Any] | None]]] = []
        track_degraded_flag: list[bool] = []
        any_degraded = False
        labels: list[str] = []

        for idx in range(track_count):
            entity = dict(entities[idx]) if entities is not None else None
            query_text = str(entity.get("name") or "") if entity is not None else target_labels[idx]
            label = _entity_display_label(entity, dup_names) if entity is not None else target_labels[idx]
            labels.append(label)

            # Layer 1: Qdrant pre-filtering on verified keyword-indexed fields when available.
            filters: dict[str, Any] | None = None
            req_k = fetch_k
            if entity is not None:
                f_map: dict[str, Any] = {}
                if entity.get("qdrant_initiative_id"):
                    f_map["initiative_id"] = entity["qdrant_initiative_id"]
                if entity.get("track_code"):
                    f_map["track_code"] = str(entity["track_code"]).upper()
                else:
                    # Bounded over-fetch when track_code is absent (always >= fetch_k, capped at 20).
                    req_k = max(fetch_k, min(20, fetch_k * 3))
                filters = f_map or None

            sub_chunks, sub_ctx = self._retrieve_for_query(query_text, top_k=req_k, filters=filters)
            is_degraded = bool(sub_ctx and sub_ctx.get("degraded"))
            track_degraded_flag.append(is_degraded)
            if is_degraded:
                any_degraded = True

            sub_details = (sub_ctx or {}).get("hit_details")
            has_aligned_details = bool(sub_details) and len(sub_details) == len(sub_chunks)

            if has_aligned_details:
                usable = filter_usable_chunks(query_text, sub_chunks, hit_details=sub_details)
                usable_ids = {id(c) for c in usable}
                paired = [(c, d) for c, d in zip(sub_chunks, sub_details) if id(c) in usable_ids]
            else:
                usable = filter_usable_chunks(query_text, sub_chunks, hit_details=None)
                paired = [(c, None) for c in usable]

            # Layer 2: mandatory fail-closed identity validation for entity-constrained retrieval.
            if entity is not None:
                paired = [(c, d) for c, d in paired if _chunk_matches_entity(c, d, entity)]

            per_track_candidates.append(paired)

        # Fair round-robin allocation across all targets up to _MAX_MERGED_CHUNKS.
        merged_chunks: list[RetrievedChunk] = []
        merged_details: list[dict[str, Any]] = []
        all_have_details = True
        seen_keys: set[tuple[str, str]] = set()
        cursors = [0] * track_count
        allocated_counts = [0] * track_count

        while len(merged_chunks) < _MAX_MERGED_CHUNKS:
            progressed = False
            for idx, candidates in enumerate(per_track_candidates):
                if len(merged_chunks) >= _MAX_MERGED_CHUNKS:
                    break
                while cursors[idx] < len(candidates):
                    chunk, detail = candidates[cursors[idx]]
                    cursors[idx] += 1
                    dedup_key = (chunk.url, chunk.text)
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                    merged_chunks.append(chunk)
                    allocated_counts[idx] += 1
                    if detail is not None:
                        merged_details.append(detail)
                    else:
                        all_have_details = False
                    progressed = True
                    break
            if not progressed:
                break

        missing_tracks: list[str] = []
        degraded_tracks: list[str] = []
        covered_tracks: list[str] = []
        for idx, label in enumerate(labels):
            count = allocated_counts[idx]
            if count == 0:
                missing_tracks.append(label)
            elif track_degraded_flag[idx] or count < min_expected:
                degraded_tracks.append(label)
            else:
                covered_tracks.append(label)

        coverage_diagnostics: dict[str, Any] = {
            "missing_tracks": missing_tracks,
            "degraded_tracks": degraded_tracks,
            "covered_tracks": covered_tracks,
            "per_track_counts": dict(zip(labels, allocated_counts)),
        }

        print(
            f"[MultiTrackRAG] tracks={labels} | chunks={len(merged_chunks)} "
            f"| counts={allocated_counts} | missing={missing_tracks} | degraded={degraded_tracks}",
            flush=True,
        )
        if not merged_chunks and any_degraded:
            return build_degraded_response(lang), []

        resp = generate_answer(
            question,
            merged_chunks,
            self.llm,
            lang,
            retrieval_status="ok",
            degraded=any_degraded and not merged_chunks,
            hit_details=merged_details if (all_have_details and len(merged_details) == len(merged_chunks)) else None,
            query_intent="specific_fact",
            coverage_diagnostics=coverage_diagnostics,
        )

        if not resp.refused and (missing_tracks or degraded_tracks):
            note = self._build_multi_track_coverage_note(lang, missing_tracks, degraded_tracks)
            if note:
                resp = resp.model_copy(update={"answer": f"{resp.answer}\n\n{note}"})

        return resp, merged_chunks

    def _answer_multi_track(
        self,
        question: str,
        lang: str,
        mentioned_tracks: Sequence[str],
    ) -> tuple[ChatResponse, list[RetrievedChunk]]:
        return self._answer_for_targets(question, lang, mentioned_tracks, entities=None)

    def answer_for_entities(
        self,
        question: str,
        lang: str,
        entities: Sequence[dict[str, Any]],
    ) -> tuple[ChatResponse, list[RetrievedChunk]]:
        """Retrieve and answer strictly scoped to resolved track entities."""
        if not entities:
            return self.answer_with_trace(question, lang)
        labels = [str(e.get("name") or "") for e in entities]
        return self._answer_for_targets(question, lang, labels, entities=entities)

    def answer_with_trace(self, question: str, lang: str) -> tuple[ChatResponse, list[RetrievedChunk]]:
        """Like answer(), plus the chunks the model was given (used by evaluation)."""
        direct = try_handle_non_factual_query(question, lang)
        if direct is not None:
            return direct, []

        mentioned_tracks = extract_mentioned_tracks(question)
        if len(mentioned_tracks) >= 2:
            return self._answer_multi_track(question, lang, mentioned_tracks)

        chunks, retrieval_context = self._retrieve_for_query(question, top_k=self.top_k)

        status = (retrieval_context or {}).get("result_status", "ok")
        degraded = bool((retrieval_context or {}).get("degraded", False))
        intent = (retrieval_context or {}).get("intent", "specific_fact")
        coverage_diag = (retrieval_context or {}).get("coverage_diagnostics")
        if status == "needs_clarification" and not chunks:
            return build_clarification_response(question, lang), chunks
        if status == "degraded_empty" or (degraded and not chunks):
            return build_degraded_response(lang), chunks

        hit_details = (retrieval_context or {}).get("hit_details")
        if hit_details and len(hit_details) == len(chunks):
            usable_chunks = filter_usable_chunks(question, chunks, hit_details=hit_details)
            usable_ids = {id(c) for c in usable_chunks}
            filtered_details = [d for c, d in zip(chunks, hit_details) if id(c) in usable_ids]
            resp = generate_answer(
                question,
                usable_chunks,
                self.llm,
                lang,
                retrieval_status=status,
                degraded=degraded,
                hit_details=filtered_details,
                query_intent=intent,
                coverage_diagnostics=coverage_diag,
            )
            return resp, chunks

        return (
            generate_answer(
                question,
                chunks,
                self.llm,
                lang,
                retrieval_status=status,
                degraded=degraded,
                query_intent=intent,
                coverage_diagnostics=coverage_diag,
            ),
            chunks,
        )

    def answer(self, question: str, lang: str) -> ChatResponse:
        return self.answer_with_trace(question, lang)[0]
