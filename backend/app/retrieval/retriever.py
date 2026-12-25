"""Hybrid dense + sparse retriever for the NTI ChatBot RAG pipeline.

Integrates with the existing:
- Embedder (backend/app/retrieval/embedding.py)
- Qdrant VectorStore (backend/app/retrieval/vector_store.py)
- QueryProcessor (backend/app/retrieval/query_processor.py)
- Shared output contract RetrievedChunk (backend/app/contract.py)
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import logging
import math
from pathlib import Path
import re
from time import perf_counter
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field

try:
    from app import config
    from app.contract import RetrievedChunk
    from app.retrieval.embedding import Embedder, get_embedder
    from app.retrieval.query_processor import (
        LOCATION_EQUIVALENCE,
        MetadataFilters,
        ProcessedQuery,
        QueryProcessor,
        extract_canonical_locations,
        tokenize_for_lexical,
    )
    from app.retrieval.vector_store import DEFAULT_CHUNKS, VectorStore, load_chunks, to_payload
except ImportError:  # pragma: no cover - standalone import fallback
    from backend.app import config  # type: ignore
    from backend.app.contract import RetrievedChunk  # type: ignore
    from backend.app.retrieval.embedding import Embedder, get_embedder  # type: ignore
    from backend.app.retrieval.query_processor import (  # type: ignore
        LOCATION_EQUIVALENCE,
        MetadataFilters,
        ProcessedQuery,
        QueryProcessor,
        extract_canonical_locations,
        tokenize_for_lexical,
    )
    from backend.app.retrieval.vector_store import (  # type: ignore
        DEFAULT_CHUNKS,
        VectorStore,
        load_chunks,
        to_payload,
    )

logger = logging.getLogger(__name__)

RetrievalMode = Literal["dense", "sparse", "hybrid"]
ResultStatus = Literal[
    "ok",
    "empty_query",
    "needs_clarification",
    "no_results",
    "degraded_partial",
    "degraded_empty",
]
VALID_MODES: frozenset[str] = frozenset({"dense", "sparse", "hybrid"})
VALID_AUDIENCES: frozenset[str] = frozenset({"students", "graduates", "employees"})
PRODUCTION_SPARSE_SOURCE: SparseSource = "vector_store"
PRODUCTION_ALLOW_CHUNKS_FALLBACK: bool = False


# ---------------------------------------------------------------------------
# Output models (internal rich representation + shared contract adapter)
# ---------------------------------------------------------------------------
class AdjacentChunkSnippet(BaseModel):
    """Optional neighbor chunk snippet from the same source record."""

    chunk_id: str
    relation: Literal["previous", "next"]
    chunk_index: int | None = None
    text: str
    table_header_repeated: bool | None = None
    semantic_break_before: bool | None = None


class RetrievalHit(BaseModel):
    """Rich internal retrieval result retaining full NTI provenance and scores."""

    chunk_id: str | None = None
    record_id: str | None = None
    doc_id: str | None = None
    parent_id: str | None = None
    text: str
    title: str
    url: str
    source_url: str | None = None
    source_page_url: str | None = None
    page_url: str | None = None
    apply_url: str | None = None
    recommendation_url: str | None = None
    initiative: str | None = None
    initiative_id: str | None = None
    initiative_url: str | None = None
    category: str | None = None
    category_id: str | None = None
    category_url: str | None = None
    track_id: str | None = None
    track_name: str | None = None
    track_code: str | None = None
    record_type: str | None = None
    section_type: str | None = None
    kind: Literal["page", "faq"] = "page"
    language: str | None = None
    registration_status: str | None = None
    scraped_at: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    dataset_version: str | None = None
    token_count: int | None = None
    word_count: int | None = None
    source_file: str | None = None
    source_span: list[int] | None = None
    table_header_repeated: bool | None = None
    semantic_break_before: bool | None = None
    shared_modules: list[Any] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_index: int | None = None
    chunk_count: int | None = None
    previous_chunk_id: str | None = None
    next_chunk_id: str | None = None
    score: float
    rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    fusion_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    retrieval_method: RetrievalMode
    adjacent_chunks: list[AdjacentChunkSnippet] = Field(default_factory=list)

    def to_contract(self) -> RetrievedChunk:
        """Convert to the shared RetrievedChunk contract without altering contract.py."""
        return RetrievedChunk(
            text=self.text,
            url=self.url,
            title=self.title,
            score=self.score,
            kind=self.kind,
        )


class RetrievalResponse(BaseModel):
    """Structured retrieval response including diagnostics, scores, and errors."""

    query: ProcessedQuery
    mode: RetrievalMode
    hits: list[RetrievalHit] = Field(default_factory=list)
    result_status: ResultStatus = "ok"
    max_dense_score: float | None = None
    below_dense_threshold: bool = False
    dense_candidate_count: int = 0
    sparse_candidate_count: int = 0
    sparse_source: str | None = None
    latency_ms: float = 0.0
    timings_ms: dict[str, float] = Field(default_factory=dict)
    coverage_diagnostics: dict[str, Any] = Field(default_factory=dict)
    degraded: bool = False
    errors: list[str] = Field(default_factory=list)

    def to_retrieved_chunks(self) -> list[RetrievedChunk]:
        """Return results mapped to the shared RetrievedChunk contract."""
        return [hit.to_contract() for hit in self.hits]


# ---------------------------------------------------------------------------
# Filter validation & consistent payload matching
# ---------------------------------------------------------------------------
def validate_filters(filters: MetadataFilters) -> MetadataFilters:
    """Validate hard filter values; reject malformed types/ranges with ValueError."""
    data = filters.model_dump()
    for str_field in (
        "language",
        "initiative_id",
        "record_type",
        "section_type",
        "category_id",
        "track_code",
    ):
        val = data.get(str_field)
        if isinstance(val, str):
            stripped = val.strip()
            data[str_field] = stripped if stripped else None
        elif val is not None:
            raise ValueError(f"Filter {str_field!r} must be a string or None, got {type(val).__name__}")

    if data["track_code"] is not None:
        data["track_code"] = data["track_code"].upper()

    audience = data.get("audience")
    if audience is not None:
        if not isinstance(audience, str) or audience not in VALID_AUDIENCES:
            raise ValueError(
                f"Invalid audience filter {audience!r}; expected one of {sorted(VALID_AUDIENCES)}"
            )

    student_year = data.get("student_year")
    if student_year is not None:
        if isinstance(student_year, bool) or not isinstance(student_year, int) or not (1 <= student_year <= 5):
            raise ValueError(
                f"Invalid student_year filter {student_year!r}; expected integer in 1..5"
            )

    years_grad = data.get("years_since_graduation")
    if years_grad is not None:
        if isinstance(years_grad, bool) or not isinstance(years_grad, int) or years_grad < 0:
            raise ValueError(
                f"Invalid years_since_graduation filter {years_grad!r}; expected non-negative integer"
            )

    return MetadataFilters(**data)


def matches_filters(payload: dict[str, Any], filters: MetadataFilters | None) -> bool:
    """Apply exact VectorStore.search() metadata filtering semantics to a payload dict.

    Eligibility fields (audience, student_year, years_since_graduation) preserve chunks
    whose corresponding metadata field is missing or empty, matching VectorStore._or_unknown().
    """
    if filters is None:
        return True

    for key in ("language", "initiative_id", "record_type", "section_type", "category_id", "track_code"):
        expected = getattr(filters, key)
        if expected:
            actual = payload.get(key)
            if actual != expected:
                return False

    meta = payload.get("metadata")
    if not isinstance(meta, dict):
        meta = {}

    if filters.audience:
        aud = meta.get("audience_type")
        if aud not in (None, [], ""):
            if isinstance(aud, (list, tuple, set)):
                if filters.audience not in aud:
                    return False
            elif aud != filters.audience:
                return False

    if filters.student_year is not None:
        years = meta.get("student_years_allowed")
        if years not in (None, [], ""):
            if isinstance(years, (list, tuple, set)):
                if int(filters.student_year) not in [int(y) for y in years]:
                    return False
            elif int(years) != int(filters.student_year):
                return False

    if filters.years_since_graduation is not None:
        max_grad = meta.get("max_years_since_graduation")
        if max_grad is not None:
            if float(max_grad) < float(filters.years_since_graduation):
                return False

    return True


# ---------------------------------------------------------------------------
# Sparse BM25 Index (synchronized with VectorStore payloads or chunks.jsonl)
# ---------------------------------------------------------------------------
def build_sparse_document_text(payload: dict[str, Any]) -> str:
    """Construct lexical document text directly from indexed payload fields."""
    parts: list[str] = []
    for label, key in (
        ("Initiative", "initiative"),
        ("Category", "category"),
        ("Track", "track_name"),
        ("Track code", "track_code"),
        ("Title", "title"),
    ):
        val = payload.get(key)
        if val:
            parts.append(f"{label}: {val}")
    heading_path = payload.get("heading_path")
    if isinstance(heading_path, Sequence) and not isinstance(heading_path, str):
        hp = " > ".join(str(h) for h in heading_path if h)
        if hp:
            parts.append(hp)
    body = payload.get("text") or ""
    if body:
        parts.append(str(body))
    return "\n".join(parts)


def _normalize_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Ensure a chunk or Qdrant payload dict carries standard URL, kind, and chunk_id fields."""
    if "chunk_id" in raw and "url" in raw and "kind" in raw and "text" in raw:
        return dict(raw)
    if "embedding_text" in raw:
        return to_payload(raw, "sparse")
    p = dict(raw)
    p.setdefault("chunk_id", p.get("id"))
    p.setdefault("kind", "faq" if p.get("record_type") in ("faq", "faq_pair") else "page")
    p.setdefault(
        "url",
        p.get("recommendation_url") or p.get("source_page_url") or p.get("source_url") or "",
    )
    p.setdefault("title", p.get("track_name") or p.get("initiative") or "NTI")
    return p


SparseSource = Literal["auto", "vector_store", "chunks_file"]


def _compute_payload_digest(payloads: Sequence[dict[str, Any]]) -> str:
    """Compute a deterministic digest of chunk identities and fingerprints."""
    pairs = sorted(
        (
            str(p.get("chunk_id") or p.get("id") or ""),
            str(p.get("fingerprint") or p.get("section_hash") or p.get("content_hash") or ""),
        )
        for p in payloads
    )
    h = hashlib.sha256()
    for cid, fp in pairs:
        h.update(f"{cid}:{fp}|".encode("utf-8"))
    return h.hexdigest()[:24]


class BM25SparseIndex:
    """In-memory Okapi BM25 index over NTI chunk payloads with VectorStore filter parity."""

    def __init__(
        self,
        payloads: Sequence[dict[str, Any]],
        *,
        k1: float | None = None,
        b: float | None = None,
        source: str = "memory",
        collection_name: str | None = None,
        fingerprint_digest: str | None = None,
    ) -> None:
        self.k1 = config.BM25_K1 if k1 is None else k1
        self.b = config.BM25_B if b is None else b
        self.source = source
        self.collection_name = collection_name
        self.docs: list[dict[str, Any]] = []
        self.by_chunk_id: dict[str, dict[str, Any]] = {}
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_lengths: list[int] = []
        self.idf: dict[str, float] = {}

        for raw in payloads:
            if raw.get("indexable") is False:
                continue
            payload = _normalize_payload(raw)
            cid = payload.get("chunk_id")
            if cid and cid in self.by_chunk_id:
                continue
            doc_idx = len(self.docs)
            self.docs.append(payload)
            if cid:
                self.by_chunk_id[str(cid)] = payload
            tokens = tokenize_for_lexical(build_sparse_document_text(payload))
            self.doc_lengths.append(len(tokens))
            counts = Counter(tokens)
            for term, freq in counts.items():
                self.postings[term].append((doc_idx, freq))

        self.size = len(self.docs)
        self.fingerprint_digest = (
            fingerprint_digest
            if fingerprint_digest is not None
            else _compute_payload_digest(self.docs)
        )
        self.avg_dl = (sum(self.doc_lengths) / self.size) if self.size else 0.0
        for term, plist in self.postings.items():
            df = len(plist)
            # Standard non-negative BM25 IDF (Lucene variant).
            self.idf[term] = math.log((self.size - df + 0.5) / (df + 0.5) + 1.0)

    @classmethod
    def from_chunks_file(
        cls,
        path: str | Path = DEFAULT_CHUNKS,
        *,
        k1: float | None = None,
        b: float | None = None,
    ) -> BM25SparseIndex:
        chunks = load_chunks(path)
        return cls(
            [to_payload(c, "bm25") for c in chunks],
            k1=k1,
            b=b,
            source="chunks_file",
            collection_name=str(path),
        )

    @classmethod
    def from_vector_store(
        cls,
        store: VectorStore,
        *,
        k1: float | None = None,
        b: float | None = None,
        batch_size: int = 512,
    ) -> BM25SparseIndex:
        """Build the sparse index directly by scrolling payloads from Qdrant."""
        collection_name: str | None = getattr(store, "alias", None)
        if hasattr(store, "_target"):
            try:
                collection_name = store._target() or collection_name
            except Exception:
                pass
        payloads: list[dict[str, Any]] = []
        offset = None
        while True:
            pts, offset = store.client.scroll(
                collection_name=store.alias,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in pts:
                if p.payload:
                    payloads.append(dict(p.payload))
            if offset is None:
                break
        return cls(
            payloads,
            k1=k1,
            b=b,
            source="vector_store",
            collection_name=collection_name,
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
        *,
        filters: MetadataFilters | None = None,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Score matching chunks with BM25 and apply identical metadata filtering."""
        if not query or not query.strip() or self.size == 0 or top_k <= 0:
            return []

        q_terms = list(dict.fromkeys(tokenize_for_lexical(query)))
        if not q_terms:
            return []

        scores: dict[int, float] = defaultdict(float)
        avg_dl = self.avg_dl or 1.0

        for term in q_terms:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_idx, tf in plist:
                dl = self.doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / (denom or 1.0))

        candidates: list[tuple[float, str, dict[str, Any]]] = []
        for doc_idx, score in scores.items():
            if score <= min_score:
                continue
            payload = self.docs[doc_idx]
            if not matches_filters(payload, filters):
                continue
            cid = str(payload.get("chunk_id") or doc_idx)
            candidates.append((score, cid, payload))

        candidates.sort(key=lambda item: (-item[0], item[1]))
        return [{"score": float(score), **payload} for score, _, payload in candidates[:top_k]]


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------
def _hit_key(hit: dict[str, Any]) -> str:
    cid = hit.get("chunk_id")
    if cid:
        return str(cid)
    rid = str(hit.get("record_id") or "")
    text_hash = hashlib.sha256((hit.get("text") or "").encode("utf-8")).hexdigest()[:16]
    return f"{rid}:{text_hash}"


def _build_hit(
    payload: dict[str, Any],
    *,
    score: float,
    method: RetrievalMode,
    dense_score: float | None = None,
    sparse_score: float | None = None,
    fusion_score: float | None = None,
    dense_rank: int | None = None,
    sparse_rank: int | None = None,
) -> RetrievalHit:
    url = (
        payload.get("url")
        or payload.get("recommendation_url")
        or payload.get("source_page_url")
        or payload.get("source_url")
        or ""
    )
    kind_raw = payload.get("kind")
    if kind_raw not in ("page", "faq"):
        kind_raw = "faq" if payload.get("record_type") in ("faq", "faq_pair") else "page"
    title = payload.get("title") or payload.get("track_name") or payload.get("initiative") or ""
    meta = payload.get("metadata")
    heading_path = payload.get("heading_path")
    shared_modules = payload.get("shared_modules")
    source_span = payload.get("source_span")
    return RetrievalHit(
        chunk_id=payload.get("chunk_id"),
        record_id=payload.get("record_id"),
        doc_id=payload.get("doc_id"),
        parent_id=payload.get("parent_id"),
        text=payload.get("text") or "",
        title=title,
        url=url,
        source_url=payload.get("source_url"),
        source_page_url=payload.get("source_page_url"),
        page_url=payload.get("page_url"),
        apply_url=payload.get("apply_url"),
        recommendation_url=payload.get("recommendation_url"),
        initiative=payload.get("initiative"),
        initiative_id=payload.get("initiative_id"),
        initiative_url=payload.get("initiative_url"),
        category=payload.get("category"),
        category_id=payload.get("category_id"),
        category_url=payload.get("category_url"),
        track_id=payload.get("track_id"),
        track_name=payload.get("track_name"),
        track_code=payload.get("track_code"),
        record_type=payload.get("record_type"),
        section_type=payload.get("section_type"),
        kind=kind_raw,
        language=payload.get("language"),
        registration_status=payload.get("registration_status"),
        scraped_at=payload.get("scraped_at"),
        heading_path=list(heading_path) if isinstance(heading_path, list) else [],
        dataset_version=payload.get("dataset_version"),
        token_count=payload.get("token_count"),
        word_count=payload.get("word_count"),
        source_file=payload.get("source_file"),
        source_span=list(source_span) if isinstance(source_span, list) else None,
        table_header_repeated=payload.get("table_header_repeated"),
        semantic_break_before=payload.get("semantic_break_before"),
        shared_modules=list(shared_modules) if isinstance(shared_modules, list) else [],
        metadata=dict(meta) if isinstance(meta, dict) else {},
        chunk_index=payload.get("chunk_index"),
        chunk_count=payload.get("chunk_count"),
        previous_chunk_id=payload.get("previous_chunk_id"),
        next_chunk_id=payload.get("next_chunk_id"),
        score=float(score),
        dense_score=dense_score,
        sparse_score=sparse_score,
        fusion_score=fusion_score,
        dense_rank=dense_rank,
        sparse_rank=sparse_rank,
        retrieval_method=method,
    )


_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_DEAD_LINK_RE = re.compile(
    r"\[([^\]]*)\]\(\s*(?:javascript:[^)]*|#[^)]*)\s*\)",
    re.IGNORECASE,
)
_MD_HTTP_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", re.IGNORECASE)
_MD_HEADING_QUOTE_RE = re.compile(r"(?m)^\s{0,3}(?:#{1,6}|>+)\s*")
_LOCATION_LINE_RE = re.compile(r"(?im)^\s*Location:\s*(.+)$")
_GOVERNORATE_LINE_RE = re.compile(r"(?im)\bGovernorate:\s*([^\n>#]+)")
_CAMPUS_LINE_RE = re.compile(r"(?im)^\s*([A-Za-z][A-Za-z\s-]{2,40}?\s+Campus)\s*$")


def _dedup_text_key(text: str) -> str:
    """Normalize irrelevant Markdown images/formatting while preserving meaningful links and text."""
    cleaned = _MD_IMAGE_RE.sub(" ", text)
    cleaned = _MD_DEAD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_HTTP_LINK_RE.sub(r"\1 \2", cleaned)
    cleaned = _MD_HEADING_QUOTE_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "")
    return " ".join(cleaned.split()).casefold()


def _distinct_location_key(hit: RetrievalHit) -> str | None:
    """Return a sub-location key for multi-branch/governorate records so distinct locations aren't capped."""
    url_norm = (hit.url or "").rstrip("/").lower()
    is_dir_page = hit.initiative_id == "nti-contact" or url_norm.endswith(
        ("/contact_us.html", "/nti_sites.html", "/creativa.html", "/cathuloc.php")
    )
    m = _LOCATION_LINE_RE.search(hit.text)
    if m:
        return " ".join(m.group(1).split()).casefold()
    m_gov = _GOVERNORATE_LINE_RE.search(hit.title or "") or _GOVERNORATE_LINE_RE.search(hit.text)
    if m_gov:
        return " ".join(m_gov.group(1).split()).casefold()
    m_campus = _CAMPUS_LINE_RE.search(hit.text)
    if m_campus:
        return " ".join(m_campus.group(1).split()).casefold()
    if is_dir_page:
        if hit.heading_path:
            tail = " ".join(str(hit.heading_path[-1]).split()).casefold()
            if tail and tail not in {"contact us", "creativa branches", "nti sites"}:
                return tail
        return hit.chunk_id or None
    return None


def _extract_declared_header_locations(hit: RetrievalHit) -> set[str]:
    """Extract canonical locations from the chunk's declared location header (not street/highway body)."""
    header_parts: list[str] = []
    m_loc = _LOCATION_LINE_RE.search(hit.text)
    if m_loc:
        header_parts.append(m_loc.group(1))
    m_gov = _GOVERNORATE_LINE_RE.search(hit.title or "") or _GOVERNORATE_LINE_RE.search(hit.text)
    if m_gov:
        header_parts.append(m_gov.group(1))
    m_campus = _CAMPUS_LINE_RE.search(hit.text)
    if m_campus:
        header_parts.append(m_campus.group(1))
    if not header_parts and (
        hit.initiative_id == "nti-contact"
        or (hit.url or "").rstrip("/").lower().endswith(("/contact_us.html", "/nti_sites.html"))
    ):
        if hit.heading_path:
            header_parts.append(str(hit.heading_path[-1]))
    if not header_parts:
        return set()
    return set(extract_canonical_locations(" ".join(header_parts)))


def _apply_location_preference(
    candidates: list[RetrievalHit], processed: ProcessedQuery
) -> list[RetrievalHit]:
    """Prefer chunks whose declared location header matches requested locations and demote mismatched branches."""
    requested = processed.filters.soft_preferences.get("locations") or []
    if not requested or not candidates:
        return candidates
    accepted: set[str] = set()
    for loc in requested:
        accepted.add(loc)
        accepted.update(LOCATION_EQUIVALENCE.get(loc, ()))

    def _tier(hit: RetrievalHit) -> int:
        declared = _extract_declared_header_locations(hit)
        if not declared:
            return 1
        return 2 if (declared & accepted) else 0

    return sorted(candidates, key=_tier, reverse=True)


_TRACK_MATCH_STOP_TOKENS: frozenset[str] = frozenset({
    "nti", "dey", "eta", "huawei", "cisco", "creativa", "hireready",
    "upskilling", "summer", "training", "program", "programs", "course",
    "courses", "track", "tracks", "module", "modules", "scholarship",
    "scholarships", "initiative", "initiatives", "diploma", "academy",
    "academies", "associate", "professional", "engineer", "engineering",
    "developer", "specialist", "analyst", "level", "and", "for", "with",
    "the", "of", "in", "to", "on", "by",
})


def _extract_track_match_tokens(query: str) -> set[str]:
    """Tokenize a query for lexical track matching, detaching Arabic prefixes from Latin tokens."""
    cleaned = re.sub(
        r"(?:^|\s)(?:وال|بال|كال|فال|لل|ال)([A-Za-z])",
        r" \1",
        query or "",
    )
    return set(tokenize_for_lexical(cleaned))


def _query_matches_track(
    hit: RetrievalHit,
    query_tokens: set[str],
    *,
    min_token_len: int = 3,
) -> bool:
    """Return True when ``hit.track_name`` shares a meaningful non-generic token with ``query_tokens``."""
    tname = (hit.track_name or "").strip()
    if not tname or not query_tokens:
        return False
    excluded = set(tokenize_for_lexical(hit.initiative or "")) | _TRACK_MATCH_STOP_TOKENS
    track_tokens = {
        t for t in tokenize_for_lexical(tname)
        if len(t) >= min_token_len and t not in excluded
    }
    return bool(track_tokens & query_tokens)


def _apply_intent_preference(
    candidates: list[RetrievalHit], processed: ProcessedQuery
) -> list[RetrievalHit]:
    """Adjust ranking conservatively for broad discovery & complete-list eligibility intents."""
    if not candidates:
        return candidates
    intent = getattr(processed, "intent", "specific_fact")
    reason = getattr(processed, "decomposition_reason", None)
    locs = processed.filters.soft_preferences.get("locations") or []

    if intent == "broad_discovery" and reason == "multi_location_decomposition":
        # Prefer actual sites/contact directory entries over generic attendance FAQs
        def _loc_tier(hit: RetrievalHit) -> int:
            url_l = (hit.url or "").lower()
            if hit.initiative_id == "nti-contact" or url_l.endswith(("/contact_us.html", "/nti_sites.html")):
                return 2
            if hit.section_type == "faq":
                return 0
            return 1

        if any(_loc_tier(h) == 2 for h in candidates):
            return sorted(candidates, key=_loc_tier, reverse=True)
        return candidates

    if intent == "broad_discovery" and not locs and processed.filters.track_code is None:
        # Prefer initiative overviews and category indexes over unrelated course tracks,
        # while preserving course/track chunks that explicitly match a track named in the query
        # (e.g., "هل تراك NLP موجود في منح NTI؟").
        has_overviews = any(h.section_type in ("overview", "category_index", "category", "info") for h in candidates)
        if has_overviews:
            q_toks_prog = _extract_track_match_tokens(
                processed.normalized_query or processed.original_query
            )

            def _prog_tier(hit: RetrievalHit) -> int:
                is_course = hit.section_type == "course" or hit.record_type in ("track", "course")
                if is_course and _query_matches_track(hit, q_toks_prog, min_token_len=3):
                    return 3
                if hit.section_type in ("overview", "category_index"):
                    return 2
                if hit.section_type in ("category", "info"):
                    return 1
                if hit.section_type == "course":
                    return 0
                return 1

            return sorted(candidates, key=_prog_tier, reverse=True)

    if intent == "complete_list" and reason == "exhaustive_eligibility_decomposition":
        # Prefer FAQ, terms, and overview chunks over unrelated track/course pages,
        # while preserving an explicitly named track when the query asks about a specific track.
        has_policy = any(h.section_type in ("faq", "terms", "overview", "info") for h in candidates)
        if has_policy:
            q_toks_el = _extract_track_match_tokens(
                processed.normalized_query or processed.original_query
            )

            def _elig_tier(hit: RetrievalHit) -> int:
                if hit.section_type in ("faq", "terms"):
                    return 2
                if hit.section_type == "course" and _query_matches_track(hit, q_toks_el, min_token_len=2):
                    return 2
                if hit.section_type in ("overview", "info"):
                    return 1
                if hit.section_type == "course":
                    return 0
                return 1

            return sorted(candidates, key=_elig_tier, reverse=True)

    if intent == "comparison" and processed.filters.track_code is None:
        mentioned_inits = processed.filters.soft_preferences.get("mentioned_initiatives") or []
        mentioned_codes = processed.filters.soft_preferences.get("mentioned_track_codes") or []
        if not mentioned_codes:
            mentioned_set = set(mentioned_inits)
            has_init_overviews = any(
                (not mentioned_set or h.initiative_id in mentioned_set)
                and (h.record_type == "initiative" or h.section_type in ("overview", "info", "terms", "faq"))
                and ((h.dense_score is not None and h.dense_score >= 0.35) or (h.sparse_rank is not None and h.sparse_rank <= 3))
                for h in candidates
            )
            if has_init_overviews:
                q_toks = _extract_track_match_tokens(processed.original_query)

                def _cmp_tier(hit: RetrievalHit) -> int:
                    has_signal = (
                        (hit.dense_score is not None and hit.dense_score >= 0.35)
                        or (hit.sparse_rank is not None and hit.sparse_rank <= 3)
                    )
                    if not has_signal:
                        return -1
                    in_target = (not mentioned_set) or (hit.initiative_id in mentioned_set)
                    is_course = hit.section_type == "course" or hit.record_type in ("track", "course")
                    if is_course and _query_matches_track(hit, q_toks, min_token_len=3):
                        return 3
                    if in_target and (hit.record_type == "initiative" or hit.section_type in ("overview", "info", "terms")):
                        return 3
                    if in_target and not is_course:
                        return 2
                    if not is_course:
                        return 1
                    return 0

                return sorted(candidates, key=_cmp_tier, reverse=True)

    if intent == "specific_fact" and processed.filters.track_code is None:
        mentioned_codes = processed.filters.soft_preferences.get("mentioned_track_codes") or []
        mentioned_inits = processed.filters.soft_preferences.get("mentioned_initiatives") or []
        target_inits: set[str] = set()
        if processed.filters.initiative_id:
            target_inits.add(processed.filters.initiative_id)
        elif mentioned_inits:
            target_inits.update(mentioned_inits)

        if target_inits and not mentioned_codes:
            # Semantic-first initiative ranking for both single- and multi-initiative queries
            # (no brittle keyword blacklists): split attached Arabic definite article before
            # Latin tokens ("الai" -> "ai") and normalize Arabic spelling via normalized_query.
            q_clean = re.sub(
                r"(?:^|\s)(?:وال|بال|كال|فال|لل|ال)([A-Za-z])",
                r" \1",
                processed.normalized_query or processed.original_query,
            )
            q_toks = set(tokenize_for_lexical(q_clean))

            def _has_signal(hit: RetrievalHit) -> bool:
                return (
                    (hit.dense_score is not None and hit.dense_score >= 0.35)
                    or (hit.sparse_rank is not None and hit.sparse_rank <= 3)
                )

            def _is_course(hit: RetrievalHit) -> bool:
                return hit.section_type == "course" or hit.record_type in ("track", "course")

            def _track_matches_query(hit: RetrievalHit) -> bool:
                tname = (hit.track_name or "").strip()
                if not tname:
                    return False
                init_toks = set(tokenize_for_lexical(hit.initiative or "")) | {
                    "nti", "dey", "eta", "huawei", "cisco", "creativa", "hireready",
                    "upskilling", "summer", "training", "program", "course", "track",
                    "associate", "professional", "engineer", "developer", "level",
                }
                t_toks = {t for t in tokenize_for_lexical(tname) if len(t) >= 2 and t not in init_toks}
                return bool(t_toks & q_toks)

            has_matching_course = any(
                h.initiative_id in target_inits and _is_course(h) and _has_signal(h) and _track_matches_query(h)
                for h in candidates
            )
            has_init_policy = any(
                h.initiative_id in target_inits
                and h.section_type in ("faq", "terms", "overview", "info", "category_index")
                and _has_signal(h)
                for h in candidates
            )

            if has_matching_course:
                # Query explicitly references a track/topic (e.g., "AI tracks in HireReady" or
                # "interview for Agentic AI Developer"): let matching tracks and initiative FAQ/Terms
                # compete on their actual BGE-M3 + BM25 RRF score while demoting unrelated courses.
                def _matched_track_tier(hit: RetrievalHit) -> int:
                    if not _has_signal(hit):
                        return -1
                    course = _is_course(hit)
                    if hit.initiative_id in target_inits:
                        if (course and _track_matches_query(hit)) or hit.section_type in ("faq", "terms"):
                            return 2
                        if hit.section_type in ("overview", "info", "category_index") or not course:
                            return 1
                        return 0
                    return 0 if course else 1

                return sorted(candidates, key=_matched_track_tier, reverse=True)

            if has_init_policy:
                # General single- or multi-initiative question (no specific track mentioned):
                # prevent unrelated course pages from crowding out FAQ, Terms, Overview, and Category Index.
                def _init_policy_tier(hit: RetrievalHit) -> int:
                    if not _has_signal(hit):
                        return -1
                    course = _is_course(hit)
                    if hit.initiative_id in target_inits:
                        if hit.section_type in ("faq", "terms"):
                            return 3
                        if hit.section_type in ("overview", "info", "category_index"):
                            return 2
                        if not course:
                            return 1
                        return 0
                    return 0 if course else 1

                return sorted(candidates, key=_init_policy_tier, reverse=True)

    return candidates


class Retriever:
    """Orchestrates query processing, dense search, sparse BM25, RRF fusion, and selection."""

    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        sparse_index: BM25SparseIndex | None = None,
        query_processor: QueryProcessor | None = None,
        chunks_path: str | Path | None = None,
        default_mode: RetrievalMode | None = None,
        default_top_k: int | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        rrf_k: int | None = None,
        dense_min_score: float | None = None,
        sparse_min_score: float | None = None,
        hybrid_min_score: float | None = None,
        max_chunks_per_record: int | None = None,
        diversify_urls: bool | None = None,
        expand_adjacent: bool | None = None,
        fail_open: bool = True,
        sparse_source: SparseSource = "auto",
        allow_chunks_fallback: bool = True,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._sparse_index = sparse_index
        self._chunks_file_stat: tuple[int, int] | None = None
        self.query_processor = query_processor or QueryProcessor()
        self.chunks_path = Path(chunks_path) if chunks_path is not None else DEFAULT_CHUNKS
        if sparse_source not in ("auto", "vector_store", "chunks_file"):
            raise ValueError(f"Unsupported sparse_source: {sparse_source!r}")
        self.sparse_source: SparseSource = sparse_source
        self.allow_chunks_fallback = allow_chunks_fallback

        mode = (default_mode or config.RETRIEVAL_MODE).lower()
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported retrieval mode: {mode!r}")
        self.default_mode: RetrievalMode = mode  # type: ignore[assignment]
        self.default_top_k = config.RETRIEVAL_TOP_K if default_top_k is None else default_top_k
        self.dense_top_k = config.DENSE_TOP_K if dense_top_k is None else dense_top_k
        self.sparse_top_k = config.SPARSE_TOP_K if sparse_top_k is None else sparse_top_k
        self.rrf_k = config.RRF_K if rrf_k is None else rrf_k
        self.dense_min_score = config.DENSE_MIN_SCORE if dense_min_score is None else dense_min_score
        self.sparse_min_score = (
            config.SPARSE_MIN_SCORE if sparse_min_score is None else sparse_min_score
        )
        self.hybrid_min_score = (
            config.HYBRID_MIN_SCORE if hybrid_min_score is None else hybrid_min_score
        )
        self.max_chunks_per_record = (
            config.MAX_CHUNKS_PER_RECORD
            if max_chunks_per_record is None
            else max_chunks_per_record
        )
        self.diversify_urls = config.DIVERSIFY_URLS if diversify_urls is None else diversify_urls
        self.expand_adjacent = (
            config.ENABLE_ADJACENT_EXPANSION if expand_adjacent is None else expand_adjacent
        )
        self.fail_open = fail_open

    @classmethod
    def for_production(cls, *, fail_open: bool = True, **kwargs: Any) -> Retriever:
        """Construct a strict production Retriever backed exclusively by live Qdrant."""
        sparse_source = kwargs.pop("sparse_source", PRODUCTION_SPARSE_SOURCE)
        allow_fallback = kwargs.pop("allow_chunks_fallback", PRODUCTION_ALLOW_CHUNKS_FALLBACK)
        if sparse_source != PRODUCTION_SPARSE_SOURCE or allow_fallback is not False:
            raise ValueError(
                "Production Retriever requires sparse_source='vector_store' and allow_chunks_fallback=False"
            )
        return cls(
            sparse_source=PRODUCTION_SPARSE_SOURCE,
            allow_chunks_fallback=PRODUCTION_ALLOW_CHUNKS_FALLBACK,
            fail_open=fail_open,
            **kwargs,
        )

    # ---- lazy component accessors
    def get_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    def get_vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore()
        return self._vector_store

    def _store_signature(self, store: VectorStore) -> tuple[str | None, int | None, str | None]:
        """Return lightweight (collection_name, point_count, fingerprint_digest) from VectorStore."""
        collection_name: str | None = None
        point_count: int | None = None
        if hasattr(store, "info"):
            try:
                info = store.info()
                collection_name = info.get("collection")
                point_count = info.get("points")
            except Exception:
                pass
        fp_digest: str | None = None
        if hasattr(store, "client") and hasattr(store.client, "scroll"):
            rows: list[dict[str, Any]] = []
            offset = None
            while True:
                pts, offset = store.client.scroll(
                    collection_name=store.alias,
                    limit=512,
                    offset=offset,
                    with_payload=["chunk_id", "fingerprint", "section_hash", "content_hash"],
                    with_vectors=False,
                )
                for p in pts:
                    if p.payload:
                        rows.append(dict(p.payload))
                if offset is None:
                    break
            fp_digest = _compute_payload_digest(rows)
            if point_count is None:
                point_count = len(rows)
        return collection_name, point_count, fp_digest

    def _build_sparse_candidate(self) -> BM25SparseIndex:
        """Build a new BM25SparseIndex according to the explicit sparse_source policy."""
        if self.sparse_source == "chunks_file":
            if not self.chunks_path.is_file():
                raise FileNotFoundError(f"Configured chunks_file does not exist: {self.chunks_path}")
            stat = self.chunks_path.stat()
            idx = BM25SparseIndex.from_chunks_file(self.chunks_path)
            self._chunks_file_stat = (stat.st_mtime_ns, stat.st_size)
            return idx

        if self.sparse_source == "vector_store":
            store = self.get_vector_store()
            idx = BM25SparseIndex.from_vector_store(store)
            if idx.size == 0:
                raise RuntimeError(
                    f"VectorStore collection {store.alias!r} returned 0 payloads for sparse index"
                )
            return idx

        # "auto": prefer active VectorStore when available (or required by allow_chunks_fallback=False).
        if self._vector_store is not None or not self.allow_chunks_fallback:
            try:
                store = self.get_vector_store()
                idx = BM25SparseIndex.from_vector_store(store)
                if idx.size > 0:
                    return idx
                logger.warning(
                    "VectorStore collection %r has 0 payloads; allow_chunks_fallback=%s",
                    getattr(store, "alias", "unknown"),
                    self.allow_chunks_fallback,
                )
                if not self.allow_chunks_fallback:
                    raise RuntimeError(
                        f"VectorStore collection {getattr(store, 'alias', 'unknown')!r} returned 0 payloads while allow_chunks_fallback=False"
                    )
            except Exception as exc:
                logger.warning("Failed to scroll VectorStore for sparse index: %s", exc)
                if not self.allow_chunks_fallback:
                    raise

        if self.allow_chunks_fallback and self.chunks_path.is_file():
            stat = self.chunks_path.stat()
            idx = BM25SparseIndex.from_chunks_file(self.chunks_path)
            self._chunks_file_stat = (stat.st_mtime_ns, stat.st_size)
            return idx

        return BM25SparseIndex([])

    def get_sparse_index(self) -> BM25SparseIndex:
        if self._sparse_index is not None:
            return self._sparse_index
        self._sparse_index = self._build_sparse_candidate()
        return self._sparse_index

    def _is_sparse_unchanged(self) -> bool:
        """Check whether the active sparse index already matches its source."""
        if self._sparse_index is None:
            return False
        cur = self._sparse_index
        if cur.source == "vector_store" and self._vector_store is not None:
            col, count, digest = self._store_signature(self._vector_store)
            if (
                (col is None or col == cur.collection_name)
                and (count is None or count == cur.size)
                and (digest is None or digest == cur.fingerprint_digest)
            ):
                return True
            return False
        if cur.source == "chunks_file" and self.chunks_path.is_file() and self._chunks_file_stat:
            stat = self.chunks_path.stat()
            return (stat.st_mtime_ns, stat.st_size) == self._chunks_file_stat
        return False

    def refresh_sparse_index(self, *, force: bool = True) -> BM25SparseIndex:
        """Atomically refresh the sparse index; keeps previous valid index on failure."""
        if not force and self._is_sparse_unchanged():
            return self._sparse_index  # type: ignore[return-value]

        previous = self._sparse_index
        try:
            candidate = self._build_sparse_candidate()
        except Exception as exc:
            logger.warning("Sparse index refresh failed; preserving previous index: %s", exc)
            if previous is not None:
                return previous
            raise

        if candidate.size == 0 and previous is not None and previous.size > 0:
            logger.warning("Sparse index refresh yielded 0 docs; preserving previous valid index")
            return previous

        self._sparse_index = candidate
        return self._sparse_index

    def sync_with_vector_store(
        self,
        chunks: list[dict[str, Any]],
        embedder: Embedder | None = None,
    ) -> dict[str, Any]:
        """Run VectorStore.sync() and refresh sparse index only when collection changed."""
        store = self.get_vector_store()
        emb = embedder or self.get_embedder()
        result = dict(store.sync(chunks, emb))
        changed = (
            result.get("added", 0) + result.get("updated", 0) + result.get("deleted", 0)
        ) > 0 or result.get("mode") == "rebuild"
        if changed or self._sparse_index is None:
            try:
                self.refresh_sparse_index(force=True)
                result["sparse_refreshed"] = True
            except Exception as exc:
                result["sparse_refreshed"] = False
                result["sparse_refresh_error"] = f"{type(exc).__name__}:{exc}"
        else:
            result["sparse_refreshed"] = False
        return result

    def rebuild_with_vector_store(
        self,
        chunks: list[dict[str, Any]],
        embedder: Embedder | None = None,
        *,
        keep_old: int = 1,
    ) -> str:
        """Run VectorStore.rebuild() and atomically refresh sparse index on success."""
        store = self.get_vector_store()
        emb = embedder or self.get_embedder()
        new_collection = store.rebuild(chunks, emb, keep_old=keep_old)
        self.refresh_sparse_index(force=True)
        return new_collection

    # ---- main retrieval entry points
    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: RetrievalMode | None = None,
        filters: MetadataFilters | dict[str, Any] | None = None,
        conversation_context: Sequence[dict[str, str]] | None = None,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        rrf_k: int | None = None,
        min_score: float | None = None,
        expand_adjacent: bool | None = None,
        auto_filters: bool | None = None,
        enable_expansion: bool | None = None,
        adaptive_k: bool = False,
    ) -> RetrievalResponse:
        """Run query processing and execute dense, sparse, or hybrid retrieval."""
        t0 = perf_counter()
        active_mode = self.default_mode if mode is None else mode.lower()  # type: ignore[union-attr]
        if active_mode not in VALID_MODES:
            raise ValueError(f"Unsupported retrieval mode {mode!r}; expected dense | sparse | hybrid")

        k = self.default_top_k if top_k is None else top_k
        d_k = self.dense_top_k if dense_top_k is None else dense_top_k
        s_k = self.sparse_top_k if sparse_top_k is None else sparse_top_k
        fusion_k = self.rrf_k if rrf_k is None else rrf_k
        if k < 1 or d_k < 1 or s_k < 1 or fusion_k < 1:
            raise ValueError("top_k, dense_top_k, sparse_top_k, and rrf_k must all be >= 1")

        t_qp0 = perf_counter()
        processed = self.query_processor.process(
            query,
            conversation_context=conversation_context,
            explicit_filters=filters,
            enable_auto_filters=auto_filters,
            enable_expansion=enable_expansion,
        )
        validated_filters = validate_filters(processed.filters)
        processed = processed.model_copy(update={"filters": validated_filters})
        qp_ms = (perf_counter() - t_qp0) * 1000.0

        if processed.is_empty:
            total_ms = (perf_counter() - t0) * 1000.0
            return RetrievalResponse(
                query=processed,
                mode=active_mode,  # type: ignore[arg-type]
                hits=[],
                result_status="empty_query",
                sparse_source=self._sparse_index.source if self._sparse_index else None,
                latency_ms=total_ms,
                timings_ms={"query_processing_ms": round(qp_ms, 3), "total_ms": round(total_ms, 3)},
            )

        if processed.needs_clarification:
            total_ms = (perf_counter() - t0) * 1000.0
            return RetrievalResponse(
                query=processed,
                mode=active_mode,  # type: ignore[arg-type]
                result_status="needs_clarification",
                sparse_source=self._sparse_index.source if self._sparse_index else None,
                latency_ms=total_ms,
                timings_ms={"query_processing_ms": round(qp_ms, 3), "total_ms": round(total_ms, 3)},
            )

        errors: list[str] = []
        degraded = False
        dense_raw: list[dict[str, Any]] = []
        sparse_raw: list[dict[str, Any]] = []

        # Adaptive depth for broad discovery, complete-list, and comparison intents when enabled.
        intent = getattr(processed, "intent", "specific_fact")
        if adaptive_k and intent in ("broad_discovery", "complete_list", "comparison"):
            k = min(12, max(k, 10))
            d_k = max(d_k, 35)
            s_k = max(s_k, 35)

        subqueries = list(getattr(processed, "subqueries", None) or [processed.effective_query])
        if not subqueries:
            subqueries = [processed.effective_query]
        candidates_per_subquery: dict[str, dict[str, int]] = {}

        # In dense mode, apply dense_min_score unless overridden; in hybrid mode, leave
        # candidate generation open (unless caller passed min_score for dense) and apply
        # hybrid_min_score to the fused score.
        dense_threshold = (
            min_score
            if (active_mode == "dense" and min_score is not None)
            else (self.dense_min_score if active_mode == "dense" else None)
        )
        sparse_threshold = (
            min_score
            if (active_mode == "sparse" and min_score is not None)
            else self.sparse_min_score
        )
        hybrid_threshold = (
            min_score
            if (active_mode == "hybrid" and min_score is not None)
            else self.hybrid_min_score
        )

        filter_kwargs = validated_filters.to_vector_store_kwargs()
        embed_ms = 0.0
        dense_search_ms = 0.0
        sparse_search_ms = 0.0
        fusion_ms = 0.0

        if active_mode in ("dense", "hybrid"):
            dense_limit = k if active_mode == "dense" else max(d_k, k)
            # Over-fetch slightly when per-record diversity cap is active.
            if active_mode == "dense" and self.max_chunks_per_record:
                dense_limit = max(dense_limit, k * 2)
            try:
                embedder = self.get_embedder()
                store = self.get_vector_store()
                dense_by_key: dict[str, dict[str, Any]] = {}
                for sq_idx, sq_text in enumerate(subqueries):
                    sq_proc = processed if sq_idx == 0 else self.query_processor.process(
                        sq_text, enable_auto_filters=False, enable_rewriting=False, enable_expansion=enable_expansion
                    )
                    t_emb0 = perf_counter()
                    q_vec = embedder.embed_query(sq_proc.dense_query)
                    embed_ms += (perf_counter() - t_emb0) * 1000.0
                    t_den0 = perf_counter()
                    sq_dense = store.search(
                        q_vec,
                        top_k=dense_limit,
                        min_score=dense_threshold,
                        **filter_kwargs,
                    )
                    dense_search_ms += (perf_counter() - t_den0) * 1000.0
                    candidates_per_subquery.setdefault(sq_text, {"dense": 0, "sparse": 0})["dense"] = len(sq_dense)
                    for item in sq_dense:
                        key = _hit_key(item)
                        if key not in dense_by_key or float(item["score"]) > float(dense_by_key[key]["score"]):
                            dense_by_key[key] = item
                dense_raw = sorted(dense_by_key.values(), key=lambda x: -float(x["score"]))
            except Exception as exc:
                msg = f"dense_retrieval_error:{type(exc).__name__}:{exc}"
                logger.warning("Dense retrieval failed: %s", exc)
                errors.append(msg)
                degraded = True
                if not self.fail_open and active_mode == "dense":
                    raise

        sparse_source: str | None = None
        if active_mode in ("sparse", "hybrid"):
            sparse_limit = k if active_mode == "sparse" else max(s_k, k)
            if active_mode == "sparse" and self.max_chunks_per_record:
                sparse_limit = max(sparse_limit, k * 2)
            try:
                sparse_index = self.get_sparse_index()
                sparse_source = sparse_index.source
                sparse_by_key: dict[str, dict[str, Any]] = {}
                for sq_idx, sq_text in enumerate(subqueries):
                    sq_proc = processed if sq_idx == 0 else self.query_processor.process(
                        sq_text, enable_auto_filters=False, enable_rewriting=False, enable_expansion=enable_expansion
                    )
                    t_sp0 = perf_counter()
                    sq_sparse = sparse_index.search(
                        sq_proc.sparse_query,
                        top_k=sparse_limit,
                        filters=validated_filters,
                        min_score=sparse_threshold,
                    )
                    sparse_search_ms += (perf_counter() - t_sp0) * 1000.0
                    candidates_per_subquery.setdefault(sq_text, {"dense": 0, "sparse": 0})["sparse"] = len(sq_sparse)
                    for item in sq_sparse:
                        key = _hit_key(item)
                        if key not in sparse_by_key or float(item["score"]) > float(sparse_by_key[key]["score"]):
                            sparse_by_key[key] = item
                sparse_raw = sorted(sparse_by_key.values(), key=lambda x: -float(x["score"]))
            except Exception as exc:
                msg = f"sparse_retrieval_error:{type(exc).__name__}:{exc}"
                logger.warning("Sparse retrieval failed: %s", exc)
                errors.append(msg)
                degraded = True
                if not self.fail_open and active_mode == "sparse":
                    raise

        if active_mode == "dense":
            candidates = [
                _build_hit(
                    h,
                    score=float(h["score"]),
                    method="dense",
                    dense_score=float(h["score"]),
                    dense_rank=rank,
                )
                for rank, h in enumerate(dense_raw, 1)
                if dense_threshold is None or float(h["score"]) >= dense_threshold
            ]
        elif active_mode == "sparse":
            candidates = [
                _build_hit(
                    h,
                    score=float(h["score"]),
                    method="sparse",
                    sparse_score=float(h["score"]),
                    sparse_rank=rank,
                )
                for rank, h in enumerate(sparse_raw, 1)
            ]
        else:
            if errors and not dense_raw and not sparse_raw and not self.fail_open:
                raise RuntimeError("; ".join(errors))
            t_fus0 = perf_counter()
            candidates = self._fuse_rrf(
                dense_raw,
                sparse_raw,
                rrf_k=fusion_k,
                min_fusion_score=hybrid_threshold,
            )
            fusion_ms = (perf_counter() - t_fus0) * 1000.0

        t_sel0 = perf_counter()
        ranked_candidates = _apply_intent_preference(
            _apply_location_preference(candidates, processed), processed
        )
        selected = self._select_results(ranked_candidates, top_k=k, processed=processed)
        selected = self._expand_dominant_record_siblings(
            selected, ranked_candidates=ranked_candidates, top_k=k, processed=processed
        )

        # Selective adjacent expansion: run globally if enabled, or automatically when caller left
        # expand_adjacent=None and query is complete_list/broad_discovery or hits contain multi-chunk
        # list sections ("terms", "overview", "category_index").
        do_expand = self.expand_adjacent if expand_adjacent is None else expand_adjacent
        if selected:
            if do_expand:
                self._attach_adjacent_chunks(selected)
            elif expand_adjacent is None and (
                intent in ("complete_list", "broad_discovery")
                or any(h.section_type in ("terms", "category_index") for h in selected)
            ):
                target_subset = [
                    h for h in selected
                    if intent == "complete_list" or h.section_type in ("terms", "overview", "category_index")
                ]
                if target_subset:
                    self._attach_adjacent_chunks(target_subset)
        selection_ms = (perf_counter() - t_sel0) * 1000.0
        total_ms = (perf_counter() - t0) * 1000.0
        dense_scores = [h.dense_score for h in selected if h.dense_score is not None]
        max_dense = max(dense_scores) if dense_scores else None
        below_dense = max_dense is not None and max_dense < self.dense_min_score
        if not selected:
            if degraded:
                status: ResultStatus = "degraded_empty"
            elif processed.needs_clarification:
                status = "needs_clarification"
            else:
                status = "no_results"
        elif degraded:
            status = "degraded_partial"
        elif processed.needs_clarification:
            status = "needs_clarification"
        else:
            status = "ok"

        coverage_diag = {
            "original_query": processed.original_query,
            "intent": intent,
            "subqueries": subqueries,
            "candidates_per_subquery": candidates_per_subquery,
            "unique_records": len({h.record_id for h in selected if h.record_id}),
            "unique_initiatives": len({h.initiative_id for h in selected if h.initiative_id}),
            "selected_chunks": [h.chunk_id for h in selected if h.chunk_id],
            "excluded_candidate_count": max(0, len(ranked_candidates) - len(selected)),
            "incomplete_or_ambiguous": bool(
                processed.needs_clarification
                or (intent in ("broad_discovery", "complete_list") and len(ranked_candidates) > len(selected))
            ),
        }

        return RetrievalResponse(
            query=processed,
            mode=active_mode,  # type: ignore[arg-type]
            hits=selected,
            result_status=status,
            max_dense_score=max_dense,
            below_dense_threshold=below_dense,
            dense_candidate_count=len(dense_raw),
            sparse_candidate_count=len(sparse_raw),
            sparse_source=sparse_source,
            latency_ms=total_ms,
            timings_ms={
                "query_processing_ms": round(qp_ms, 3),
                "embedding_ms": round(embed_ms, 3),
                "dense_search_ms": round(dense_search_ms, 3),
                "sparse_search_ms": round(sparse_search_ms, 3),
                "fusion_ms": round(fusion_ms, 3),
                "selection_ms": round(selection_ms, 3),
                "total_ms": round(total_ms, 3),
            },
            coverage_diagnostics=coverage_diag,
            degraded=degraded,
            errors=errors,
        )

    def retrieve_contract(self, query: str, **kwargs: Any) -> list[RetrievedChunk]:
        """Convenience wrapper returning the shared RetrievedChunk contract list."""
        return self.retrieve(query, **kwargs).to_retrieved_chunks()

    # ---- fusion and selection
    def _fuse_rrf(
        self,
        dense_hits: list[dict[str, Any]],
        sparse_hits: list[dict[str, Any]],
        *,
        rrf_k: int,
        min_fusion_score: float,
    ) -> list[RetrievalHit]:
        """Combine dense and sparse rankings via Reciprocal Rank Fusion (RRF)."""
        by_key: dict[str, dict[str, Any]] = {}
        dense_info: dict[str, tuple[int, float]] = {}
        sparse_info: dict[str, tuple[int, float]] = {}

        prev_dense_score: float | None = None
        effective_dense_rank = 0
        for rank, item in enumerate(dense_hits, 1):
            key = _hit_key(item)
            score = float(item["score"])
            # Tied or non-positive dense scores (e.g. 0.0 on cross-lingual HashEmbedder
            # queries) share the same rank so arbitrary point-ID order cannot beat sparse hits.
            norm_score = 0.0 if score <= 0.0 else round(score, 9)
            if prev_dense_score is None or norm_score < prev_dense_score:
                effective_dense_rank = rank
                prev_dense_score = norm_score
            if key not in dense_info:
                dense_info[key] = (effective_dense_rank, score)
            by_key.setdefault(key, item)

        for rank, item in enumerate(sparse_hits, 1):
            key = _hit_key(item)
            if key not in sparse_info:
                sparse_info[key] = (rank, float(item["score"]))
            by_key.setdefault(key, item)

        fused: list[RetrievalHit] = []
        for key, payload in by_key.items():
            d_rank, d_score = dense_info.get(key, (None, None))
            s_rank, s_score = sparse_info.get(key, (None, None))
            rrf_score = (1.0 / (rrf_k + d_rank) if d_rank is not None else 0.0) + (
                1.0 / (rrf_k + s_rank) if s_rank is not None else 0.0
            )
            if rrf_score < min_fusion_score:
                continue
            fused.append(
                _build_hit(
                    payload,
                    score=rrf_score,
                    method="hybrid",
                    dense_score=d_score,
                    sparse_score=s_score,
                    fusion_score=rrf_score,
                    dense_rank=d_rank,
                    sparse_rank=s_rank,
                )
            )

        # Stable deterministic ordering: highest RRF score, then best single rank, then chunk_id.
        fused.sort(
            key=lambda h: (
                -h.score,
                min(h.dense_rank or 10**9, h.sparse_rank or 10**9),
                h.chunk_id or "",
            )
        )
        return fused

    def _select_results(
        self,
        candidates: list[RetrievalHit],
        *,
        top_k: int,
        processed: ProcessedQuery | None = None,
    ) -> list[RetrievalHit]:
        """Deduplicate chunks/identical texts and enforce optional per-record cap.

        With diversify_urls, a page's second and later chunks are held back while other pages
        can still fill the slots; they only fill leftover slots, in rank order.
        Multi-location directory pages (contact_us / nti_sites) keep distinct branch locations
        without letting max_chunks_per_record hide them.
        Explicit track-code queries (e.g. S009, W005) preserve full sections of that matching
        track record when the runtime default cap (>= 2) is in effect so certificates and
        prerequisites chunks are not truncated.
        """
        selected: list[RetrievalHit] = []
        deferred: list[RetrievalHit] = []
        seen_chunk_ids: set[str] = set()
        seen_texts: set[str] = set()
        seen_urls: set[str] = set()
        per_record_counts: Counter[str] = Counter()
        target_track = (
            (processed.filters.track_code or "").upper()
            if processed is not None
            else ""
        )
        is_broad_unscoped = bool(
            processed is not None
            and not processed.filters.initiative_id
            and not processed.filters.track_code
            and not processed.filters.soft_preferences.get("locations")
        )
        is_track_listing_query = bool(
            processed is not None
            and not processed.filters.track_code
            and re.search(
                r"(?:كورس|كورسات|تراك|تراكات|مسار|مسارات|دورة|دورات|برامج|برنامج|تخصص|تخصصات|"
                r"\bcourses?\b|\btracks?\b|\bmodules?\b|\bprograms?\b|\bspecializations?\b)",
                processed.original_query,
                re.IGNORECASE,
            )
            and not re.search(
                r"(?:دعم|مالي|مكافأة|مكافاه|مواصلات|رسوم|مصاريف|شروط|حضور|غياب|مدة|مدته|مستندات|اوراق|"
                r"انترفيو|إنترفيو|مقابلة|مقابله|قبول|امتحان|اختبار|شهادة|شهاده|تأجيل|انسحاب|"
                r"\ballowance\b|\bfinancial\b|\bfee\b|\bfees\b|\beligib|\battendance\b|\bdocuments?\b|"
                r"\bduration\b|\binterview\b|\bexam\b|\btest\b|\badmission\b|\bcertificate\b|\bwithdraw\b|\bdefer\b)",
                processed.original_query,
                re.IGNORECASE,
            )
        )
        effective_diversify = self.diversify_urls or is_broad_unscoped or is_track_listing_query
        dominant_record_id = self._detect_dominant_multi_chunk_record(
            candidates,
            processed=processed,
            is_track_listing_query=is_track_listing_query,
        )

        def _cap_reached(hit: RetrievalHit, rec_key: str | None) -> bool:
            if not self.max_chunks_per_record or not rec_key:
                return False
            if dominant_record_id and hit.record_id == dominant_record_id:
                return per_record_counts[rec_key] >= max(top_k, hit.chunk_count or 0, 7)
            if self.max_chunks_per_record >= 2:
                if target_track and (hit.track_code or "").upper() == target_track:
                    return False
                if (
                    processed is not None
                    and getattr(processed, "intent", None) == "complete_list"
                    and hit.section_type in ("terms", "category_index", "overview")
                ):
                    return per_record_counts[rec_key] >= min(4, top_k)
            return per_record_counts[rec_key] >= self.max_chunks_per_record

        def take(hit: RetrievalHit, norm_text: str, rec_key: str | None) -> None:
            if hit.chunk_id:
                seen_chunk_ids.add(hit.chunk_id)
            if norm_text:
                seen_texts.add(norm_text)
            if rec_key:
                per_record_counts[rec_key] += 1
            hit.rank = len(selected) + 1
            selected.append(hit)

        allow_multi_branch_expansion = bool(
            processed is None
            or getattr(processed, "decomposition_reason", None) == "multi_location_decomposition"
            or bool(processed.filters.soft_preferences.get("locations"))
        )

        for hit in candidates:
            if hit.chunk_id and hit.chunk_id in seen_chunk_ids:
                continue
            norm_text = _dedup_text_key(hit.text)
            if norm_text and norm_text in seen_texts:
                continue

            loc_key = _distinct_location_key(hit) if allow_multi_branch_expansion else None
            rec_key = (
                f"{hit.record_id}::loc::{loc_key}"
                if (hit.record_id and loc_key)
                else hit.record_id
            )
            if _cap_reached(hit, rec_key):
                continue

            url_key = f"{hit.url}#loc={loc_key}" if (hit.url and loc_key) else hit.url
            # On broad program discovery, multi-initiative comparison, or initiative course
            # discovery, diversify in pass 1 so every distinct initiative/track gets represented
            # before a second chunk from the same initiative/track repeats.
            is_init_comparison = (
                processed is not None
                and getattr(processed, "intent", None) == "comparison"
                and not processed.filters.track_code
                and len(processed.filters.soft_preferences.get("mentioned_initiatives") or []) >= 2
                and not (processed.filters.soft_preferences.get("mentioned_track_codes") or [])
            )
            is_track_listing = (
                processed is not None
                and not processed.filters.track_code
                and (hit.section_type == "course" or hit.record_type in ("track", "course"))
                and bool(hit.record_id)
                and bool(
                    re.search(
                        r"(?:كورس|كورسات|تراك|تراكات|مسار|مسارات|دورة|دورات|برامج|برنامج|تخصص|تخصصات|"
                        r"\bcourses?\b|\btracks?\b|\bmodules?\b|\bprograms?\b|\bspecializations?\b)",
                        processed.original_query,
                        re.IGNORECASE,
                    )
                )
            )
            broad_init_key = (
                f"init::{hit.initiative_id}"
                if (
                    processed is not None
                    and hit.initiative_id
                    and (
                        (
                            getattr(processed, "intent", None) == "broad_discovery"
                            and getattr(processed, "decomposition_reason", None) == "broad_program_discovery"
                        )
                        or is_init_comparison
                    )
                )
                else (f"track::{hit.record_id}" if is_track_listing else None)
            )
            div_key = broad_init_key or url_key
            if (
                effective_diversify
                and not (dominant_record_id and hit.record_id == dominant_record_id)
                and div_key in seen_urls
            ):
                deferred.append(hit)
                continue

            seen_urls.add(div_key)
            take(hit, norm_text, rec_key)
            if len(selected) >= top_k:
                break

        for hit in deferred:
            if len(selected) >= top_k:
                break
            norm_text = _dedup_text_key(hit.text)
            if hit.chunk_id and hit.chunk_id in seen_chunk_ids:
                continue
            if norm_text and norm_text in seen_texts:
                continue
            loc_key = _distinct_location_key(hit) if allow_multi_branch_expansion else None
            rec_key = (
                f"{hit.record_id}::loc::{loc_key}"
                if (hit.record_id and loc_key)
                else hit.record_id
            )
            if _cap_reached(hit, rec_key):
                continue
            take(hit, norm_text, rec_key)

        return selected

    @staticmethod
    def _detect_dominant_multi_chunk_record(
        candidates: list[RetrievalHit],
        *,
        processed: ProcessedQuery | None,
        is_track_listing_query: bool = False,
    ) -> str | None:
        """Detect when a top-ranked result is a single multi-chunk directory/overview page
        (e.g., NTI Scientific Departments with 5 chunks or NTI Scientific Labs with 7 chunks)
        so URL diversification and per-record capping do not drop sibling items from that page."""
        if not candidates or is_track_listing_query:
            return None
        if processed is not None:
            intent = getattr(processed, "intent", None)
            decomp = getattr(processed, "decomposition_reason", None)
            if intent == "comparison" or decomp in (
                "broad_program_discovery",
                "multi_location_decomposition",
            ):
                return None

        def _is_multi_chunk_overview(hit: RetrievalHit) -> bool:
            chunk_count = hit.chunk_count or 0
            return bool(
                hit.record_id
                and hit.record_type not in ("track", "course")
                and hit.section_type in ("overview", "category_index", "terms")
                and 3 <= chunk_count <= 15
            )

        # 1. On enumeration/list queries ("ما هي الأقسام العلمية...", "what are ..."), if a
        #    multi-chunk overview/directory page appears in the top 10 candidates and its
        #    title/heading explicitly matches a topic expansion term (e.g. "departments", "labs"),
        #    prefer that page directly over generic Arabic pages mentioning "المعهد القومي للاتصالات".
        topic_terms: set[str] = set()
        is_enum = False
        if processed is not None:
            q = processed.original_query or ""
            is_enum = bool(
                re.search(
                    r"(?:ما هي|ما هى|ايه هي|إيه هي|ايه هما|إيه هما|كل |جميع|قائمة|عدد|"
                    r"الأقسام|الاقسام|المعامل|what are|list all|all the)",
                    q,
                    re.IGNORECASE,
                )
            )
            topic_terms = {
                t.lower()
                for t in (processed.expanded_terms or ())
                if len(t) >= 4
                and t.lower()
                not in (
                    "nti",
                    "egypt",
                    "national",
                    "telecommunication",
                    "institute",
                    "scientific",
                    "training",
                    "program",
                    "programs",
                )
            }
            if is_enum and topic_terms:
                for h in candidates[: min(25, len(candidates))]:
                    if not _is_multi_chunk_overview(h):
                        continue
                    title_low = f"{h.title or ''} {' '.join(h.heading_path or ())}".lower()
                    if any(term in title_low for term in topic_terms):
                        return h.record_id

        # 2. Otherwise, if the #1 top candidate itself is a multi-chunk overview/directory record
        #    and appears >= 2 times in the top 8 candidates (or is chunk 1 of an enumeration query),
        #    treat it as the dominant record — but NEVER expand an unrelated page whose title does
        #    not match explicit topic terms (e.g., never expand NTI Sites when asking for departments).
        top0 = candidates[0]
        if _is_multi_chunk_overview(top0):
            top0_title = f"{top0.title or ''} {' '.join(top0.heading_path or ())}".lower()
            if topic_terms and not any(term in top0_title for term in topic_terms):
                return None
            top_slice = candidates[: min(8, len(candidates))]
            if sum(1 for h in top_slice if h.record_id == top0.record_id) >= 2:
                return top0.record_id
            if is_enum and top0.chunk_index == 1:
                return top0.record_id
        return None

    def _expand_dominant_record_siblings(
        self,
        selected: list[RetrievalHit],
        *,
        ranked_candidates: list[RetrievalHit],
        top_k: int,
        processed: ProcessedQuery | None,
    ) -> list[RetrievalHit]:
        """When the primary answer comes from a single multi-chunk overview/directory page
        (e.g. Scientific Departments 5/5 or Scientific Labs 7/7), include any missing sibling
        chunks from that same record_id so enumerated lists are never truncated to 1 item."""
        if not selected:
            return selected
        dominant_record_id = self._detect_dominant_multi_chunk_record(
            ranked_candidates,
            processed=processed,
            is_track_listing_query=False,
        )
        if not dominant_record_id:
            return selected
        anchor = next((h for h in selected if h.record_id == dominant_record_id), None)
        if anchor is None:
            return selected
        chunk_count = anchor.chunk_count or 0
        if not (3 <= chunk_count <= 15):
            return selected
        present_ids = {h.chunk_id for h in selected if h.chunk_id}
        present_for_rec = sum(1 for h in selected if h.record_id == dominant_record_id)
        if present_for_rec >= chunk_count:
            return selected
        try:
            sparse_index = self.get_sparse_index()
        except Exception:
            return selected
        siblings = [
            doc
            for doc in sparse_index.docs
            if doc.get("record_id") == dominant_record_id
            and doc.get("chunk_id")
            and doc.get("chunk_id") not in present_ids
        ]
        if not siblings:
            return selected
        siblings.sort(key=lambda d: int(d.get("chunk_index") or 0))
        # Prefer one representative chunk per distinct heading_path first so multi-section pages
        # with 10+ chunks (e.g. 5 departments split into 10 chunks) cover every section cleanly
        # without overflowing the context window.
        seen_headings = {
            tuple(h.heading_path or ())
            for h in selected
            if h.record_id == dominant_record_id and h.heading_path
        }
        primary_siblings: list[dict[str, Any]] = []
        extra_siblings: list[dict[str, Any]] = []
        for doc in siblings:
            hp = tuple(doc.get("heading_path") or ())
            if hp and hp not in seen_headings:
                seen_headings.add(hp)
                primary_siblings.append(doc)
            else:
                extra_siblings.append(doc)
        ordered_siblings = primary_siblings if primary_siblings else extra_siblings
        out = list(selected)
        max_total = max(top_k, min(10, len(ordered_siblings) + present_for_rec + 1))
        for doc in ordered_siblings:
            sib_hit = _build_hit(
                doc,
                score=anchor.score,
                method=anchor.retrieval_method,
                dense_score=anchor.dense_score,
                sparse_score=anchor.sparse_score,
                sparse_rank=anchor.sparse_rank,
                fusion_score=anchor.fusion_score,
            )
            out.append(sib_hit)
        dom_hits = sorted(
            [h for h in out if h.record_id == dominant_record_id],
            key=lambda h: int(h.chunk_index or 0),
        )
        other_hits = [h for h in out if h.record_id != dominant_record_id]
        merged = (dom_hits + other_hits)[:max_total]
        for idx, hit in enumerate(merged, 1):
            hit.rank = idx
        return merged

    def _attach_adjacent_chunks(self, hits: list[RetrievalHit]) -> None:
        """Optionally attach unseen previous/next chunks from the same record_id."""
        try:
            sparse_index = self.get_sparse_index()
        except Exception:
            return
        lookup = sparse_index.by_chunk_id
        if not lookup:
            return
        selected_ids = {h.chunk_id for h in hits if h.chunk_id}

        for hit in hits:
            neighbors: list[AdjacentChunkSnippet] = []
            for rel, nid in (("previous", hit.previous_chunk_id), ("next", hit.next_chunk_id)):
                if not nid or nid in selected_ids:
                    continue
                nb = lookup.get(nid)
                if not nb or nb.get("record_id") != hit.record_id:
                    continue
                neighbors.append(
                    AdjacentChunkSnippet(
                        chunk_id=nid,
                        relation=rel,  # type: ignore[arg-type]
                        chunk_index=nb.get("chunk_index"),
                        text=nb.get("text") or "",
                        table_header_repeated=nb.get("table_header_repeated"),
                        semantic_break_before=nb.get("semantic_break_before"),
                    )
                )
            hit.adjacent_chunks = neighbors
