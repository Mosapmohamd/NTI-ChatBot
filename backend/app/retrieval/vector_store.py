"""Qdrant vector store for NTI chunks (data/chunked/chunks.jsonl).

Design decisions
* One point per *indexable* chunk. Chunks with indexable=false
  (indexing_policy="parent_only", e.g. bare FAQ headings) are skipped.
* Vector input = chunk["embedding_text"] (title/section prefix + text);
  payload keeps the original chunk["text"] for the LLM + citations.
* Point id = uuid5(chunk_id)  (Qdrant ids must be uuid/int; chunk_id is a
  string) -> re-ingesting the same chunk overwrites, never duplicates.
* Incremental sync: payload stores content_hash+section_hash+text hash; a sync
  only re-embeds new/changed chunks and deletes chunks that disappeared.
* Zero-downtime rebuild: build into "<alias>_v<timestamp>", then atomically
  switch the alias. The app always queries the alias.

Env vars: QDRANT_URL (default http://localhost:6333), QDRANT_API_KEY,
QDRANT_PATH (local on-disk mode, no server), QDRANT_COLLECTION (alias name,
default "nti_chunks").
"""

from __future__ import annotations

import hashlib
from importlib import import_module
import json
import os
import time
import uuid
from pathlib import Path
from typing import Iterable, Iterator

try:
    _qdrant_client = import_module("qdrant_client")
except ModuleNotFoundError as exc:
    if exc.name != "qdrant_client":
        raise
    QdrantClient = None
    models = None
else:
    QdrantClient = _qdrant_client.QdrantClient
    models = _qdrant_client.models

try:
    from app.config import EMBEDDING_DIM
except ImportError:  # pragma: no cover
    EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", 1024))

try:
    from app.contract import RetrievedChunk
except ImportError:  # pragma: no cover
    RetrievedChunk = None

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHUNKS = ROOT / "data" / "chunked" / "chunks.jsonl"
DEFAULT_ALIAS = os.environ.get("QDRANT_COLLECTION", "nti_chunks")
_NS = uuid.UUID("6f1c2f0e-4b7e-4c52-9a53-6e7d1d0c0a11")  # fixed namespace

# Fields copied into the payload (big/noisy ones like `links` are dropped;
# the useful URLs are already in apply_url / recommendation_url).
PAYLOAD_FIELDS = (
    "chunk_id", "record_id", "doc_id", "parent_id", "initiative_id", "initiative",
    "category_id", "category", "category_type", "track_id", "track_name",
    "track_code", "record_type", "section_type", "title", "heading_path",
    "source_url", "source_page_url", "page_url", "initiative_url", "category_url",
    "recommendation_url", "apply_url", "registration_status", "language",
    "scraped_at", "content_hash", "section_hash", "chunk_index", "chunk_count",
    "previous_chunk_id", "next_chunk_id", "dataset_version", "metadata",
    "token_count", "word_count",
)
# Fields we allow filtering on (keyword payload index).
KEYWORD_INDEXES = (
    "language", "record_type", "section_type", "initiative_id", "doc_id",
    "category_id", "track_code", "category_type", "registration_status",
)
# Eligibility metadata (nested under payload["metadata"]) -> filterable at search time.
METADATA_KEYWORD_INDEXES = ("metadata.audience_type", "metadata.funding", "metadata.program_type")
METADATA_INTEGER_INDEXES = ("metadata.student_years_allowed", "metadata.max_years_since_graduation")


# ---------------------------------------------------------------- chunks I/O
def load_chunks(path: str | Path = DEFAULT_CHUNKS) -> list[dict]:
    """Read chunks.jsonl, keep indexable ones, fail on duplicate chunk_id."""
    out, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            cid = c["chunk_id"]
            if cid in seen:
                raise ValueError(f"duplicate chunk_id at line {n}: {cid}")
            seen.add(cid)
            if c.get("indexable", True):
                out.append(c)
    return out


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


def _fingerprint(c: dict, model_name: str) -> str:
    """Changes when the text OR the model changes -> triggers re-embedding."""
    raw = "|".join([model_name, c.get("content_hash", ""), c.get("section_hash", ""),
                    hashlib.sha256(c["embedding_text"].encode()).hexdigest()])
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def to_payload(c: dict, model_name: str) -> dict:
    p = {k: c.get(k) for k in PAYLOAD_FIELDS}
    p["text"] = c["text"]
    p["fingerprint"] = _fingerprint(c, model_name)
    p["kind"] = "faq" if c.get("record_type") in ("faq", "faq_pair") else "page"
    p["url"] = c.get("recommendation_url") or c.get("source_page_url") or c.get("source_url")
    return p


# -------------------------------------------------------------------- store
class VectorStore:
    def __init__(self, client: QdrantClient | None = None, alias: str = DEFAULT_ALIAS,
                 dim: int = EMBEDDING_DIM):
        if QdrantClient is None:
            raise RuntimeError("qdrant-client is required; install it with 'pip install qdrant-client'")
        self.alias, self.dim = alias, dim
        if client is None:
            if os.environ.get("QDRANT_PATH"):
                client = QdrantClient(path=os.environ["QDRANT_PATH"])
            else:
                client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
                                      api_key=os.environ.get("QDRANT_API_KEY"))
        self.client = client

    # ---- collections / alias
    def _target(self) -> str | None:
        """Real collection behind the alias (or the alias name if it is a plain collection)."""
        for a in self.client.get_aliases().aliases:
            if a.alias_name == self.alias:
                return a.collection_name
        return self.alias if self.client.collection_exists(self.alias) else None

    def create_collection(self, name: str) -> None:
        self.client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
        )
        for field in KEYWORD_INDEXES:
            self.client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
        for field in METADATA_KEYWORD_INDEXES:
            self.client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
        for field in METADATA_INTEGER_INDEXES:
            self.client.create_payload_index(name, field, models.PayloadSchemaType.INTEGER)

    def _switch_alias(self, new: str) -> None:
        ops = []
        old = next((a.collection_name for a in self.client.get_aliases().aliases
                    if a.alias_name == self.alias), None)
        if old:
            ops.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=self.alias)))
        ops.append(models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=new, alias_name=self.alias)))
        self.client.update_collection_aliases(change_aliases_operations=ops)

    # ---- indexing
    def _upsert(self, collection: str, chunks: list[dict], embedder, batch: int = 64) -> int:
        n = 0
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            vecs = embedder.embed_documents([c["embedding_text"] for c in part])
            self.client.upsert(collection, points=[
                models.PointStruct(id=point_id(c["chunk_id"]), vector=v,
                                   payload=to_payload(c, embedder.name))
                for c, v in zip(part, vecs)
            ])
            n += len(part)
        return n

    def rebuild(self, chunks: list[dict], embedder, keep_old: int = 1) -> str:
        """Full rebuild into a fresh versioned collection, then atomic alias swap."""
        if embedder.dim != self.dim:
            raise ValueError(f"embedder dim {embedder.dim} != store dim {self.dim}")
        if embedder.name == "hash-test" and not os.environ.get("QDRANT_PATH"):
            raise RuntimeError("refusing to rebuild with the hash test embedder on a real Qdrant server")
        old = self._target()
        new = f"{self.alias}_v{time.strftime('%Y%m%d%H%M%S')}"
        self.create_collection(new)
        self._upsert(new, chunks, embedder)
        if self.client.count(new, exact=True).count != len(chunks):
            self.client.delete_collection(new)
            raise RuntimeError("point count mismatch after build; alias not switched")
        # a plain collection named exactly like the alias must go before alias creation
        if old == self.alias:
            self.client.delete_collection(old)
        self._switch_alias(new)
        # prune old versions (keep `keep_old` previous ones for rollback)
        versions = sorted(c.name for c in self.client.get_collections().collections
                          if c.name.startswith(self.alias + "_v") and c.name != new)
        for name in versions[:-keep_old] if keep_old else versions:
            self.client.delete_collection(name)
        return new

    def sync(self, chunks: list[dict], embedder) -> dict:
        """Incremental update: embed only new/changed chunks, delete removed ones."""
        if embedder.dim != self.dim:
            raise ValueError(f"embedder dim {embedder.dim} != store dim {self.dim}")
        if embedder.name == "hash-test" and not os.environ.get("QDRANT_PATH"):
            raise RuntimeError("refusing to sync the hash test embedder into a real Qdrant server")
        target = self._target()
        if target is None:
            self.rebuild(chunks, embedder)
            return {"added": len(chunks), "updated": 0, "deleted": 0, "unchanged": 0, "mode": "rebuild"}
        existing: dict[str, str] = {}
        offset = None
        while True:
            pts, offset = self.client.scroll(target, limit=512, offset=offset,
                                             with_payload=["fingerprint"], with_vectors=False)
            existing.update({str(p.id): (p.payload or {}).get("fingerprint") for p in pts})
            if offset is None:
                break
        wanted = {point_id(c["chunk_id"]): c for c in chunks}
        todo = [c for pid, c in wanted.items()
                if existing.get(pid) != _fingerprint(c, embedder.name)]
        stale = [pid for pid in existing if pid not in wanted]
        self._upsert(target, todo, embedder)
        if stale:
            self.client.delete(target, points_selector=models.PointIdsList(points=stale))
        added = sum(1 for c in todo if point_id(c["chunk_id"]) not in existing)
        return {"added": added, "updated": len(todo) - added, "deleted": len(stale),
                "unchanged": len(wanted) - len(todo), "mode": "sync"}

    # ---- search
    def search(self, query_vector: list[float], top_k: int = 5, *, language: str | None = None,
               initiative_id: str | None = None, record_type: str | None = None,
               section_type: str | None = None, min_score: float | None = None,
               category_id: str | None = None, track_code: str | None = None,
               audience: str | None = None, student_year: int | None = None,
               years_since_graduation: int | None = None) -> list[dict]:
        """audience: "students" | "graduates" | "employees".
        student_year: current study year (1-5).
        years_since_graduation: how many years ago the user graduated.
        Eligibility filters keep chunks whose field is UNKNOWN (missing/empty): a page that
        does not state a rule must not be hidden from the user."""
        must = []
        for key, val in (("language", language), ("initiative_id", initiative_id),
                         ("record_type", record_type), ("section_type", section_type),
                         ("category_id", category_id), ("track_code", track_code)):
            if val:
                must.append(models.FieldCondition(key=key, match=models.MatchValue(value=val)))

        def _or_unknown(key: str, cond: models.FieldCondition) -> models.Filter:
            return models.Filter(should=[
                cond, models.IsEmptyCondition(is_empty=models.PayloadField(key=key))])

        if audience:
            k = "metadata.audience_type"
            must.append(_or_unknown(k, models.FieldCondition(
                key=k, match=models.MatchAny(any=[audience]))))
        if student_year is not None:
            k = "metadata.student_years_allowed"
            must.append(_or_unknown(k, models.FieldCondition(
                key=k, match=models.MatchAny(any=[int(student_year)]))))
        if years_since_graduation is not None:
            k = "metadata.max_years_since_graduation"
            must.append(_or_unknown(k, models.FieldCondition(
                key=k, range=models.Range(gte=years_since_graduation))))
        res = self.client.query_points(
            self.alias, query=query_vector, limit=top_k,
            query_filter=models.Filter(must=must) if must else None,
            score_threshold=min_score, with_payload=True,
        )
        return [{"score": float(p.score), **(p.payload or {})} for p in res.points]

    def to_retrieved(self, hits: list[dict]):
        """Convert hits to the shared contract (RetrievedChunk)."""
        if RetrievedChunk is None:
            raise RuntimeError("app.contract not importable")
        return [RetrievedChunk(text=h["text"], url=h["url"], title=h["title"],
                               score=h["score"], kind=h["kind"]) for h in hits]

    def versions(self) -> list[str]:
        return sorted(c.name for c in self.client.get_collections().collections
                      if c.name.startswith(self.alias + "_v"))

    def rollback(self) -> str:
        """Point the alias back to the previous versioned collection."""
        cur = self._target()
        older = [v for v in self.versions() if cur is None or v < cur]
        if not older:
            raise RuntimeError("no older version to roll back to")
        self._switch_alias(older[-1])
        return older[-1]

    def info(self) -> dict:
        t = self._target()
        return {"alias": self.alias, "collection": t, "versions": self.versions(),
                "points": self.client.count(t, exact=True).count if t else 0}