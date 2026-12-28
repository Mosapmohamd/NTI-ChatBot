"""Semantic cache for the ``knowledge`` tool (Redis Stack vector search).

What it caches: the finished ``ChatResponse`` of ``RagPipeline.answer(query, lang)``, i.e. the
retrieval AND the generation, which is where the seconds are. The agent's tool-choice call still
runs (it decides the tool); personalization and complaints are never cached (their replies depend
on the visitor's profile and session).

A lookup has two tiers:

1. exact: a hash of the normalized question + language + version. No embedding is computed.
2. semantic: the question is embedded (the retriever's BGE-M3), and the nearest cached question of
   the same language and version is found by KNN. It is a hit only if its cosine similarity is at
   least the threshold AND the entity guard agrees: the same NTI program and the same numbers in
   both questions. ("monthly allowance in HireReady" and "... in Upskilling" are close in the
   embedding space and have different answers.)

A cached answer is valid only for the *version* it was made under: the collection behind the Qdrant
alias (a rebuilt index changes it), the model, and a schema number. Entries also expire (TTL), since
registration status and dates change.

The cache never breaks the chat: every Redis or embedding error becomes a ``bypass`` (the question
is answered normally), and after a few failures in a row the cache steps aside for a while instead
of adding a timeout to every request.

Shadow mode looks up and records what would have been served, but always returns the fresh answer.
Use it first, on real traffic, to see the false-hit rate before serving anything from the cache.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from app import config
from app.chat.intent import program_topic
from app.contract import ChatResponse
from app.retrieval.normalize import normalize

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1"  # bump when the cached payload or the key layout changes
Status = Literal["hit_exact", "hit_semantic", "miss", "guard_reject", "bypass"]


# --- what makes two questions "the same question" ------------------------------------------------


def normalize_query(text: str) -> str:
    return normalize(text)


def entity_signature(query: str) -> frozenset[str]:
    """The NTI program the question is about and the numbers in it. Two questions with different
    signatures never share an answer, however close their embeddings are."""
    signature: set[str] = set()
    topic = program_topic(query)
    if topic:
        signature.add(f"program:{topic}")
    signature.update(f"num:{n}" for n in re.findall(r"\d+", normalize(query)))
    return frozenset(signature)


def is_cacheable(response: ChatResponse) -> bool:
    """Only a plain, sourced answer is stored: not a refusal, an outage, a clarification, a partial
    answer, a complaint draft or a thanks reply (their cause may be gone a moment later)."""
    return (
        not response.refused
        and not response.unavailable
        and not response.ask_feedback
        and response.complaint is None
        and response.reply_kind in (None, "answer")
        and bool(response.citations)
    )


def _exact_key(query: str, lang: str, version: str) -> str:
    digest = hashlib.sha256(f"{normalize_query(query)}|{lang}|{version}".encode()).hexdigest()
    return digest[:40]


# --- backends --------------------------------------------------------------------------------


class CacheBackend(Protocol):
    def get_exact(self, key: str) -> str | None: ...
    def set_exact(self, key: str, payload: str, ttl: float) -> None: ...
    def nearest(
        self, vector: list[float], lang: str, version: str
    ) -> tuple[str, str, float] | None:
        """(question, payload, cosine similarity) of the closest entry, or None when there is none."""
        ...

    def put(self, question: str, vector: list[float], lang: str, version: str, payload: str, ttl: float) -> None: ...
    def flush(self) -> None: ...


class InMemoryBackend:
    """Brute-force cosine over a list. For tests and offline runs; same behaviour as Redis."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._exact: dict[str, tuple[str, float]] = {}
        self._rows: list[dict[str, Any]] = []

    def get_exact(self, key: str) -> str | None:
        with self._lock:
            item = self._exact.get(key)
            if item is None or item[1] <= self._clock():
                return None
            return item[0]

    def set_exact(self, key: str, payload: str, ttl: float) -> None:
        with self._lock:
            self._exact[key] = (payload, self._clock() + ttl)

    def nearest(self, vector: list[float], lang: str, version: str) -> tuple[str, str, float] | None:
        import numpy as np

        query = np.asarray(vector, dtype=np.float32)
        query = query / (np.linalg.norm(query) or 1.0)
        best: tuple[str, str, float] | None = None
        with self._lock:
            now = self._clock()
            self._rows = [r for r in self._rows if r["expires"] > now]
            for row in self._rows:
                if row["lang"] != lang or row["version"] != version:
                    continue
                sim = float(np.dot(query, row["vec"]))
                if best is None or sim > best[2]:
                    best = (row["question"], row["payload"], sim)
        return best

    def put(self, question, vector, lang, version, payload, ttl) -> None:
        import numpy as np

        vec = np.asarray(vector, dtype=np.float32)
        vec = vec / (np.linalg.norm(vec) or 1.0)
        with self._lock:
            self._rows.append({"question": question, "vec": vec, "lang": lang, "version": version,
                               "payload": payload, "expires": self._clock() + ttl})

    def flush(self) -> None:
        with self._lock:
            self._exact.clear()
            self._rows.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._rows)


class RedisBackend:
    """Redis Stack (RediSearch): a HASH per entry with a FLOAT32 HNSW vector (COSINE) and TAG
    filters for language and version, plus plain keys with a TTL for the exact tier.

    The cached response is stored in the field `data`: redis-py's search `Document` has an argument
    named `payload`, so a field of that name makes every search fail.

    Short socket timeouts: a slow Redis must cost the chat a few milliseconds, not seconds.
    Needs the `redis` package and a Redis with the search module (e.g. `redis/redis-stack-server`)."""

    def __init__(
        self,
        url: str,
        *,
        dim: int,
        prefix: str = "nti:semcache",
        timeout: float = 0.05,
        client: Any | None = None,
    ) -> None:
        if client is None:
            import redis

            client = redis.Redis.from_url(url, socket_timeout=timeout, socket_connect_timeout=timeout)
        self._r = client
        self._dim = dim
        self._prefix = prefix
        self._index = f"{prefix}:idx"
        self._ready = False
        self._lock = threading.Lock()

    def _ensure_index(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            from redis.commands.search.field import TagField, TextField, VectorField

            try:  # the module was renamed between redis-py releases
                from redis.commands.search.index_definition import IndexDefinition, IndexType
            except ImportError:
                from redis.commands.search.indexDefinition import IndexDefinition, IndexType

            try:
                self._r.ft(self._index).info()
            except Exception:  # no such index yet
                schema = (
                    TagField("lang"),
                    TagField("ver"),
                    TextField("question"),
                    VectorField("vec", "HNSW", {"TYPE": "FLOAT32", "DIM": self._dim,
                                                "DISTANCE_METRIC": "COSINE"}),
                )
                self._r.ft(self._index).create_index(
                    schema,
                    definition=IndexDefinition(prefix=[f"{self._prefix}:s:"], index_type=IndexType.HASH),
                )
            self._ready = True

    def get_exact(self, key: str) -> str | None:
        raw = self._r.get(f"{self._prefix}:e:{key}")
        return raw.decode("utf-8") if raw is not None else None

    def set_exact(self, key: str, payload: str, ttl: float) -> None:
        self._r.set(f"{self._prefix}:e:{key}", payload, px=int(ttl * 1000))

    def nearest(self, vector: list[float], lang: str, version: str) -> tuple[str, str, float] | None:
        import numpy as np
        from redis.commands.search.query import Query

        self._ensure_index()
        query = (
            Query(f"(@lang:{{{lang}}} @ver:{{{version}}})=>[KNN 1 @vec $v AS dist]")
            .sort_by("dist")
            .return_fields("question", "data", "dist")
            .dialect(2)
        )
        result = self._r.ft(self._index).search(
            query, query_params={"v": np.asarray(vector, dtype=np.float32).tobytes()}
        )
        if not result.docs:
            return None
        doc = result.docs[0]
        return str(doc.question), str(doc.data), 1.0 - float(doc.dist)  # cosine distance -> similarity

    def put(self, question, vector, lang, version, payload, ttl) -> None:
        import numpy as np

        self._ensure_index()
        key = f"{self._prefix}:s:{uuid.uuid4().hex}"
        self._r.hset(key, mapping={
            "question": question, "lang": lang, "ver": version, "data": payload,
            "vec": np.asarray(vector, dtype=np.float32).tobytes(),
        })
        self._r.pexpire(key, int(ttl * 1000))

    def flush(self) -> None:
        for key in self._r.scan_iter(match=f"{self._prefix}:*", count=500):
            self._r.delete(key)
        self._ready = False


# --- the cache ---------------------------------------------------------------------------------


@dataclass
class Lookup:
    status: Status
    response: ChatResponse | None = None
    similarity: float | None = None  # of the nearest entry, whether or not it was a hit
    matched_question: str | None = None
    guard_ok: bool | None = None  # entity guard verdict for the nearest entry
    lookup_ms: float = 0.0
    store_attempted: bool = False
    stored: bool = False
    shadow_answer_match: bool | None = None
    shadow_citations_match: bool | None = None
    shadow_agree: bool | None = None
    vector: list[float] | None = field(default=None, repr=False)
    candidate_payload: str | None = field(default=None, repr=False)

    @property
    def hit(self) -> bool:
        return self.status in ("hit_exact", "hit_semantic")


class SemanticCache:
    def __init__(
        self,
        backend: CacheBackend,
        embed: Callable[[str], list[float]],
        *,
        version: Callable[[], str | None],
        threshold: float = config.SEMANTIC_CACHE_THRESHOLD,
        ttl_seconds: float = config.SEMANTIC_CACHE_TTL_SECONDS,
        shadow: bool = False,
        max_failures: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.backend, self._embed, self._version = backend, embed, version
        self.threshold, self.ttl, self.shadow = threshold, ttl_seconds, shadow
        self._max_failures, self._cooldown, self._clock = max_failures, cooldown_seconds, clock
        self._failures = 0
        self._open_until = 0.0
        self._lock = threading.Lock()
        self._stats: dict[str, int] = {}

    # ---- bookkeeping ----

    def _count(self, name: str) -> None:
        with self._lock:
            self._stats[name] = self._stats.get(name, 0) + 1

    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def _failed(self, exc: Exception) -> None:
        self._count("errors")
        with self._lock:
            self._failures += 1
            if self._failures >= self._max_failures:
                self._open_until = self._clock() + self._cooldown
                self._failures = 0
        logger.warning("semantic cache error, bypassing: %s: %s", type(exc).__name__, exc)

    def _succeeded(self) -> None:
        with self._lock:
            self._failures = 0

    # ---- lookup / store ----

    def lookup(self, query: str, lang: str) -> Lookup:
        t0 = time.perf_counter()
        if self._clock() < self._open_until:
            return self._done(Lookup("bypass"), t0)
        try:
            version = self._version()
            if not version:
                return self._done(Lookup("bypass"), t0)

            payload = self.backend.get_exact(_exact_key(query, lang, version))
            if payload is not None:
                self._succeeded()
                return self._done(Lookup("hit_exact", self._revive(payload), 1.0, query, True), t0)

            vector = self._embed(query)
            nearest = self.backend.nearest(vector, lang, version)
            self._succeeded()
            if nearest is None:
                return self._done(Lookup("miss", vector=vector), t0)
            question, payload, similarity = nearest
            guard_ok = entity_signature(query) == entity_signature(question)
            if similarity < self.threshold:
                return self._done(
                    Lookup("miss", None, similarity, question, guard_ok, vector=vector,
                           candidate_payload=payload),
                    t0,
                )
            if not guard_ok:
                return self._done(
                    Lookup("guard_reject", None, similarity, question, False, vector=vector,
                           candidate_payload=payload),
                    t0,
                )
            candidate = self._revive(payload)
            return self._done(
                Lookup("hit_semantic", candidate, similarity, question, True, vector=vector,
                       candidate_payload=payload),
                t0,
            )
        except Exception as exc:  # Redis down, embedder failed, bad payload ...
            self._failed(exc)
            return self._done(Lookup("bypass"), t0)

    def store(self, query: str, lang: str, response: ChatResponse, vector: list[float] | None = None) -> bool:
        if not is_cacheable(response):
            self._count("not_cacheable")
            return False
        try:
            version = self._version()
            if not version:
                return False
            payload = response.model_dump_json()
            self.backend.set_exact(_exact_key(query, lang, version), payload, self.ttl)
            self.backend.put(query, vector if vector is not None else self._embed(query), lang, version,
                             payload, self.ttl)
            self._succeeded()
            self._count("stored")
            return True
        except Exception as exc:
            self._failed(exc)
            return False

    def get_or_compute(
        self, query: str, lang: str, compute: Callable[[], ChatResponse]
    ) -> tuple[ChatResponse, Lookup]:
        """The cached answer for this question, or `compute()` (stored for next time)."""
        lookup = self.lookup(query, lang)
        if lookup.hit and not self.shadow and lookup.response is not None:
            return lookup.response, lookup
        fresh = compute()
        if lookup.hit and self.shadow and lookup.response is not None:
            lookup.shadow_answer_match = normalize_query(lookup.response.answer) == normalize_query(fresh.answer)
            lookup.shadow_citations_match = (
                {c.url for c in lookup.response.citations} == {c.url for c in fresh.citations}
            )
            lookup.shadow_agree = lookup.shadow_answer_match and lookup.shadow_citations_match
            self._count("shadow_agree" if lookup.shadow_agree else "shadow_disagree")
            logger.info(
                "[Cache] shadow would_hit sim=%.3f answer_match=%s citations_match=%s",
                lookup.similarity or 0.0,
                lookup.shadow_answer_match,
                lookup.shadow_citations_match,
            )
        if lookup.status != "bypass" and not lookup.hit:
            lookup.store_attempted = True
            lookup.stored = self.store(query, lang, fresh, lookup.vector)
        return fresh, lookup

    # ---- helpers ----

    def _revive(self, payload: str) -> ChatResponse:
        response = ChatResponse.model_validate_json(payload)
        return response.model_copy(update={"message_id": str(uuid.uuid4())})

    def _done(self, lookup: Lookup, t0: float) -> Lookup:
        lookup.lookup_ms = (time.perf_counter() - t0) * 1000.0
        self._count(lookup.status if not (self.shadow and lookup.hit) else f"shadow_{lookup.status}")
        sim = f"{lookup.similarity:.3f}" if lookup.similarity is not None else "-"
        logger.info("[Cache] status=%s sim=%s lookup_ms=%.1f", lookup.status, sim, lookup.lookup_ms)
        return lookup


# --- production wiring ---------------------------------------------------------------------------


class IndexVersion:
    """The version a cached answer is valid for: the collection behind the Qdrant alias, the model
    and the schema number. The alias is re-read at most every `refresh_seconds`, so a rebuilt index
    invalidates the cache within seconds without a Qdrant call per question."""

    def __init__(self, get_store: Callable[[], Any], model: str = "", refresh_seconds: float = 10.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._get_store, self._model = get_store, model
        self._refresh, self._clock = refresh_seconds, clock
        self._value: str | None = None
        self._read_at = float("-inf")

    def __call__(self) -> str | None:
        now = self._clock()
        if self._value is None or now - self._read_at >= self._refresh:
            target = self._get_store()._target()  # noqa: SLF001 - the collection behind the alias
            self._value = (
                hashlib.sha1(f"{target}|{self._model}|{SCHEMA_VERSION}".encode()).hexdigest()[:12]
                if target
                else None
            )
            self._read_at = now
        return self._value


def build_semantic_cache(pipeline: Any) -> SemanticCache | None:
    """The cache for the knowledge tool, or None when it is off (SEMANTIC_CACHE_ENABLED) or the
    pipeline has no live retriever to take the embedder and the index version from."""
    if not config.SEMANTIC_CACHE_ENABLED:
        return None
    inner = getattr(getattr(pipeline, "retriever", None), "retriever", None)
    if inner is None or not hasattr(inner, "get_embedder") or not hasattr(inner, "get_vector_store"):
        return None
    llm = getattr(pipeline, "llm", None)
    model = str(getattr(llm, "model", "") or getattr(getattr(llm, "inner", None), "model", ""))
    backend = RedisBackend(config.REDIS_URL, dim=config.EMBEDDING_DIM,
                           timeout=config.SEMANTIC_CACHE_TIMEOUT_MS / 1000.0)
    return SemanticCache(
        backend,
        lambda text: inner.get_embedder().embed_query(text),
        version=IndexVersion(inner.get_vector_store, model),
        threshold=config.SEMANTIC_CACHE_THRESHOLD,
        ttl_seconds=config.SEMANTIC_CACHE_TTL_SECONDS,
        shadow=config.SEMANTIC_CACHE_SHADOW,
    )


__all__ = [
    "CacheBackend", "InMemoryBackend", "IndexVersion", "Lookup", "RedisBackend", "SemanticCache",
    "build_semantic_cache", "entity_signature", "is_cacheable", "normalize_query",
]