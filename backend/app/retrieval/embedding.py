"""Embedding layer for the NTI ChatBot (Arabic + English).

Default model: BAAI/bge-m3 (dense, 1024-d, multilingual, 8192-token window).
BGE-M3 needs NO instruction prefix for queries or passages, and we L2-normalize
so cosine similarity == dot product.

Env vars:
  EMBEDDING_BACKEND  "bge-m3" (default) | "hash"  (hash = offline/test only)
  EMBEDDING_MODEL    HF model id (default BAAI/bge-m3)
  EMBEDDING_DIM      from app.config (default 1024)
  EMBEDDING_DEVICE   cpu | cuda | mps (default: auto)
  EMBEDDING_BATCH    batch size (default 16)
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol, Sequence

try:  
    from app.config import EMBEDDING_DIM
except ImportError:  # pragma: no cover - standalone use
    EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", 1024))

DEFAULT_MODEL = "BAAI/bge-m3"


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class BGEM3Embedder:
    """Dense BGE-M3 embeddings through sentence-transformers."""

    def __init__(self, model_name: str | None = None, device: str | None = None,
                 batch_size: int | None = None, max_seq_length: int = 1024):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.name = model_name or os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL)
        self.batch_size = batch_size or int(os.environ.get("EMBEDDING_BATCH", 16))
        device = device or os.environ.get("EMBEDDING_DEVICE") or None
        self._model = SentenceTransformer(self.name, device=device)
        # Our chunks are <= ~512 tokens; 1024 leaves headroom and saves memory.
        self._model.max_seq_length = max_seq_length
        self.dim = int(self._model.get_sentence_embedding_dimension())
        if self.dim != EMBEDDING_DIM:
            raise ValueError(
                f"model dim {self.dim} != EMBEDDING_DIM {EMBEDDING_DIM}; "
                "fix the env var or rebuild the collection"
            )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vecs = self._model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=len(texts) > 64, convert_to_numpy=True,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder. Offline tests / CI ONLY.

    Not semantic - it only matches on shared tokens - but it has the same
    interface and shape, so the whole pipeline can be exercised without
    downloading a 2 GB model.
    """

    _tok = re.compile(r"\w+", re.UNICODE)

    def __init__(self, dim: int | None = None):
        self.name = "hash-test"
        self.dim = dim or EMBEDDING_DIM

    def _one(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for t in self._tok.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)


def get_embedder(backend: str | None = None) -> Embedder:
    backend = (backend or os.environ.get("EMBEDDING_BACKEND", "bge-m3")).lower()
    if backend in ("bge-m3", "bge", "bgem3"):
        return BGEM3Embedder()
    if backend == "hash":
        return HashEmbedder()
    raise ValueError(f"unknown EMBEDDING_BACKEND: {backend!r}")
