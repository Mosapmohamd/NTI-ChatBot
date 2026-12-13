"""Settings read from environment variables (defaults from the plan)."""

import os


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Below this retrieval score the bot refuses and links to Contact Us (tune in Task 5.3).
MIN_SCORE: float = _float("MIN_SCORE", 0.35)
# BGE-M3 dense vector size.
EMBEDDING_DIM: int = _int("EMBEDDING_DIM", 1024)
# Citations and crawling are limited to this domain.
ALLOWED_SOURCE_DOMAIN: str = os.environ.get("ALLOWED_SOURCE_DOMAIN", "nti.sci.eg")
# Where a refusal sends the visitor (found in the scraped NTI pages).
CONTACT_URL: str = os.environ.get("CONTACT_URL", "https://www.nti.sci.eg/contact_us.html")
# Local LLM served by Ollama (Task D1 picks the final model).
OLLAMA_URL: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL: str = os.environ.get("LLM_MODEL", "gemma3-gpu:latest")

# Retrieval and query-processing defaults (Member 3).
RETRIEVAL_MODE: str = os.environ.get("RETRIEVAL_MODE", "hybrid").strip().lower()
RETRIEVAL_TOP_K: int = _int("RETRIEVAL_TOP_K", 5)
DENSE_TOP_K: int = _int("DENSE_TOP_K", 20)
SPARSE_TOP_K: int = _int("SPARSE_TOP_K", 20)
RRF_K: int = _int("RRF_K", 60)

# Mode-specific score thresholds (dense cosine, BM25 lexical, and RRF are on different scales).
DENSE_MIN_SCORE: float = _float("DENSE_MIN_SCORE", MIN_SCORE)
SPARSE_MIN_SCORE: float = _float("SPARSE_MIN_SCORE", 0.0)
HYBRID_MIN_SCORE: float = _float("HYBRID_MIN_SCORE", 0.0)

# BM25 lexical scoring parameters.
BM25_K1: float = _float("BM25_K1", 1.2)
BM25_B: float = _float("BM25_B", 0.75)

# Result selection and query-processing toggles.
MAX_CHUNKS_PER_RECORD: int = _int("MAX_CHUNKS_PER_RECORD", 2)
ENABLE_QUERY_EXPANSION: bool = _bool("ENABLE_QUERY_EXPANSION", True)
ENABLE_QUERY_REWRITING: bool = _bool("ENABLE_QUERY_REWRITING", True)
ENABLE_AUTO_FILTERS: bool = _bool("ENABLE_AUTO_FILTERS", True)
ENABLE_ADJACENT_EXPANSION: bool = _bool("ENABLE_ADJACENT_EXPANSION", False)

