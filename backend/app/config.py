"""Settings read from environment variables (defaults from the plan)."""

import os


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# Below this retrieval score the bot refuses and links to Contact Us (tune in Task 5.3).
MIN_SCORE: float = _float("MIN_SCORE", 0.35)
# BGE-M3 dense vector size.
EMBEDDING_DIM: int = _int("EMBEDDING_DIM", 1024)
# Citations and crawling are limited to this domain.
ALLOWED_SOURCE_DOMAIN: str = os.environ.get("ALLOWED_SOURCE_DOMAIN", "nti.sci.eg")
