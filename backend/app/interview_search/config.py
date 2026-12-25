"""Isolated environment-driven configuration for the Interview Experience Search Tool.

Follows the repository's ``os.environ`` convention without modifying ``app/config.py`` or ``.env``.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from app.config import load_env_file

# Reuse the repo's existing .env loader convention (real env vars always win).
_REPO_ROOT = Path(__file__).resolve().parents[3]
for _env_candidate in (_REPO_ROOT / ".env", Path(__file__).resolve().parents[2] / ".env"):
    load_env_file(_env_candidate)

DEFAULT_DB_PATH: str = str(_REPO_ROOT / ".sessions" / "interview_experiences.sqlite")


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _str_env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class InterviewSearchConfig:
    """Configuration values for live search, extraction, timeouts, and historical storage."""

    tavily_api_key: str = ""
    tavily_base_url: str = "https://api.tavily.com"
    search_depth: str = "basic"  # "basic" (1 credit) or "advanced" (2 credits)
    extract_depth: str = "basic"  # "basic" or "advanced"
    request_timeout: float = 20.0
    extract_timeout: float = 25.0
    max_queries_per_request: int = 6
    max_results_per_query: int = 5
    max_results_cap: int = 25
    max_extract_urls: int = 10
    max_retries: int = 2
    db_path: str = DEFAULT_DB_PATH
    preferred_domains: tuple[str, ...] = ()
    excluded_domains: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> "InterviewSearchConfig":
        preferred_raw = _str_env("INTERVIEW_SEARCH_INCLUDE_DOMAINS", "")
        excluded_raw = _str_env("INTERVIEW_SEARCH_EXCLUDE_DOMAINS", "")
        return cls(
            tavily_api_key=_str_env("TAVILY_API_KEY", ""),
            tavily_base_url=_str_env("TAVILY_BASE_URL", "https://api.tavily.com").rstrip("/"),
            search_depth=_str_env("TAVILY_SEARCH_DEPTH", "basic").lower() or "basic",
            extract_depth=_str_env("TAVILY_EXTRACT_DEPTH", "basic").lower() or "basic",
            request_timeout=max(1.0, _float_env("INTERVIEW_SEARCH_TIMEOUT", 20.0)),
            extract_timeout=max(1.0, _float_env("INTERVIEW_SEARCH_EXTRACT_TIMEOUT", 25.0)),
            max_queries_per_request=max(1, min(10, _int_env("INTERVIEW_SEARCH_MAX_QUERIES", 6))),
            max_results_per_query=max(1, min(10, _int_env("INTERVIEW_SEARCH_RESULTS_PER_QUERY", 5))),
            max_results_cap=max(1, min(50, _int_env("INTERVIEW_SEARCH_MAX_RESULTS_CAP", 25))),
            max_extract_urls=max(0, min(20, _int_env("INTERVIEW_SEARCH_MAX_EXTRACT_URLS", 10))),
            max_retries=max(0, min(3, _int_env("INTERVIEW_SEARCH_MAX_RETRIES", 2))),
            db_path=_str_env("INTERVIEW_SEARCH_DB_PATH", DEFAULT_DB_PATH) or DEFAULT_DB_PATH,
            preferred_domains=tuple(d.strip() for d in preferred_raw.split(",") if d.strip()),
            excluded_domains=tuple(d.strip() for d in excluded_raw.split(",") if d.strip()),
        )

    def has_tavily_key(self) -> bool:
        return bool(self.tavily_api_key and self.tavily_api_key.strip())

    def __repr__(self) -> str:
        # Never expose API keys in logs, exceptions, or repr output.
        masked_key = "***configured***" if self.has_tavily_key() else ""
        return (
            f"InterviewSearchConfig(tavily_api_key={masked_key!r}, "
            f"tavily_base_url={self.tavily_base_url!r}, "
            f"search_depth={self.search_depth!r}, "
            f"extract_depth={self.extract_depth!r}, "
            f"request_timeout={self.request_timeout!r}, "
            f"max_queries_per_request={self.max_queries_per_request!r}, "
            f"db_path={self.db_path!r})"
        )
