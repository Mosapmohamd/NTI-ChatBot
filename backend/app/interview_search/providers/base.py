"""Provider-agnostic interfaces and exceptions for Interview Experience Search.

Allows adding future providers (e.g., Brave Search API) without rewriting
``service.py``, ``verifier.py``, ``store.py``, or ``ranker.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol


class ProviderError(RuntimeError):
    """Base error raised by any search/extraction provider."""

    def __init__(self, message: str, *, code: str = "provider_error") -> None:
        super().__init__(message)
        self.code = code


class ConfigurationError(ProviderError):
    """Raised when a required API key or provider setting is missing/invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="configuration_error")


class RateLimitError(ProviderError):
    """Raised when the provider rejects a request due to rate limiting (HTTP 429)."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message, code="rate_limited")
        self.retry_after = retry_after


class SearchTimeoutError(ProviderError):
    """Raised when a provider HTTP call times out."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="timeout")


@dataclass(frozen=True)
class SearchHit:
    """Normalized search result returned by any search provider."""

    url: str
    title: str | None = None
    content: str = ""
    score: float = 0.0
    published_at: str | None = None
    raw_content: str | None = None
    query: str = ""


@dataclass(frozen=True)
class ExtractedPage:
    """Normalized page content returned by a provider's extraction endpoint."""

    url: str
    raw_content: str
    success: bool = True
    error: str | None = None


@dataclass(frozen=True)
class ExtractionResult:
    """Batch extraction result separating accessible pages from failed ones."""

    pages: dict[str, ExtractedPage] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)


class SearchProvider(Protocol):
    """Protocol that every search provider adapter must implement."""

    name: str

    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        include_domains: Sequence[str] | None = None,
        exclude_domains: Sequence[str] | None = None,
    ) -> list[SearchHit]: ...

    def extract(
        self,
        urls: Sequence[str],
        *,
        query: str | None = None,
    ) -> ExtractionResult: ...
