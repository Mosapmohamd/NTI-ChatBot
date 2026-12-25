"""Tavily REST API adapter implementing ``SearchProvider``.

Official documentation reference: https://docs.tavily.com/
- Search endpoint: ``POST https://api.tavily.com/search``
- Extract endpoint: ``POST https://api.tavily.com/extract``
- Auth header: ``Authorization: Bearer <TAVILY_API_KEY>``

Never logs or exposes API keys in error messages.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
import time
from typing import Any

import httpx

from app.interview_search.config import InterviewSearchConfig
from app.interview_search.providers.base import (
    ConfigurationError,
    ExtractedPage,
    ExtractionResult,
    ProviderError,
    RateLimitError,
    SearchHit,
    SearchTimeoutError,
)
from app.interview_search.url_utils import is_search_result_url, validate_public_url

logger = logging.getLogger(__name__)


def _sanitize_error_message(message: str, api_key: str) -> str:
    """Strip any accidental occurrence of the API key from error strings."""
    cleaned = message
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    return cleaned


def _safe_float_score(raw: Any) -> float:
    """Parse provider relevance scores safely; malformed values fall back to 0.0."""
    if raw is None or isinstance(raw, bool):
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return value


class TavilyProvider:
    """Search and content extraction adapter for Tavily REST API using ``httpx``."""

    name = "tavily"

    def __init__(
        self,
        config: InterviewSearchConfig | None = None,
        *,
        api_key: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._config = config or InterviewSearchConfig.from_env()
        self._api_key = (self._config.tavily_api_key if api_key is None else api_key).strip()
        self._base_url = self._config.tavily_base_url.rstrip("/")
        self._client = client

    def _require_key(self) -> str:
        if not self._api_key:
            raise ConfigurationError(
                "TAVILY_API_KEY is not configured. Set the TAVILY_API_KEY environment variable "
                "to enable live interview experience search."
            )
        return self._api_key

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._require_key()}",
            "Content-Type": "application/json",
        }

    def _post_with_retry(self, endpoint: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        api_key = self._require_key()
        url = f"{self._base_url}{endpoint}"
        headers = self._headers()
        own_client = self._client is None
        client = self._client or httpx.Client(timeout=timeout, follow_redirects=False)
        last_error: Exception | None = None

        try:
            for attempt in range(self._config.max_retries + 1):
                try:
                    response = client.post(url, headers=headers, json=payload, timeout=timeout)
                except httpx.TimeoutException as exc:
                    last_error = exc
                    if attempt >= self._config.max_retries:
                        raise SearchTimeoutError(
                            f"Tavily request to {endpoint} timed out after {timeout:.1f}s."
                        ) from None
                    continue
                except httpx.HTTPError as exc:
                    safe_msg = _sanitize_error_message(str(exc), api_key)
                    raise ProviderError(
                        f"Tavily network error on {endpoint}: {safe_msg}"
                    ) from None

                if response.status_code == 429:
                    retry_after_raw = (
                        response.headers.get("retry-after")
                        or response.headers.get("Retry-After")
                    )
                    retry_after: float | None = None
                    if retry_after_raw:
                        try:
                            retry_after = float(retry_after_raw)
                        except ValueError:
                            retry_after = None
                    if attempt < self._config.max_retries:
                        delay = min(max(retry_after or (1.5 * (attempt + 1)), 0.1), 5.0)
                        time.sleep(delay)
                        continue
                    raise RateLimitError(
                        "Tavily rate limit exceeded (HTTP 429). Please retry shortly.",
                        retry_after=retry_after,
                    )

                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("location") or ""
                    if not validate_public_url(location):
                        raise ProviderError(
                            f"Tavily API redirect on {endpoint} pointed to an unsafe or invalid URL."
                        )
                    raise ProviderError(
                        f"Tavily API returned an unexpected redirect (HTTP {response.status_code})."
                    )

                if response.status_code in (401, 403):
                    raise ConfigurationError(
                        f"Tavily authentication failed (HTTP {response.status_code}). "
                        "Verify that TAVILY_API_KEY is valid."
                    )

                if response.status_code >= 400:
                    raise ProviderError(
                        f"Tavily API error on {endpoint} (HTTP {response.status_code})."
                    )

                try:
                    data = response.json()
                except ValueError:
                    raise ProviderError(
                        f"Tavily returned invalid JSON from {endpoint}."
                    ) from None

                if not isinstance(data, dict):
                    raise ProviderError(
                        f"Tavily returned an unexpected payload type from {endpoint}."
                    )
                return data
        finally:
            if own_client:
                client.close()

        raise ProviderError(
            f"Tavily request to {endpoint} failed: {_sanitize_error_message(str(last_error), api_key)}"
        )

    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        include_domains: Sequence[str] | None = None,
        exclude_domains: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        """Execute ``POST /search`` and return normalized hits with valid public URLs."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []

        bounded_max = max(1, min(10, int(max_results)))
        payload: dict[str, Any] = {
            "query": cleaned_query,
            "search_depth": self._config.search_depth if self._config.search_depth in ("basic", "advanced") else "basic",
            "topic": "general",
            "max_results": bounded_max,
            "include_answer": False,
            "include_raw_content": False,
        }
        if include_domains:
            payload["include_domains"] = [d for d in include_domains if d]
        if exclude_domains:
            payload["exclude_domains"] = [d for d in exclude_domains if d]

        data = self._post_with_retry("/search", payload, self._config.request_timeout)
        hits: list[SearchHit] = []
        for item in data.get("results") or []:
            if not isinstance(item, dict):
                continue
            raw_url = str(item.get("url") or "").strip()
            if not validate_public_url(raw_url):
                continue
            if is_search_result_url(raw_url):
                logger.debug("Skipping search-results listing URL returned by provider: %s", raw_url)
                continue
            hits.append(
                SearchHit(
                    url=raw_url,
                    title=(str(item["title"]).strip() if item.get("title") else None),
                    content=str(item.get("content") or "").strip(),
                    score=_safe_float_score(item.get("score")),
                    published_at=(str(item["published_date"]).strip() if item.get("published_date") else None),
                    raw_content=(str(item["raw_content"]) if item.get("raw_content") else None),
                    query=cleaned_query,
                )
            )
        return hits

    def extract(
        self,
        urls: Sequence[str],
        *,
        query: str | None = None,
    ) -> ExtractionResult:
        """Execute ``POST /extract`` for up to 20 valid public URLs per request."""
        valid_urls: list[str] = []
        failed: dict[str, str] = {}
        seen: set[str] = set()
        for raw_url in urls:
            u = (raw_url or "").strip()
            if not validate_public_url(u):
                if u:
                    failed[u] = "Invalid or non-public URL."
                continue
            if is_search_result_url(u):
                failed[u] = "Search-results listing URL cannot be used as original source."
                continue
            if u not in seen:
                seen.add(u)
                valid_urls.append(u)

        if not valid_urls:
            return ExtractionResult(pages={}, failed=failed)

        # Tavily Extract supports at most 20 URLs per request.
        batch = valid_urls[: min(20, max(1, self._config.max_extract_urls or 20))]
        payload: dict[str, Any] = {
            "urls": batch,
            "extract_depth": self._config.extract_depth if self._config.extract_depth in ("basic", "advanced") else "basic",
            "format": "markdown",
            "timeout": min(60.0, max(1.0, self._config.extract_timeout)),
        }
        if query and query.strip():
            payload["query"] = query.strip()
            payload["chunks_per_source"] = 3

        data = self._post_with_retry("/extract", payload, self._config.extract_timeout)

        pages: dict[str, ExtractedPage] = {}
        for item in data.get("results") or []:
            if not isinstance(item, dict):
                continue
            u = str(item.get("url") or "").strip()
            content = str(item.get("raw_content") or "").strip()
            if u and content:
                pages[u] = ExtractedPage(url=u, raw_content=content, success=True)
            elif u:
                failed[u] = "Extracted content was empty."

        for item in data.get("failed_results") or []:
            if not isinstance(item, dict):
                continue
            u = str(item.get("url") or "").strip()
            err = str(item.get("error") or "Page could not be extracted.").strip()
            if u:
                failed[u] = err

        return ExtractionResult(pages=pages, failed=failed)
