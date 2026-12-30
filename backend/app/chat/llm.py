"""LLM clients: Groq (cloud) when GROQ_API_KEY is set, otherwise Ollama (local).

Deterministic: temperature 0, no streaming."""

import logging
import os
import re
import time

import httpx

from app.config import LLM_MODEL, OLLAMA_URL

_THINK = re.compile(r"<think>.*?</think>", re.S)
logger = logging.getLogger(__name__)


def log_prompt_cache_usage(provider: str, model: str, data: dict) -> dict[str, int] | None:
    """Log prompt prefix cache hit metrics from OpenAI-compatible usage payloads."""
    try:
        usage = data.get("usage") if isinstance(data, dict) else None
        if not isinstance(usage, dict):
            return None
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        details = usage.get("prompt_tokens_details")
        raw_cached = details.get("cached_tokens") if isinstance(details, dict) else None
        if raw_cached is None:
            raw_cached = usage.get("cached_tokens")
        cached_tokens = int(raw_cached or 0)
        if cached_tokens > 0:
            logger.info(
                "[PromptCache] provider=%s model=%s cached_tokens=%d/%d",
                provider,
                model,
                cached_tokens,
                prompt_tokens,
            )
        else:
            logger.debug(
                "[PromptCache] provider=%s model=%s cached_tokens=0/%d",
                provider,
                model,
                prompt_tokens,
            )
        return {"prompt_tokens": prompt_tokens, "cached_tokens": cached_tokens}
    except Exception:
        return None


class OllamaLLM:
    def __init__(self, base_url: str = OLLAMA_URL, model: str = LLM_MODEL,
                 client: httpx.Client | None = None, timeout: float = 600.0):
        self.base_url, self.model = base_url.rstrip("/"), model
        self.client = client or httpx.Client(timeout=timeout)

    def __call__(self, messages: list[dict]) -> str:
        r = self.client.post(f"{self.base_url}/api/chat", json={
            "model": self.model, "messages": messages, "stream": False,
            "think": False, "options": {"temperature": 0, "num_ctx": 8192}})
        r.raise_for_status()
        return _THINK.sub("", r.json()["message"]["content"]).strip()


class GroqLLM:
    """Groq's OpenAI-compatible chat API."""

    def __init__(self, api_key: str, model: str, base_url: str = "https://api.groq.com/openai/v1",
                 client: httpx.Client | None = None, timeout: float = 120.0):
        self.model, self.base_url = model, base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self.client = client or httpx.Client(timeout=timeout)

    def __call__(self, messages: list[dict]) -> str:
        payload = {"model": self.model, "messages": messages, "temperature": 0, "stream": False}
        r = None
        for attempt in range(3):
            r = self.client.post(f"{self.base_url}/chat/completions", headers=self._headers, json=payload)
            if r.status_code != 429 or attempt == 2:
                break
            retry_after = r.headers.get("retry-after") or r.headers.get("Retry-After")
            try:
                delay = min(max(float(retry_after), 1.0), 12.0) if retry_after else 3.0 * (attempt + 1)
            except ValueError:
                delay = 3.0 * (attempt + 1)
            time.sleep(delay)
        assert r is not None
        r.raise_for_status()
        data = r.json()
        log_prompt_cache_usage("groq", self.model, data)
        choice = data["choices"][0]
        text = _THINK.sub("", choice["message"].get("content") or "").strip()
        if not text:  # an empty reply would otherwise look like a normal refusal
            raise RuntimeError(f"Groq returned an empty reply (finish_reason={choice.get('finish_reason')}, "
                               f"model={self.model})")
        return text


def make_llm(timeout: float = 600.0):
    """Groq if GROQ_API_KEY is set (in .env or the environment), else local Ollama."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return GroqLLM(key, os.environ.get("GROQ_MODEL", "").strip() or "qwen/qwen3.8-27b",
                       os.environ.get("GROQ_BASE_URL", "").strip() or "https://api.groq.com/openai/v1")
    return OllamaLLM(timeout=timeout)
