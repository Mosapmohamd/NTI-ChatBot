"""LLM clients: Groq (cloud) when GROQ_API_KEY is set, otherwise Ollama (local).

Deterministic: temperature 0, no streaming."""

import logging
import math
import os
import re
import time

import httpx

from app.config import LLM_MODEL, OLLAMA_URL

_THINK = re.compile(r"<think>.*?</think>", re.S)

logger = logging.getLogger(__name__)

MAX_RETRIES = 2  # after a 429
MAX_RETRY_WAIT_S = 8.0  # in total, per call: a visitor is waiting
DEFAULT_RETRY_AFTER_S = 10  # what we tell the visitor when the provider names no time


class LLMBusyError(Exception):
    """The provider is rate limited, failing or unreachable: worth trying again later."""

    def __init__(self, message: str, retry_after: int = DEFAULT_RETRY_AFTER_S):
        super().__init__(message)
        self.retry_after = retry_after


def _asked_wait(response) -> float | None:
    try:
        seconds = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return seconds if 0 <= seconds < math.inf else None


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
                 client: httpx.Client | None = None, timeout: float = 120.0,
                 fallback_model: str = "", sleep=time.sleep):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.fallback_model = fallback_model
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self.client = client or httpx.Client(timeout=timeout)
        self._sleep = sleep

    def _send(self, payload: dict):
        try:
            return self.client.post(f"{self.base_url}/chat/completions", headers=self._headers, json=payload)
        except httpx.TransportError as exc:
            logger.warning("LLM provider unreachable (model=%s): %s: %s", payload["model"], type(exc).__name__, exc)
            raise LLMBusyError("LLM provider unreachable") from exc

    def post(self, payload: dict):
        """One chat completion. A 429 is retried as the provider asks, within MAX_RETRY_WAIT_S, then
        sent once to the fallback model. Raises LLMBusyError when that does not help, or on a 5xx."""
        waited = 0.0
        for attempt in range(MAX_RETRIES + 1):
            r = self._send(payload)
            if r.status_code != 429 or attempt == MAX_RETRIES:
                break
            asked = _asked_wait(r)
            delay = 2.0 * (attempt + 1) if asked is None else asked
            if waited + delay > MAX_RETRY_WAIT_S:  # retrying sooner would only be refused again
                break
            self._sleep(delay)
            waited += delay
        if r.status_code != 429 and r.status_code < 500:
            r.raise_for_status()
            return r
        logger.warning("LLM provider answered %s (model=%s): %s", r.status_code, payload["model"], r.text[:500])
        if r.status_code == 429 and self.fallback_model and self.fallback_model != payload["model"]:
            other = self._send({**payload, "model": self.fallback_model})
            if other.status_code < 300:
                return other
            logger.warning("LLM fallback model %s answered %s: %s",
                           self.fallback_model, other.status_code, other.text[:500])
        asked = _asked_wait(r)
        retry_after = DEFAULT_RETRY_AFTER_S if asked is None else min(max(math.ceil(asked), 1), 3600)
        raise LLMBusyError(f"LLM provider answered {r.status_code}", retry_after)

    def __call__(self, messages: list[dict]) -> str:
        payload = {"model": self.model, "messages": messages, "temperature": 0, "stream": False}
        r = self.post(payload)
        choice = r.json()["choices"][0]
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
                       os.environ.get("GROQ_BASE_URL", "").strip() or "https://api.groq.com/openai/v1",
                       fallback_model=os.environ.get("LLM_FALLBACK_MODEL", "").strip())
    return OllamaLLM(timeout=timeout)
