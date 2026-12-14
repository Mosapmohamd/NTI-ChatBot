"""Local LLM client (Ollama). Deterministic: temperature 0, no streaming."""

import re

import httpx

from app.config import LLM_MODEL, OLLAMA_URL

_THINK = re.compile(r"<think>.*?</think>", re.S)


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