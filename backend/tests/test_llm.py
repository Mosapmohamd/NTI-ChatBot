import json

import httpx

from app.chat.llm import OllamaLLM


def make(handler):
    return OllamaLLM(base_url="http://ollama:11434", model="gemma3-gpu:latest",
                     client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_posts_messages_deterministically_and_returns_content():
    seen = {}

    def handler(req):
        seen["url"], seen["body"] = str(req.url), json.loads(req.content)
        return httpx.Response(200, json={"message": {"content": "hello [1]"}})

    out = make(handler)([{"role": "user", "content": "hi"}])
    assert out == "hello [1]"
    assert seen["url"] == "http://ollama:11434/api/chat"
    b = seen["body"]
    assert b["model"] == "gemma3-gpu:latest" and b["stream"] is False and b["think"] is False
    assert b["options"]["temperature"] == 0
    assert b["messages"] == [{"role": "user", "content": "hi"}]


def test_strips_think_blocks_from_reply():
    h = lambda req: httpx.Response(200, json={"message": {"content": "<think>hmm</think>\nAnswer [1]"}})
    assert make(h)([]) == "Answer [1]"


def test_http_error_raises():
    import pytest
    with pytest.raises(httpx.HTTPStatusError):
        make(lambda req: httpx.Response(500))([])


def test_default_model_is_gemma3_gpu_when_env_is_unset(monkeypatch):
    import importlib

    from app import config

    monkeypatch.delenv("LLM_MODEL", raising=False)
    try:
        assert importlib.reload(config).LLM_MODEL == "gemma3-gpu:latest"
    finally:
        monkeypatch.undo()
        importlib.reload(config)
