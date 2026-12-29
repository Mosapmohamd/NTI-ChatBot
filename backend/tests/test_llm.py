import json

import httpx

from app.chat.llm import OllamaLLM


def make(handler):
    return OllamaLLM(base_url="http://ollama:11434", model="gemma3:4b",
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
    assert b["model"] == "gemma3:4b" and b["stream"] is False and b["think"] is False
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
        assert importlib.reload(config).LLM_MODEL == "gemma3:4b"
    finally:
        monkeypatch.undo()
        importlib.reload(config)


# ---- Groq + provider choice ----
import json as _json


def make_groq(handler, **kw):
    from app.chat.llm import GroqLLM
    return GroqLLM(api_key="gsk_test", model="qwen/qwen3.8-27b", base_url="https://api.groq.com/openai/v1/",
                   client=httpx.Client(transport=httpx.MockTransport(handler)), **kw)


def test_groq_posts_openai_style_request_with_bearer_key():
    seen = {}

    def handler(req):
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers["authorization"], _json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello [1]"}}]})

    assert make_groq(handler)([{"role": "user", "content": "hi"}]) == "hello [1]"
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["auth"] == "Bearer gsk_test"
    assert seen["body"]["model"] == "qwen/qwen3.8-27b" and seen["body"]["temperature"] == 0
    assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}]


def test_groq_strips_think_blocks_and_raises_on_http_error():
    import pytest
    ok = lambda req: httpx.Response(200, json={"choices": [{"message": {"content": "<think>x</think>\nA [1]"}}]})
    assert make_groq(ok)([]) == "A [1]"
    from app.chat.llm import LLMBusyError
    with pytest.raises(LLMBusyError):
        make_groq(lambda req: httpx.Response(429), sleep=lambda s: None)([])


def test_groq_http_error_does_not_leak_the_api_key():
    import pytest
    with pytest.raises(httpx.HTTPStatusError) as e:
        make_groq(lambda req: httpx.Response(401, json={"error": {"message": "bad key"}}))([])
    assert "401" in str(e.value) and "gsk_test" not in str(e.value)


def test_make_llm_uses_groq_when_a_key_is_set(monkeypatch):
    from app.chat.llm import GroqLLM, make_llm
    monkeypatch.setenv("GROQ_API_KEY", "gsk_abc")
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    llm = make_llm()
    assert isinstance(llm, GroqLLM) and llm.model == "qwen/qwen3.8-27b"


def test_make_llm_falls_back_to_ollama_when_key_missing_or_blank(monkeypatch):
    from app.chat.llm import make_llm
    for value in (None, "", "   "):
        if value is None:
            monkeypatch.delenv("GROQ_API_KEY", raising=False)
        else:
            monkeypatch.setenv("GROQ_API_KEY", value)
        assert isinstance(make_llm(), OllamaLLM)


def test_groq_empty_reply_is_an_error_not_a_silent_refusal():
    import pytest
    body = {"choices": [{"finish_reason": "length", "message": {"content": "", "reasoning": "thinking..."}}]}
    with pytest.raises(RuntimeError) as e:
        make_groq(lambda req: httpx.Response(200, json=body))([])
    assert "empty" in str(e.value) and "length" in str(e.value)


def test_groq_reply_that_is_only_a_think_block_is_also_an_error():
    import pytest
    body = {"choices": [{"finish_reason": "stop", "message": {"content": "<think>only thoughts</think>"}}]}
    with pytest.raises(RuntimeError):
        make_groq(lambda req: httpx.Response(200, json=body))([])
