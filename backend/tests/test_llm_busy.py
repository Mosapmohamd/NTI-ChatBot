"""What happens when the LLM provider is rate limited or down. A fake provider answers over httpx."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.assistant.graph import build_main_assistant
from app.assistant.llm_adapter import ProjectToolCallingLLM
from app.assistant.session_store import SessionStore
from app.chat.llm import GroqLLM, LLMBusyError, make_llm
from app.chat.rag_pipeline import RagPipeline
from app.contract import RetrievedChunk
from app.main import create_app

BUSY = "The assistant is busy, please try again in a moment"


def ok(content="fine", tool_calls=None):
    message = {"content": content, **({"tool_calls": tool_calls} if tool_calls else {})}
    return httpx.Response(200, json={"choices": [{"message": message}]})


def limited(retry_after=None):
    headers = {} if retry_after is None else {"retry-after": str(retry_after)}
    return httpx.Response(429, headers=headers, json={"error": {"message": "secret provider text"}})


class Provider:
    """Answers with the queued replies in order and records each request."""

    def __init__(self, *replies):
        self.replies, self.requests, self.slept = list(replies), [], []

    def __call__(self, request):
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0) if self.replies else ok()
        if isinstance(reply, Exception):
            raise reply
        return reply

    def llm(self, **kwargs):
        return GroqLLM("gsk_test", "main-model", client=httpx.Client(transport=httpx.MockTransport(self)),
                       sleep=self.slept.append, **kwargs)

    @property
    def models(self):
        return [r["model"] for r in self.requests]


def test_a_429_is_retried_after_the_time_the_provider_asks_for():
    provider = Provider(limited(2), limited(3), ok("hello"))
    assert provider.llm()([]) == "hello"
    assert provider.slept == [2.0, 3.0]


def test_after_two_retries_it_gives_up():
    provider = Provider(limited(1), limited(1), limited(7))
    with pytest.raises(LLMBusyError) as error:
        provider.llm()([])
    assert len(provider.requests) == 3
    assert error.value.retry_after == 7


def test_it_never_waits_more_than_eight_seconds_in_total():
    provider = Provider(limited(5), limited(5))
    with pytest.raises(LLMBusyError):
        provider.llm()([])
    assert provider.slept == [5.0]
    assert len(provider.requests) == 2, "retrying before Retry-After would only be refused again"


def test_a_long_retry_after_is_not_waited_for():
    provider = Provider(limited(3600))
    with pytest.raises(LLMBusyError) as error:
        provider.llm()([])
    assert provider.slept == [] and error.value.retry_after == 3600


def test_without_retry_after_it_backs_off_briefly():
    provider = Provider(limited(), limited(), ok("hello"))
    assert provider.llm()([]) == "hello"
    assert sum(provider.slept) <= 8 and len(provider.slept) == 2


def test_the_fallback_model_is_tried_once_after_the_retries():
    provider = Provider(limited(1), limited(1), limited(1), ok("from fallback"))
    assert provider.llm(fallback_model="small-model")([]) == "from fallback"
    assert provider.models == ["main-model"] * 3 + ["small-model"]


def test_a_failing_fallback_still_ends_busy():
    provider = Provider(limited(3600), httpx.Response(404, json={"error": "no such model"}))
    with pytest.raises(LLMBusyError):
        provider.llm(fallback_model="small-model")([])
    assert provider.models == ["main-model", "small-model"]


@pytest.mark.parametrize("failure", [httpx.Response(500), httpx.Response(503), httpx.ConnectError("boom")])
def test_server_errors_and_network_failures_are_busy_without_retry_or_fallback(failure):
    provider = Provider(failure)
    with pytest.raises(LLMBusyError):
        provider.llm(fallback_model="small-model")([])
    assert len(provider.requests) == 1


def test_the_tool_calling_request_follows_the_same_rules():
    provider = Provider(limited(1), limited(1), limited(1), ok("from fallback"))
    bound = ProjectToolCallingLLM(provider.llm(fallback_model="small-model")).bind_tools([])
    assert bound.invoke([]).content == "from fallback"
    assert provider.models[-1] == "small-model"


def test_the_fallback_model_comes_from_the_environment_and_is_off_when_empty(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "")
    assert make_llm().fallback_model == ""
    monkeypatch.setenv("LLM_FALLBACK_MODEL", " small-model ")
    assert make_llm().fallback_model == "small-model"


class Retriever:
    def retrieve(self, query, top_k=5):
        return [RetrievedChunk(text="HireReady is a training program for graduates.", title="HireReady",
                               url="https://www.nti.sci.eg/dey/HireReady.html", score=0.9, kind="page")]


def knowledge_call():
    return ok("", [{"id": "call_1", "type": "function",
                    "function": {"name": "knowledge", "arguments": '{"query": "HireReady", "lang": "en"}'}}])


@pytest.fixture
def app_with(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "")

    def make(provider):
        assistant = build_main_assistant(
            RagPipeline(Retriever(), provider.llm()),
            llm=ProjectToolCallingLLM(provider.llm()),
            session_store=SessionStore(tmp_path / "sessions.sqlite"),
            summary_llm=lambda messages: "",
            rewrite_llm=lambda messages: "HireReady",
            complaint_llm=lambda messages: "",
        )
        return TestClient(create_app(get_assistant=lambda: assistant))

    return make


def ask(client, message="What is HireReady?"):
    return client.post("/chat", json={"session_id": "s1", "message": message, "lang": "en"})


@pytest.mark.parametrize("failure", [limited(30), httpx.Response(502, text="bad gateway")])
def test_chat_answers_503_with_a_friendly_detail_and_logs_the_cause(app_with, caplog, failure):
    response = ask(app_with(Provider(failure)))
    assert response.status_code == 503
    assert response.json() == {"detail": BUSY}
    assert int(response.headers["retry-after"]) >= 1
    assert "groq.com" not in response.text and "secret provider text" not in response.text
    assert str(failure.status_code) in caplog.text


def test_other_provider_errors_do_not_leak_the_url_either(app_with):
    response = ask(app_with(Provider(httpx.Response(401, json={"error": "bad key"}))))
    assert response.status_code == 502
    assert "groq.com" not in response.text and "401" not in response.text


def test_the_chat_still_works_after_the_provider_failed_in_the_middle_of_a_turn(app_with):
    provider = Provider(knowledge_call(), httpx.Response(500))
    client = app_with(provider)
    assert ask(client).status_code == 503

    provider.replies = [knowledge_call(), ok("It trains graduates. [1]")]
    provider.requests.clear()
    assert ask(client).status_code == 200

    sent = provider.requests[0]["messages"]
    called = [c["id"] for m in sent for c in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in sent if m["role"] == "tool"]
    assert called == answered, "a provider rejects a tool call that was never answered"
