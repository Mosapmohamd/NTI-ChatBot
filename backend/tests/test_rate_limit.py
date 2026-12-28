"""Per-IP rate limits on the endpoints that cost money or write data."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app import config
from app.contract import ChatResponse
from app.feedback.store import MemoryFeedbackStore
from app.main import create_app
from app.rate_limit import Limit, RateLimiter

DOCKERFILE = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text(encoding="utf-8")


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Assistant:
    def handle(self, request):
        return ChatResponse(message_id="m", answer="ok", citations=[], refused=False, cards=[])


class Recognizer:
    def transcribe_file(self, source, filename=None, language="auto"):
        return {"success": True, "transcription": "hi"}


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def make_app(monkeypatch, clock):
    def make(**settings):
        values = {
            "RATE_LIMIT_ENABLED": True,
            "RATE_LIMIT_CHAT_PER_MIN": 3,
            "RATE_LIMIT_TRANSCRIBE_PER_MIN": 2,
            "RATE_LIMIT_FEEDBACK_PER_MIN": 1,
            "RATE_LIMIT_CHAT_PER_DAY": 0,
            "RATE_LIMIT_TRANSCRIBE_PER_DAY": 0,
            **settings,
        }
        for name, value in values.items():
            monkeypatch.setattr(config, name, value)
        return create_app(
            get_assistant=Assistant,
            get_recognizer=Recognizer,
            feedback_store=MemoryFeedbackStore(),
            rate_limit_clock=clock,
        )

    return make


def client_at(app, ip="203.0.113.1"):
    return TestClient(app, client=(ip, 40000))


def chat(client, **kwargs):
    return client.post("/chat", json={"session_id": "s", "message": "hello", "lang": "en"}, **kwargs)


def transcribe(client):
    return client.post("/transcribe", files={"file": ("a.wav", b"RIFF", "audio/wav")})


def feedback(client, session="s1"):
    body = {"session_id": session, "outcome": "rated", "stars": 5, "trigger": "thanks"}
    return client.post("/feedback", json=body)


def test_over_the_limit_is_429_with_retry_after_and_a_short_detail(make_app, clock):
    client = client_at(make_app())
    assert [chat(client).status_code for _ in range(3)] == [200, 200, 200]
    clock.now += 20
    refused = chat(client)
    assert refused.status_code == 429
    assert refused.headers["retry-after"] == "40"
    assert refused.json() == {"detail": "Too many requests. Try again in 40 seconds."}


def test_the_count_resets_after_the_window_and_refused_requests_do_not_extend_it(make_app, clock):
    client = client_at(make_app())
    for _ in range(10):
        chat(client)
    clock.now += 60
    assert chat(client).status_code == 200


def test_each_endpoint_has_its_own_limit(make_app):
    client = client_at(make_app())
    assert [transcribe(client).status_code for _ in range(3)] == [200, 200, 429]
    assert [feedback(client, f"s{i}").status_code for i in range(2)] == [200, 429]
    assert chat(client).status_code == 200


def test_other_routes_are_not_limited(make_app):
    client = client_at(make_app())
    assert {client.get("/health").status_code for _ in range(20)} == {200}
    assert {client.get("/").status_code for _ in range(20)} == {200}


def test_different_ips_are_independent(make_app):
    app = make_app()
    first, second = client_at(app, "203.0.113.1"), client_at(app, "203.0.113.2")
    for _ in range(3):
        chat(first)
    assert chat(first).status_code == 429
    assert chat(second).status_code == 200


def test_disabled_lets_everything_through(make_app):
    client = client_at(make_app(RATE_LIMIT_ENABLED=False))
    assert {chat(client).status_code for _ in range(30)} == {200}


def test_the_daily_cap_outlasts_the_minute_window(make_app, clock):
    client = client_at(make_app(RATE_LIMIT_CHAT_PER_DAY=4))
    for _ in range(3):
        chat(client)
    clock.now += 60
    assert chat(client).status_code == 200
    clock.now += 60
    refused = chat(client)
    assert refused.status_code == 429
    assert int(refused.headers["retry-after"]) == 86400 - 120
    clock.now += 86400
    assert chat(client).status_code == 200


def test_a_429_still_carries_cors_headers(make_app, monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "https://nti.sci.eg")
    client = client_at(make_app(RATE_LIMIT_CHAT_PER_MIN=1))
    chat(client)
    refused = chat(client, headers={"Origin": "https://nti.sci.eg"})
    assert refused.status_code == 429
    assert refused.headers["access-control-allow-origin"] == "https://nti.sci.eg"


def behind_proxy_as_deployed(app):
    """The app wrapped the way uvicorn wraps it, with the proxy list the image ships."""
    trusted = re.search(r'FORWARDED_ALLOW_IPS="([^"]+)"', DOCKERFILE).group(1)
    return ProxyHeadersMiddleware(app, trusted_hosts=trusted)


def test_behind_the_proxy_two_forwarded_addresses_get_separate_counters(make_app):
    caddy = client_at(behind_proxy_as_deployed(make_app(RATE_LIMIT_CHAT_PER_MIN=1)), "172.18.0.5")
    one = {"X-Forwarded-For": "198.51.100.1"}
    two = {"X-Forwarded-For": "198.51.100.2"}
    assert chat(caddy, headers=one).status_code == 200
    assert chat(caddy, headers=one).status_code == 429
    assert chat(caddy, headers=two).status_code == 200


def test_a_forwarded_header_from_an_untrusted_peer_is_ignored(make_app):
    visitor = client_at(behind_proxy_as_deployed(make_app(RATE_LIMIT_CHAT_PER_MIN=1)), "203.0.113.9")
    assert chat(visitor, headers={"X-Forwarded-For": "198.51.100.1"}).status_code == 200
    assert chat(visitor, headers={"X-Forwarded-For": "198.51.100.2"}).status_code == 429


def test_the_image_starts_uvicorn_with_proxy_headers_and_never_trusts_everyone():
    command = json.loads(re.search(r"^CMD (\[.*\])$", DOCKERFILE, re.M).group(1))
    assert "--proxy-headers" in command
    assert "*" not in DOCKERFILE.split("FORWARDED_ALLOW_IPS=")[1].splitlines()[0]


def test_memory_stays_bounded_and_old_entries_are_dropped(clock):
    limiter = RateLimiter({"/chat": Limit(per_minute=1)}, clock=clock, max_entries=100)
    for i in range(500):
        limiter.check("/chat", f"ip-{i}")
    assert len(limiter) == 100
    clock.now += 61
    limiter.check("/chat", "later")
    assert len(limiter) == 1
