"""Visitors only ever see a sentence written for them; technical details stay in the server log."""

from unittest.mock import MagicMock

from fastapi import APIRouter, HTTPException
from fastapi.testclient import TestClient

from app.main import create_app
from app.public_errors import PUBLIC_DETAILS, PublicHTTPException


def _client(router: APIRouter | None = None, assistant=None) -> TestClient:
    app = create_app(get_assistant=lambda: assistant or MagicMock(), get_recognizer=lambda: MagicMock())
    if router is not None:
        app.include_router(router)
    return TestClient(app, raise_server_exceptions=False)


def _probe_router() -> APIRouter:
    router = APIRouter()

    @router.get("/probe/plain")
    def plain():
        raise HTTPException(status_code=502, detail="httpx.HTTPStatusError: 429 for https://api.groq.com/...")

    @router.get("/probe/public")
    def public():
        raise PublicHTTPException(status_code=410, detail="Please start a new conversation.")

    @router.get("/probe/crash")
    def crash():
        raise RuntimeError("Qdrant connection refused at http://10.0.0.5:6333 (C:\\secrets\\key.txt)")

    return router


def test_a_plain_http_exception_detail_is_replaced_by_the_generic_sentence():
    resp = _client(_probe_router()).get("/probe/plain")
    assert resp.status_code == 502
    assert resp.json() == {"detail": PUBLIC_DETAILS[502]}


def test_a_public_http_exception_keeps_its_visitor_text():
    resp = _client(_probe_router()).get("/probe/public")
    assert resp.status_code == 410
    assert resp.json() == {"detail": "Please start a new conversation."}


def test_an_unhandled_exception_is_a_generic_500_without_traceback():
    resp = _client(_probe_router()).get("/probe/crash")
    assert resp.status_code == 500
    body = resp.text
    assert "Qdrant" not in body and "6333" not in body and "secrets" not in body and "Traceback" not in body


def test_request_validation_errors_do_not_echo_the_input_or_the_schema():
    resp = _client().post("/chat", json={"session_id": "s1", "message": "x" * 5000, "lang": "en"})
    assert resp.status_code == 422
    assert resp.json() == {"detail": PUBLIC_DETAILS[422]}
    assert "xxxx" not in resp.text and "loc" not in resp.text and "max_length" not in resp.text


def test_malformed_json_is_a_generic_422():
    resp = _client().post("/chat", content=b"{not json", headers={"Content-Type": "application/json"})
    assert resp.status_code == 422
    assert resp.json() == {"detail": PUBLIC_DETAILS[422]}


def test_unknown_api_route_and_wrong_method_get_generic_text():
    client = _client()
    assert client.post("/no-such-endpoint").json() == {"detail": PUBLIC_DETAILS[404]}
    wrong = client.get("/chat")
    assert wrong.status_code == 405
    assert wrong.json() == {"detail": PUBLIC_DETAILS[405]}


def test_api_docs_are_hidden_unless_enabled(monkeypatch):
    monkeypatch.delenv("API_DOCS", raising=False)
    monkeypatch.delenv("DEBUG_UI", raising=False)
    client = _client()
    assert client.get("/openapi.json").status_code == 404
    assert client.get("/docs").status_code in (404, 200)  # 200 only if the site has a docs page
    assert "swagger" not in client.get("/docs").text.lower()

    monkeypatch.setenv("API_DOCS", "1")
    assert _client().get("/openapi.json").status_code == 200


def test_chat_failure_never_returns_the_exception_text():
    assistant = MagicMock()
    assistant.handle.side_effect = RuntimeError("Groq 401 invalid GROQ_API_KEY at https://api.groq.com")
    resp = _client(assistant=assistant).post("/chat", json={"session_id": "s1", "message": "hi", "lang": "en"})
    assert resp.status_code == 502
    assert "Groq" not in resp.text and "API_KEY" not in resp.text
    assert "something went wrong" in resp.json()["detail"].lower()


def test_debug_chat_still_shows_pipeline_error_when_debug_ui_enabled(monkeypatch):
    monkeypatch.setenv("DEBUG_UI", "1")
    pipeline = MagicMock()
    pipeline.answer_with_trace.side_effect = RuntimeError("ollama down")
    assistant = MagicMock()
    assistant.handle.side_effect = RuntimeError("ollama down")
    app = create_app(get_pipeline=lambda: pipeline, get_assistant=lambda: assistant, get_recognizer=lambda: MagicMock())
    client = TestClient(app, raise_server_exceptions=False)

    debug_resp = client.post("/debug/chat", json={"message": "hello", "lang": "en"})
    assert debug_resp.status_code == 502
    assert "RuntimeError: ollama down" in debug_resp.json()["detail"]

    chat_resp = client.post("/chat", json={"session_id": "s1", "message": "hello", "lang": "en"})
    assert chat_resp.status_code == 502
    assert "ollama down" not in chat_resp.text
    assert "RuntimeError" not in chat_resp.text
