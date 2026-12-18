from fastapi.testclient import TestClient

from app.contract import ChatResponse, Citation
from app.main import create_app


class _FakeChatPipeline:
    def __init__(self, response: ChatResponse | None = None, exc: Exception | None = None):
        self.response = response or ChatResponse(
            message_id="msg-1",
            answer="NTI Nasr City campus is at 5 Mahmoud El Miligui Street [1].",
            citations=[Citation(title="NTI Contact and Locations", url="https://www.nti.sci.eg/contact_us.html")],
            refused=False,
        )
        self.exc = exc
        self.calls: list[tuple[str, str]] = []

    def answer(self, question: str, lang: str) -> ChatResponse:
        self.calls.append((question, lang))
        if self.exc:
            raise self.exc
        return self.response


def test_post_chat_returns_chat_response():
    pipe = _FakeChatPipeline()
    client = TestClient(create_app(get_pipeline=lambda: pipe))

    res = client.post(
        "/chat",
        json={"session_id": "sess-1", "message": "  Where is NTI in Cairo?  ", "lang": "en"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["message_id"] == "msg-1"
    assert body["refused"] is False
    assert body["citations"][0]["url"] == "https://www.nti.sci.eg/contact_us.html"
    assert pipe.calls == [("Where is NTI in Cairo?", "en")]


def test_post_chat_rejects_blank_message_and_handles_pipeline_errors():
    pipe = _FakeChatPipeline()
    client = TestClient(create_app(get_pipeline=lambda: pipe))
    blank = client.post("/chat", json={"session_id": "s", "message": "   ", "lang": "ar"})
    assert blank.status_code == 422
    assert pipe.calls == []

    broken_client = TestClient(create_app(get_pipeline=lambda: _FakeChatPipeline(exc=RuntimeError("Ollama offline"))))
    err = broken_client.post("/chat", json={"session_id": "s", "message": "hi", "lang": "en"})
    assert err.status_code == 502
    assert "Ollama offline" in err.json()["detail"]


def test_cors_and_frontend_widget_assets_served(monkeypatch):
    monkeypatch.delenv("DEBUG_UI", raising=False)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    client = TestClient(create_app(get_pipeline=lambda: _FakeChatPipeline()))

    preflight = client.options(
        "/chat",
        headers={"Origin": "http://localhost:5500", "Access-Control-Request-Method": "POST"},
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "*"

    home = client.get("/")
    assert home.status_code == 200
    assert "demo-chatbot.js" in home.text

    chatbot = client.get("/chatbot.html")
    assert chatbot.status_code == 200
    assert "nti-chat-client.js" in chatbot.text

    cfg = client.get("/nti-chat-config.js")
    assert cfg.status_code == 200
    assert 'CHAT_ENDPOINT: "/chat"' in cfg.text

    # Debug UI remains disabled when DEBUG_UI is unset
    assert client.get("/test").status_code == 404
    assert client.post("/debug/chat", json={"message": "hi"}).status_code == 404
    assert client.get("/../backend/app/config.py").status_code == 404
