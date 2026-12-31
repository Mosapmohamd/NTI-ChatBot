import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from app.contract import ChatResponse, Citation
from app.main import create_app


class _FakeToolLLM:
    """Mock LLM that invokes the knowledge tool for /chat API contract tests."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="NTI Nasr City campus is at 5 Mahmoud El Miligui Street [1].")
        user_msg = messages[-1].content
        return AIMessage(
            content="",
            tool_calls=[{"id": "call_1", "name": "knowledge", "args": {"query": user_msg}}],
        )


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
    client = TestClient(create_app(get_pipeline=lambda: pipe, get_llm=_FakeToolLLM))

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
    client = TestClient(create_app(get_pipeline=lambda: pipe, get_llm=_FakeToolLLM))
    blank = client.post("/chat", json={"session_id": "s", "message": "   ", "lang": "ar"})
    assert blank.status_code == 422
    assert pipe.calls == []

    broken_client = TestClient(
        create_app(
            get_pipeline=lambda: _FakeChatPipeline(exc=RuntimeError("Ollama offline")),
            get_llm=_FakeToolLLM,
        )
    )
    err = broken_client.post("/chat", json={"session_id": "s", "message": "hi", "lang": "en"})
    assert err.status_code == 502
    assert "Ollama offline" not in err.json()["detail"]
    assert "RuntimeError" not in err.json()["detail"]
    assert err.json()["detail"] == "Sorry, something went wrong while processing your request. Please try again shortly."

    err_ar = broken_client.post("/chat", json={"session_id": "s", "message": "مرحبا", "lang": "ar"})
    assert err_ar.status_code == 502
    assert "Ollama offline" not in err_ar.json()["detail"]
    assert "RuntimeError" not in err_ar.json()["detail"]
    assert "عذرًا" in err_ar.json()["detail"]

    busy_client = TestClient(
        create_app(
            get_pipeline=lambda: _FakeChatPipeline(exc=httpx.ReadTimeout("upstream timed out")),
            get_llm=_FakeToolLLM,
        )
    )
    busy_err = busy_client.post("/chat", json={"session_id": "s", "message": "hi", "lang": "en"})
    assert busy_err.status_code == 503
    assert "timed out" not in busy_err.json()["detail"].lower()
    assert "busy" in busy_err.json()["detail"].lower()

    unhandled_app = create_app(get_pipeline=lambda: pipe, get_llm=_FakeToolLLM)

    @unhandled_app.get("/_boom")
    def _boom():
        raise RuntimeError("secret stack detail")

    unhandled_client = TestClient(unhandled_app, raise_server_exceptions=False)
    boom = unhandled_client.get("/_boom")
    assert boom.status_code == 500
    assert boom.json() == {"detail": "Something went wrong. Please try again shortly."}
    assert "secret stack detail" not in boom.text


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

    # One way in: "/" only. The old entry points just forward there, and the
    # separate chat client is gone.
    for old_entry, target in (("/index.html", "/"), ("/chatbot.html", "/?ask=open")):
        moved = client.get(old_entry, follow_redirects=False)
        assert moved.status_code == 307
        assert moved.headers["location"] == target
    assert client.get("/nti-chat-client.js").status_code == 404

    cfg = client.get("/nti-chat-config.js")
    assert cfg.status_code == 200
    assert 'CHAT_ENDPOINT: "/chat"' in cfg.text

    # Debug UI remains disabled when DEBUG_UI is unset
    assert client.get("/test").status_code == 404
    assert client.post("/debug/chat", json={"message": "hi"}).status_code == 404
    assert client.get("/../backend/app/config.py").status_code == 404


def test_mirrored_php_and_query_routes_resolved(monkeypatch):
    monkeypatch.delenv("DEBUG_UI", raising=False)
    client = TestClient(create_app(get_pipeline=lambda: _FakeChatPipeline()))

    cat4m = client.get("/dey/cat4m.php")
    assert cat4m.status_code == 200
    assert "catID=307" in cat4m.text

    ai_cat = client.get("/dey/courses4m.php?catID=307")
    assert ai_cat.status_code == 200
    assert "Artificial intelligence" in ai_cat.text

    active_users = client.get("/dey/includes/activeUsers.php")
    assert active_users.status_code == 200

    dip_help = client.get("/dip/help.php")
    assert dip_help.status_code == 200
    assert "How to Create Diploma Account" in dip_help.text
