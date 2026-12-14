from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.contract import ChatResponse, RetrievedChunk
from app.debug_ui import create_router


class FakePipeline:
    def __init__(self, chunks=None, exc=None):
        self.chunks = chunks if chunks is not None else []
        self.exc = exc
        self.calls = []

    def answer_with_trace(self, question, lang):
        self.calls.append((question, lang))
        if self.exc:
            raise self.exc
        resp = ChatResponse(message_id="m", answer="ok [1]", refused=not self.chunks)
        return resp, self.chunks


def make_client(pipeline):
    app = FastAPI()
    app.include_router(create_router(lambda: pipeline))
    return TestClient(app)


def chunk(score):
    return RetrievedChunk(text="t", url="https://nti.sci.eg/a", title="A", score=score)


def test_returns_answer_chunks_and_gate_flags():
    p = FakePipeline([chunk(0.6), chunk(0.2)])
    body = make_client(p).post("/debug/chat", json={"message": "ايه شروط التقديم؟"}).json()
    assert p.calls == [("ايه شروط التقديم؟", "ar")]
    assert body["response"]["answer"] == "ok [1]"
    assert [c["passed_gate"] for c in body["chunks"]] == [True, False]
    assert body["latency_ms"] >= 0 and body["model"] and body["min_score"] > 0


def test_blank_message_rejected_without_calling_pipeline():
    p = FakePipeline()
    r = make_client(p).post("/debug/chat", json={"message": "   "})
    assert r.status_code == 422
    assert p.calls == []


def test_no_chunks_gives_empty_list_and_200():
    r = make_client(FakePipeline([])).post("/debug/chat", json={"message": "hello", "lang": "en"})
    assert r.status_code == 200
    assert r.json()["chunks"] == [] and r.json()["response"]["refused"] is True


def test_pipeline_error_returns_502_with_detail():
    r = make_client(FakePipeline(exc=RuntimeError("ollama down"))).post(
        "/debug/chat", json={"message": "hello"})
    assert r.status_code == 502
    assert "ollama down" in r.json()["detail"]


def test_test_page_served():
    r = make_client(FakePipeline()).get("/test")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/debug/chat" in r.text and 'id="samples"' in r.text


def test_routes_absent_without_debug_ui(monkeypatch):
    from app.main import create_app
    monkeypatch.delenv("DEBUG_UI", raising=False)
    c = TestClient(create_app())
    assert c.get("/test").status_code == 404
    assert c.post("/debug/chat", json={"message": "hi"}).status_code == 404
    assert c.get("/health").status_code == 200


def test_routes_present_with_debug_ui(monkeypatch):
    from app.main import create_app
    monkeypatch.setenv("DEBUG_UI", "1")
    assert TestClient(create_app()).get("/test").status_code == 200


class RecordingFake(FakePipeline):
    def __init__(self, reply, **kw):
        super().__init__(**kw)
        self.llm = type("L", (), {"last_reply": None})()
        self._reply = reply

    def answer_with_trace(self, question, lang):
        if self._reply is not None:
            self.llm.last_reply = self._reply
        return super().answer_with_trace(question, lang)


def test_raw_reply_is_returned_when_llm_recorded_it():
    p = RecordingFake("65000 [1,3]", chunks=[chunk(0.7)])
    body = make_client(p).post("/debug/chat", json={"message": "hello"}).json()
    assert body["raw_reply"] == "65000 [1,3]"


def test_raw_reply_is_null_when_llm_was_not_called():
    p = RecordingFake(None, chunks=[chunk(0.1)])
    body = make_client(p).post("/debug/chat", json={"message": "hello"}).json()
    assert body["raw_reply"] is None


def test_recording_llm_keeps_last_reply():
    from app.debug_ui import RecordingLLM
    llm = RecordingLLM(lambda messages: "hi [1]")
    assert llm([{"role": "user", "content": "x"}]) == "hi [1]"
    assert llm.last_reply == "hi [1]"


def test_model_shown_is_the_one_the_llm_actually_uses():
    p = RecordingFake("x [1]", chunks=[chunk(0.7)])
    p.llm.model = "qwen/qwen3.8-27b"
    body = make_client(p).post("/debug/chat", json={"message": "hello"}).json()
    assert body["model"] == "qwen/qwen3.8-27b"


def test_recording_llm_exposes_the_wrapped_model():
    from app.debug_ui import RecordingLLM
    inner = lambda m: "x"
    inner.model = "gemma3:4b"
    assert RecordingLLM(inner).model == "gemma3:4b"
