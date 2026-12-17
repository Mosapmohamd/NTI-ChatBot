from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.agents.base import AgentContext
from app.agents.orchestrator import Orchestrator
from app.agents.wiring import CallableLLM
from app.catalog.loader import load_programs
from app.chat_api import create_router
from app.contract import ChatResponse, Message


def client_for(get_orchestrator):
    app = FastAPI()
    app.include_router(create_router(get_orchestrator))
    return TestClient(app)


def orchestrator():
    ctx = AgentContext(programs=load_programs(), tracks=[], locations=[], contact_us_url="https://www.nti.sci.eg/contact_us.html")
    return Orchestrator(ctx, lambda c, r, s: ChatResponse(message_id="q", answer="from rag", refused=False))


def test_chat_returns_a_chat_response():
    r = client_for(orchestrator).post("/chat", json={"session_id": "s", "message": "ايه شروط التقديم؟", "lang": "ar"})
    assert r.status_code == 200 and r.json()["answer"] == "from rag"


def test_chat_rejects_an_empty_message():
    r = client_for(orchestrator).post("/chat", json={"session_id": "s", "message": "", "lang": "ar"})
    assert r.status_code == 422


def test_chat_reports_a_down_backend_as_502():
    def broken():
        raise ConnectionError("qdrant down")
    r = client_for(broken).post("/chat", json={"session_id": "s", "message": "hi there", "lang": "en"})
    assert r.status_code == 502 and "qdrant down" in r.json()["detail"]


def test_callable_llm_passes_system_then_messages_to_the_team_callable():
    seen = []
    llm = CallableLLM(lambda chat: seen.append(chat) or "ok")
    assert llm.complete("SYS", [Message(role="user", content="hi")]) == "ok"
    assert seen[0] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]
