"""Tests for the LLM-Driven Single-Node LangGraph Main Assistant Agent with Knowledge Direct Return."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.assistant.graph import ASSISTANT_SYSTEM_PROMPT, MainAssistantAgent, build_main_assistant
from app.assistant.llm_adapter import ProjectToolCallingLLM
from app.assistant.tools import (
    ToolRegistration,
    ToolRegistry,
    build_default_registry,
    make_knowledge_tool,
)
from app.chat.llm import GroqLLM, OllamaLLM
from app.chat.rag_pipeline import RagPipeline
from app.contract import ChatRequest, ChatResponse, Citation, RetrievedChunk
from app.main import create_app

CONTACT = "https://www.nti.sci.eg/contact_us.html"


class _StubRagPipeline:
    """Records calls reaching the callable Knowledge Tool (RAG Pipeline)."""

    def __init__(
        self,
        response: ChatResponse | None = None,
        exc: Exception | None = None,
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        self._response = response
        self._exc = exc

    def answer(self, question: str, lang: str) -> ChatResponse:
        self.calls.append((question, lang))
        if self._exc is not None:
            raise self._exc
        if self._response is not None:
            return self._response
        return ChatResponse(
            message_id="rag-exact-id-123",
            answer="EXACT RAG ANSWER: HireReady requires graduation within 5 years [1].",
            citations=[Citation(title="HireReady", url="https://www.nti.sci.eg/dey/HireReady.html")],
            refused=False,
        )


class _ScriptedBoundLLM:
    """Returns pre-scripted AIMessages and records every invocation."""

    def __init__(self, responses: list[AIMessage], parent: _MockToolCallingLLM) -> None:
        self._responses = list(responses)
        self._parent = parent

    def invoke(self, messages):
        self._parent.invocations.append(list(messages))
        if not self._responses:
            raise AssertionError("Mock LLM was called more times than expected!")
        return self._responses.pop(0)


class _MockToolCallingLLM:
    """Mock implementing ``bind_tools(tools) -> invoke(messages) -> AIMessage``."""

    def __init__(self, scripted_responses: list[AIMessage]) -> None:
        self._scripted_responses = list(scripted_responses)
        self.bound_tools: list = []
        self.invocations: list[list] = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return _ScriptedBoundLLM(self._scripted_responses, self)


def test_llm_receives_all_four_tools_and_graph_has_only_agent_and_tool_node():
    pipe = _StubRagPipeline()
    llm = _MockToolCallingLLM([AIMessage(content="[GREETING] Hello!")])
    agent = build_main_assistant(pipe, llm=llm, enable_memory=False)

    # 1. All four tools are bound to the LLM with clear descriptions
    tool_names = {t.name for t in llm.bound_tools}
    assert tool_names == {"knowledge", "personalization", "complaints", "interview"}
    for t in llm.bound_tools:
        assert t.description and len(t.description) > 20

    # 2. System prompt enforces NTI scope, default knowledge fallback, and greeting-only direct replies
    assert "NOT a general-purpose chatbot" in ASSISTANT_SYSTEM_PROMPT
    assert "[GREETING]" in ASSISTANT_SYSTEM_PROMPT

    # 3. Graph has ONE Main Assistant Agent Node ("agent"), ONE shared ToolNode ("tools"),
    #    and ONE memory-update node ("update_memory") — NO separate per-tool nodes.
    assert agent._graph.checkpointer is None
    user_nodes = {n for n in agent._graph.nodes.keys() if not n.startswith("__")}
    assert user_nodes == {"agent", "tools", "update_memory"}

    # 4. All four tools (Knowledge, Personalization, Complaints, and Interview) are implemented
    registry = agent.registry
    for tool_name in ("knowledge", "personalization", "complaints", "interview"):
        assert registry.is_implemented(tool_name) is True
        assert registry.get(tool_name).handler is not None


def test_personal_application_messages_are_described_and_can_select_personalization():
    for message, lang in (
        ("عايزة أقدم", "ar"),
        ("أنا خريج هندسة وعايز أقدم في ايه؟", "ar"),
        ("I want to apply; what is right for me?", "en"),
        ("Check whether I am eligible", "en"),
    ):
        pipe = _StubRagPipeline()
        llm = _MockToolCallingLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"call-{lang}",
                            "name": "personalization",
                            "args": {"query": message, "lang": lang},
                        }
                    ],
                )
            ]
        )
        state = build_main_assistant(pipe, llm=llm).invoke_state(
            ChatRequest(session_id="s-personal", message=message, lang=lang)
        )

        assert state["selected_tool"] == "personalization"
        assert pipe.calls == []

    assert "عايزة أقدم" in ASSISTANT_SYSTEM_PROMPT
    assert "profile or application" in ASSISTANT_SYSTEM_PROMPT.lower()


def test_simple_english_and_arabic_greetings_respond_directly_without_tool_calls():
    # 1. Standalone English greetings -> interactive welcome, no tool/RAG call
    pipe_en = _StubRagPipeline()
    llm_en = _MockToolCallingLLM(
        [AIMessage(content="[GREETING] Hello! Welcome to NTI. How can I help you with NTI programs today?")]
    )
    state_en = build_main_assistant(pipe_en, llm=llm_en, enable_memory=False).invoke_state(
        ChatRequest(session_id="s-en", message="Hello!", lang="en")
    )
    assert len(llm_en.invocations) == 1
    assert state_en["selected_tool"] is None
    assert state_en["execution_status"] == "direct"
    assert pipe_en.calls == []
    assert state_en["response"] is not None and not state_en["response"].refused
    assert state_en["response"].answer == "Hello! Welcome to NTI. How can I help you with NTI programs today?"
    assert "[GREETING]" not in state_en["response"].answer

    # 2. Standalone Arabic greeting -> interactive welcome, no tool/RAG call
    pipe_ar = _StubRagPipeline()
    llm_ar = _MockToolCallingLLM(
        [AIMessage(content="[GREETING] وعليكم السلام ورحمة الله وبركاته! أهلاً بيك في NTI، أقدر أساعدك إزاي؟")]
    )
    state_ar = build_main_assistant(pipe_ar, llm=llm_ar, enable_memory=False).invoke_state(
        ChatRequest(session_id="s-ar", message="السلام عليكم", lang="ar")
    )
    assert len(llm_ar.invocations) == 1
    assert state_ar["selected_tool"] is None
    assert state_ar["execution_status"] == "direct"
    assert pipe_ar.calls == []
    assert state_ar["response"] is not None and not state_ar["response"].refused
    assert "أهلاً بيك" in state_ar["response"].answer
    assert "[GREETING]" not in state_ar["response"].answer


def test_standalone_thanks_farewells_and_combined_conversational_respond_directly_without_tools():
    conversational_cases = [
        # Standalone thanks (EN & AR)
        ("Thanks!", "en", "[GREETING] You're very welcome! Is there anything else I can help you with?"),
        ("شكراً ليك", "ar", "[GREETING] العفو! سعيد إني قدرت أساعدك. محتاج تعرف حاجة تانية؟"),
        ("تسلم", "ar", "[GREETING] الله يسلمك! لو محتاج أي مساعدة تانية بخصوص NTI أنا معاك."),
        # Standalone farewells (EN & AR)
        ("Goodbye!", "en", "[GREETING] Goodbye! It was a pleasure helping you. Have a great day!"),
        ("مع السلامة", "ar", "[GREETING] مع السلامة! نتمنى لك التوفيق، ومستنيينك في أي وقت لو احتجت مساعدة."),
        # Combined conversational-only (greeting + farewell / thanks + farewell) without substantive content
        ("Hello, how are you? Goodbye!", "en", "[GREETING] Hello! I'm doing great, thanks for asking. Have a wonderful day!"),
        ("شكراً، مع السلامة.", "ar", "[GREETING] العفو! مع السلامة وبالتوفيق دايمًا."),
    ]
    for user_msg, lang, scripted_reply in conversational_cases:
        pipe = _StubRagPipeline()
        llm = _MockToolCallingLLM([AIMessage(content=scripted_reply)])
        state = build_main_assistant(pipe, llm=llm, enable_memory=False).invoke_state(
            ChatRequest(session_id="s-conv", message=user_msg, lang=lang)
        )
        assert len(llm.invocations) == 1
        assert state["selected_tool"] is None
        assert state["execution_status"] == "direct"
        assert pipe.calls == []
        assert state["response"] is not None
        assert state["response"].refused is False
        assert state["response"].citations == []
        assert "[GREETING]" not in state["response"].answer
        assert state["response"].answer == scripted_reply.removeprefix("[GREETING] ")


def test_conversational_expressions_combined_with_substantive_requests_invoke_appropriate_tools():
    # 1. Greeting/thanks/farewell + substantive Knowledge question -> invokes `knowledge` (Pass 2 skipped, verbatim RAG)
    exact_rag = ChatResponse(
        message_id="rag-mixed-1",
        answer="DEY admission requires Egyptian nationality and graduation within 5 years.",
        citations=[Citation(title="DEY", url="https://www.nti.sci.eg/dey/")],
        refused=False,
    )
    knowledge_mixed_cases = [
        ("السلام عليكم، إيه شروط التقديم؟", "ar"),
        ("What are the available tracks? Thanks!", "en"),
        ("إيه شروط التقديم؟ وشكراً ليك", "ar"),
        ("Goodbye, but before I go, what are the admission requirements?", "en"),
        ("مع السلامة، بس عايز أعرف أماكن الفروع.", "ar"),
    ]
    for query, lang in knowledge_mixed_cases:
        pipe = _StubRagPipeline(response=exact_rag)
        llm = _MockToolCallingLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "c_mix", "name": "knowledge", "args": {"query": query, "lang": lang}}],
                )
            ]
        )
        state = build_main_assistant(pipe, llm=llm, enable_memory=False).invoke_state(
            ChatRequest(session_id="s-mix", message=query, lang=lang)
        )
        # Bypassed Pass 2 and returned verbatim RAG response without prepending/appending greeting/farewell
        assert len(llm.invocations) == 1
        assert pipe.calls == [(query, lang)]
        assert state["selected_tool"] == "knowledge"
        assert state["execution_status"] == "executed"
        assert state["response"] == exact_rag

    # 2. Thanks + personalization request -> invokes `personalization`
    pipe_p = _StubRagPipeline()
    llm_p = _MockToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "c_p", "name": "personalization", "args": {"query": "Thanks! Can you check my eligibility?"}}],
            ),
        ]
    )
    st_p = build_main_assistant(pipe_p, llm=llm_p, enable_memory=False).invoke_state(
        ChatRequest(session_id="s-mix-p", message="Thanks! Can you check my eligibility?", lang="en")
    )
    assert st_p["selected_tool"] == "personalization"
    assert st_p["execution_status"] == "executed"
    assert pipe_p.calls == []

    # 3. Complaint + farewell -> invokes `complaints` (in the ToolNode, no Pass 2)
    pipe_c = _StubRagPipeline()
    llm_c = _MockToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "c_c", "name": "complaints", "args": {"query": "I want to submit a complaint. Goodbye!"}}],
            ),
        ]
    )
    st_c = build_main_assistant(pipe_c, llm=llm_c, enable_memory=False).invoke_state(
        ChatRequest(session_id="s-mix-c", message="I want to submit a complaint. Goodbye!", lang="en")
    )
    assert st_c["selected_tool"] == "complaints"
    assert st_c["execution_status"] == "executed"
    assert pipe_c.calls == []


def test_knowledge_tool_skips_pass_2_and_preserves_exact_rag_response():
    """Knowledge: Agent (Pass 1) -> ToolNode -> Direct Return (NO Pass-2 Agent LLM call)."""
    exact_rag_resp = ChatResponse(
        message_id="rag-verbatim-999",
        answer="Exact RAG text with bullet:\n- Egyptian graduates within 5 years [1].",
        citations=[
            Citation(title="HireReady", url="https://www.nti.sci.eg/dey/HireReady.html"),
            Citation(title="DEY FAQ", url="https://www.nti.sci.eg/dey/faq.html"),
        ],
        refused=False,
        profile_missing=["degree"],
        reply_kind="answer",
    )
    cases = [
        ("What are HireReady requirements?", "en"),
        ("ما هي شروط التقديم في مبادرة شباب مصر الرقمية؟", "ar"),
        ("Hi, what are the requirements for DEY?", "en"),
        ("Tell me about it", "en"),
    ]
    for query, lang in cases:
        pipe = _StubRagPipeline(response=exact_rag_resp)
        # Only ONE scripted LLM response — a 2nd Agent LLM call would raise AssertionError!
        llm = _MockToolCallingLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "call_k1", "name": "knowledge", "args": {"query": query, "lang": lang}}
                    ],
                ),
            ]
        )
        state = build_main_assistant(pipe, llm=llm, enable_memory=False).invoke_state(
            ChatRequest(session_id="s-q", message=query, lang=lang)
        )

        # Agent LLM invoked ONCE (Pass 1 only); Knowledge tool executed ONCE
        assert len(llm.invocations) == 1
        assert isinstance(llm.invocations[0][0], SystemMessage)
        assert isinstance(llm.invocations[0][1], SystemMessage)
        assert isinstance(llm.invocations[0][2], HumanMessage)
        assert pipe.calls == [(query, lang)]

        assert state["selected_tool"] == "knowledge"
        assert state["execution_status"] == "executed"

        # Every single ChatResponse field matches the original RAG response verbatim
        resp = state["response"]
        assert resp == exact_rag_resp
        assert resp.message_id == "rag-verbatim-999"
        assert resp.answer == exact_rag_resp.answer
        assert resp.citations == exact_rag_resp.citations
        assert resp.refused is False
        assert resp.profile_missing == ["degree"]
        assert resp.reply_kind == "answer"


def test_out_of_scope_cooking_and_general_knowledge_skip_pass_2_and_return_exact_rag_refusal():
    class _EmptyRetriever:
        def retrieve(self, query: str, top_k: int = 6):
            return []

    # Case 1: LLM disobeys prompt and tries to give a cooking recipe directly (no tool call, no [GREETING]).
    # Scope guardrail intercepts it, routes to `knowledge` via ToolNode, and returns RAG refusal directly
    # with ONLY 1 Agent LLM call (NO Pass 2)!
    rag_pipe_1 = RagPipeline(_EmptyRetriever(), lambda msgs: "should not be called")
    llm_disobedient = _MockToolCallingLLM(
        [AIMessage(content="To cook pasta with béchamel, boil the pasta and make a white sauce...")]
    )
    state_cook = MainAssistantAgent(build_default_registry(rag_pipe_1), llm_disobedient).invoke_state(
        ChatRequest(session_id="s-cook", message="How do I cook pasta with béchamel?", lang="en")
    )
    assert len(llm_disobedient.invocations) == 1
    assert state_cook["selected_tool"] == "knowledge"
    assert state_cook["execution_status"] == "executed"
    assert state_cook["response"] is not None
    assert state_cook["response"].refused is True
    assert state_cook["response"].citations == []
    assert CONTACT in state_cook["response"].answer
    assert "boil the pasta" not in state_cook["response"].answer

    # Case 2: General knowledge question ("Who is the president of France?") -> Knowledge -> Direct RAG refusal
    rag_pipe_2 = RagPipeline(_EmptyRetriever(), lambda msgs: "should not be called")
    llm_gk = _MockToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_gk", "name": "knowledge", "args": {"query": "Who is the president of France?"}}
                ],
            ),
        ]
    )
    state_gk = MainAssistantAgent(build_default_registry(rag_pipe_2), llm_gk).invoke_state(
        ChatRequest(session_id="s-gk", message="Who is the president of France?", lang="en")
    )
    assert len(llm_gk.invocations) == 1
    assert state_gk["selected_tool"] == "knowledge"
    assert state_gk["response"] is not None
    assert state_gk["response"].refused is True
    assert state_gk["response"].citations == []
    assert CONTACT in state_gk["response"].answer


def test_personalization_returns_directly_without_agent_pass_2():
    """Personalization preserves its own result and terminates without a second Agent pass."""
    pipe = _StubRagPipeline()
    llm = _MockToolCallingLLM(
        [
            # Pass 1: calls personalization placeholder
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "personalization", "args": {"query": "Recommend a track"}}],
            ),
        ]
    )
    agent = build_main_assistant(pipe, llm=llm, enable_memory=False)
    state = agent.invoke_state(ChatRequest(session_id="s-loop", message="Recommend a track", lang="en"))

    assert len(llm.invocations) == 1
    assert pipe.calls == []
    assert state["execution_status"] == "executed"
    assert state["response"] is not None


def test_placeholder_tools_retain_pass_2_post_tool_behavior_without_calling_rag():
    for tool_name in ("interview",):
        pipe = _StubRagPipeline()
        llm = _MockToolCallingLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"call_{tool_name}",
                            "name": tool_name,
                            "args": {"query": "test request", "lang": "en"},
                        }
                    ],
                ),
                AIMessage(content=f"Sorry, the {tool_name} tool is not available yet."),
            ]
        )
        registry = ToolRegistry()
        registry.register(make_knowledge_tool(pipe))
        registry.register(
            ToolRegistration(
                name=tool_name,
                implemented=False,
                description="Placeholder tool for testing.",
            )
        )
        agent = MainAssistantAgent(registry, llm)
        state = agent.invoke_state(ChatRequest(session_id="s-ph", message="test request", lang="en"))

        # Placeholder tools still loop back to Agent (Pass 2)
        assert len(llm.invocations) == 2
        tool_msgs = [m for m in llm.invocations[1] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert json.loads(tool_msgs[0].content)["status"] == "not_implemented"

        assert state["selected_tool"] == tool_name
        assert state["execution_status"] == "not_implemented"
        assert state["response"] is not None
        assert state["response"].refused is True
        assert state["response"].citations == []
        assert state["response"].answer == f"Sorry, the {tool_name} tool is not available yet."
        assert pipe.calls == []


def test_real_rag_citations_and_answer_preserved_verbatim_without_pass_2():
    class _FixedRetriever:
        def __init__(self, chunks):
            self.chunks = chunks

        def retrieve(self, query: str, top_k: int = 6):
            return self.chunks

    c_good = RetrievedChunk(
        text="HireReady is open to Egyptian graduates within 5 years of graduation.",
        url="https://www.nti.sci.eg/dey/HireReady.html",
        title="HireReady",
        score=0.85,
    )
    real_pipe_ok = RagPipeline(
        _FixedRetriever([c_good]),
        lambda msgs: "HireReady is open to Egyptian graduates within 5 years.",
    )
    llm_ok = _MockToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "knowledge", "args": {"query": "Who can apply to HireReady?"}}],
            ),
        ]
    )
    r_ok = MainAssistantAgent(build_default_registry(real_pipe_ok), llm_ok).handle(
        ChatRequest(session_id="s-ok", message="Who can apply to HireReady?", lang="en")
    )
    assert len(llm_ok.invocations) == 1
    assert not r_ok.refused
    assert r_ok.answer == "HireReady is open to Egyptian graduates within 5 years."
    assert len(r_ok.citations) == 1
    assert r_ok.citations[0].url == "https://www.nti.sci.eg/dey/HireReady.html"


def test_no_deterministic_intent_or_greeting_classifier_in_assistant_package():
    assistant_dir = Path(__file__).resolve().parents[2] / "app" / "assistant"
    assert not (assistant_dir / "routing.py").exists()
    for py_file in assistant_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "understand_and_route" not in src, f"Stale routing reference in {py_file.name}"
        assert "detect_intent" not in src, f"Deterministic detect_intent found in {py_file.name}"
        assert "detect_courtesy" not in src, f"Deterministic detect_courtesy found in {py_file.name}"


def test_project_llm_adapter_sends_native_tools_and_parses_tool_calls():
    captured_payloads: list[dict] = []

    class _FakeResp:
        status_code = 200
        headers: dict[str, str] = {}
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_groq_1",
                                    "type": "function",
                                    "function": {
                                        "name": "knowledge",
                                        "arguments": '{"query": "HireReady", "lang": "en"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }

    class _FakeHttpClient:
        def post(self, url, headers=None, json=None):
            captured_payloads.append(json)
            return _FakeResp()

    groq = GroqLLM(api_key="test-key", model="qwen/qwen3.8-27b", client=_FakeHttpClient())
    adapter = ProjectToolCallingLLM(groq)
    bound = adapter.bind_tools(build_default_registry(_StubRagPipeline()).as_langchain_tools())
    ai_msg = bound.invoke([SystemMessage(content="sys"), HumanMessage(content="HireReady")])

    assert len(captured_payloads) == 1
    sent_tools = {t["function"]["name"] for t in captured_payloads[0]["tools"]}
    assert sent_tools == {"knowledge", "personalization", "complaints", "interview"}
    assert captured_payloads[0]["tool_choice"] == "auto"
    assert ai_msg.tool_calls == [
        {
            "id": "call_groq_1",
            "name": "knowledge",
            "args": {"query": "HireReady", "lang": "en"},
            "type": "tool_call",
        }
    ]

    class _UnsupportedOllamaClient:
        def post(self, url, json=None):
            class _R:
                status_code = 400
                text = '{"error": "registry.ollama.ai/library/gemma3:4b does not support tools"}'

                def raise_for_status(self):
                    raise AssertionError("Should raise RuntimeError with clear message first")

            return _R()

    ollama = OllamaLLM(model="gemma3:4b", client=_UnsupportedOllamaClient())
    bound_ollama = ProjectToolCallingLLM(ollama).bind_tools(
        build_default_registry(_StubRagPipeline()).as_langchain_tools()
    )
    try:
        bound_ollama.invoke([HumanMessage(content="hi")])
        raise AssertionError("Expected RuntimeError for Ollama model without tool support")
    except RuntimeError as exc:
        assert "does not support native tool calling" in str(exc)


def test_fastapi_invokes_llm_agent_and_preserves_api_contract():
    pipe = _StubRagPipeline()
    # Only 1 Agent LLM call needed for Knowledge through FastAPI /chat
    llm = _MockToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "knowledge", "args": {"query": "What are HireReady requirements?"}}],
            ),
        ]
    )
    agent = build_main_assistant(pipe, llm=llm, enable_memory=False)
    client = TestClient(create_app(get_assistant=lambda: agent))

    r = client.post(
        "/chat",
        json={"session_id": "web-1", "message": "What are HireReady requirements?", "lang": "en"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["message_id"] == "rag-exact-id-123"
    assert body["answer"] == "EXACT RAG ANSWER: HireReady requires graduation within 5 years [1]."
    assert body["refused"] is False
    assert body["citations"] == [{"title": "HireReady", "url": "https://www.nti.sci.eg/dey/HireReady.html"}]
    assert len(llm.invocations) == 1
    assert pipe.calls == [("What are HireReady requirements?", "en")]

    assert client.post("/chat", json={"session_id": "web-1", "message": "", "lang": "en"}).status_code == 422
    assert client.post("/chat", json={"session_id": "web-1", "message": "   ", "lang": "ar"}).status_code == 422

    broken_llm = _MockToolCallingLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "c2", "name": "knowledge", "args": {"query": "What is NTI?"}}],
            ),
        ]
    )
    broken_agent = build_main_assistant(_StubRagPipeline(exc=RuntimeError("LLM unavailable")), llm=broken_llm, enable_memory=False)
    broken_client = TestClient(create_app(get_assistant=lambda: broken_agent))
    err = broken_client.post("/chat", json={"session_id": "web-1", "message": "What is NTI?", "lang": "en"})
    assert err.status_code == 502
    assert "LLM unavailable" not in err.json()["detail"]
    assert "RuntimeError" not in err.json()["detail"]
    assert err.json()["detail"] == "Sorry, something went wrong while processing your request. Please try again shortly."
