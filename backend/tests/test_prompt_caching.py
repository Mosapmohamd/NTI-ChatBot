"""Tests for static system prompt separation (prefix caching) and cache usage logging."""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.assistant.graph import ASSISTANT_SYSTEM_PROMPT, MainAssistantAgent
from app.assistant.llm_adapter import _to_wire_messages
from app.assistant.tools import ToolRegistry, make_knowledge_tool
from app.chat.generator import build_messages
from app.chat.llm import log_prompt_cache_usage
from app.contract import ChatRequest, ChatResponse, RetrievedChunk


class _CapturingToolLLM:
    def __init__(self) -> None:
        self.calls: list[list] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        return AIMessage(content="[GREETING] أهلاً بيك في NTI!")


class _StubPipeline:
    def answer(self, query: str, lang: str) -> ChatResponse:
        return ChatResponse(message_id="m1", answer="ok", citations=[], refused=False)


def test_agent_splits_static_system_prompt_from_dynamic_context() -> None:
    llm = _CapturingToolLLM()
    registry = ToolRegistry()
    registry.register(make_knowledge_tool(_StubPipeline()))
    agent = MainAssistantAgent(registry, llm, system_prompt=ASSISTANT_SYSTEM_PROMPT)

    agent.handle(ChatRequest(session_id="sess-A", message="hi", lang="en"))
    agent.handle(ChatRequest(session_id="sess-B", message="أهلاً", lang="ar"))

    assert len(llm.calls) == 2
    first_call, second_call = llm.calls

    assert isinstance(first_call[0], SystemMessage)
    assert isinstance(first_call[1], SystemMessage)
    assert isinstance(second_call[0], SystemMessage)
    assert isinstance(second_call[1], SystemMessage)

    # Message 0 is byte-for-byte identical across sessions and languages.
    assert first_call[0].content == ASSISTANT_SYSTEM_PROMPT
    assert second_call[0].content == ASSISTANT_SYSTEM_PROMPT
    assert first_call[0].content == second_call[0].content
    assert "sess-A" not in first_call[0].content
    assert "sess-B" not in second_call[0].content

    # Message 1 carries per-request dynamic context.
    assert "sess-A" in first_call[1].content
    assert "'en'" in first_call[1].content
    assert "sess-B" in second_call[1].content
    assert "'ar'" in second_call[1].content


def test_agent_keeps_static_prefix_with_active_state_in_message_1() -> None:
    llm = _CapturingToolLLM()
    registry = ToolRegistry()
    registry.register(make_knowledge_tool(_StubPipeline()))
    agent = MainAssistantAgent(registry, llm, system_prompt=ASSISTANT_SYSTEM_PROMPT)

    agent._node_agent(
        {
            "messages": [HumanMessage(content="yes please")],
            "session_id": "sess-interview",
            "message": "yes please",
            "lang": "en",
            "rolling_summary": "Visitor asked about DEY.",
            "complaint": {"problem": "Cannot login", "offered": True},
            "recommendation": {"asks": 1, "profile": {"qualification": "graduate"}},
            "interview": {"awaiting": "more_questions"},
        }
    )

    sent = llm.calls[-1]
    assert sent[0].content == ASSISTANT_SYSTEM_PROMPT
    dyn = sent[1].content
    assert "ACTIVE SESSION CONVERSATION MEMORY" in dyn
    assert "COMPLAINT IN PROGRESS" in dyn
    assert "RECOMMENDATION IN PROGRESS" in dyn
    assert "INTERVIEW IN PROGRESS" in dyn

    wire = _to_wire_messages(sent)
    assert wire[0] == {"role": "system", "content": ASSISTANT_SYSTEM_PROMPT}
    assert wire[1]["role"] == "system"
    assert wire[1]["content"] == dyn


def test_generator_system_prompt_is_static_per_language() -> None:
    c1 = RetrievedChunk(id="1", title="T1", url="https://www.nti.sci.eg/a", text="Text A", score=0.9)
    c2 = RetrievedChunk(id="2", title="T2", url="https://www.nti.sci.eg/b", text="Text B", score=0.8)

    for lang in ("en", "ar"):
        m1 = build_messages("Question one", [c1], lang)
        m2 = build_messages("Question two", [c2], lang)
        assert m1[0]["role"] == "system"
        assert m2[0]["role"] == "system"
        assert m1[0]["content"] == m2[0]["content"]
        assert "Question one" not in m1[0]["content"]
        assert "Question two" not in m2[0]["content"]


def test_log_prompt_cache_usage_handles_hits_misses_and_malformed_payloads(caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger="app.chat.llm"):
        hit = log_prompt_cache_usage(
            "nvidia",
            "inkling-2-small",
            {"usage": {"prompt_tokens": 1200, "prompt_tokens_details": {"cached_tokens": 900}}},
        )
        miss = log_prompt_cache_usage(
            "groq",
            "qwen3.8",
            {"usage": {"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 0}}},
        )
        fallback = log_prompt_cache_usage(
            "nvidia",
            "inkling-2-small",
            {"usage": {"prompt_tokens": 800, "cached_tokens": 640}},
        )
        none_res = log_prompt_cache_usage("groq", "qwen3.8", {})
        bad_res = log_prompt_cache_usage("groq", "qwen3.8", {"usage": "bad"})

    assert hit == {"prompt_tokens": 1200, "cached_tokens": 900}
    assert miss == {"prompt_tokens": 500, "cached_tokens": 0}
    assert fallback == {"prompt_tokens": 800, "cached_tokens": 640}
    assert none_res is None
    assert bad_res is None
    assert any("cached_tokens=900/1200" in r.message and r.levelno == logging.INFO for r in caplog.records)
    assert any("cached_tokens=0/500" in r.message and r.levelno == logging.DEBUG for r in caplog.records)
    assert any("cached_tokens=640/800" in r.message and r.levelno == logging.INFO for r in caplog.records)
