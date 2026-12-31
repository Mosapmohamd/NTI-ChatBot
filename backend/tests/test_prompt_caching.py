"""Tests for single-SystemMessage static prefix ordering and prompt cache usage logging."""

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


def test_agent_uses_single_system_message_with_static_prefix() -> None:
    llm = _CapturingToolLLM()
    registry = ToolRegistry()
    registry.register(make_knowledge_tool(_StubPipeline()))
    agent = MainAssistantAgent(registry, llm, system_prompt=ASSISTANT_SYSTEM_PROMPT)

    agent.handle(ChatRequest(session_id="sess-A", message="hi", lang="en"))
    agent.handle(ChatRequest(session_id="sess-B", message="أهلاً", lang="ar"))

    assert len(llm.calls) == 2
    first_call, second_call = llm.calls

    for sent in (first_call, second_call):
        assert sum(isinstance(m, SystemMessage) for m in sent) == 1
        assert isinstance(sent[0], SystemMessage)
        assert isinstance(sent[1], HumanMessage)
        assert sent[0].content.startswith(ASSISTANT_SYSTEM_PROMPT + "\n\n")
        wire = _to_wire_messages(sent)
        assert sum(m["role"] == "system" for m in wire) == 1
        assert wire[0] == {"role": "system", "content": sent[0].content}

    prefix_len = len(ASSISTANT_SYSTEM_PROMPT)
    first_prefix, first_suffix = first_call[0].content[:prefix_len], first_call[0].content[prefix_len:]
    second_prefix, second_suffix = second_call[0].content[:prefix_len], second_call[0].content[prefix_len:]

    # Static prefix is byte-for-byte identical across sessions and languages.
    assert first_prefix == ASSISTANT_SYSTEM_PROMPT
    assert second_prefix == ASSISTANT_SYSTEM_PROMPT
    assert first_prefix == second_prefix
    assert "sess-A" not in first_prefix
    assert "sess-B" not in second_prefix

    # Per-request dynamic context lives strictly in the suffix.
    assert "sess-A" in first_suffix
    assert "'en'" in first_suffix
    assert "sess-B" in second_suffix
    assert "'ar'" in second_suffix


def test_agent_keeps_static_prefix_before_active_state_in_single_system_message() -> None:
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
    assert sum(isinstance(m, SystemMessage) for m in sent) == 1
    assert isinstance(sent[0], SystemMessage)
    assert isinstance(sent[1], HumanMessage)
    assert sent[0].content.startswith(ASSISTANT_SYSTEM_PROMPT + "\n\n")

    dyn = sent[0].content[len(ASSISTANT_SYSTEM_PROMPT):]
    assert "ACTIVE SESSION CONVERSATION MEMORY" in dyn
    assert "COMPLAINT IN PROGRESS" in dyn
    assert "RECOMMENDATION IN PROGRESS" in dyn
    assert "INTERVIEW IN PROGRESS" in dyn

    wire = _to_wire_messages(sent)
    assert sum(m["role"] == "system" for m in wire) == 1
    assert wire[0] == {"role": "system", "content": sent[0].content}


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
        no_details = log_prompt_cache_usage(
            "groq",
            "qwen/qwen3.8-27b",
            {"usage": {"prompt_tokens": 1957}},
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
    assert no_details == {"prompt_tokens": 1957, "cached_tokens": 0}
    assert fallback == {"prompt_tokens": 800, "cached_tokens": 640}
    assert none_res is None
    assert bad_res is None
    assert any("cached_tokens=900/1200" in r.message and r.levelno == logging.INFO for r in caplog.records)
    assert any("cached_tokens=0/500" in r.message and r.levelno == logging.DEBUG for r in caplog.records)
    assert any("cached_tokens=0/1957" in r.message and r.levelno == logging.DEBUG for r in caplog.records)
    assert any("cached_tokens=640/800" in r.message and r.levelno == logging.INFO for r in caplog.records)
