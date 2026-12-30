"""Native tool-calling adapter reusing the project's existing LLM clients (GroqLLM / OllamaLLM).

Implements the standard LangChain/LangGraph ``bind_tools(tools) -> invoke(messages) -> AIMessage``
interface directly on top of ``app.chat.llm.make_llm()`` without duplicating provider config
or silently falling back to deterministic routing.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import re
import time
from typing import Any, Protocol
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from app.chat.llm import GroqLLM, OllamaLLM, log_prompt_cache_usage, make_llm

_THINK = re.compile(r"<think>.*?</think>", re.S)


class BoundToolCallingLLM(Protocol):
    """Protocol for an LLM with tools bound, returning a LangChain AIMessage."""

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage: ...


class ToolCallingLLM(Protocol):
    """Protocol for any LLM client supporting LangGraph-style tool binding."""

    def bind_tools(self, tools: Sequence[BaseTool]) -> BoundToolCallingLLM: ...


def _to_wire_messages(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Serialize LangChain messages into OpenAI/Groq/Ollama chat message payloads."""
    wire: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            wire.append({"role": "system", "content": str(msg.content)})
        elif isinstance(msg, HumanMessage):
            wire.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, AIMessage):
            entry: dict[str, Any] = {"role": "assistant", "content": str(msg.content or "")}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("args", {}), ensure_ascii=False),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            wire.append(entry)
        elif isinstance(msg, ToolMessage):
            entry = {
                "role": "tool",
                "tool_call_id": msg.tool_call_id,
                "content": str(msg.content),
            }
            if msg.name:
                entry["name"] = msg.name
            wire.append(entry)
        else:
            wire.append({"role": "user", "content": str(msg.content)})
    return wire


def _parse_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Convert OpenAI/Groq/Ollama tool_calls into LangChain AIMessage tool_calls."""
    parsed: list[dict[str, Any]] = []
    for tc in raw_calls or []:
        fn = tc.get("function") or {}
        name = fn.get("name") or tc.get("name") or ""
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if not isinstance(args, dict):
            args = {}
        parsed.append(
            {
                "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                "name": name,
                "args": args,
                "type": "tool_call",
            }
        )
    return parsed


class _BoundProjectLLM:
    """Bound wrapper around ``GroqLLM`` or ``OllamaLLM`` that sends native tool schemas."""

    def __init__(self, llm: GroqLLM | OllamaLLM, tools: Sequence[BaseTool]) -> None:
        self._llm = llm
        self._tools = list(tools)
        self._tool_schemas = [convert_to_openai_tool(t) for t in self._tools]

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        wire_messages = _to_wire_messages(messages)
        if isinstance(self._llm, GroqLLM):
            return self._invoke_groq(wire_messages)
        if isinstance(self._llm, OllamaLLM):
            return self._invoke_ollama(wire_messages)
        raise TypeError(
            f"Unsupported LLM client for native tool calling: {type(self._llm).__name__}"
        )

    def _invoke_groq(self, wire_messages: list[dict[str, Any]]) -> AIMessage:
        assert isinstance(self._llm, GroqLLM)
        payload: dict[str, Any] = {
            "model": self._llm.model,
            "messages": wire_messages,
            "temperature": 0,
            "stream": False,
        }
        if self._tool_schemas:
            payload["tools"] = self._tool_schemas
            payload["tool_choice"] = "auto"

        r = None
        for attempt in range(3):
            r = self._llm.client.post(
                f"{self._llm.base_url}/chat/completions",
                headers=self._llm._headers,
                json=payload,
            )
            if r.status_code != 429 or attempt == 2:
                break
            retry_after = r.headers.get("retry-after") or r.headers.get("Retry-After")
            try:
                delay = min(max(float(retry_after), 1.0), 12.0) if retry_after else 3.0 * (attempt + 1)
            except ValueError:
                delay = 3.0 * (attempt + 1)
            time.sleep(delay)

        assert r is not None
        r.raise_for_status()
        data = r.json()
        log_prompt_cache_usage("groq", self._llm.model, data)
        msg = data["choices"][0]["message"]
        content = _THINK.sub("", msg.get("content") or "").strip()
        tool_calls = _parse_tool_calls(msg.get("tool_calls"))
        return AIMessage(content=content, tool_calls=tool_calls)

    def _invoke_ollama(self, wire_messages: list[dict[str, Any]]) -> AIMessage:
        assert isinstance(self._llm, OllamaLLM)
        payload: dict[str, Any] = {
            "model": self._llm.model,
            "messages": wire_messages,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_ctx": 8192},
        }
        if self._tool_schemas:
            payload["tools"] = self._tool_schemas

        r = self._llm.client.post(f"{self._llm.base_url}/api/chat", json=payload)
        if r.status_code == 400 and "does not support tools" in r.text.lower():
            raise RuntimeError(
                f"Configured Ollama model '{self._llm.model}' does not support native tool calling. "
                "Set LLM_MODEL to a tool-calling model (e.g., qwen3:8b or llama3.1:8b) or configure GROQ_API_KEY."
            )
        r.raise_for_status()
        msg = r.json().get("message") or {}
        content = _THINK.sub("", msg.get("content") or "").strip()
        tool_calls = _parse_tool_calls(msg.get("tool_calls"))
        return AIMessage(content=content, tool_calls=tool_calls)


class ProjectToolCallingLLM:
    """Adapter exposing ``bind_tools()`` on top of the existing ``GroqLLM`` / ``OllamaLLM``."""

    def __init__(self, llm: GroqLLM | OllamaLLM) -> None:
        self._llm = llm
        self.model = llm.model
        self.provider = type(llm).__name__

    def bind_tools(self, tools: Sequence[BaseTool]) -> _BoundProjectLLM:
        return _BoundProjectLLM(self._llm, tools)


def make_tool_calling_llm(timeout: float = 120.0) -> ProjectToolCallingLLM:
    """Reuse ``app.chat.llm.make_llm()`` with native tool-calling support."""
    return ProjectToolCallingLLM(make_llm(timeout=timeout))
