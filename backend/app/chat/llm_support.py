"""What the ported agents need from an LLM call: the error type and a thin `traced_complete`.

The solo version records a trace span around the call; the team repo has no tracing yet, so this
calls the client directly. The signature is kept, so tracing can be added here later."""

from typing import NamedTuple

from app.contract import LLMClient, Message

MAX_PARTIAL_CHARS = 2000  # how much of an unfinished answer an LLMError carries


class LLMError(Exception):
    """The LLM call failed: network error, timeout, HTTP error or an unusable response."""

    def __init__(self, message: str = "", done_reason: str | None = None, partial: str = ""):
        super().__init__(message)
        self.done_reason = done_reason
        self.partial = partial[:MAX_PARTIAL_CHARS]


def traced_complete(
    llm: LLMClient,
    system: str,
    messages: list[Message],
    json_schema: dict | None = None,
    *,
    schema_name: str = "",
    attempt: int | None = None,
    schema_bounds: dict | None = None,
) -> str:
    return llm.complete(system, messages, json_schema=json_schema)
class FakeCall(NamedTuple):
    system: str
    messages: list[Message]
    json_schema: dict | None


class FakeLLM:
    """Test double: returns the given responses in order and records every call."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[FakeCall] = []

    def complete(
        self, system: str, messages: list[Message], json_schema: dict | None = None
    ) -> str:
        self.calls.append(FakeCall(system, messages, json_schema))
        if len(self.calls) > len(self._responses):
            raise RuntimeError("FakeLLM has no more responses")
        return self._responses[len(self.calls) - 1]
