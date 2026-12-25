"""Phase 2 integration tests: Interview Search wired as a functional LangGraph tool.

Uses mocked InterviewSearchService and LLM responses. Zero live Tavily or network calls.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from app.assistant.graph import MainAssistantAgent
from app.assistant.interview import extract_interview_params, format_interview_response
from app.assistant.tools import build_default_registry
from app.contract import ChatRequest, ChatResponse, Citation
from app.interview_search.models import (
    InterviewQuestionResult,
    InterviewSearchResponse,
    SourceAttribution,
)


class _StubRagPipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def answer(self, question: str, lang: str) -> ChatResponse:
        self.calls.append((question, lang))
        return ChatResponse(
            message_id="rag-1",
            answer="Official NTI knowledge answer.",
            citations=[Citation(title="NTI", url="https://www.nti.sci.eg/")],
            refused=False,
        )


class _ScriptedBoundLLM:
    def __init__(self, responses: list[AIMessage], parent: _MockLLM) -> None:
        self._responses = list(responses)
        self._parent = parent

    def invoke(self, messages):
        self._parent.invocations.append(list(messages))
        return self._responses.pop(0)


class _MockLLM:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.invocations: list[list] = []

    def bind_tools(self, tools):
        return _ScriptedBoundLLM(self._responses, self)


class _FakeInterviewService:
    def __init__(self, response: InterviewSearchResponse | None = None, exc: Exception | None = None) -> None:
        self.calls: list[dict] = []
        self._response = response
        self._exc = exc

    def search_interview_experiences(
        self,
        program_name: str,
        track_name: str | None = None,
        interview_type: str | None = None,
        language: str | None = None,
        max_results: int = 10,
    ) -> InterviewSearchResponse:
        self.calls.append(
            {
                "program_name": program_name,
                "track_name": track_name,
                "interview_type": interview_type,
                "language": language,
                "max_results": max_results,
            }
        )
        if self._exc is not None:
            raise self._exc
        assert self._response is not None
        return self._response


def _make_q(
    text: str,
    qtype: str,
    url: str,
    *,
    platform: str = "LinkedIn",
    evidence_level: str = "exact_program_evidence",
    program_name: str | None = "NTI HireReady",
    track_name: str | None = "AI",
) -> InterviewQuestionResult:
    return InterviewQuestionResult(
        question=text,
        original_question_text=text,
        normalized_question=text.lower().rstrip("?."),
        question_type=qtype,  # type: ignore[arg-type]
        evidence_level=evidence_level,  # type: ignore[arg-type]
        first_seen_at="2026-12-25T00:00:00+00:00",
        last_verified_at="2026-12-25T00:00:00+00:00",
        verification_status="verified",
        program_name=program_name,
        track_name=track_name,
        source=SourceAttribution(
            url=url,
            title=f"{platform} Source",
            platform=platform,
            domain=url.split("/")[2],
            evidence_excerpt=text,
            page_verified=True,
            verification_status="verified",
        ),
    )


def test_interview_query_invokes_tool_and_passes_program_and_track():
    actual = _make_q("What is overfitting?", "actual_interview", "https://www.linkedin.com/posts/actual-1")
    common = _make_q(
        "Explain CNN vs RNN?",
        "common_interview_question",
        "https://towardsdatascience.com/common-dl",
        platform="Medium",
        evidence_level="general_practice_question",
        program_name=None,
    )
    svc = _FakeInterviewService(
        InterviewSearchResponse(
            status="success",
            program="NTI HireReady",
            track="AI",
            live_search_performed=True,
            live_search_status="success",
            results=[actual],
            common_interview_questions=[common],
        )
    )
    pipe = _StubRagPipeline()
    llm = _MockLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_iv",
                        "name": "interview",
                        "args": {
                            "query": "عايز أسئلة انترفيو HireReady AI",
                            "lang": "ar",
                            "program_name": "HireReady",
                            "track_name": "AI",
                        },
                    }
                ],
            )
        ]
    )
    registry = build_default_registry(pipe, interview_service=svc)
    agent = MainAssistantAgent(registry, llm, session_store=None)
    state = agent.invoke_state(
        ChatRequest(session_id="s-iv-1", message="عايز أسئلة انترفيو HireReady AI", lang="ar")
    )

    # Direct return (Pass 2 skipped), RAG NOT called, Interview service called with exact args
    assert len(llm.invocations) == 1
    assert pipe.calls == []
    assert svc.calls == [
        {
            "program_name": "HireReady",
            "track_name": "AI",
            "interview_type": None,
            "language": "ar",
            "max_results": 10,
        }
    ]
    assert state["selected_tool"] == "interview"
    assert state["execution_status"] == "executed"
    resp = state["response"]
    assert resp is not None and resp.refused is False
    assert "أسئلة من تجارب مقابلات فعلية" in resp.answer
    assert "أسئلة شائعة مرتبطة بالتراك" in resp.answer
    # Actual MUST appear before Common!
    assert resp.answer.index("أسئلة من تجارب مقابلات فعلية") < resp.answer.index("أسئلة شائعة مرتبطة بالتراك")
    assert "What is overfitting?" in resp.answer
    assert "Explain CNN vs RNN?" in resp.answer
    assert {c.url for c in resp.citations} == {
        "https://www.linkedin.com/posts/actual-1",
        "https://towardsdatascience.com/common-dl",
    }


def test_unrelated_query_does_not_invoke_interview_tool():
    svc = _FakeInterviewService()
    pipe = _StubRagPipeline()
    llm = _MockLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_kb",
                        "name": "knowledge",
                        "args": {"query": "ما هي عناوين فروع NTI؟", "lang": "ar"},
                    }
                ],
            )
        ]
    )
    registry = build_default_registry(pipe, interview_service=svc)
    agent = MainAssistantAgent(registry, llm, session_store=None)
    state = agent.invoke_state(ChatRequest(session_id="s-kb", message="ما هي عناوين فروع NTI؟", lang="ar"))
    assert state["selected_tool"] == "knowledge"
    assert len(pipe.calls) == 1
    assert svc.calls == []


def test_missing_program_returns_clarification_without_calling_service():
    svc = _FakeInterviewService()
    pipe = _StubRagPipeline()
    llm = _MockLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_iv", "name": "interview", "args": {"query": "عايز أسئلة الانترفيو", "lang": "ar"}}
                ],
            )
        ]
    )
    registry = build_default_registry(pipe, interview_service=svc)
    agent = MainAssistantAgent(registry, llm, session_store=None)
    state = agent.invoke_state(ChatRequest(session_id="s-clarify", message="عايز أسئلة الانترفيو", lang="ar"))
    assert svc.calls == []
    assert state["response"] is not None
    assert state["response"].reply_kind == "clarify"
    assert state["response"].refused is False


def test_common_only_fallback_actual_only_empty_and_dedup_precedence():
    actual = _make_q("What is overfitting?", "actual_interview", "https://www.linkedin.com/posts/a1")
    common_dup = _make_q(
        "What is overfitting?",
        "common_interview_question",
        "https://towardsdatascience.com/dup",
        evidence_level="general_practice_question",
        program_name=None,
    )
    common_extra = _make_q(
        "What is tokenization in NLP?",
        "common_interview_question",
        "https://towardsdatascience.com/nlp",
        evidence_level="general_practice_question",
        program_name=None,
    )

    # Common-only fallback
    r_common = format_interview_response(
        InterviewSearchResponse(
            status="success",
            program="NTI HireReady",
            track="AI",
            common_interview_questions=[common_extra],
        ),
        "ar",
    )
    assert r_common.refused is False
    assert "أسئلة من تجارب مقابلات فعلية" not in r_common.answer
    assert "أسئلة شائعة مرتبطة بالتراك" in r_common.answer

    # Actual-only
    r_actual = format_interview_response(
        InterviewSearchResponse(status="success", program="NTI HireReady", track="AI", results=[actual]),
        "ar",
    )
    assert r_actual.refused is False
    assert "أسئلة من تجارب مقابلات فعلية" in r_actual.answer
    assert "أسئلة شائعة مرتبطة بالتراك" not in r_actual.answer

    # Duplicate retains Actual only (does NOT reappear under Common)
    r_dup = format_interview_response(
        InterviewSearchResponse(
            status="success",
            program="NTI HireReady",
            track="AI",
            results=[actual],
            common_interview_questions=[common_dup],
        ),
        "ar",
    )
    assert "أسئلة من تجارب مقابلات فعلية" in r_dup.answer
    assert "أسئلة شائعة مرتبطة بالتراك" not in r_dup.answer

    # Empty -> honest not_found
    r_empty = format_interview_response(
        InterviewSearchResponse(status="empty", program="NTI HireReady", track="AI"),
        "ar",
    )
    assert r_empty.refused is True
    assert r_empty.reply_kind == "not_found"


def test_unsupported_ambiguous_and_provider_errors_never_look_like_empty_success():
    r_unsup = format_interview_response(
        InterviewSearchResponse(status="unsupported_program", program="Google"),
        "ar",
    )
    assert r_unsup.refused is True
    assert r_unsup.reply_kind == "off_topic"

    r_ambig = format_interview_response(
        InterviewSearchResponse(status="clarification_required", program="DEY"),
        "ar",
    )
    assert r_ambig.refused is False
    assert r_ambig.reply_kind == "clarify"

    for err_code in ("configuration_error", "rate_limited", "timeout", "provider_error"):
        r_err = format_interview_response(
            InterviewSearchResponse(
                status="error",
                program="NTI HireReady",
                error_code=err_code,
                error_message="tvly-secret-must-not-leak",
            ),
            "ar",
        )
        assert r_err.refused is True
        assert r_err.unavailable is True
        assert r_err.reply_kind != "not_found"
        assert "tvly-secret" not in r_err.answer


def test_extract_interview_params_uses_memory_safely():
    prog, track, itype = extract_interview_params(
        "عايز أسئلة الانترفيو التقني",
        structured_state={"current_program": "NTI HireReady", "current_track": "AI"},
    )
    assert prog == "NTI HireReady"
    assert track == "AI"
    assert itype == "technical"

    # Program switch must NOT inherit old track from previous program!
    prog2, track2, _ = extract_interview_params(
        "أسئلة انترفيو Creativa",
        structured_state={"current_program": "NTI HireReady", "current_track": "AI"},
    )
    assert prog2 == "NTI Creativa"
    assert track2 is None


def test_system_prompt_aligns_with_implemented_interview_tool_and_preserves_rules():
    from app.assistant.graph import ASSISTANT_SYSTEM_PROMPT

    assert "REGISTERED PLACEHOLDER" not in ASSISTANT_SYSTEM_PROMPT
    assert "placeholder tools (`interview`)" not in ASSISTANT_SYSTEM_PROMPT
    assert "4. `interview` (IMPLEMENTED):" in ASSISTANT_SYSTEM_PROMPT
    assert "Does this program have an interview?" in ASSISTANT_SYSTEM_PROMPT
    assert "route those to `knowledge`" in ASSISTANT_SYSTEM_PROMPT
    assert "Do NOT fabricate or invent interview experiences, questions, sources" in ASSISTANT_SYSTEM_PROMPT
    # Existing Knowledge, Personalization, and Complaints rules remain intact
    assert "1. `knowledge` (IMPLEMENTED" in ASSISTANT_SYSTEM_PROMPT
    assert "2. `personalization` (IMPLEMENTED)" in ASSISTANT_SYSTEM_PROMPT
    assert "3. `complaints` (IMPLEMENTED)" in ASSISTANT_SYSTEM_PROMPT
    assert "[GREETING]" in ASSISTANT_SYSTEM_PROMPT

