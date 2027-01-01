"""Focused tests for explicit `last_followup` state and contextual follow-up rewriting."""

from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage

from app.assistant.graph import MainAssistantAgent
from app.assistant.memory import empty_structured_memory, rewrite_contextual_query
from app.assistant.session_store import SessionStore
from app.assistant.tools import ToolRegistry, make_knowledge_tool
from app.contract import ChatRequest, ChatResponse, Citation


def _recent_with_assistant(text: str, program_note: str = "HireReady") -> list[dict[str, str]]:
    return [
        {"role": "user", "content": f"Tell me about {program_note}"},
        {"role": "assistant", "content": text},
    ]


class _StubToolLLM:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        user_text = str(messages[-1].content)
        return AIMessage(
            content="",
            tool_calls=[
                {"id": "call_kb", "name": "knowledge", "args": {"query": user_text, "lang": "ar"}}
            ],
        )


class _RecordingPipeline:
    def __init__(self, answer: str):
        self._answer = answer
        self.queries: list[str] = []

    def answer(self, query: str, lang: str) -> ChatResponse:
        self.queries.append(query)
        return ChatResponse(
            message_id="kb-1",
            answer=self._answer,
            citations=[Citation(title="HireReady", url="https://www.nti.sci.eg/dey/")],
            refused=False,
            reply_kind="answer",
        )


def test_declarative_followup_followed_by_arabic_acceptance_triggers_rewrite() -> None:
    declarative = "لو حابب تعرف أكتر عن المسار اللي اخترته 'Agentic AI Developer'، أنا موجود أساعدك."
    seen: list[str] = []

    def _llm(messages):
        seen.append(messages[-1]["content"])
        return "تفاصيل مسار Agentic AI Developer في HireReady"

    res = rewrite_contextual_query(
        "آه عرفني أكتر",
        lang="ar",
        structured_state={"current_program": "HireReady", "current_track": "Agentic AI Developer", "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=_recent_with_assistant(f"معلومات عن HireReady.\n\n{declarative}"),
        previous_followup=declarative,
        rewrite_llm=_llm,
    )
    assert res.was_rewritten is True
    assert "Agentic AI Developer" in res.query
    assert declarative in seen[0]


def test_ordinary_clarification_question_without_last_followup_does_not_trigger_rewrite() -> None:
    def _must_not_call(messages):
        raise AssertionError("Ordinary clarification ending with ؟ must NOT trigger follow-up rewrite path")

    res = rewrite_contextual_query(
        "آه عرفني أكتر",
        lang="ar",
        structured_state=empty_structured_memory(),
        rolling_summary="",
        recent_messages=_recent_with_assistant("تقصد أنهي تراك؟"),
        previous_followup=None,
        rewrite_llm=_must_not_call,
    )
    assert res.was_rewritten is False
    assert res.query == "آه عرفني أكتر"


def test_longer_english_and_arabic_replies_trigger_rewrite() -> None:
    # 9-word English reply without demonstrative pronouns
    en_calls = 0

    def _en_llm(messages):
        nonlocal en_calls
        en_calls += 1
        return "HireReady program overview and details"

    res_en = rewrite_contextual_query(
        "I would like to know more about the program.",
        lang="en",
        structured_state={"current_program": "HireReady", "current_track": None, "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=_recent_with_assistant("HireReady is an NTI initiative."),
        previous_followup="If you want more details about HireReady, I can share them.",
        rewrite_llm=_en_llm,
    )
    assert en_calls == 1
    assert res_en.was_rewritten is True
    assert "HireReady" in res_en.query

    # 6-8 word Arabic reply without demonstrative pronouns
    ar_calls = 0

    def _ar_llm(messages):
        nonlocal ar_calls
        ar_calls += 1
        return "تفاصيل منحة HireReady"

    res_ar = rewrite_contextual_query(
        "ممكن أعرف تفاصيل أكتر عن المنحة؟",
        lang="ar",
        structured_state={"current_program": "HireReady", "current_track": None, "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=_recent_with_assistant("منحة HireReady تابعة للمعهد القومي للاتصالات."),
        previous_followup="تحب تعرف تفاصيل أكتر عن المنحة؟",
        rewrite_llm=_ar_llm,
    )
    assert ar_calls == 1
    assert res_ar.was_rewritten is True
    assert "HireReady" in res_ar.query


def test_clear_independent_question_about_another_program_is_not_rewritten() -> None:
    def _must_not_call(messages):
        raise AssertionError("Independent question naming another program must skip rewriting")

    res = rewrite_contextual_query(
        "What are the available tracks in Creativa?",
        lang="en",
        structured_state={"current_program": "HireReady", "current_track": None, "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=_recent_with_assistant("HireReady is an NTI program."),
        previous_followup="Would you like to check HireReady fees?",
        rewrite_llm=_must_not_call,
    )
    assert res.was_rewritten is False
    assert res.query == "What are the available tracks in Creativa?"


def test_rewrite_failure_and_timeout_fallback_safely_to_original_query() -> None:
    followup = "لو حابب تعرف أكتر أنا موجود أساعدك."

    def _boom(messages):
        raise RuntimeError("LLM unavailable")

    res_err = rewrite_contextual_query(
        "آه عرفني أكتر",
        lang="ar",
        structured_state={"current_program": "HireReady", "current_track": None, "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=_recent_with_assistant("معلومات عن HireReady."),
        previous_followup=followup,
        rewrite_llm=_boom,
    )
    assert res_err.was_rewritten is False
    assert res_err.query == "آه عرفني أكتر"

    def _slow(messages):
        time.sleep(1.5)
        return "Too late"

    res_timeout = rewrite_contextual_query(
        "Yes please",
        lang="en",
        structured_state={"current_program": "HireReady", "current_track": None, "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=_recent_with_assistant("HireReady info."),
        previous_followup="Would you like details on HireReady?",
        rewrite_llm=_slow,
        timeout=0.3,
    )
    assert res_timeout.was_rewritten is False
    assert res_timeout.query == "Yes please"


def test_long_contextual_followups_arabic_and_english_trigger_rewrite() -> None:
    long_ar = (
        "أنا كنت بسألك قبل شوية عن التراك اللي كنا بنتكلم عليه، "
        "ممكن تشرحلي المحتوى العملي والمتطلبات الأساسية بتاعته بالتفصيل من فضلك؟"
    )
    assert len(long_ar.split()) > 15
    ar_res = rewrite_contextual_query(
        long_ar,
        lang="ar",
        structured_state={"current_program": "HireReady", "current_track": "Agentic AI Developer", "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=_recent_with_assistant("معلومات عن HireReady."),
        previous_followup="لو حابب تعرف تفاصيل أكتر عن المسار، قولّي.",
        rewrite_llm=lambda m: "محتوى ومتطلبات مسار Agentic AI Developer في HireReady",
    )
    assert ar_res.was_rewritten is True
    assert "Agentic AI Developer" in ar_res.query

    long_en = (
        "I noticed earlier we were talking about the program you mentioned, "
        "could you please walk me through every remaining official detail and schedule?"
    )
    assert len(long_en.split()) > 15
    en_res = rewrite_contextual_query(
        long_en,
        lang="en",
        structured_state={"current_program": "HireReady", "current_track": None, "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=_recent_with_assistant("HireReady is an NTI initiative."),
        previous_followup="Would you like more details about the program?",
        rewrite_llm=lambda m: "Official details and schedule for HireReady",
    )
    assert en_res.was_rewritten is True
    assert "HireReady" in en_res.query


def test_long_independent_question_remains_unchanged() -> None:
    independent = (
        "Could you please explain what the official working hours of the institute "
        "headquarters are during public holidays and summer months?"
    )
    assert len(independent.split()) > 15
    res = rewrite_contextual_query(
        independent,
        lang="en",
        structured_state={"current_program": "HireReady", "current_track": None, "current_topic": None, "current_location": None},
        rolling_summary="Earlier discussion was about HireReady.",
        recent_messages=_recent_with_assistant("HireReady info."),
        previous_followup="Want to know more about HireReady?",
        rewrite_llm=lambda m: independent,
    )
    assert res.was_rewritten is False
    assert res.query == independent


def test_explicit_location_and_missing_context_bypass_rewrite() -> None:
    def _must_not_call(messages):
        raise AssertionError("Should bypass rewrite_llm")

    # Explicit location mention bypasses rewriting
    res_loc = rewrite_contextual_query(
        "ما هي مواعيد العمل في القرية الذكية؟",
        lang="ar",
        structured_state={"current_program": "HireReady", "current_track": None, "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=_recent_with_assistant("HireReady info."),
        previous_followup="تحب تعرف تفاصيل أكتر؟",
        rewrite_llm=_must_not_call,
    )
    assert res_loc.was_rewritten is False

    # Missing previous context bypasses rewriting
    res_empty = rewrite_contextual_query(
        "Tell me more about the training schedule and requirements please",
        lang="en",
        structured_state=empty_structured_memory(),
        rolling_summary="",
        recent_messages=[],
        previous_followup=None,
        rewrite_llm=_must_not_call,
    )
    assert res_empty.was_rewritten is False


def test_last_followup_lifecycle_persistence_and_session_isolation(tmp_path: Path) -> None:
    store = SessionStore(db_path=tmp_path / "followup_sessions.sqlite", ttl_minutes=30)
    pipeline = _RecordingPipeline("معلومات رسمية عن منحة HireReady.")
    followup_queue = [
        "لو حابب تعرف أكتر عن شروط HireReady، قولّي.",  # Turn 1 (declarative)
        "تحب تعرف المستندات المطلوبة لمنحة HireReady؟",  # Turn 2 (new follow-up replaces old)
        "NONE",                                           # Turn 3 (no follow-up clears last_followup)
    ]
    followup_idx = 0
    rewrite_seen: list[str] = []

    def _followup_llm(messages):
        nonlocal followup_idx
        val = followup_queue[min(followup_idx, len(followup_queue) - 1)]
        followup_idx += 1
        return val if val == "NONE" else f"SUGGESTION: {val}"

    def _rewrite_llm(messages):
        rewrite_seen.append(messages[-1]["content"])
        return "شروط القبول في منحة HireReady"

    reg = ToolRegistry()
    reg.register(make_knowledge_tool(pipeline))
    agent = MainAssistantAgent(
        reg,
        _StubToolLLM(),
        session_store=store,
        summary_llm=_followup_llm,
        rewrite_llm=_rewrite_llm,
    )

    # Turn 1: generates declarative follow-up and saves it in last_followup
    s1 = agent.invoke_state(ChatRequest(session_id="sess-A", message="كلمني عن HireReady", lang="ar"))
    assert s1["last_followup"] == followup_queue[0]
    assert s1["response"].followup == followup_queue[0]

    # Turn 2: reads Turn 1's last_followup for rewriting BEFORE replacing it with Turn 2's follow-up
    s2 = agent.invoke_state(ChatRequest(session_id="sess-A", message="آه عرفني أكتر", lang="ar"))
    assert len(rewrite_seen) == 1
    assert followup_queue[0] in rewrite_seen[0]
    assert pipeline.queries[-1] == "شروط القبول في منحة HireReady"
    assert s2["last_followup"] == followup_queue[1]
    assert s2["response"].followup == followup_queue[1]

    # Turn 3: new response has NO follow-up -> last_followup is cleared to None
    s3 = agent.invoke_state(ChatRequest(session_id="sess-A", message="أيوه قولّي المستندات", lang="ar"))
    assert s3["last_followup"] is None
    assert s3["response"].followup is None

    # Session B is completely isolated and must NOT see Session A's follow-up state
    rewrite_calls_before_b = len(rewrite_seen)
    s_b = agent.invoke_state(ChatRequest(session_id="sess-B", message="آه عرفني أكتر", lang="ar"))
    assert len(rewrite_seen) == rewrite_calls_before_b
    assert s_b["response"].followup == "NONE" or s_b["last_followup"] is None

    store.close()


def test_clarify_with_first_person_search_query_is_not_shown_as_clarification() -> None:
    restated = (
        "إيه الشروط المطلوبة عشان أقدر أقدم في مسار الذكاء الاصطناعي للأعمال "
        "(AI For Business) ضمن مبادرة كرياتيفا في الإسماعيلية؟"
    )
    rw = rewrite_contextual_query(
        "طب إيه اللي المفروض أكون عارفه قبل ما أبدأ؟",
        lang="ar",
        structured_state={"current_program": "Creativa", "current_track": None, "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=[{"role": "assistant", "content": "AI For Business متاح ضمن كرياتيفا."}],
        rewrite_llm=lambda _m: f"CLARIFY: {restated}",
    )
    assert rw.needs_clarification is False
    assert rw.clarification_question is None
    assert rw.was_rewritten is True
    assert rw.query == restated

    # Genuine user-facing clarification question must still be preserved
    genuine = "هل تقصد مسار AI For Business في كرياتيفا أم التدريب الصيفي؟"
    rw_gen = rewrite_contextual_query(
        "طب إيه شروطه؟",
        lang="ar",
        structured_state={"current_program": None, "current_track": None, "current_topic": None, "current_location": None},
        rolling_summary="",
        recent_messages=[{"role": "assistant", "content": "AI For Business متاح في كرياتيفا والتدريب الصيفي."}],
        rewrite_llm=lambda _m: f"CLARIFY: {genuine}",
    )
    assert rw_gen.needs_clarification is True
    assert rw_gen.clarification_question == genuine


def test_fallback_tool_query_preserved_only_for_short_ack_on_rewrite_failure() -> None:
    import time

    prev_fu = "تحب تعرف تفاصيل أكتر عن تدريب الصيف أو منحة مصر الرقمية DEY؟"
    ctx_query = "تفاصيل تدريب الصيف ومنحة مصر الرقمية DEY Creativa"
    empty_state = {
        "current_program": None,
        "current_track": None,
        "current_topic": None,
        "current_location": None,
    }

    # 1. Rewrite succeeds -> rewritten query is used (NOT fallback_query)
    rw_ok = rewrite_contextual_query(
        "ياريت",
        lang="ar",
        structured_state=empty_state,
        rolling_summary="",
        recent_messages=[],
        previous_followup=prev_fu,
        rewrite_llm=lambda _m: "تفاصيل منحة DEY وتدريب الصيف",
        fallback_query=ctx_query,
    )
    assert rw_ok.was_rewritten is True
    assert rw_ok.query == "تفاصيل منحة DEY وتدريب الصيف"

    # 2. Rewrite raises 503 -> valid contextual fallback_query is preserved
    def _fail_503(_m):
        raise RuntimeError("503 Service Unavailable")

    rw_503 = rewrite_contextual_query(
        "ياريت",
        lang="ar",
        structured_state=empty_state,
        rolling_summary="",
        recent_messages=[],
        previous_followup=prev_fu,
        rewrite_llm=_fail_503,
        fallback_query=ctx_query,
    )
    assert rw_503.was_rewritten is True
    assert rw_503.query == ctx_query

    # 3. Rewrite times out -> valid contextual fallback_query is preserved
    def _slow(_m):
        time.sleep(0.25)
        return "too late"

    rw_to = rewrite_contextual_query(
        "ياريت",
        lang="ar",
        structured_state=empty_state,
        rolling_summary="",
        recent_messages=[],
        previous_followup=prev_fu,
        rewrite_llm=_slow,
        timeout=0.05,
        fallback_query=ctx_query,
    )
    assert rw_to.was_rewritten is True
    assert rw_to.query == ctx_query

    # 4. Short ack + no valid fallback_query -> existing safe fallback remains
    rw_none = rewrite_contextual_query(
        "ياريت",
        lang="ar",
        structured_state=empty_state,
        rolling_summary="",
        recent_messages=[],
        previous_followup=prev_fu,
        rewrite_llm=_fail_503,
        fallback_query=None,
    )
    assert rw_none.was_rewritten is False
    assert rw_none.query == "ياريت"

    # 5. Normal non-short user query + rewrite failure -> existing fallback remains (no fallback_query override)
    long_q = "إيه الشروط والأوراق المطلوبة للتقديم في المسار ده؟"
    rw_norm = rewrite_contextual_query(
        long_q,
        lang="ar",
        structured_state=empty_state,
        rolling_summary="",
        recent_messages=[],
        previous_followup=prev_fu,
        rewrite_llm=_fail_503,
        fallback_query=ctx_query,
    )
    assert rw_norm.was_rewritten is False
    assert rw_norm.query == long_q

    # 6. Malformed or acknowledgment-only fallback_query candidates -> rejected
    for bad in ("", "تمام", "yes", "CLARIFY: أي برنامج؟", "line1\nline2", "singleword", "x" * 501):
        rw_bad = rewrite_contextual_query(
            "ياريت",
            lang="ar",
            structured_state=empty_state,
            rolling_summary="",
            recent_messages=[],
            previous_followup=prev_fu,
            rewrite_llm=_fail_503,
            fallback_query=bad,
        )
        assert rw_bad.was_rewritten is False, f"Bad fallback accepted: {bad!r}"
        assert rw_bad.query == "ياريت"
