from __future__ import annotations

from app.assistant.memory import (
    empty_structured_memory,
    rewrite_contextual_query,
    update_structured_state,
)


def _mock_semantic_llm(responses: dict[str, str]):
    """Deterministic mock semantic rewriter LLM tracking call count and prompts."""
    calls: list[list[dict[str, str]]] = []

    def _llm(messages: list[dict[str, str]]) -> str:
        calls.append(messages)
        user_msg = messages[-1]["content"]
        for needle, reply in responses.items():
            if needle in user_msg:
                return reply
        return "INDEPENDENT"

    return _llm, calls


def test_pronoun_free_followup_program_context_summer_training():
    state = update_structured_state(empty_structured_memory(), "عايز أعرف تفاصيل Summer Training")
    assert state["current_program"] == "Summer Training"

    llm, calls = _mock_semantic_llm(
        {"ايه التراكات المتاحة؟": "REWRITE: ايه التراكات المتاحة في Summer Training؟"}
    )
    rw = rewrite_contextual_query(
        "ايه التراكات المتاحة؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[
            {"role": "user", "content": "عايز أعرف تفاصيل Summer Training"},
            {"role": "assistant", "content": "التدريب الصيفي في NTI مخصص لطلاب الجامعات."},
        ],
        rewrite_llm=llm,
    )

    assert len(calls) == 1
    assert rw.was_rewritten is True
    assert rw.needs_clarification is False
    assert "Summer Training" in rw.query


def test_pronoun_free_followup_scholarship_track_and_topic_contexts():
    # Scholarship context (HireReady)
    st_hr = update_structured_state(empty_structured_memory(), "كلمني عن HireReady")
    llm_hr, _ = _mock_semantic_llm({"طب شروط التقديم؟": "REWRITE: إيه شروط التقديم في HireReady؟"})
    rw_hr = rewrite_contextual_query(
        "طب شروط التقديم؟",
        lang="ar",
        structured_state=st_hr,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "كلمني عن HireReady"}],
        rewrite_llm=llm_hr,
    )
    assert rw_hr.was_rewritten is True
    assert "HireReady" in rw_hr.query

    # Track context (Machine Learning extracted via chunk-derived catalog)
    st_ml = update_structured_state(empty_structured_memory(), "أنا مهتم بتراك Machine Learning")
    assert st_ml["current_track"] == "Machine Learning"
    llm_ml, _ = _mock_semantic_llm(
        {"لازم أكون عارف Python؟": "REWRITE: هل لازم أكون عارف Python في تراك Machine Learning؟"}
    )
    rw_ml = rewrite_contextual_query(
        "لازم أكون عارف Python؟",
        lang="ar",
        structured_state=st_ml,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "أنا مهتم بتراك Machine Learning"}],
        rewrite_llm=llm_ml,
    )
    assert rw_ml.was_rewritten is True
    assert "Machine Learning" in rw_ml.query

    # Topic context without pronouns
    st_st = update_structured_state(empty_structured_memory(), "عايز أعرف نظام الدراسة في Summer Training")
    llm_st, _ = _mock_semantic_llm(
        {"طب بيكون فيه مشاريع عملية؟": "REWRITE: هل يوجد مشاريع عملية في Summer Training؟"}
    )
    rw_st = rewrite_contextual_query(
        "طب بيكون فيه مشاريع عملية؟",
        lang="ar",
        structured_state=st_st,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "عايز أعرف نظام الدراسة في Summer Training"}],
        rewrite_llm=llm_st,
    )
    assert rw_st.was_rewritten is True
    assert "Summer Training" in rw_st.query


def test_independent_question_is_not_polluted_with_previous_program():
    state = update_structured_state(empty_structured_memory(), "عايز أعرف تفاصيل Summer Training")
    llm, calls = _mock_semantic_llm({"SQL و NoSQL": "INDEPENDENT"})

    rw = rewrite_contextual_query(
        "إيه الفرق بين SQL و NoSQL؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "عايز أعرف تفاصيل Summer Training"}],
        rewrite_llm=llm,
    )

    assert len(calls) == 1
    assert rw.was_rewritten is False
    assert rw.needs_clarification is False
    assert rw.query == "إيه الفرق بين SQL و NoSQL؟"
    assert "Summer Training" not in rw.query


def test_explicit_context_switch_skips_llm_and_updates_structured_state():
    st1 = update_structured_state(empty_structured_memory(), "كلمني عن Summer Training")
    assert st1["current_program"] == "Summer Training"

    llm, calls = _mock_semantic_llm({})
    switch_msg = "طيب بالنسبة لـ HireReady، إيه التراكات المتاحة؟"
    rw = rewrite_contextual_query(
        switch_msg,
        lang="ar",
        structured_state=st1,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "كلمني عن Summer Training"}],
        rewrite_llm=llm,
    )

    # Zero LLM call when a new program is explicitly named!
    assert len(calls) == 0
    assert rw.was_rewritten is False
    assert rw.query == switch_msg

    st2 = update_structured_state(st1, switch_msg)
    assert st2["current_program"] == "HireReady"


def test_rolling_summary_only_multiple_entities_clarification_and_empty_memory():
    # Context stored ONLY in rolling_summary (no recent_messages, empty structured_state)
    llm_sum, _ = _mock_semantic_llm(
        {"What are the available tracks?": "REWRITE: What are the available tracks in Creativa?"}
    )
    rw_sum = rewrite_contextual_query(
        "What are the available tracks?",
        lang="en",
        structured_state=empty_structured_memory(),
        rolling_summary="The user asked about NTI Creativa Innovation Hubs.",
        recent_messages=[],
        rewrite_llm=llm_sum,
    )
    assert rw_sum.was_rewritten is True
    assert "Creativa" in rw_sum.query

    # Multiple active entities -> clarification requested instead of guessing
    llm_amb, _ = _mock_semantic_llm(
        {"ايه التراكات المتاحة؟": "CLARIFY: هل تقصد تراكات HireReady أم Creativa؟"}
    )
    rw_amb = rewrite_contextual_query(
        "ايه التراكات المتاحة؟",
        lang="ar",
        structured_state=empty_structured_memory(),
        rolling_summary="User compared HireReady and Creativa.",
        recent_messages=[],
        rewrite_llm=llm_amb,
    )
    assert rw_amb.needs_clarification is True
    assert "HireReady" in (rw_amb.clarification_question or "")

    # Empty session memory -> zero LLM calls for normal questions; clarify for explicit pronoun
    llm_empty, empty_calls = _mock_semantic_llm({})
    rw_empty_normal = rewrite_contextual_query(
        "ايه التراكات المتاحة؟",
        lang="ar",
        structured_state=empty_structured_memory(),
        rolling_summary="",
        recent_messages=[],
        rewrite_llm=llm_empty,
    )
    assert len(empty_calls) == 0
    assert rw_empty_normal.was_rewritten is False
    assert rw_empty_normal.needs_clarification is False

    rw_empty_pronoun = rewrite_contextual_query(
        "What are its requirements?",
        lang="en",
        structured_state=empty_structured_memory(),
        rolling_summary="",
        recent_messages=[],
        rewrite_llm=llm_empty,
    )
    assert rw_empty_pronoun.needs_clarification is True


def test_semantic_rewrite_can_be_disabled_and_fallback_does_not_pollute():
    state = update_structured_state(empty_structured_memory(), "عايز أعرف تفاصيل Summer Training")
    llm, calls = _mock_semantic_llm({"ايه التراكات المتاحة؟": "REWRITE: ..."})

    rw_off = rewrite_contextual_query(
        "ايه التراكات المتاحة؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "عايز أعرف تفاصيل Summer Training"}],
        rewrite_llm=llm,
        semantic_enabled=False,
    )
    assert len(calls) == 0
    assert rw_off.was_rewritten is False

    # When rewrite_llm is None, pronoun-free independent question is NOT blindly suffixed
    rw_no_llm = rewrite_contextual_query(
        "إيه الفرق بين SQL و NoSQL؟",
        lang="ar",
        structured_state=state,
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "عايز أعرف تفاصيل Summer Training"}],
        rewrite_llm=None,
    )
    assert rw_no_llm.was_rewritten is False
    assert rw_no_llm.query == "إيه الفرق بين SQL و NoSQL؟"
