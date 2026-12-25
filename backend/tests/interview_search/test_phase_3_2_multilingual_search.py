"""Phase 3.2 unit tests for language-independent multilingual interview search."""

from __future__ import annotations

from app.interview_search.query_builder import (
    allocate_dual_path_queries,
    build_common_search_queries,
    build_search_queries,
    resolve_program,
)


def _has_ar(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def _has_en(text: str) -> bool:
    return any("a" <= ch.lower() <= "z" for ch in text)


def test_language_parameter_does_not_restrict_actual_or_common_queries():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    actual_ar, common_ar = allocate_dual_path_queries(res, language="ar", max_queries=6)
    actual_en, common_en = allocate_dual_path_queries(res, language="en", max_queries=6)
    actual_mix, common_mix = allocate_dual_path_queries(res, language="mixed", max_queries=6)
    actual_none, common_none = allocate_dual_path_queries(res, language=None, max_queries=6)

    assert actual_ar == actual_en == actual_mix == actual_none
    assert common_ar == common_en == common_mix == common_none


def test_actual_queries_include_arabic_english_and_mixed_with_nti_anchors():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    qs = build_search_queries(res, language="en", max_queries=6)
    assert len(qs) == 6
    assert any(_has_ar(q) and _has_en(q) for q in qs)  # mixed AR+EN
    assert any(not _has_ar(q) and _has_en(q) for q in qs)  # pure EN
    for q in qs:
        ql = q.lower()
        assert "nti" in ql or "digital egypt youth" in ql
        assert "hireready" in ql


def test_common_queries_include_arabic_and_english_without_nti_anchors():
    res_ai = resolve_program("HireReady", track_name="AI", interview_type="technical")
    qs_ai = build_common_search_queries(res_ai, language="en", max_queries=4)
    assert len(qs_ai) == 4
    assert any(_has_ar(q) for q in qs_ai)
    assert any(not _has_ar(q) and _has_en(q) for q in qs_ai)
    for q in qs_ai:
        ql = q.lower()
        assert "nti" not in ql
        assert "hireready" not in ql

    res_ds = resolve_program("HireReady", track_name="Data Science", interview_type="technical")
    qs_ds = build_common_search_queries(res_ds, language="ar", max_queries=4)
    assert any("علم البيانات" in q for q in qs_ds)
    assert any("data science" in q.lower() for q in qs_ds)


def test_small_max_queries_never_exceeds_budget_and_actual_keeps_priority():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    for budget in (1, 2, 3, 4, 5, 6):
        aq, cq = allocate_dual_path_queries(res, language="en", max_queries=budget)
        assert len(aq) + len(cq) <= budget
        assert len(aq) >= len(cq)
        assert len(aq) >= 1
        assert len({q.lower() for q in [*aq, *cq]}) == len(aq) + len(cq)


def test_unsupported_track_still_returns_no_common_queries():
    res = resolve_program("HireReady", track_name="Underwater Basket Weaving")
    assert build_common_search_queries(res, language="ar", max_queries=4) == []
    assert build_common_search_queries(res, language="en", max_queries=4) == []
    aq, cq = allocate_dual_path_queries(res, language="en", max_queries=6)
    assert len(aq) == 6
    assert cq == []
