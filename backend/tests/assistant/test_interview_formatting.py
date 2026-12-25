"""Focused formatting tests for clickable interview search Markdown responses."""

from __future__ import annotations

from app.assistant.interview import format_interview_response
from app.interview_search.models import InterviewQuestionResult, InterviewSearchResponse, SourceAttribution


def _mk_q(
    q: str,
    url: str,
    *,
    platform: str = "Vertical Institute",
    q_type: str = "common_interview_question",
    ev: str = "general_practice_question",
    ver: str = "verified",
    pv: bool = True,
) -> InterviewQuestionResult:
    return InterviewQuestionResult(
        question=q,
        original_question_text=q,
        normalized_question=q.lower().rstrip("?"),
        interview_type="technical",
        question_type=q_type,  # type: ignore[arg-type]
        evidence_level=ev,  # type: ignore[arg-type]
        verification_status=ver,  # type: ignore[arg-type]
        first_seen_at="2026-12-25T00:00:00+00:00",
        last_verified_at="2026-12-25T00:00:00+00:00",
        source=SourceAttribution(
            url=url,
            title="Source Title",
            platform=platform,
            domain="example.com",
            evidence_excerpt=q,
            page_verified=pv,
            verification_status=ver,  # type: ignore[arg-type]
        ),
    )


def test_clickable_actual_and_common_questions_with_icon_and_compact_attribution():
    actual_url = "https://www.linkedin.com/posts/actual-nti"
    common_url = "https://verticalinstitute.com/blog/ai-ml"
    resp = InterviewSearchResponse(
        status="success",
        program="NTI HireReady",
        track="AI",
        results=[
            _mk_q(
                "What is gradient descent?",
                actual_url,
                platform="LinkedIn",
                q_type="actual_interview",
                ev="exact_program_evidence",
                ver="partially_verified",
                pv=True,
            )
        ],
        common_interview_questions=[
            _mk_q("What is overfitting?", common_url, ver="verified", pv=True),
            _mk_q("How does backpropagation work?", common_url, ver="snippet_only", pv=False),
        ],
    )
    out = format_interview_response(resp, "en")
    assert f"1. [What is gradient descent?]({actual_url}) [↗]({actual_url})" in out.answer
    assert "   Source: LinkedIn · Partially Verified" in out.answer
    assert f"1. [What is overfitting?]({common_url}) [↗]({common_url})" in out.answer
    assert "   Source: Vertical Institute · Page Verified" in out.answer
    assert f"2. [How does backpropagation work?]({common_url}) [↗]({common_url})" in out.answer
    assert "   Source: Vertical Institute · Snippet Only" in out.answer
    # No bare raw URL printed on the attribution line.
    for ln in out.answer.splitlines():
        if ln.strip().startswith("Source:"):
            assert "https://" not in ln


def test_multiple_sources_arabic_and_empty_category_combinations():
    url_a = "https://example.com/a"
    url_b = "https://example.com/b"

    # Actual empty + Common populated (Arabic).
    common_only = InterviewSearchResponse(
        status="success",
        program="NTI HireReady",
        track="AI",
        common_interview_questions=[
            _mk_q("ما هو overfitting؟", url_a, platform="موقع A"),
            _mk_q("ما الفرق بين CNN و RNN؟", url_b, platform="موقع B", ver="snippet_only", pv=False),
        ],
    )
    out_ar = format_interview_response(common_only, "ar")
    assert "أسئلة من تجارب مقابلات فعلية" not in out_ar.answer
    assert "أسئلة شائعة مرتبطة بالتراك" in out_ar.answer
    assert f"1. [ما هو overfitting؟]({url_a}) [↗]({url_a})" in out_ar.answer
    assert "   المصدر: موقع A · تم التحقق من الصفحة" in out_ar.answer
    assert f"2. [ما الفرق بين CNN و RNN؟]({url_b}) [↗]({url_b})" in out_ar.answer
    assert "   المصدر: موقع B · مقتطف فقط" in out_ar.answer

    # Common empty + Actual populated.
    actual_only = InterviewSearchResponse(
        status="success",
        program="NTI HireReady",
        track="AI",
        results=[
            _mk_q(
                "Explain regularization.",
                url_a,
                platform="LinkedIn",
                q_type="actual_interview",
                ev="exact_program_evidence",
            )
        ],
    )
    out_act = format_interview_response(actual_only, "en")
    assert "Actual Interview Questions — Exact Track" in out_act.answer
    assert "Common Track-Specific Interview Questions" not in out_act.answer
    assert f"1. [Explain regularization.]({url_a}) [↗]({url_a})" in out_act.answer

    # Both empty.
    both_empty = InterviewSearchResponse(status="empty", program="NTI HireReady", track="AI")
    out_empty = format_interview_response(both_empty, "en")
    assert out_empty.refused is True
    assert out_empty.reply_kind == "not_found"
    assert "No verified interview questions" in out_empty.answer
