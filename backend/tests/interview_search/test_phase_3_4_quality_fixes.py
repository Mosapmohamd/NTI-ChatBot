"""Phase 3.4 regression tests for meta-FAQ filtering, Common extraction, and adapter labels."""

from __future__ import annotations

import pytest

from app.assistant.interview import format_interview_response
from app.interview_search.models import InterviewQuestionResult, InterviewSearchResponse, SourceAttribution
from app.interview_search.providers.base import ExtractedPage, SearchHit
from app.interview_search.query_builder import resolve_program
from app.interview_search.verifier import classify_question_intent, verify_and_extract_with_metrics


@pytest.mark.parametrize(
    "meta_q",
    [
        "What are common interview questions in AI / ML roles?",
        "What are the most common data science interview questions?",
        "What are the most common data science interview questions I should practice?",
        "What interview questions should I prepare for?",
        "What are the top questions I should practice for an AI interview?",
        "ما أشهر أسئلة مقابلات الذكاء الاصطناعي؟",
        "ما الأسئلة التي يجب أن أستعد لها للمقابلة؟",
    ],
)
def test_meta_faq_questions_rejected_as_prep_requests(meta_q: str):
    assert classify_question_intent(meta_q) == "interview_preparation_request"


@pytest.mark.parametrize(
    "tech_q",
    [
        "What is overfitting?",
        "What is the difference between supervised and unsupervised learning?",
        "How does backpropagation work?",
        "Explain the bias-variance tradeoff.",
        "ما الفرق بين التعلم الخاضع للإشراف وغير الخاضع للإشراف؟",
    ],
)
def test_legitimate_technical_questions_not_rejected_by_intent_classifier(tech_q: str):
    assert classify_question_intent(tech_q) == "actual_interview_question"


def test_meta_faq_heading_excluded_while_real_numbered_and_imperative_questions_extracted():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    url = "https://example.com/ai-interview-guide"
    hit = SearchHit(url=url, title="AI ML Interview Questions Guide", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "## What are common interview questions in AI / ML roles?\n"
            "Common Machine Learning interview questions:\n"
            "1. What is overfitting?\n"
            "2. Explain the bias-variance tradeoff.\n"
            "3. How does backpropagation work?\n"
        ),
        success=True,
    )
    cands, _w, rej = verify_and_extract_with_metrics(hit, page, res)
    qs = [c.question for c in cands]
    assert len(cands) == 3
    assert all(c.question_type == "common_interview_question" for c in cands)
    assert all(c.source.url == url for c in cands)
    assert all(c.source.page_verified is True for c in cands)
    assert "What is overfitting?" in qs
    assert "Explain the bias-variance tradeoff." in qs
    assert "How does backpropagation work?" in qs
    assert all("common interview questions in ai" not in q.lower() for q in qs)
    assert rej.get("interview_preparation_request", 0) >= 1


def test_arabic_common_questions_extracted_verbatim_and_meta_heading_only_returns_empty():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    url_ar = "https://example.com/ar-ai-questions"
    page_ar = ExtractedPage(
        url=url_ar,
        raw_content=(
            "أسئلة مقابلات الذكاء الاصطناعي الشائعة:\n"
            "- ما الفرق بين التعلم الخاضع للإشراف وغير الخاضع للإشراف؟\n"
            "- اشرح معنى overfitting في تعلم الآلة\n"
        ),
        success=True,
    )
    cands_ar, _w, _r = verify_and_extract_with_metrics(
        SearchHit(url=url_ar, title="أسئلة مقابلات الذكاء الاصطناعي", content="snippet"),
        page_ar,
        res,
    )
    assert len(cands_ar) == 2
    assert any("ما الفرق بين التعلم الخاضع للإشراف" in c.original_question_text for c in cands_ar)
    assert any("اشرح معنى overfitting" in c.original_question_text for c in cands_ar)

    url_meta = "https://example.com/only-meta"
    page_meta = ExtractedPage(
        url=url_meta,
        raw_content="Common AI interview questions:\n- What are common interview questions in AI / ML roles?\n",
        success=True,
    )
    cands_meta, _w2, _r2 = verify_and_extract_with_metrics(
        SearchHit(url=url_meta, title="AI Interview FAQ", content="snippet"),
        page_meta,
        res,
    )
    assert cands_meta == []


def test_generic_educational_prose_with_imperative_lines_rejected():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    url = "https://example.com/ml-tutorial"
    page = ExtractedPage(
        url=url,
        raw_content="Beginner Machine Learning tutorial:\n1. Explain the bias-variance tradeoff.\n",
        success=True,
    )
    cands, _w, _r = verify_and_extract_with_metrics(
        SearchHit(url=url, title="ML Tutorial", content="snippet"),
        page,
        res,
    )
    assert cands == []


def _mk_item(q: str, *, q_type: str, ev: str, ver: str, pv: bool, url: str) -> InterviewQuestionResult:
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
            platform="web",
            domain="example.com",
            evidence_excerpt=q,
            page_verified=pv,
            verification_status=ver,  # type: ignore[arg-type]
        ),
    )


def test_adapter_separates_buckets_shows_badges_and_supports_mixed_framing():
    resp = InterviewSearchResponse(
        status="success",
        program="NTI HireReady",
        track="AI",
        results=[
            _mk_item(
                "What is gradient descent?",
                q_type="actual_interview",
                ev="exact_program_evidence",
                ver="verified",
                pv=True,
                url="https://example.com/exact",
            )
        ],
        different_track_results=[
            _mk_item(
                "What is a VLAN?",
                q_type="actual_interview",
                ev="exact_program_evidence",
                ver="snippet_only",
                pv=False,
                url="https://example.com/diff",
            )
        ],
        common_interview_questions=[
            _mk_item(
                "What is overfitting?",
                q_type="common_interview_question",
                ev="general_practice_question",
                ver="verified",
                pv=True,
                url="https://example.com/common",
            )
        ],
    )

    chat_en = format_interview_response(resp, "en")
    assert "Actual Interview Questions — Exact Track" in chat_en.answer
    assert "Actual Interview Questions — Different Track" in chat_en.answer
    assert "Actual Interview Questions — Program Level" not in chat_en.answer
    assert "Common Track-Specific Interview Questions" in chat_en.answer
    assert "· Page Verified" in chat_en.answer
    assert "· Snippet Only" in chat_en.answer
    assert "https://example.com/exact" in chat_en.answer
    assert "https://example.com/diff" in chat_en.answer
    assert "https://example.com/common" in chat_en.answer

    chat_ar = format_interview_response(resp, "ar")
    assert "أسئلة من تجارب مقابلات فعلية — نفس التراك" in chat_ar.answer
    assert "أسئلة من تجارب مقابلات فعلية — تراك مختلف" in chat_ar.answer
    assert "· تم التحقق من الصفحة" in chat_ar.answer
    assert "· مقتطف فقط" in chat_ar.answer

    chat_mix = format_interview_response(resp, "ar", user_message="عايز أسئلة interview لتراك AI في NTI HireReady")
    assert "Actual Interview Questions — Exact Track / أسئلة من تجارب مقابلات فعلية — نفس التراك" in chat_mix.answer
    assert "Common Track-Specific Interview Questions / أسئلة شائعة مرتبطة بالتراك" in chat_mix.answer
    assert "· Page Verified / تم التحقق من الصفحة" in chat_mix.answer
    assert "· Snippet Only / مقتطف فقط" in chat_mix.answer
