"""Phase 3.7 regression tests for bounded Markdown Common interview-section context linkage."""

from __future__ import annotations

from app.interview_search.providers.base import ExtractedPage, SearchHit
from app.interview_search.query_builder import resolve_program
from app.interview_search.verifier import verify_and_extract_with_metrics


def test_subheading_questions_with_answers_inherit_bounded_common_section():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    url = "https://example.com/ai-ml-top-10"
    page = ExtractedPage(
        url=url,
        raw_content=(
            "## Top 10 AI/ML Interview Questions (With Expert Answers)\n\n"
            "### 1. What is the difference between supervised and unsupervised learning?\n"
            "**Answer:** Supervised learning uses labeled data.\n\n"
            "### 2. How does a decision tree work?\n"
            "**Answer:** It splits data based on feature thresholds.\n\n"
            "## Generic Python Study Notes\n\n"
            "### What is a Python decorator?\n"
            "Decorators wrap functions to extend behavior.\n"
        ),
        success=True,
    )
    cands, _w, _r = verify_and_extract_with_metrics(
        SearchHit(url=url, title="AI/ML Guide", content="snippet"),
        page,
        res,
    )
    qs = [c.original_question_text for c in cands]
    assert len(cands) == 2
    assert all(c.question_type == "common_interview_question" for c in cands)
    assert all(c.source.page_verified is True for c in cands)
    assert all(c.source.url == url for c in cands)
    assert any("supervised and unsupervised" in q.lower() for q in qs)
    assert any("decision tree" in q.lower() for q in qs)
    # Unrelated sibling H2 section MUST NOT inherit Common context!
    assert all("decorator" not in q.lower() for q in qs)


def test_bold_quoted_q_lines_under_common_heading_extracted_and_bounded():
    res = resolve_program("HireReady", track_name="Data Science", interview_type="technical")
    url = "https://example.com/ds-common"
    page = ExtractedPage(
        url=url,
        raw_content=(
            "## Key Technical Topics and Common Questions\n\n"
            '**Q: “What is overfitting in machine learning?”**\n'
            "**A:** *Supervised learning memorizes training noise.*\n\n"
            '**Q: “How do you handle missing data in statistics and pandas?”**\n'
            "**A:** *Imputation with mean or median.*\n\n"
            "## Actionable Takeaways\n\n"
            "**Q: “What laptop should I buy for data science?”**\n"
            "Buy enough RAM.\n"
        ),
        success=True,
    )
    cands, _w, _r = verify_and_extract_with_metrics(
        SearchHit(url=url, title="Data Science Prep", content="snippet"),
        page,
        res,
    )
    qs = [c.original_question_text for c in cands]
    assert len(cands) == 2
    assert any("overfitting" in q.lower() for q in qs)
    assert any("missing data" in q.lower() for q in qs)
    assert all("laptop" not in q.lower() for q in qs)


def test_meta_faq_heading_does_not_open_bounded_common_scope():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    url = "https://example.com/meta-faq-h2"
    page = ExtractedPage(
        url=url,
        raw_content=(
            "## What are common interview questions in AI / ML roles?\n\n"
            "### What is overfitting?\n"
            "Overfitting occurs when a model memorizes noise.\n"
        ),
        success=True,
    )
    cands, _w, _r = verify_and_extract_with_metrics(
        SearchHit(url=url, title="AI FAQ", content="snippet"),
        page,
        res,
    )
    assert cands == []


def test_unrelated_track_rejected_inside_bounded_common_section():
    res = resolve_program("HireReady", track_name="Cybersecurity", interview_type="technical")
    url = "https://example.com/ai-only-common"
    page = ExtractedPage(
        url=url,
        raw_content=(
            "## Top 10 AI/ML Interview Questions\n\n"
            "### 1. What is overfitting in machine learning?\n"
            "Overfitting happens when training error is low and test error is high.\n"
        ),
        success=True,
    )
    cands, _w, _r = verify_and_extract_with_metrics(
        SearchHit(url=url, title="AI Questions", content="snippet"),
        page,
        res,
    )
    assert cands == []


def test_arabic_subheading_common_section_supported():
    res = resolve_program("HireReady", track_name="AI", interview_type="technical")
    url = "https://example.com/ar-h2-common"
    page = ExtractedPage(
        url=url,
        raw_content=(
            "## أسئلة مقابلات الذكاء الاصطناعي الشائعة\n\n"
            "### ما الفرق بين التعلم الخاضع للإشراف وغير الخاضع للإشراف؟\n"
            "التعلم الخاضع للإشراف يعتمد على بيانات مصنفة.\n"
        ),
        success=True,
    )
    cands, _w, _r = verify_and_extract_with_metrics(
        SearchHit(url=url, title="أسئلة ذكاء اصطناعي", content="snippet"),
        page,
        res,
    )
    assert len(cands) == 1
    assert "التعلم الخاضع للإشراف" in cands[0].original_question_text
    assert cands[0].question_type == "common_interview_question"
