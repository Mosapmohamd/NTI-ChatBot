"""Phase 1.4.2.1 regression tests for all 4 Phase 1.4.2 audit findings:
1. Topic-prefixed technical bullets are preserved (never misclassified as comments).
2. Preparation & logistics meta-questions (including "my interview") are rejected.
3. Admission/GPA questions in non-comment posts are rejected as applicant_eligibility.
4. Nested replies without dashes are isolated conservatively (never promoted to post_* or verified).

Makes ZERO external network calls.
"""

from __future__ import annotations

import pytest

from app.interview_search.providers.base import ExtractedPage, SearchHit
from app.interview_search.query_builder import resolve_program
from app.interview_search.verifier import (
    _split_evidence_units,
    classify_question_intent,
    verify_and_extract_with_metrics,
)


# ---------------------------------------------------------------------------
# Finding 1: Topic-prefixed technical bullets vs genuine social-media comments
# ---------------------------------------------------------------------------

def test_topic_colon_bullets_under_interview_lead_in_are_preserved():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://medium.com/@cand/hireready-ai-exp"
    raw = (
        "NTI HireReady AI technical interview experience in Egypt.\n"
        "In my interview they asked me:\n"
        "- Machine Learning: What is overfitting in machine learning?\n"
        "- Deep Learning: Explain the difference between CNN and RNN?\n"
    )
    units = _split_evidence_units(raw)
    assert all(not u.is_comment for u in units)

    hit = SearchHit(url=url, title="My NTI HireReady AI Interview", content="snippet")
    cands, _, rej = verify_and_extract_with_metrics(
        hit, ExtractedPage(url=url, raw_content=raw, success=True), res
    )
    assert len(cands) == 2
    assert rej == {}
    assert all(c.evidence_level == "exact_program_evidence" for c in cands)
    assert all(c.verification_status == "verified" for c in cands)
    assert all(c.track_match_status == "exact_track_match" for c in cands)
    assert all(c.evidence_audit.is_comment is False for c in cands)
    assert all(c.source.url == url for c in cands)
    qs = " | ".join(c.question.lower() for c in cands)
    assert "overfitting" in qs
    assert "cnn and rnn" in qs


def test_real_author_attributed_comments_remain_isolated():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://www.facebook.com/nti.egypt/posts/hireready-ai-1"
    raw = (
        "NTI HireReady AI track at National Telecommunication Institute.\n"
        "- Sara Ahmed: In my NTI HireReady AI technical interview in Egypt, they asked me: What is gradient descent?\n"
        "- Ali Hassan: What is the difference between a list and a tuple?\n"
    )
    units = _split_evidence_units(raw)
    comments = [u for u in units if u.is_comment]
    assert len(comments) == 2
    assert {c.author for c in comments} == {"Sara Ahmed", "Ali Hassan"}

    hit = SearchHit(url=url, title="NTI HireReady AI", content="snippet")
    cands, _, rej = verify_and_extract_with_metrics(
        hit, ExtractedPage(url=url, raw_content=raw, success=True), res
    )
    assert len(cands) == 1
    assert cands[0].evidence_audit.author == "Sara Ahmed"
    assert rej.get("not_an_actual_interview_question", 0) == 1


# ---------------------------------------------------------------------------
# Finding 2 & 3: Prep, Logistics & Applicant Eligibility Classification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "question,expected",
    [
        ("What questions were asked in the interview?", "interview_preparation_request"),
        ("What questions did they ask you during your interview?", "interview_preparation_request"),
        ("When will I receive my interview invitation?", "interview_logistics"),
        ("Where does the interview take place?", "interview_logistics"),
        ("Is there an interview or an exam?", "program_information"),
        ("What is the minimum GPA required for admission?", "applicant_eligibility"),
        ("What are the admission requirements?", "applicant_eligibility"),
        ("Is there a minimum GPA?", "applicant_eligibility"),
        ("Am I eligible to apply?", "applicant_eligibility"),
        ("Is this program open to university students?", "applicant_eligibility"),
        ("Do I need to finish military service?", "applicant_eligibility"),
        ("إيه الأسئلة اللي اتسألت في الانترفيو؟", "interview_preparation_request"),
    ],
)
def test_prep_logistics_and_eligibility_intent_classification(question: str, expected: str):
    assert classify_question_intent(question) == expected


def test_non_comment_gpa_admission_question_rejected_as_eligibility():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://www.facebook.com/nti.egypt/posts/999"
    hit = SearchHit(url=url, title="NTI HireReady AI Egypt", content="snippet")
    page = ExtractedPage(
        url=url,
        raw_content=(
            "NTI HireReady AI technical interview information at National Telecommunication Institute.\n"
            "What is the minimum GPA required for admission?\n"
        ),
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert cands == []
    assert rej.get("applicant_eligibility") == 1


# ---------------------------------------------------------------------------
# Finding 4: Nested Replies Without Leading Dash
# ---------------------------------------------------------------------------

def test_nested_reply_without_dash_isolated_and_never_verified():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://www.facebook.com/groups/981088199996406/posts/555"
    raw = (
        "NTI HireReady AI technical interview at National Telecommunication Institute.\n"
        "- Ahmed Ali: In my NTI HireReady AI interview in Egypt, they asked me: What is gradient descent?\n"
        "  Reply without dash: What is the best laptop for this track?\n"
    )
    units = _split_evidence_units(raw)
    reply_units = [u for u in units if u.is_comment and u.author is None]
    assert len(reply_units) == 1

    hit = SearchHit(url=url, title="NTI HireReady AI", content="snippet")
    cands, _, rej = verify_and_extract_with_metrics(
        hit, ExtractedPage(url=url, raw_content=raw, success=True), res
    )
    assert len(cands) == 1
    assert cands[0].evidence_audit.author == "Ahmed Ali"
    assert cands[0].evidence_level == "exact_program_evidence"
    assert cands[0].verification_status == "verified"
    assert rej.get("not_an_actual_interview_question", 0) >= 1
