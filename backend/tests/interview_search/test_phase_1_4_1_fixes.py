"""Phase 1.4.1 isolated regression tests:
- Social-media comment thread isolation (zero cross-unit evidence leakage)
- Question-level intent classification (applicant/eligibility/logistics/scheduling/program-info vs interview Qs)
- Incomplete/mid-sentence snippet rejection (preserving legitimate short technical questions)
- Author attribution preservation on genuine first-person comment experiences

Makes ZERO external network calls.
"""

from __future__ import annotations

import pytest

from app.interview_search.providers.base import ExtractedPage, SearchHit
from app.interview_search.query_builder import resolve_program
from app.interview_search.verifier import classify_question_intent, verify_and_extract_with_metrics


# ---------------------------------------------------------------------------
# A. Facebook Thread Isolation & Zero Cross-Unit Evidence Leakage
# ---------------------------------------------------------------------------

def test_facebook_thread_isolates_comments_and_only_keeps_genuine_interview_question():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://www.facebook.com/nti.egypt/posts/hireready-ai-announcement-123"
    hit = SearchHit(
        url=url,
        title="National Telecommunication Institute - Digital Egypt Youth – HireReady | AI",
        content="Announcement post",
    )
    page = ExtractedPage(
        url=url,
        raw_content=(
            "Digital Egypt Youth – HireReady at National Telecommunication Institute (NTI Egypt) in AI track.\n"
            "- Dalia Khaled Hamed: هو مقر الامتحان والانترفيو بيكون فين ؟\n"
            "- محمد طارق: ينفع للطلبه ؟\n"
            "- Mohamed Sanad: لازم تكون مخلص جيش حتا لو هتخش ف شهر ٧ ولا عادي ؟؟\n"
            "- Abdo Kashmer: مين الفئة اللي تقدر تقدم ؟\n"
            "- A'laa Al-DmiRy: مبيفتحش معايا خالص من امبارح ؟\n"
            "- يوسف حسين: التراكات اللي مكتوب جنبها محافظات معينه مش هاتبقث متاحة غير في المحافظات دي ؟\n"
            "- Sara Ahmed: In my NTI HireReady AI technical interview in Egypt, they asked me to explain the difference between overfitting and underfitting.\n"
        ),
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    c = cands[0]
    assert "overfitting and underfitting" in c.question.lower()
    assert c.evidence_level == "exact_program_evidence"
    assert c.verification_status == "verified"
    assert c.track_match_status == "exact_track_match"
    assert c.source.url == url
    assert c.evidence_audit.is_comment is True
    assert c.evidence_audit.author == "Sara Ahmed"
    assert c.evidence_audit.unit_id == "comment_7"
    # Verify applicant/logistics comments were explicitly rejected with reasons.
    assert rej.get("interview_logistics", 0) >= 1
    assert rej.get("applicant_eligibility", 0) >= 2


def test_comment_never_inherits_program_track_or_interview_from_parent_or_sibling():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://www.facebook.com/groups/981088199996406/posts/1428192358619319"
    hit = SearchHit(
        url=url,
        title="NTI HireReady AI track discussion",
        content="Group post",
    )
    page = ExtractedPage(
        url=url,
        raw_content=(
            "NTI HireReady AI track at National Telecommunication Institute — interview thread.\n"
            "- User One: What is the difference between a list and a tuple?\n"
            "- User Two: How many tracks does Cybersecurity have in this round?\n"
        ),
        success=True,
    )
    cands, _, rej = verify_and_extract_with_metrics(hit, page, res)
    # Neither comment contains its own interview-event evidence -> ZERO verified results!
    assert cands == []
    assert rej.get("not_an_actual_interview_question", 0) >= 1


def test_genuine_comment_with_different_track_never_inherits_ai_from_post():
    res = resolve_program("HireReady", track_name="AI")
    url = "https://www.facebook.com/groups/981088199996406/posts/999"
    hit = SearchHit(
        url=url,
        title="NTI HireReady AI track",
        content="Group post",
    )
    page = ExtractedPage(
        url=url,
        raw_content=(
            "NTI HireReady AI track at National Telecommunication Institute.\n"
            "- Karim Nabil: In my NTI HireReady Cybersecurity technical interview in Egypt, they asked me to explain how a firewall inspects packets.\n"
        ),
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    assert len(cands) == 1
    assert cands[0].track_match_status == "different_track"
    assert cands[0].evidence_audit.author == "Karim Nabil"


# ---------------------------------------------------------------------------
# B. Applicant, Eligibility, Process, Program-Info & Logistics Rejection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "question,expected_intent",
    [
        ("ينفع للطلبة؟", "applicant_eligibility"),
        ("لازم أكون مخلص جيش؟", "applicant_eligibility"),
        ("مين الفئة اللي تقدر تقدم؟", "applicant_eligibility"),
        ("مبيفتحش معايا خالص من امبارح ؟", "application_process"),
        ("إيه التراكات المتاحة؟", "program_information"),
        ("هو مفيش اوفلاين في السمر؟", "program_information"),
        ("الانترفيو بيجيلي بعد قد إيه من التقديم؟", "interview_logistics"),
        ("هو مقر الامتحان والانترفيو بيكون فين ؟", "interview_logistics"),
        ("Is this program available for students?", "applicant_eligibility"),
        ("Do I need to finish military service before applying?", "applicant_eligibility"),
        ("Where does the interview take place?", "interview_logistics"),
        ("How long after applying will I receive an interview invitation?", "interview_logistics"),
        ("What tracks are available?", "program_information"),
        ("What are the interview questions?", "interview_preparation_request"),
        ("Is there an interview or an exam?", "program_information"),
        ("What is the difference between overfitting and underfitting?", "actual_interview_question"),
        ("Explain CNN vs RNN?", "actual_interview_question"),
        ("What is overfitting?", "actual_interview_question"),
    ],
)
def test_question_level_intent_classification(question: str, expected_intent: str):
    assert classify_question_intent(question) == expected_intent


# ---------------------------------------------------------------------------
# C. Incomplete & Mid-Sentence Snippet Rejection
# ---------------------------------------------------------------------------

def test_eta_incomplete_fragments_rejected_while_short_technical_question_preserved():
    res = resolve_program("Summer Training")
    url = "http://www.nti.sci.eg/eta"
    hit = SearchHit(
        url=url,
        title="NTI - National Telecommunication Institute ETA",
        content="snippet",
    )
    page = ExtractedPage(
        url=url,
        raw_content=(
            "NTI Egypt technical interview experience.\n"
            "of any training unit?\n"
            "registration details and need to correct it?\n"
            "and how to apply?\n"
            "What is overfitting?\n"
        ),
        success=True,
    )
    cands, _, _ = verify_and_extract_with_metrics(hit, page, res)
    qs = [c.question for c in cands]
    assert qs == ["What is overfitting?"]
