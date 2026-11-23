from datetime import date

import pytest
from pydantic import ValidationError

from app.contract import (
    ApplicationPrep,
    ChatRequest,
    ChatResponse,
    Citation,
    Eligibility,
    Profile,
    Program,
    Recommendation,
    RetrievedChunk,
)


def make_program() -> Program:
    return Program(
        id="train-to-hire",
        name_ar="تدريب للتوظيف",
        name_en="Train To Hire",
        kind="program",
        track="ai",
        min_qualification="bachelor",
        max_age=35,
        required_skills=["python"],
        conditions=["Egyptian national"],
        opens_on=date(2026, 12, 1),
        closes_on=None,
        apply_url="https://www.nti.sci.eg/apply",
        source_url="https://www.nti.sci.eg/program",
        approved=True,
        needs_review=False,
    )


def roundtrip(model):
    assert type(model)(**model.model_dump()) == model


def test_retrieved_chunk_roundtrip_and_default_kind():
    chunk = RetrievedChunk(text="t", url="https://www.nti.sci.eg/a", title="A", score=0.9)
    assert chunk.kind == "page"
    roundtrip(chunk)


def test_retrieved_chunk_faq_kind():
    chunk = RetrievedChunk(text="t", url="u", title="A", score=0.5, kind="faq")
    assert chunk.kind == "faq"
    with pytest.raises(ValidationError):
        RetrievedChunk(text="t", url="u", title="A", score=0.5, kind="blog")


def test_program_roundtrip():
    roundtrip(make_program())


def test_program_kind_is_restricted():
    data = make_program().model_dump()
    data["kind"] = "course"
    with pytest.raises(ValidationError):
        Program(**data)


def test_program_optional_fields_accept_none():
    data = make_program().model_dump()
    data.update(min_qualification=None, max_age=None, opens_on=None, closes_on=None)
    roundtrip(Program(**data))


def test_profile_roundtrip_with_everything_unknown():
    profile = Profile(qualification=None, age=None, skills=[], interests=[], goal=None)
    roundtrip(profile)


def test_eligibility_roundtrip_and_status_restricted():
    roundtrip(Eligibility(status="unknown", met=[], unmet=[], missing=["age"]))
    with pytest.raises(ValidationError):
        Eligibility(status="maybe", met=[], unmet=[], missing=[])


def test_recommendation_roundtrip():
    eligibility = Eligibility(status="eligible", met=["age"], unmet=[], missing=[])
    roundtrip(Recommendation(program_id="p", score=0.8, reasons=["skill match"], eligibility=eligibility))


def test_application_prep_roundtrip():
    roundtrip(ApplicationPrep(checklist=["CV"], missing_info=["age"], apply_url="https://www.nti.sci.eg/apply"))


def test_chat_request_roundtrip():
    roundtrip(ChatRequest(session_id="s1", message="hello", lang="en"))


def test_chat_request_rejects_unsupported_language():
    with pytest.raises(ValidationError):
        ChatRequest(session_id="s1", message="bonjour", lang="fr")


def test_chat_response_roundtrip_with_cards_and_citations():
    response = ChatResponse(
        message_id="m1",
        answer="answer",
        citations=[Citation(title="T", url="https://www.nti.sci.eg/a")],
        refused=False,
        cards=[make_program()],
        profile_missing=["age"],
    )
    roundtrip(response)
    assert response.model_dump()["citations"] == [{"title": "T", "url": "https://www.nti.sci.eg/a"}]


def test_chat_response_refusal_has_no_citations_by_default():
    response = ChatResponse(message_id="m1", answer="cannot answer", refused=True)
    assert response.citations == [] and response.cards == [] and response.profile_missing == []


def test_config_defaults():
    from app import config

    assert config.MIN_SCORE == 0.35
    assert config.EMBEDDING_DIM == 1024
    assert config.ALLOWED_SOURCE_DOMAIN == "nti.sci.eg"
