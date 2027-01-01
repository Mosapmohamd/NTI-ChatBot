"""Shared contract between the workstreams. Only additive changes: new fields carry defaults.
(Superset of the first contract: every field the team already used is unchanged.)
"""

from datetime import date
from typing import Literal, Protocol
from pydantic import BaseModel, Field, model_validator

Lang = Literal["ar", "en"]
ProgramKind = Literal["program", "scholarship", "training", "job", "initiative", "event"]

class RetrievedChunk(BaseModel):
    text: str
    url: str          # citation URL: always a page on ALLOWED_SOURCE_DOMAIN
    title: str
    score: float      # cosine similarity 0..1
    kind: Literal["page", "faq"] = "page"

class Program(BaseModel):
    id: str
    name_ar: str
    name_en: str
    kind: ProgramKind
    track: str
    min_qualification: str | None = None   # a key of QUALIFICATION_RANK (T9)
    max_qualification: str | None = None   # a key of QUALIFICATION_RANK; None = no upper limit
    max_age: int | None = None
    required_skills: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    opens_on: date | None = None
    closes_on: date | None = None
    apply_url: str
    source_url: str
    approved: bool = False
    needs_review: bool = False
    allowed_fields: list[str] = Field(default_factory=list)  # empty = any field
    registration_open: bool | None = None  # None = the page says nothing; False = closed
    contact_email: str | None = None  # the program page's own address (C1); None = the page has none

class Track(BaseModel):
    """One track of a program (data-5): generated from the team crawl, reviewed by hand."""
    id: str                                  # program id + "-" + slug of the track name; unique
    program: str                             # an id of programs.yaml
    name: str
    code: str | None = None                  # the NTI track code, None when the page has none
    categories: list[str] = Field(default_factory=list)
    url: str                                 # https, on ALLOWED_SOURCE_DOMAIN
    registration: Literal["open", "closed", "unknown"]
    registration_text: str | None = None     # the page's words, None when it has none
    seen_on: date                            # the day of the crawl
    approved: bool = False
    needs_review: bool = True

class Location(BaseModel):
    """One NTI place (quality-15): generated from the Contact Us and Creativa pages, reviewed by hand."""
    id: str                                  # slug of the place; unique
    kind: Literal["headquarters", "creativa_hub"]
    names: list[str] = Field(min_length=1)   # English, Arabic and common aliases; unique across places
    address: str | None = None               # the Contact Us page's text, None when it has none
    phones: list[str] = Field(default_factory=list)   # headquarters only
    fax: list[str] = Field(default_factory=list)      # headquarters only
    creativa_tracks: list[str] = Field(default_factory=list)  # track names of the Creativa page
    source_urls: list[str] = Field(min_length=1)      # https, on ALLOWED_SOURCE_DOMAIN
    approved: bool = False
    needs_review: bool = True

class Profile(BaseModel):
    qualification: str | None = None
    age: int | None = None
    skills: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    goal: str | None = None
    field_of_study: str | None = None

class Eligibility(BaseModel):
    status: Literal["eligible", "not_eligible", "unknown"]
    met: list[str] = Field(default_factory=list)
    unmet: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)

class Recommendation(BaseModel):
    program_id: str
    score: float
    reasons: list[str]
    eligibility: Eligibility

class ApplicationPrep(BaseModel):
    checklist: list[str]
    missing_info: list[str]
    apply_url: str

class Citation(BaseModel):
    title: str
    url: str

class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)
    lang: Lang

class ComplaintDraft(BaseModel):
    """A complaint email the visitor sends themselves: the bot never sends anything."""

    to: str | None = None  # the program's contact_email; None when its page gives none
    subject: str
    body: str  # ends with the placeholders the visitor fills in (name, national ID, phone, program)
    program_id: str | None = None
    source_url: str  # the program's page, or the Contact Us page when there is no address

class Choice(BaseModel):
    """One option under a clarifying question: `label` is what a button shows, `value` is the text
    sent back as the next message (the name of a program or a track, in the reply's language)."""
    label: str
    value: str

class InterviewQuestionItem(BaseModel):
    """One approved practice interview question retrieved from SQLite."""
    id: int
    number: int
    question: str
    expected_answer: str
    category: str
    difficulty: str
    topic: str = ""
    language: str = "en"
    source_type: str = "ai_generated_sample"

class InterviewQuestionSet(BaseModel):
    """Structured interview practice payload for frontend question cards and future PDF export."""
    initiative_id: str
    initiative_name_en: str
    initiative_name_ar: str
    track_id: str
    track_name: str
    total_questions: int
    category_filter: str | None = None
    difficulty_filter: str | None = None
    disclaimer: str
    questions: list[InterviewQuestionItem] = Field(default_factory=list)

class ChatResponse(BaseModel):
    message_id: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool
    cards: list[Program] = Field(default_factory=list)
    profile_missing: list[str] = Field(default_factory=list)
    unavailable: bool = False   # the model could not be reached: not an answer, not a refusal
    ask_feedback: bool = False  # the reply to a thanks message, until the chat has its feedback
    complaint: ComplaintDraft | None = None  # the email drafted for a complaint (C2)
    # What kind of reply this is, for the widget and the evals; absent (None) for an ordinary
    # answer and for the replies that were never given a kind. `refused` stays true for
    # "not_found" and "off_topic".
    reply_kind: Literal["answer", "partial", "clarify", "not_found", "chat", "off_topic"] | None = None
    # The programs or tracks a "clarify" reply asks the visitor to pick from (CV3); empty otherwise.
    options: list[Choice] = Field(default_factory=list)
    # Structured interview practice questions from SQLite (None for non-interview responses).
    interview_questions: InterviewQuestionSet | None = None
    # Optional proactive conversational follow-up suggestion (rendered independently after sources/cards).
    followup: str | None = None

class FeedbackRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    outcome: Literal["rated", "skipped"]
    stars: int | None = Field(default=None, ge=1, le=5)  # required when rated, absent when skipped
    comment: str | None = Field(default=None, max_length=500)  # only when rated
    trigger: Literal["thanks", "close", "new_chat", "idle"]

    @model_validator(mode="after")
    def _stars_and_comment_follow_the_outcome(self) -> "FeedbackRequest":
        if self.outcome == "rated" and self.stars is None:
            raise ValueError("stars are required when the outcome is rated")
        if self.outcome == "skipped" and (self.stars is not None or self.comment is not None):
            raise ValueError("a skipped feedback has no stars and no comment")
        return self

class FeedbackResponse(BaseModel):
    ok: bool

class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

class LLMClient(Protocol):
    def complete(self, system: str, messages: list[Message], json_schema: dict | None = None) -> str: ...

class SpeechToText(Protocol):
    def transcribe(self, audio: bytes, mime: str, lang_hint: str | None) -> str: ...

class Retriever(Protocol):
    def retrieve(self, query: str, lang: Lang, k: int = 5) -> list[RetrievedChunk]: ...


class RateLimitedResponse(BaseModel):
    """The body of the 429 a visitor gets over the rate limit; `Retry-After` carries the same seconds."""

    error: Literal["rate_limited"] = "rate_limited"
    retry_after: int = Field(ge=1)


class WidgetConfig(BaseModel):
    """GET /api/widget-config (W2b): what the widget needs to know before it asks for consent.

    `external_llm` names the outside service that writes the reply (the visitor's message text, with
    numbers and emails removed, is sent to it), or is null while the LLM runs on this machine.
    `voice_input` is false when VOICE_INPUT=false: the widget hides its microphone (added
    2026-12-07, so the demo can run on text only). Never a secret."""

    external_llm: Literal["Cloudflare"] | None = None
    voice_input: bool = True
