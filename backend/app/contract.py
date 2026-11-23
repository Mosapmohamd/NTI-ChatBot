"""Shared contract between the five workstreams.

Changes only by agreement of all five people. Names and fields come from the
implementation plan (Task 0).
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    text: str
    url: str
    title: str
    score: float
    # "faq" chunks are curated Q&A entries; "page" chunks come from crawled pages.
    kind: Literal["page", "faq"] = "page"


class Program(BaseModel):
    id: str
    name_ar: str
    name_en: str
    kind: Literal["program", "scholarship", "training", "job", "initiative", "event"]
    track: str
    min_qualification: str | None
    max_age: int | None
    required_skills: list[str]
    conditions: list[str]
    opens_on: date | None
    closes_on: date | None
    apply_url: str
    source_url: str
    approved: bool
    needs_review: bool


class Profile(BaseModel):
    qualification: str | None = None
    age: int | None = None
    skills: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    goal: str | None = None


class Eligibility(BaseModel):
    status: Literal["eligible", "not_eligible", "unknown"]
    met: list[str]
    unmet: list[str]
    missing: list[str]


class Recommendation(BaseModel):
    program_id: str
    score: float
    reasons: list[str]
    eligibility: Eligibility


class ApplicationPrep(BaseModel):
    checklist: list[str]
    missing_info: list[str]
    apply_url: str


class ChatRequest(BaseModel):
    session_id: str
    message: str
    lang: Literal["ar", "en"]


class Citation(BaseModel):
    title: str
    url: str


class ChatResponse(BaseModel):
    message_id: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool
    cards: list[Program] = Field(default_factory=list)
    profile_missing: list[str] = Field(default_factory=list)
