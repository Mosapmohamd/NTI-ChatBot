"""Pydantic contracts for the Interview Experience Search Tool.

Distinguishes strictly between:
- ``exact_program_evidence``: explicit NTI program match + verified relationship to interview + question.
- ``program_related_evidence``: explicit NTI program match, but interview-question relationship incomplete/ambiguous.
- ``nti_related_evidence``: NTI interview experience without specifying the program.
- ``general_practice_question``: generic practice/LLM knowledge (never presented as real history).
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, model_validator

EvidenceLevel = Literal[
    "exact_program_evidence",
    "program_related_evidence",
    "nti_related_evidence",
    "general_practice_question",
]

VerificationStatus = Literal[
    "verified",
    "snippet_only",
    "partially_verified",
    "unverified",
    "rejected",
]

TrackMatchStatus = Literal[
    "exact_track_match",
    "program_level_match",
    "different_track",
    "track_not_specified",
]

QuestionType = Literal["actual_interview", "common_interview_question"]

QuestionExtractionType = Literal[
    "verbatim_question",
    "narrative_extraction",
    "extracted_paraphrase",
]

InterviewType = Literal["technical", "english", "personal", "hr", "other"]

LiveSearchStatus = Literal[
    "success",
    "empty",
    "partial",
    "configuration_error",
    "rate_limited",
    "timeout",
    "provider_error",
    "not_attempted",
]

ToolStatus = Literal["success", "partial", "clarification_required", "unsupported_program", "error", "empty"]


class EvidenceAudit(BaseModel):
    """Auditable supporting excerpts connecting program, interview, and question."""

    program_evidence_excerpt: str | None = None
    interview_evidence_excerpt: str | None = None
    question_evidence_excerpt: str | None = None
    unit_id: str | None = None  # Local post/comment evidence unit identifier
    author: str | None = None  # Preserved author attribution when present in source
    is_comment: bool = False  # True when extracted from an independently parsed comment line


class SearchQualityMetrics(BaseModel):
    """Auditable pipeline quality metrics measured from actual execution (never estimated)."""

    raw_search_hits: int = 0
    relevant_sources_count: int = 0
    extracted_questions_count: int = 0
    exact_program_verified_count: int = 0
    program_level_uncertain_count: int = 0
    different_track_count: int = 0
    common_interview_questions_count: int = 0
    snippet_only_count: int = 0
    rejected_noise_counts: dict[str, int] = Field(default_factory=dict)
    arabic_query_executed: bool = False
    search_latency_ms: float = 0.0
    extract_latency_ms: float = 0.0


class SourceAttribution(BaseModel):
    """Traceable original public source metadata attached to every verified question."""

    url: str  # Exact original HTTP/HTTPS public post or webpage URL
    title: str | None = None
    platform: str = "Web"
    domain: str
    published_at: str | None = None  # ISO date/timestamp if available from source
    evidence_excerpt: str
    page_verified: bool = False  # True ONLY when original page content was accessible & checked
    verification_status: VerificationStatus = "snippet_only"
    source_id: str | None = None  # Internal dedup/storage identifier (excluded from user display)

    @model_validator(mode="after")
    def _enforce_status_consistency(self) -> "SourceAttribution":
        # Invariant: snippet_only MUST never coexist with page_verified=True.
        if self.page_verified and self.verification_status == "snippet_only":
            raise ValueError("Inconsistent status: page_verified=True cannot have verification_status='snippet_only'.")
        if not self.page_verified and self.verification_status == "verified":
            raise ValueError("Inconsistent status: page_verified=False cannot have verification_status='verified'.")
        return self


class InterviewQuestionResult(BaseModel):
    """Single interview question item in the public tool response."""

    question: str  # Original extracted wording (or verbatim narrative clause)
    original_question_text: str | None = None  # Exact wording preserved from source
    normalized_question: str  # Internal normalized text used for deduplication only
    supporting_sentence: str | None = None  # Exact sentence from source supporting narrative extraction
    extraction_type: QuestionExtractionType = "verbatim_question"
    question_type: QuestionType = "actual_interview"
    interview_type: InterviewType = "other"
    evidence_level: EvidenceLevel
    track_match_status: TrackMatchStatus = "track_not_specified"
    evidence_audit: EvidenceAudit | None = None
    is_new: bool = False
    published_at: str | None = None  # When the original source was published (null if unknown)
    first_seen_at: str  # ISO UTC timestamp when our system first discovered it
    last_verified_at: str  # ISO UTC timestamp when the source was last checked
    verification_status: VerificationStatus
    program_name: str | None = None
    track_name: str | None = None
    source: SourceAttribution  # Primary source attribution for compact UI rendering
    additional_sources: list[SourceAttribution] = Field(default_factory=list)  # Independent corroborating sources
    evidence_note: str | None = None
    relevance_score: float = 0.0


class StoredSourceRecord(BaseModel):
    """Persistent metadata for a single public webpage/post (shared across its questions)."""

    source_id: str
    source_url: str  # Exact original public URL
    normalized_url: str
    source_title: str | None = None
    source_platform: str = "Web"
    source_domain: str
    published_at: str | None = None
    page_verified: bool = False
    verification_status: VerificationStatus = "snippet_only"
    first_seen_at: str
    last_verified_at: str


class StoredExperienceRecord(BaseModel):
    """Persistent historical interview question record backed by verified source(s)."""

    record_id: str
    program_name: str
    track_name: str | None = None
    track_match_status: TrackMatchStatus = "track_not_specified"
    interview_type: InterviewType = "other"
    question_text: str
    original_question_text: str | None = None
    normalized_question: str
    supporting_sentence: str | None = None
    extraction_type: QuestionExtractionType = "verbatim_question"
    question_type: QuestionType = "actual_interview"
    source_id: str
    source_platform: str
    source_url: str
    source_title: str | None = None
    source_domain: str
    published_at: str | None = None
    first_seen_at: str
    last_verified_at: str
    evidence_excerpt: str
    evidence_level: EvidenceLevel
    verification_status: VerificationStatus
    page_verified: bool = False
    content_hash: str
    additional_sources: list[SourceAttribution] = Field(default_factory=list)


class InterviewSearchResponse(BaseModel):
    """Structured output contract returned by ``search_interview_experiences``."""

    status: ToolStatus
    program: str | None = None
    track: str | None = None
    interview_type: str | None = None
    language: str | None = None
    live_search_performed: bool = False
    live_search_status: LiveSearchStatus = "not_attempted"
    new_questions_count: int = 0
    historical_questions_count: int = 0
    queries_executed: list[str] = Field(default_factory=list)
    results: list[InterviewQuestionResult] = Field(default_factory=list)  # Exact/program + matching track
    program_level_results: list[InterviewQuestionResult] = Field(default_factory=list)  # Same program, no track
    different_track_results: list[InterviewQuestionResult] = Field(default_factory=list)  # Same program, other track
    nti_related_results: list[InterviewQuestionResult] = Field(default_factory=list)
    common_interview_questions: list[InterviewQuestionResult] = Field(default_factory=list)
    general_practice_questions: list[InterviewQuestionResult] = Field(default_factory=list)
    clarification_message: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    metrics: SearchQualityMetrics | None = None
