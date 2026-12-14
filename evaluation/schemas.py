"""Pydantic schemas for Golden Dataset records, Stage 1 predictions, and Stage 2 reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

LanguageValue = Literal["en", "ar", "mixed"]
AnswerabilityValue = Literal["answerable", "unanswerable", "partially_answerable", "ambiguous"]
ExpectedBehaviorValue = Literal["answer", "abstain", "partial_answer", "ask_clarification"]
DifficultyValue = Literal["easy", "medium", "hard"]
GeneratorLanguageValue = Literal["en", "ar"]


class SupportingChunkRef(BaseModel):
    chunk_id: str
    relevance: Literal["primary", "secondary"]
    contribution: str


class GoldenRecord(BaseModel):
    id: str
    question: str
    language: LanguageValue
    question_type: str
    answerability: AnswerabilityValue
    difficulty: DifficultyValue
    conversation_history: list[dict[str, Any]] = Field(default_factory=list)
    golden_answer: str
    expected_behavior: ExpectedBehaviorValue
    supporting_chunks: list[SupportingChunkRef] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    unanswerable_reason: str | None = None
    evaluation_notes: str = ""
    tags: list[str] = Field(default_factory=list)


class RetrievedChunkTrace(BaseModel):
    """Full provenance of one retrieved chunk, preserving production MIN_SCORE gate status."""

    rank: int
    chunk_id: str | None = None
    record_id: str | None = None
    title: str = ""
    url: str = ""
    kind: Literal["page", "faq"] = "page"
    text: str = ""
    retrieval_method: str = "hybrid"
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    fusion_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    gate_score: float
    passed_gate: bool
    metadata: dict[str, Any] = Field(default_factory=dict)


class PredictionRecord(BaseModel):
    """Persisted Stage 1 output for one question (no evaluation metrics computed here)."""

    id: str
    question: str
    language: LanguageValue
    effective_generator_language: GeneratorLanguageValue | None = None
    language_limitation_note: str | None = None
    question_type: str
    difficulty: DifficultyValue
    answerability: AnswerabilityValue
    expected_behavior: ExpectedBehaviorValue
    golden_answer: str
    supporting_chunk_ids: list[str] = Field(default_factory=list)

    # Retrieval outputs captured from the existing Retriever
    retrieval_status: str = "not_run"
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunk_contents: list[str] = Field(default_factory=list)
    retrieval_scores: list[float] = Field(default_factory=list)
    retrieval_ranks: list[int] = Field(default_factory=list)
    retrieved_metadata: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunkTrace] = Field(default_factory=list)
    passed_gate_chunk_ids: list[str] = Field(default_factory=list)
    bm25_only_filtered_count: int = 0
    max_dense_score: float | None = None
    below_dense_threshold: bool | None = None
    retrieval_timings_ms: dict[str, float] = Field(default_factory=dict)

    # Generation outputs captured from the existing RagPipeline + OllamaLLM
    generated_answer: str | None = None
    raw_reply: str | None = None
    citations: list[dict[str, str]] = Field(default_factory=list)
    refused: bool | None = None
    generation_status: Literal["ok", "refused", "skipped_retrieval_only", "error"] = "ok"
    generation_latency_ms: float | None = None
    execution_errors: list[str] = Field(default_factory=list)


class RunMetadata(BaseModel):
    """Experiment provenance written alongside Stage 1 predictions."""

    experiment_id: str
    created_at_utc: str
    stage: Literal["prediction_generation"] = "prediction_generation"
    mode: Literal["retrieval", "end_to_end"]
    dataset_path: str
    dataset_sha256: str
    dataset_total_records: int
    selected_records: int
    filters: dict[str, Any] = Field(default_factory=dict)
    retrieval_mode: str
    top_k: int
    dense_top_k: int
    sparse_top_k: int
    rrf_k: int
    min_score_gate: float
    max_chunks_per_record: int
    use_live_qdrant: bool
    qdrant_info: dict[str, Any] | None = None
    embedding_model: str
    reranker_configured: bool = False
    reranker_name: str | None = None
    generation_model: str | None = None
    prompt_version: str
    git_commit: str | None = None
    succeeded_count: int = 0
    failed_count: int = 0


class MetricValue(BaseModel):
    """Self-describing metric entry distinguishing calculation method and availability."""

    value: float | bool | None = None
    method: Literal[
        "exact_mathematical",
        "rule_based",
        "embedding_based",
        "unavailable_requires_manual_review",
    ]
    status: Literal["computed", "not_applicable", "skipped_disabled", "unavailable_requires_manual_review"] = "computed"
    note: str | None = None


class QuestionEvalResult(BaseModel):
    """Persisted Stage 2 evaluation record for one question."""

    id: str
    question: str
    language: LanguageValue
    effective_generator_language: GeneratorLanguageValue | None = None
    language_limitation_note: str | None = None
    question_type: str
    difficulty: DifficultyValue
    answerability: AnswerabilityValue
    expected_behavior: ExpectedBehaviorValue
    golden_answer: str
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    passed_gate_chunk_ids: list[str] = Field(default_factory=list)
    retrieval_scores: list[float] = Field(default_factory=list)
    generated_answer: str | None = None
    raw_reply: str | None = None
    actual_behavior: str
    behavior_match: bool | None = None
    retrieval_metrics: dict[str, MetricValue] = Field(default_factory=dict)
    context_gate_diagnostics: dict[str, Any] = Field(default_factory=dict)
    generation_metrics: dict[str, MetricValue] = Field(default_factory=dict)
    unavailable_metrics: dict[str, MetricValue] = Field(default_factory=dict)
    execution_status: str
    error_details: list[str] = Field(default_factory=list)
