"""Configuration for two-stage RAG prediction generation and evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from evaluation import DEFAULT_CHUNKS_PATH, DEFAULT_DATASET_PATH, DEFAULT_RESULTS_DIR

Stage1Mode = Literal["retrieval", "end_to_end"]
Stage2Mode = Literal["retrieval", "generation", "end_to_end"]
RetrievalMode = Literal["dense", "sparse", "hybrid"]
LanguageFilter = Literal["en", "ar", "mixed"]
DifficultyFilter = Literal["easy", "medium", "hard"]
AnswerabilityFilter = Literal["answerable", "unanswerable", "partially_answerable", "ambiguous"]


class PredictionRunConfig(BaseModel):
    """Configuration for Stage 1 (prediction generation via existing RAG components)."""

    dataset_path: Path = DEFAULT_DATASET_PATH
    chunks_path: Path = DEFAULT_CHUNKS_PATH
    results_dir: Path = DEFAULT_RESULTS_DIR
    experiment_id: str | None = None
    mode: Stage1Mode = "end_to_end"
    retrieval_mode: RetrievalMode = Field(
        default_factory=lambda: os.environ.get("RETRIEVAL_MODE", "hybrid").strip().lower()  # type: ignore[return-value]
    )
    top_k: int = Field(default_factory=lambda: int(os.environ.get("RETRIEVAL_TOP_K", "5")))
    batch_size: int = 10
    max_questions: int | None = None
    languages: list[LanguageFilter] = Field(default_factory=list)
    question_types: list[str] = Field(default_factory=list)
    difficulties: list[DifficultyFilter] = Field(default_factory=list)
    answerabilities: list[AnswerabilityFilter] = Field(default_factory=list)
    question_ids: list[str] = Field(default_factory=list)
    use_live_qdrant: bool = True
    embedding_backend: str = Field(
        default_factory=lambda: os.environ.get("EMBEDDING_BACKEND", "bge-m3").strip().lower()
    )
    llm_model: str = Field(
        default_factory=lambda: os.environ.get("LLM_MODEL", "gemma3-gpu:latest").strip()
    )
    ollama_url: str = Field(
        default_factory=lambda: os.environ.get("OLLAMA_URL", "http://localhost:11434").strip()
    )

    @field_validator("top_k", "batch_size")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v < 1:
            raise ValueError("value must be >= 1")
        return v

    @field_validator("max_questions")
    @classmethod
    def _positive_optional_int(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError("max_questions must be >= 1")
        return v


class EvaluationRunConfig(BaseModel):
    """Configuration for Stage 2 (offline evaluation of saved Stage 1 predictions)."""

    dataset_path: Path = DEFAULT_DATASET_PATH
    results_dir: Path = DEFAULT_RESULTS_DIR
    experiment_id: str
    mode: Stage2Mode = "end_to_end"
    k_values: list[int] = Field(default_factory=lambda: [3, 5, 10])
    enable_embedding_metrics: bool = False
    embedding_backend: str = Field(
        default_factory=lambda: os.environ.get("EMBEDDING_BACKEND", "bge-m3").strip().lower()
    )
    eval_tag: str | None = None

    @field_validator("k_values")
    @classmethod
    def _valid_ks(cls, ks: list[int]) -> list[int]:
        if not ks:
            raise ValueError("k_values must not be empty")
        cleaned = sorted(set(ks))
        if any(k < 1 for k in cleaned):
            raise ValueError("all k values must be >= 1")
        return cleaned
