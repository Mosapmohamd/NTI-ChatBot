"""retrieve -> (optional rerank) -> generate. Components are injected so the
real retriever/reranker from the other members drop in without code changes."""

from collections.abc import Callable
from typing import Any, Protocol

from app.chat.generator import (
    LLM,
    build_clarification_response,
    build_degraded_response,
    filter_usable_chunks,
    generate_answer,
    try_handle_non_factual_query,
)
from app.contract import ChatResponse, RetrievedChunk


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int = 6) -> list[RetrievedChunk]: ...


Reranker = Callable[[str, list[RetrievedChunk]], list[RetrievedChunk]]


class RagPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, reranker: Reranker | None = None,
                 top_k: int = 6):
        self.retriever, self.llm, self.reranker, self.top_k = retriever, llm, reranker, top_k

    def answer_with_trace(self, question: str, lang: str) -> tuple[ChatResponse, list[RetrievedChunk]]:
        """Like answer(), plus the chunks the model was given (used by evaluation)."""
        direct = try_handle_non_factual_query(question, lang)
        if direct is not None:
            return direct, []

        retrieval_context: dict[str, Any] | None = None
        if hasattr(self.retriever, "retrieve_with_context"):
            chunks, retrieval_context = self.retriever.retrieve_with_context(question, top_k=self.top_k)
        else:
            chunks = self.retriever.retrieve(question, self.top_k)

        if chunks and self.reranker:
            chunks = self.reranker(question, chunks)
            if retrieval_context is not None:
                retrieval_context = {**retrieval_context, "hit_details": None}

        status = (retrieval_context or {}).get("result_status", "ok")
        degraded = bool((retrieval_context or {}).get("degraded", False))
        intent = (retrieval_context or {}).get("intent", "specific_fact")
        coverage_diag = (retrieval_context or {}).get("coverage_diagnostics")
        if status == "needs_clarification" and not chunks:
            return build_clarification_response(question, lang), chunks
        if status == "degraded_empty" or (degraded and not chunks):
            return build_degraded_response(lang), chunks

        hit_details = (retrieval_context or {}).get("hit_details")
        if hit_details and len(hit_details) == len(chunks):
            usable_chunks = filter_usable_chunks(question, chunks, hit_details=hit_details)
            usable_ids = {id(c) for c in usable_chunks}
            filtered_details = [d for c, d in zip(chunks, hit_details) if id(c) in usable_ids]
            resp = generate_answer(
                question,
                usable_chunks,
                self.llm,
                lang,
                retrieval_status=status,
                degraded=degraded,
                hit_details=filtered_details,
                query_intent=intent,
                coverage_diagnostics=coverage_diag,
            )
            return resp, chunks

        return (
            generate_answer(
                question,
                chunks,
                self.llm,
                lang,
                retrieval_status=status,
                degraded=degraded,
                query_intent=intent,
                coverage_diagnostics=coverage_diag,
            ),
            chunks,
        )

    def answer(self, question: str, lang: str) -> ChatResponse:
        return self.answer_with_trace(question, lang)[0]
