"""retrieve -> (optional rerank) -> generate. Components are injected so the
real retriever/reranker from the other members drop in without code changes."""

from collections.abc import Callable
from typing import Protocol

from app.chat.generator import LLM, generate_answer
from app.contract import ChatResponse, RetrievedChunk


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]: ...


Reranker = Callable[[str, list[RetrievedChunk]], list[RetrievedChunk]]


class RagPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, reranker: Reranker | None = None,
                 top_k: int = 5):
        self.retriever, self.llm, self.reranker, self.top_k = retriever, llm, reranker, top_k

    def answer(self, question: str, lang: str) -> ChatResponse:
        chunks = self.retriever.retrieve(question, self.top_k)
        if chunks and self.reranker:
            chunks = self.reranker(question, chunks)
        return generate_answer(question, chunks, self.llm, lang)
