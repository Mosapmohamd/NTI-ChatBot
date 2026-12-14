"""Non-invasive adapter over the existing NTI production RAG pipeline for Stage 1 prediction capture."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from time import perf_counter
from typing import Any

from evaluation import BACKEND_DIR, REPO_ROOT
from evaluation.config import PredictionRunConfig
from evaluation.schemas import (
    GeneratorLanguageValue,
    GoldenRecord,
    PredictionRecord,
    RetrievedChunkTrace,
)

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import config as app_config  # noqa: E402
from app.chat.demo import detect_lang  # noqa: E402
from app.chat.generator import _SYSTEM  # noqa: E402
from app.chat.llm import OllamaLLM  # noqa: E402
from app.chat.rag_pipeline import RagPipeline  # noqa: E402
from app.contract import RetrievedChunk  # noqa: E402
from app.retrieval.embedding import get_embedder  # noqa: E402
from app.retrieval.evaluate import ExactDenseVectorStore  # noqa: E402
from app.retrieval.query_processor import QueryProcessor  # noqa: E402
from app.retrieval.retriever import BM25SparseIndex, RetrievalHit, RetrievalResponse, Retriever  # noqa: E402
from app.retrieval.vector_store import VectorStore, load_chunks, to_payload  # noqa: E402


def _wrap_recording_llm(base_llm: Any) -> Any:
    """Reuse app.debug_ui.RecordingLLM when fastapi is installed; minimal fallback otherwise."""
    try:
        from app.debug_ui import RecordingLLM
        return RecordingLLM(base_llm)
    except ImportError:
        class _FallbackRecordingLLM:
            def __init__(self, llm: Any) -> None:
                self.llm, self.last_reply = llm, None

            def __call__(self, messages: list[dict]) -> str:
                self.last_reply = self.llm(messages)
                return self.last_reply

        return _FallbackRecordingLLM(base_llm)


def _prompt_version_digest() -> str:
    """Deterministic fingerprint of the existing production system prompts (read-only)."""
    raw = f"{_SYSTEM['en']}\n---\n{_SYSTEM['ar']}".encode("utf-8")
    return f"sha256:{hashlib.sha256(raw).hexdigest()[:12]}"


def _git_commit_short() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return None


def resolve_generator_language(record: GoldenRecord) -> tuple[GeneratorLanguageValue, str | None]:
    """Resolve the language passed to RagPipeline using production detect_lang()."""
    detected = detect_lang(record.question)
    effective: GeneratorLanguageValue = "ar" if detected == "ar" else "en"
    limitation: str | None = None
    if record.language == "mixed":
        limitation = (
            "Original question language is 'mixed'; production generator.py only supports "
            f"'en' and 'ar' prompt modes, so detect_lang() routed this item to '{effective}'."
        )
    elif record.language in ("en", "ar") and effective != record.language:
        limitation = (
            f"Original question language is '{record.language}', while production "
            f"detect_lang() resolved '{effective}'."
        )
    return effective, limitation


def _hit_to_trace(hit: RetrievalHit, rank_fallback: int, min_score: float) -> RetrievedChunkTrace:
    """Convert a RetrievalHit into a full trace preserving HybridRetrieverAdapter gate semantics."""
    gate_score = float(hit.dense_score) if hit.dense_score is not None else 0.0
    return RetrievedChunkTrace(
        rank=hit.rank if hit.rank is not None else rank_fallback,
        chunk_id=hit.chunk_id,
        record_id=hit.record_id,
        title=hit.title,
        url=hit.url,
        kind=hit.kind,
        text=hit.text,
        retrieval_method=hit.retrieval_method,
        score=float(hit.score),
        dense_score=hit.dense_score,
        sparse_score=hit.sparse_score,
        fusion_score=hit.fusion_score,
        dense_rank=hit.dense_rank,
        sparse_rank=hit.sparse_rank,
        gate_score=gate_score,
        passed_gate=gate_score >= min_score,
        metadata={
            "initiative": hit.initiative,
            "initiative_id": hit.initiative_id,
            "category": hit.category,
            "category_id": hit.category_id,
            "track_code": hit.track_code,
            "track_name": hit.track_name,
            "record_type": hit.record_type,
            "section_type": hit.section_type,
            "language": hit.language,
            "registration_status": hit.registration_status,
            "heading_path": hit.heading_path,
            "chunk_index": hit.chunk_index,
            "chunk_count": hit.chunk_count,
            "source_page_url": hit.source_page_url,
            "apply_url": hit.apply_url,
            "recommendation_url": hit.recommendation_url,
            "payload_metadata": hit.metadata,
        },
    )


class TracingRetrieverAdapter:
    """Wraps the existing Retriever with HybridRetrieverAdapter semantics while recording full hits.

    Does not alter retrieval scoring, filtering, or MIN_SCORE gating.
    """

    def __init__(self, retriever: Retriever, *, mode: str | None = None) -> None:
        self.retriever = retriever
        self.mode = mode
        self.last_response: RetrievalResponse | None = None

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        resp = self.retriever.retrieve(query, top_k=top_k, mode=self.mode)  # type: ignore[arg-type]
        self.last_response = resp
        # Exact mirror of HybridRetrieverAdapter.retrieve():
        return [
            RetrievedChunk(
                text=h.text,
                url=h.url,
                title=h.title,
                kind=h.kind,
                score=h.dense_score if h.dense_score is not None else 0.0,
            )
            for h in resp.hits
        ]


def build_retriever(config: PredictionRunConfig) -> tuple[Retriever, dict[str, Any]]:
    """Construct the existing Retriever reusing production classes without changing production code."""
    embedder = get_embedder(config.embedding_backend)
    qdrant_info: dict[str, Any] | None = None

    if config.use_live_qdrant:
        if config.embedding_backend == "hash":
            raise ValueError(
                "Refusing to run live Qdrant retrieval with embedding_backend='hash'; "
                "use embedding_backend='bge-m3' or pass --in-memory."
            )
        store = VectorStore()
        qdrant_info = store.info()
        if not qdrant_info.get("collection") or int(qdrant_info.get("points", 0)) <= 0:
            raise RuntimeError(
                f"Live Qdrant collection is missing or empty ({qdrant_info}); "
                "ensure Qdrant is running and indexed before running Stage 1."
            )
        retriever = Retriever.for_production(
            embedder=embedder,
            vector_store=store,
            default_mode=config.retrieval_mode,
            default_top_k=config.top_k,
            fail_open=False,
        )
    else:
        chunks = load_chunks(config.chunks_path)
        dense_store = ExactDenseVectorStore(chunks, embedder)
        sparse_index = BM25SparseIndex([to_payload(c, "bm25") for c in chunks])
        retriever = Retriever(
            embedder=embedder,
            vector_store=dense_store,  # type: ignore[arg-type]
            sparse_index=sparse_index,
            query_processor=QueryProcessor(),
            default_mode=config.retrieval_mode,
            default_top_k=config.top_k,
            sparse_source="vector_store",
            allow_chunks_fallback=True,
            fail_open=False,
        )
        qdrant_info = {
            "mode": "in_memory_exact",
            "indexable_chunks": len(chunks),
        }

    meta = {
        "embedding_model": getattr(embedder, "name", config.embedding_backend),
        "qdrant_info": qdrant_info,
        "dense_top_k": retriever.dense_top_k,
        "sparse_top_k": retriever.sparse_top_k,
        "rrf_k": retriever.rrf_k,
        "min_score_gate": app_config.MIN_SCORE,
        "max_chunks_per_record": retriever.max_chunks_per_record,
        "prompt_version": _prompt_version_digest(),
        "git_commit": _git_commit_short(),
    }
    return retriever, meta


class ProductionRagRunner:
    """Executes Stage 1 prediction generation using only existing RAG components."""

    def __init__(
        self,
        config: PredictionRunConfig,
        *,
        retriever: Retriever | None = None,
        llm: Any | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        if retriever is None:
            self.retriever, self.provenance = build_retriever(config)
        else:
            self.retriever = retriever
            self.provenance = provenance or {
                "embedding_model": getattr(getattr(retriever, "_embedder", None), "name", config.embedding_backend),
                "qdrant_info": None,
                "dense_top_k": retriever.dense_top_k,
                "sparse_top_k": retriever.sparse_top_k,
                "rrf_k": retriever.rrf_k,
                "min_score_gate": app_config.MIN_SCORE,
                "max_chunks_per_record": retriever.max_chunks_per_record,
                "prompt_version": _prompt_version_digest(),
                "git_commit": _git_commit_short(),
            }

        self.adapter = TracingRetrieverAdapter(self.retriever, mode=config.retrieval_mode)
        if config.mode == "end_to_end":
            base_llm = llm if llm is not None else OllamaLLM(
                base_url=config.ollama_url,
                model=config.llm_model,
            )
            self.recording_llm: Any | None = _wrap_recording_llm(base_llm)
            self.pipeline: RagPipeline | None = RagPipeline(
                self.adapter,
                self.recording_llm,
                reranker=None,
                top_k=config.top_k,
            )
        else:
            self.recording_llm = None
            self.pipeline = None

    def run_record(self, record: GoldenRecord) -> PredictionRecord:
        """Run one GoldenRecord through the real RAG pipeline without exposing ground truth to it."""
        effective_lang, lang_note = resolve_generator_language(record)
        supporting_ids = [sc.chunk_id for sc in record.supporting_chunks]

        # Strictly isolate question text: Golden answers/supporting_chunks are never passed onward.
        question_input = record.question

        self.adapter.last_response = None
        if self.recording_llm is not None:
            self.recording_llm.last_reply = None

        errors: list[str] = []
        resp = None
        gen_latency_ms: float | None = None

        t0 = perf_counter()
        try:
            if self.config.mode == "retrieval":
                self.adapter.retrieve(question_input, top_k=self.config.top_k)
            else:
                assert self.pipeline is not None
                resp, _ = self.pipeline.answer_with_trace(question_input, effective_lang)
                gen_latency_ms = round((perf_counter() - t0) * 1000.0, 2)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

        r_resp = self.adapter.last_response
        traces: list[RetrievedChunkTrace] = []
        if r_resp is not None:
            traces = [
                _hit_to_trace(hit, idx, app_config.MIN_SCORE)
                for idx, hit in enumerate(r_resp.hits, 1)
            ]
            if r_resp.errors:
                errors.extend(r_resp.errors)

        passed_gate_ids = [t.chunk_id for t in traces if t.passed_gate and t.chunk_id]
        bm25_only_filtered = sum(1 for t in traces if t.dense_score is None and not t.passed_gate)

        if self.config.mode == "retrieval":
            gen_status = "skipped_retrieval_only" if not errors else "error"
        elif errors and resp is None:
            gen_status = "error"
        elif resp is not None and resp.refused:
            gen_status = "refused"
        else:
            gen_status = "ok"

        return PredictionRecord(
            id=record.id,
            question=record.question,
            language=record.language,
            effective_generator_language=effective_lang if self.config.mode == "end_to_end" else None,
            language_limitation_note=lang_note,
            question_type=record.question_type,
            difficulty=record.difficulty,
            answerability=record.answerability,
            expected_behavior=record.expected_behavior,
            golden_answer=record.golden_answer,
            supporting_chunk_ids=supporting_ids,
            retrieval_status=r_resp.result_status if r_resp is not None else "error",
            retrieved_chunk_ids=[t.chunk_id or "" for t in traces],
            retrieved_chunk_contents=[t.text for t in traces],
            retrieval_scores=[t.score for t in traces],
            retrieval_ranks=[t.rank for t in traces],
            retrieved_metadata=[t.metadata for t in traces],
            retrieved_chunks=traces,
            passed_gate_chunk_ids=passed_gate_ids,
            bm25_only_filtered_count=bm25_only_filtered,
            max_dense_score=r_resp.max_dense_score if r_resp is not None else None,
            below_dense_threshold=r_resp.below_dense_threshold if r_resp is not None else None,
            retrieval_timings_ms=dict(r_resp.timings_ms) if r_resp is not None else {},
            generated_answer=resp.answer if resp is not None else None,
            raw_reply=self.recording_llm.last_reply if self.recording_llm is not None else None,
            citations=[c.model_dump() for c in resp.citations] if resp is not None else [],
            refused=resp.refused if resp is not None else None,
            generation_status=gen_status,  # type: ignore[arg-type]
            generation_latency_ms=gen_latency_ms,
            execution_errors=errors,
        )
