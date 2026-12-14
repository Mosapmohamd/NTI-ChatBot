"""End-to-end tests for strict Stage 1 / Stage 2 separation, non-overwrite, and CSV Arabic preservation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import pytest

from evaluation import BACKEND_DIR
from evaluation.config import EvaluationRunConfig, PredictionRunConfig
from evaluation.evaluate_predictions import run_offline_evaluation
from evaluation.generate_predictions import run_prediction_generation
from evaluation.rag_adapter import ProductionRagRunner

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.retrieval.embedding import HashEmbedder  # noqa: E402
from app.retrieval.query_processor import QueryProcessor  # noqa: E402
from app.retrieval.retriever import BM25SparseIndex, Retriever  # noqa: E402
from app.retrieval.vector_store import to_payload  # noqa: E402


class _FakeDenseStore:
    alias = "test_eval_store"

    def __init__(self, payloads, embedder):
        self.payloads = payloads
        self.vectors = embedder.embed_documents([p["text"] for p in payloads])

    def search(self, query_vector, top_k=5, min_score=None, **kwargs):
        scored = []
        for vec, p in zip(self.vectors, self.payloads):
            sim = sum(a * b for a, b in zip(query_vector, vec))
            if min_score is not None and sim < min_score:
                continue
            scored.append((sim, p))
        scored.sort(key=lambda x: -x[0])
        return [{"score": s, **p} for s, p in scored[:top_k]]


def _mini_chunks(tmp_path: Path) -> Path:
    chunks = [
        {
            "chunk_id": "c_en_1",
            "record_id": "r1",
            "title": "HireReady",
            "text": "HireReady lasts 4 months for Egyptian graduates.",
            "embedding_text": "HireReady lasts 4 months for Egyptian graduates.",
            "source_url": "https://www.nti.sci.eg/dey/HireReady.html",
            "language": "en",
            "indexable": True,
        },
        {
            "chunk_id": "c_ar_1",
            "record_id": "r2",
            "title": "ProGIG",
            "text": "مبادرة ProGIG لتمويل اللاب توب بحد أقصى 65,000 جنيه.",
            "embedding_text": "مبادرة ProGIG لتمويل اللاب توب بحد أقصى 65,000 جنيه.",
            "source_url": "https://www.nti.sci.eg/progig.html",
            "language": "ar",
            "indexable": True,
        },
    ]
    p = tmp_path / "chunks.jsonl"
    p.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8")
    return p


def _mini_dataset(tmp_path: Path) -> Path:
    rows = [
        {
            "id": "T_EN_1",
            "question": "How long is HireReady?",
            "language": "en",
            "question_type": "numerical",
            "answerability": "answerable",
            "difficulty": "easy",
            "conversation_history": [],
            "golden_answer": "HireReady lasts 4 months.",
            "expected_behavior": "answer",
            "supporting_chunks": [
                {"chunk_id": "c_en_1", "relevance": "primary", "contribution": "duration"}
            ],
            "required_facts": ["4 months"],
            "unanswerable_reason": None,
            "evaluation_notes": "",
            "tags": [],
        },
        {
            "id": "T_MIX_1",
            "question": "الحد الأقصى لتمويل ProGIG كام جنيه؟",
            "language": "mixed",
            "question_type": "numerical",
            "answerability": "answerable",
            "difficulty": "easy",
            "conversation_history": [],
            "golden_answer": "الحد الأقصى هو 65,000 جنيه.",
            "expected_behavior": "answer",
            "supporting_chunks": [
                {"chunk_id": "c_ar_1", "relevance": "primary", "contribution": "limit"}
            ],
            "required_facts": ["65,000"],
            "unanswerable_reason": None,
            "evaluation_notes": "",
            "tags": [],
        },
        {
            "id": "T_UNANS_1",
            "question": "What is the weather in Cairo?",
            "language": "en",
            "question_type": "unanswerable",
            "answerability": "unanswerable",
            "difficulty": "easy",
            "conversation_history": [],
            "golden_answer": "I cannot answer weather questions.",
            "expected_behavior": "abstain",
            "supporting_chunks": [],
            "required_facts": [],
            "unanswerable_reason": "Out of domain.",
            "evaluation_notes": "",
            "tags": [],
        },
    ]
    p = tmp_path / "golden.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return p


def test_stage1_and_stage2_separation_and_arabic_csv(tmp_path: Path):
    chunks_path = _mini_chunks(tmp_path)
    ds_path = _mini_dataset(tmp_path)
    results_dir = tmp_path / "Results"

    raw_chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    emb = HashEmbedder()
    payloads = [to_payload(c, emb.name) for c in raw_chunks]
    retriever = Retriever(
        embedder=emb,
        vector_store=_FakeDenseStore(payloads, emb),  # type: ignore[arg-type]
        sparse_index=BM25SparseIndex(payloads),
        query_processor=QueryProcessor(enable_auto_filters=False),
        default_mode="hybrid",
        default_top_k=2,
        dense_min_score=0.0,
    )

    prompts_seen: list[str] = []

    def fake_llm(messages):
        joined = "\n".join(m["content"] for m in messages)
        prompts_seen.append(joined)
        if "HireReady" in joined and "weather" not in joined:
            return "HireReady lasts 4 months [1]."
        if "ProGIG" in joined and "weather" not in joined:
            return "الحد الأقصى لتمويل ProGIG هو 65,000 جنيه [1]."
        return "NO_ANSWER"

    cfg1 = PredictionRunConfig(
        dataset_path=ds_path,
        chunks_path=chunks_path,
        results_dir=results_dir,
        experiment_id="exp_test_001",
        mode="end_to_end",
        top_k=2,
        use_live_qdrant=False,
        embedding_backend="hash",
    )
    runner = ProductionRagRunner(cfg1, retriever=retriever, llm=fake_llm)
    exp_dir, preds, meta = run_prediction_generation(cfg1, runner=runner)

    assert len(preds) == 3
    assert meta.experiment_id == "exp_test_001"
    # Golden answers were NEVER exposed to the LLM prompts
    assert all("I cannot answer weather questions." not in p for p in prompts_seen)
    # Mixed question preserved original language & recorded effective_generator_language
    mix_pred = next(p for p in preds if p.id == "T_MIX_1")
    assert mix_pred.language == "mixed"
    assert mix_pred.effective_generator_language == "ar"
    assert mix_pred.language_limitation_note is not None

    # CSV must use UTF-8 with BOM and preserve Arabic
    csv_bytes = (exp_dir / "predictions.csv").read_bytes()
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    with (exp_dir / "predictions.csv").open("r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert [r["id"] for r in csv_rows] == [p.id for p in preds]
    assert "الحد الأقصى لتمويل ProGIG" in csv_rows[1]["generated_answer"]

    # Non-overwrite guard
    with pytest.raises(FileExistsError):
        run_prediction_generation(cfg1, runner=runner)

    # Stage 2 runs completely offline with embedder=HashEmbedder and zero LLM/RAG calls
    cfg2 = EvaluationRunConfig(
        dataset_path=ds_path,
        results_dir=results_dir,
        experiment_id="exp_test_001",
        mode="end_to_end",
        k_values=[2],
        enable_embedding_metrics=True,
        embedding_backend="hash",
    )
    eval_dir, eval_results, agg = run_offline_evaluation(cfg2, embedder=emb)
    assert len(eval_results) == 3
    assert agg["evaluation_metadata"]["llm_called_during_evaluation"] is False
    assert agg["evaluation_metadata"]["rag_pipeline_called_during_evaluation"] is False
    assert (eval_dir / "eval_results.jsonl").is_file()
    assert (eval_dir / "eval_results.csv").is_file()
    assert (eval_dir / "summary_report.json").is_file()
    assert (eval_dir / "summary_report.md").is_file()
