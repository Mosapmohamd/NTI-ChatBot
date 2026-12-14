"""Unit tests for retrieval, generation, abstention, partial, ambiguous, and unavailable metrics."""

from __future__ import annotations

import math

from evaluation.metrics import (
    aggregate_results,
    compute_generation_metrics,
    compute_retrieval_metrics,
    unavailable_metrics_block,
)
from evaluation.schemas import (
    GoldenRecord,
    PredictionRecord,
    QuestionEvalResult,
    RetrievedChunkTrace,
    SupportingChunkRef,
)


def _gold(**kw) -> GoldenRecord:
    base = {
        "id": "Q1",
        "question": "How long is HireReady and what is the contact email?",
        "language": "en",
        "question_type": "factual",
        "answerability": "answerable",
        "difficulty": "easy",
        "golden_answer": "HireReady lasts 4 months. Contact D4m@nti.sci.eg.",
        "expected_behavior": "answer",
        "supporting_chunks": [
            SupportingChunkRef(chunk_id="c1", relevance="primary", contribution="duration"),
            SupportingChunkRef(chunk_id="c2", relevance="secondary", contribution="email"),
        ],
        "required_facts": ["Duration is 4 months.", "Email is D4m@nti.sci.eg."],
    }
    base.update(kw)
    return GoldenRecord(**base)


def _trace(cid: str, rank: int, dense: float | None, min_score: float = 0.35) -> RetrievedChunkTrace:
    gate = dense if dense is not None else 0.0
    return RetrievedChunkTrace(
        rank=rank,
        chunk_id=cid,
        text=f"text {cid}",
        score=0.03,
        dense_score=dense,
        gate_score=gate,
        passed_gate=gate >= min_score,
    )


def _pred(gold: GoldenRecord, **kw) -> PredictionRecord:
    base = {
        "id": gold.id,
        "question": gold.question,
        "language": gold.language,
        "effective_generator_language": "en" if gold.language == "en" else "ar",
        "question_type": gold.question_type,
        "difficulty": gold.difficulty,
        "answerability": gold.answerability,
        "expected_behavior": gold.expected_behavior,
        "golden_answer": gold.golden_answer,
        "supporting_chunk_ids": [sc.chunk_id for sc in gold.supporting_chunks],
        "retrieval_status": "ok",
        "retrieved_chunk_ids": ["c0", "c1", "c2"],
        "retrieved_chunks": [_trace("c0", 1, 0.8), _trace("c1", 2, None), _trace("c2", 3, 0.6)],
        "passed_gate_chunk_ids": ["c0", "c2"],
        "bm25_only_filtered_count": 1,
        "generated_answer": "HireReady lasts 4 months [1]. Contact D4m@nti.sci.eg [2].",
        "raw_reply": "HireReady lasts 4 months [1]. Contact D4m@nti.sci.eg [2].",
        "refused": False,
        "generation_status": "ok",
    }
    base.update(kw)
    return PredictionRecord(**base)


def test_retrieval_metrics_exact_chunk_id_and_gate_diagnostics():
    gold = _gold()
    pred = _pred(gold)
    metrics, gate = compute_retrieval_metrics(gold, pred, [3, 5])

    assert metrics["hit_rate@3"].value == 1.0
    assert metrics["recall@3"].value == 1.0
    assert math.isclose(float(metrics["precision@3"].value), 2.0 / 3.0, rel_tol=1e-5)
    assert metrics["mrr"].value == 0.5  # first relevant is at rank 2 (c1)
    assert metrics["context_recall@3"].value == 1.0
    assert metrics["context_recall_after_gate"].value == 0.5  # c1 had dense_score=None so dropped by gate
    assert gate["supporting_dropped_by_gate_ids"] == ["c1"]
    assert gate["bm25_only_filtered_count"] == 1


def test_unanswerable_omits_ordinary_retrieval_metrics():
    gold = _gold(
        id="U1",
        answerability="unanswerable",
        expected_behavior="abstain",
        supporting_chunks=[],
    )
    pred = _pred(gold, refused=True, generation_status="refused", generated_answer="I could not find this.")
    ret_m, _ = compute_retrieval_metrics(gold, pred, [5])
    assert ret_m["recall@5"].status == "not_applicable"
    assert ret_m["recall@5"].value is None


def test_generation_metrics_numerical_entity_and_code_switching():
    gold = _gold(
        id="M1",
        question="تراك W005 مدته كام ساعة؟",
        language="mixed",
        golden_answer="تراك W005 مدته 120 ساعة، للتواصل D4m@nti.sci.eg.",
        required_facts=["120 hours", "W005"],
    )
    pred = _pred(
        gold,
        effective_generator_language="ar",
        generated_answer="تراك W005 مدته ١٢٠ ساعة، تقدر تتواصل على D4m@nti.sci.eg [1].",
    )
    gen_m, actual_behavior, match = compute_generation_metrics(gold, pred)
    assert actual_behavior == "answer" and match is True
    assert gen_m["numerical_accuracy"].value == 1.0
    assert gen_m["entity_accuracy"].value == 1.0
    assert gen_m["required_facts_deterministic_recall"].value == 1.0
    assert gen_m["language_consistency"].value == 1.0
    assert gen_m["code_switching_quality"].value == 1.0
    assert gen_m["embedding_semantic_similarity"].status == "skipped_disabled"


def test_ambiguous_raw_reply_vs_final_answer_clarification():
    gold = _gold(
        id="A1",
        answerability="ambiguous",
        expected_behavior="ask_clarification",
        golden_answer="Which program did you mean?",
    )
    # Simulates generator.py turning an uncited clarification into refusal
    pred = _pred(
        gold,
        raw_reply="Which NTI program do you mean: HireReady or Career Launch?",
        generated_answer="I could not find this in NTI's official sources. Please use Contact Us: https://www.nti.sci.eg/contact_us.html",
        refused=True,
        generation_status="refused",
    )
    gen_m, actual_behavior, match = compute_generation_metrics(gold, pred)
    assert actual_behavior == "abstain" and match is False
    assert gen_m["clarification_asked_final"].value == 0.0
    assert gen_m["clarification_asked_raw_reply"].value == 1.0


def test_unavailable_metrics_are_never_zero_and_no_composite_score():
    unavail = unavailable_metrics_block()
    for name in ("faithfulness", "completeness", "context_utilization", "hallucination_rate", "unsupported_claims_rate"):
        assert unavail[name].value is None
        assert unavail[name].status == "unavailable_requires_manual_review"

    gold = _gold()
    pred = _pred(gold)
    ret_m, gate = compute_retrieval_metrics(gold, pred, [5])
    gen_m, actual, match = compute_generation_metrics(gold, pred)
    row = QuestionEvalResult(
        id=gold.id,
        question=gold.question,
        language=gold.language,
        effective_generator_language="en",
        question_type=gold.question_type,
        difficulty=gold.difficulty,
        answerability=gold.answerability,
        expected_behavior=gold.expected_behavior,
        golden_answer=gold.golden_answer,
        supporting_chunk_ids=["c1", "c2"],
        retrieved_chunk_ids=["c0", "c1", "c2"],
        passed_gate_chunk_ids=["c0", "c2"],
        retrieval_scores=[0.03, 0.02, 0.01],
        generated_answer=pred.generated_answer,
        actual_behavior=actual,
        behavior_match=match,
        retrieval_metrics=ret_m,
        context_gate_diagnostics=gate,
        generation_metrics=gen_m,
        unavailable_metrics=unavail,
        execution_status="ok",
    )
    agg = aggregate_results([row], mode="end_to_end")
    assert "overall_score" not in agg
    assert "overall_no_composite_score_notice" in agg
    assert agg["unavailable_metrics_count"] == 5
