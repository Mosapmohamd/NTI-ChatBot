"""Centralized non-LLM-judge evaluation metrics for Retrieval, Generation, and Abstention.

Design principles:
- Strictly deterministic, rule-based, or embedding-based (reusing backend Embedder).
- Zero LLM calls and zero LLM-as-a-Judge prompts.
- Every metric explicitly documents its calculation method and limitations.
- No single misleading composite score across heterogeneous metrics.
- Unavailable metrics (e.g., faithfulness, hallucination rate) are never set to 0.0.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
import statistics
import unicodedata
from typing import Any, Sequence

from evaluation.schemas import (
    GoldenRecord,
    MetricValue,
    PredictionRecord,
    QuestionEvalResult,
)

# ---------------------------------------------------------------------------
# Metric documentation & unavailable-metric registry
# ---------------------------------------------------------------------------
METRIC_DEFINITIONS: dict[str, dict[str, str]] = {
    "recall@k": {
        "method": "exact_mathematical",
        "formula": "|Retrieved[:k] ∩ SupportingChunkIDs| / |SupportingChunkIDs|",
        "limitation": "Requires exact chunk_id match; semantically similar non-golden chunks are not counted as hits.",
    },
    "precision@k": {
        "method": "exact_mathematical",
        "formula": "|Retrieved[:k] ∩ SupportingChunkIDs| / k",
        "limitation": "Penalizes large k when a question only has 1-2 supporting chunks.",
    },
    "hit_rate@k": {
        "method": "exact_mathematical",
        "formula": "1 if |Retrieved[:k] ∩ SupportingChunkIDs| > 0 else 0",
        "limitation": "Does not measure whether all required chunks for multi-hop questions were retrieved.",
    },
    "mrr": {
        "method": "exact_mathematical",
        "formula": "1 / rank of first supporting chunk_id (0 if none retrieved)",
        "limitation": "Depends only on the highest-ranked supporting chunk.",
    },
    "ndcg@k": {
        "method": "exact_mathematical",
        "formula": "DCG@k / IDCG@k using graded relevance (primary=2, secondary=1)",
        "limitation": "Assumes independence across chunks; multi-hop coverage of all primary chunks is not isolated.",
    },
    "map@k": {
        "method": "exact_mathematical",
        "formula": "sum(Precision@r * rel(r) for r in 1..k) / min(|Supporting|, k)",
        "limitation": "Sensitive to chunk ordering and total supporting chunk count.",
    },
    "context_precision@k": {
        "method": "exact_mathematical",
        "formula": "Rank-weighted chunk-ID Average Precision over Retrieved[:k]",
        "limitation": "Measures chunk-ID ranking precision, NOT semantic sentence-level usefulness.",
    },
    "context_recall@k": {
        "method": "exact_mathematical",
        "formula": "Fraction of SupportingChunkIDs present in Retrieved[:k] (also tracked after MIN_SCORE gate)",
        "limitation": "Measures chunk-ID presence rather than claim-level entailment.",
    },
    "exact_match": {
        "method": "exact_mathematical",
        "formula": "1.0 if normalized(clean_answer) == normalized(golden_answer) else 0.0",
        "limitation": "Overly strict for natural-language paraphrases and bilingual answers.",
    },
    "token_precision": {
        "method": "exact_mathematical",
        "formula": "|Counter(pred_tokens) ∩ Counter(gold_tokens)| / |pred_tokens|",
        "limitation": "Lexical bag-of-words overlap only; does NOT prove factual correctness or groundedness.",
    },
    "token_recall": {
        "method": "exact_mathematical",
        "formula": "|Counter(pred_tokens) ∩ Counter(gold_tokens)| / |gold_tokens|",
        "limitation": "Lexical overlap only; does NOT prove factual completeness or groundedness.",
    },
    "token_f1": {
        "method": "exact_mathematical",
        "formula": "2 * P * R / (P + R) over normalized multilingual word tokens",
        "limitation": "Lexical overlap only; contradictory answers sharing keywords can score high. Never treat as proof of correctness.",
    },
    "required_facts_deterministic_recall": {
        "method": "rule_based",
        "formula": "Fraction of required_facts containing numbers/URLs/emails/track-codes whose verifiable tokens appear in answer",
        "limitation": "Covers only deterministic tokens inside required_facts; purely textual facts require manual review.",
    },
    "numerical_accuracy": {
        "method": "rule_based",
        "formula": "F1 over normalized numbers (Arabic-Indic and Western digits) between golden_answer and generated_answer",
        "limitation": "Checks number presence/matching, not whether the number is bound to the right entity or unit.",
    },
    "entity_accuracy": {
        "method": "rule_based",
        "formula": "F1 over extracted emails, URLs, NTI track codes, and cataloged initiative names",
        "limitation": "Restricted to structured patterns and cataloged NTI initiatives; uncataloged entities are not captured.",
    },
    "embedding_semantic_similarity": {
        "method": "embedding_based",
        "formula": "Cosine similarity between L2-normalized embedder vectors of clean_answer and golden_answer",
        "limitation": "Measures topical/semantic proximity only; high similarity does NOT guarantee factual accuracy or absence of hallucinations.",
    },
    "embedding_answer_relevancy": {
        "method": "embedding_based",
        "formula": "Cosine similarity between L2-normalized embedder vectors of question and clean_answer",
        "limitation": "Measures on-topic relevance to the question only; does NOT verify correctness or groundedness.",
    },
    "language_consistency": {
        "method": "rule_based",
        "formula": "Checks whether response script matches expected generator language (en vs ar; mixed mapped to effective_generator_language)",
        "limitation": "Script presence check only; does not assess grammar or translation accuracy. Mixed-language mode is unsupported by production generator.",
    },
    "code_switching_quality": {
        "method": "rule_based",
        "formula": "Checks mojibake absence and preservation of expected English technical acronyms/codes/emails/URLs in Arabic/mixed responses",
        "limitation": "Rule-based preservation check; cannot judge stylistic naturalness of Arabic-English code-switching.",
    },
    "abstention_detection": {
        "method": "rule_based",
        "formula": "refused==True OR NO_ANSWER in raw_reply OR Contact Us URL / explicit AR+EN refusal phrases",
        "limitation": "Deterministic pattern matching; subtle hedged non-answers without refusal markers may not be flagged.",
    },
}

UNAVAILABLE_METRIC_EXPLANATIONS: dict[str, str] = {
    "faithfulness": (
        "Cannot be reliably measured without claim-level NLI or human/LLM verification; "
        "lexical/embedding similarity does not detect subtle unsupported claims."
    ),
    "completeness": (
        "Cannot be reliably measured automatically across paraphrased multi-fact answers without "
        "semantic entailment judgment or human grading."
    ),
    "context_utilization": (
        "Determining whether each generated claim actually used the retrieved context rather than "
        "parametric knowledge requires manual or entailment review."
    ),
    "hallucination_rate": (
        "Detecting fabricated facts in free-form Arabic/English text cannot be reliably automated "
        "with deterministic rules alone and requires human review."
    ),
    "unsupported_claims_rate": (
        "Quantifying the fraction of unsupported statements requires manual verification against "
        "retrieved chunk texts."
    ),
}

# ---------------------------------------------------------------------------
# Normalization & extraction patterns
# ---------------------------------------------------------------------------
_CITATION_MARKER_RE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
_ARABIC_CHAR_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3\u06FA-\u06FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_LEXICAL_TRANS = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
})
_DIGITS_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_URL_RE = re.compile(r"https?://[^\s<>\]\)\"']+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", re.IGNORECASE)
_TRACK_CODE_RE = re.compile(r"\b([DEINSW]\d{3})\b", re.IGNORECASE)
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9-]{1,12}\b")
_MOJIBAKE_RE = re.compile(r"\ufffd|Ã[©¨§ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿]|Ø[§¨©ª«¬­®¯°±²³´µ¶·¸¹º»¼½¾¿]")

_INITIATIVE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nti", ("nti", "national telecommunication institute", "المعهد القومي للاتصالات")),
    ("mcit", ("mcit", "وزارة الاتصالات")),
    ("ntra", ("ntra", "الجهاز القومي لتنظيم الاتصالات")),
    ("dey-hireready", ("hireready", "hire ready", "هاير ريدي")),
    ("dey-career-launch", ("career launch", "كارير لانش")),
    ("dey-upskilling-evening", ("evening upskilling", "التدريب المسائي", "النسخة المسائية")),
    ("dey-creativa", ("creativa", "كريتيفا")),
    ("nti-huawei-eta", ("huawei", "هواوي", "egyptian talents academy", "eta")),
    ("nti-summer-training", ("summer training", "التدريب الصيفي")),
    ("nti-progig", ("progig", "الحاسب المحمول", "الحاسب الالي المحمول")),
    ("wazeefa-tech", ("wazeefa-tech", "wazeefa tech", "wazeefa", "وظيفه تك", "وظيفة تك")),
    ("nti-postgraduate-diploma", ("postgraduate diploma", "engineering diploma", "professional diploma", "الدبلومه", "الدبلومة")),
    ("nti-ccie-mobile-lab", ("ccie mobile lab", "ccie")),
    ("nti-erp-courses", ("odoo", "erp")),
)

_ABSTENTION_PHRASES = (
    "could not find this in nti",
    "cannot answer",
    "can't answer",
    "not covered in",
    "no information",
    "not available in the",
    "outside the scope",
    "لم اجد هذه المعلومه",
    "لا تتوفر لدي",
    "غير متوفر في المصادر",
    "لا توجد معلومات",
    "خارج نطاق",
    "contact_us.html",
)

_PARTIAL_DISCLOSURE_PHRASES = (
    "not stated",
    "does not state",
    "not mentioned",
    "not specified",
    "missing from",
    "لا يذكر",
    "لا تذكر",
    "غير مذكور",
    "لم يذكر",
    "لا تتوفر معلومات عن",
    "غير محدد",
    "لكن",
    "however",
)

_CLARIFICATION_PHRASES = (
    "could you clarify",
    "which program",
    "which initiative",
    "which track",
    "please specify",
    "did you mean",
    "تقصد",
    "تقصدي",
    "اي برنامج",
    "انهي مبادره",
    "اي مبادره",
    "اي تراك",
    "انهي تراك",
    "انهي واحده",
    "ممكن توضح",
    "يرجى تحديد",
)


def strip_citations(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", _CITATION_MARKER_RE.sub("", text or "")).strip()


def normalize_for_exact(text: str) -> str:
    clean = strip_citations(text)
    clean = unicodedata.normalize("NFKC", clean)
    clean = _ARABIC_DIACRITICS_RE.sub("", clean)
    clean = clean.translate(_LEXICAL_TRANS).casefold()
    clean = re.sub(r"[^\w\s]", " ", clean)
    return re.sub(r"\s+", " ", clean).strip()


def tokenize_text(text: str) -> list[str]:
    clean = unicodedata.normalize("NFKC", strip_citations(text))
    clean = _ARABIC_DIACRITICS_RE.sub("", clean)
    clean = clean.translate(_LEXICAL_TRANS).casefold()
    clean = re.sub(r"([\u0621-\u064a])([a-z0-9])", r"\1 \2", clean)
    clean = re.sub(r"([a-z0-9])([\u0621-\u064a])", r"\1 \2", clean)
    return re.findall(r"\w+", clean)


def _normalize_number_token(raw: str) -> str:
    s = raw.translate(_DIGITS_TRANS).replace(",", "").strip()
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def extract_numbers(text: str) -> list[str]:
    translated = strip_citations(text).translate(_DIGITS_TRANS)
    out: list[str] = []
    for m in _NUMBER_RE.finditer(translated):
        norm = _normalize_number_token(m.group(1))
        if norm:
            out.append(norm)
    return out


def extract_entities(text: str) -> set[str]:
    clean = strip_citations(text)
    norm_ar = _ARABIC_DIACRITICS_RE.sub("", clean).translate(_LEXICAL_TRANS).casefold()
    entities: set[str] = set()

    for m in _EMAIL_RE.finditer(clean):
        entities.add(f"email:{m.group(0).casefold()}")
    for m in _URL_RE.finditer(clean):
        url = m.group(0).rstrip(".,;:").casefold().rstrip("/")
        entities.add(f"url:{url}")
    for m in _TRACK_CODE_RE.finditer(clean):
        entities.add(f"track:{m.group(1).upper()}")
    for canonical, patterns in _INITIATIVE_PATTERNS:
        for pat in patterns:
            pat_norm = _ARABIC_DIACRITICS_RE.sub("", pat).translate(_LEXICAL_TRANS).casefold()
            if re.search(rf"(?<!\w){re.escape(pat_norm)}(?!\w)", norm_ar):
                entities.add(f"init:{canonical}")
                break
    return entities


def _f1_sets(pred_items: set[str], gold_items: set[str]) -> tuple[float, float, float]:
    if not pred_items and not gold_items:
        return 1.0, 1.0, 1.0
    if not pred_items or not gold_items:
        return 0.0, 0.0, 0.0
    inter = len(pred_items & gold_items)
    p = inter / len(pred_items)
    r = inter / len(gold_items)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


# ---------------------------------------------------------------------------
# Retrieval evaluation (exact chunk-ID matching)
# ---------------------------------------------------------------------------
def compute_retrieval_metrics(
    record: GoldenRecord,
    pred: PredictionRecord,
    k_values: Sequence[int],
) -> tuple[dict[str, MetricValue], dict[str, Any]]:
    """Compute exact chunk-ID retrieval metrics plus MIN_SCORE gate diagnostics."""
    traces = pred.retrieved_chunks
    retrieved_ids: list[str] = []
    seen_ids: set[str] = set()
    for t in traces:
        cid = t.chunk_id or ""
        if cid and cid not in seen_ids:
            retrieved_ids.append(cid)
            seen_ids.add(cid)
    if not retrieved_ids and pred.retrieved_chunk_ids:
        for cid in pred.retrieved_chunk_ids:
            if cid and cid not in seen_ids:
                retrieved_ids.append(cid)
                seen_ids.add(cid)

    rel_weights: dict[str, float] = {
        sc.chunk_id: (2.0 if sc.relevance == "primary" else 1.0)
        for sc in record.supporting_chunks
    }
    rel_ids = set(rel_weights.keys())
    passed_gate_set = set(pred.passed_gate_chunk_ids)

    supporting_retrieved = [cid for cid in retrieved_ids if cid in rel_ids]
    supporting_passed = [cid for cid in supporting_retrieved if cid in passed_gate_set]
    supporting_dropped = [cid for cid in supporting_retrieved if cid not in passed_gate_set]

    gate_diag: dict[str, Any] = {
        "retrieved_count": len(retrieved_ids),
        "passed_gate_count": len(pred.passed_gate_chunk_ids),
        "bm25_only_filtered_count": pred.bm25_only_filtered_count,
        "max_dense_score": pred.max_dense_score,
        "below_dense_threshold": pred.below_dense_threshold,
        "supporting_total": len(rel_ids),
        "supporting_retrieved_count": len(supporting_retrieved),
        "supporting_passed_gate_count": len(supporting_passed),
        "supporting_dropped_by_gate_ids": supporting_dropped,
    }

    metrics: dict[str, MetricValue] = {}

    if record.answerability == "unanswerable" or not rel_ids:
        reason = (
            "Unanswerable query: ordinary Recall/Precision omitted; see unanswerable retrieval diagnostics."
            if record.answerability == "unanswerable"
            else "No supporting chunk IDs in Golden record."
        )
        for k in k_values:
            for name in (
                f"recall@{k}",
                f"precision@{k}",
                f"hit_rate@{k}",
                f"ndcg@{k}",
                f"map@{k}",
                f"context_precision@{k}",
                f"context_recall@{k}",
            ):
                metrics[name] = MetricValue(
                    value=None,
                    method="exact_mathematical",
                    status="not_applicable",
                    note=reason,
                )
        metrics["mrr"] = MetricValue(
            value=None, method="exact_mathematical", status="not_applicable", note=reason
        )
        metrics["context_recall_after_gate"] = MetricValue(
            value=None, method="exact_mathematical", status="not_applicable", note=reason
        )
        return metrics, gate_diag

    # MRR over full retrieved list
    mrr_val = 0.0
    for rank, cid in enumerate(retrieved_ids, 1):
        if cid in rel_ids:
            mrr_val = 1.0 / rank
            break
    metrics["mrr"] = MetricValue(
        value=round(mrr_val, 6),
        method="exact_mathematical",
        note=METRIC_DEFINITIONS["mrr"]["limitation"],
    )

    # Context Recall after production MIN_SCORE gate
    metrics["context_recall_after_gate"] = MetricValue(
        value=round(len(supporting_passed) / len(rel_ids), 6),
        method="exact_mathematical",
        note="Fraction of Golden supporting chunk IDs that both appeared in retrieval AND passed MIN_SCORE.",
    )

    ideal_gains = sorted(rel_weights.values(), reverse=True)
    for k in k_values:
        top_k = retrieved_ids[:k]
        hits = [cid for cid in top_k if cid in rel_ids]
        hit_count = len(hits)

        recall_k = hit_count / len(rel_ids)
        precision_k = hit_count / k
        hit_rate_k = 1.0 if hit_count > 0 else 0.0

        # Graded NDCG@K
        dcg = sum(
            rel_weights.get(cid, 0.0) / math.log2(rank + 1)
            for rank, cid in enumerate(top_k, 1)
        )
        idcg = sum(
            gain / math.log2(rank + 1)
            for rank, gain in enumerate(ideal_gains[:k], 1)
        )
        ndcg_k = (dcg / idcg) if idcg > 0 else 0.0

        # MAP@K / Context Precision@K (rank-weighted AP over Top-K)
        running_hits = 0
        ap_sum = 0.0
        for rank, cid in enumerate(top_k, 1):
            if cid in rel_ids:
                running_hits += 1
                ap_sum += running_hits / rank
        denom = min(len(rel_ids), k)
        map_k = (ap_sum / denom) if denom > 0 else 0.0

        metrics[f"recall@{k}"] = MetricValue(
            value=round(recall_k, 6),
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["recall@k"]["limitation"],
        )
        metrics[f"precision@{k}"] = MetricValue(
            value=round(precision_k, 6),
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["precision@k"]["limitation"],
        )
        metrics[f"hit_rate@{k}"] = MetricValue(
            value=hit_rate_k,
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["hit_rate@k"]["limitation"],
        )
        metrics[f"ndcg@{k}"] = MetricValue(
            value=round(ndcg_k, 6),
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["ndcg@k"]["limitation"],
        )
        metrics[f"map@{k}"] = MetricValue(
            value=round(map_k, 6),
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["map@k"]["limitation"],
        )
        metrics[f"context_precision@{k}"] = MetricValue(
            value=round(map_k, 6),
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["context_precision@k"]["limitation"],
        )
        metrics[f"context_recall@{k}"] = MetricValue(
            value=round(recall_k, 6),
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["context_recall@k"]["limitation"],
        )

    return metrics, gate_diag


# ---------------------------------------------------------------------------
# Behavior classification (Abstention / Partial / Clarification)
# ---------------------------------------------------------------------------
def _looks_like_abstention(pred: PredictionRecord) -> bool:
    if pred.refused is True:
        return True
    raw = (pred.raw_reply or "").strip()
    if "NO_ANSWER" in raw:
        return True
    ans_norm = _ARABIC_DIACRITICS_RE.sub("", pred.generated_answer or "").translate(_LEXICAL_TRANS).casefold()
    return any(phrase in ans_norm for phrase in _ABSTENTION_PHRASES)


def _looks_like_clarification(text: str | None) -> bool:
    if not text or not text.strip():
        return False
    norm = _ARABIC_DIACRITICS_RE.sub("", strip_citations(text)).translate(_LEXICAL_TRANS).casefold()
    has_qmark = ("?" in text) or ("؟" in text)
    has_phrase = any(p in norm for p in _CLARIFICATION_PHRASES)
    return has_phrase or (has_qmark and any(w in norm for w in ("which", "clarify", "تقصد", "انهي", "اي")))


def _has_partial_disclosure(text: str | None) -> bool:
    if not text or not text.strip():
        return False
    norm = _ARABIC_DIACRITICS_RE.sub("", strip_citations(text)).translate(_LEXICAL_TRANS).casefold()
    return any(p in norm for p in _PARTIAL_DISCLOSURE_PHRASES)


def classify_actual_behavior(pred: PredictionRecord) -> tuple[str, dict[str, bool]]:
    """Deterministically classify observed generator behavior without any LLM."""
    if pred.generation_status == "skipped_retrieval_only":
        return "retrieval_only", {}
    if pred.generation_status == "error" or pred.generated_answer is None:
        return "execution_error", {}

    abstained = _looks_like_abstention(pred)
    clarified_final = _looks_like_clarification(pred.generated_answer)
    clarified_raw = _looks_like_clarification(pred.raw_reply)
    partial_cue = _has_partial_disclosure(pred.generated_answer)

    flags = {
        "abstained": abstained,
        "clarified_final": clarified_final,
        "clarified_raw": clarified_raw,
        "partial_disclosure_cue": partial_cue,
    }
    if abstained:
        return "abstain", flags
    if clarified_final:
        return "ask_clarification", flags
    return "answer", flags


# ---------------------------------------------------------------------------
# Generation metrics (exact, rule-based, and optional embedding-based)
# ---------------------------------------------------------------------------
def _check_required_facts(record: GoldenRecord, answer: str) -> tuple[float | None, int, int]:
    """Check deterministic verifiable facts (numbers, URLs, emails, track codes) in required_facts."""
    verifiable_total = 0
    verifiable_matched = 0
    ans_norm = normalize_for_exact(answer)
    ans_nums = set(extract_numbers(answer))
    ans_ents = extract_entities(answer)

    for fact in record.required_facts:
        f_nums = set(extract_numbers(fact))
        f_ents = {e for e in extract_entities(fact) if not e.startswith("init:")}
        if not f_nums and not f_ents:
            continue
        verifiable_total += 1
        nums_ok = f_nums <= ans_nums if f_nums else True
        ents_ok = f_ents <= ans_ents if f_ents else True
        # Also allow substring match for bare URLs/emails in normalized text
        if nums_ok and ents_ok:
            verifiable_matched += 1
        elif f_nums and not f_ents and all(n in ans_norm.split() for n in f_nums):
            verifiable_matched += 1

    if verifiable_total == 0:
        return None, 0, len(record.required_facts)
    return verifiable_matched / verifiable_total, verifiable_total, len(record.required_facts) - verifiable_total


def _language_consistency(record: GoldenRecord, pred: PredictionRecord, answer: str) -> MetricValue:
    has_ar = bool(_ARABIC_CHAR_RE.search(answer))
    clean_latin = _URL_RE.sub(" ", _EMAIL_RE.sub(" ", strip_citations(answer)))
    has_en = bool(_LATIN_CHAR_RE.search(clean_latin))
    target = pred.effective_generator_language or ("en" if record.language == "en" else "ar")

    if target == "en":
        ok = has_en and not has_ar
    else:
        ok = has_ar

    note = METRIC_DEFINITIONS["language_consistency"]["limitation"]
    if record.language == "mixed":
        note = (
            f"Mixed-language limitation: checked against effective_generator_language='{target}'. "
            + note
        )
    return MetricValue(value=1.0 if ok else 0.0, method="rule_based", note=note)


def _code_switching_quality(record: GoldenRecord, answer: str) -> MetricValue:
    has_mojibake = bool(_MOJIBAKE_RE.search(answer))
    gold_codes = {m.group(1).upper() for m in _TRACK_CODE_RE.finditer(record.golden_answer)}
    gold_emails = {m.group(0).casefold() for m in _EMAIL_RE.finditer(record.golden_answer)}
    gold_acronyms = {
        m.group(0)
        for m in _ACRONYM_RE.finditer(record.question + " " + record.golden_answer)
        if len(m.group(0)) >= 2
    }
    expected_tokens = gold_codes | gold_emails | gold_acronyms

    if record.language != "mixed" and not (_ARABIC_CHAR_RE.search(record.golden_answer) and expected_tokens):
        return MetricValue(
            value=None,
            method="rule_based",
            status="not_applicable",
            note="Applicable only to mixed-language or bilingual technical Arabic+English items.",
        )

    if has_mojibake:
        return MetricValue(
            value=0.0,
            method="rule_based",
            note="Detected encoding/mojibake artifact in answer.",
        )

    if not expected_tokens:
        ok = bool(_ARABIC_CHAR_RE.search(answer))
        return MetricValue(
            value=1.0 if ok else 0.0,
            method="rule_based",
            note=METRIC_DEFINITIONS["code_switching_quality"]["limitation"],
        )

    ans_upper = answer.upper()
    ans_lower = answer.casefold()
    preserved = 0
    for tok in expected_tokens:
        if "@" in tok:
            if tok in ans_lower:
                preserved += 1
        elif tok.upper() in ans_upper:
            preserved += 1
    score = preserved / len(expected_tokens)
    return MetricValue(
        value=round(score, 6),
        method="rule_based",
        note=METRIC_DEFINITIONS["code_switching_quality"]["limitation"],
    )


def compute_generation_metrics(
    record: GoldenRecord,
    pred: PredictionRecord,
    *,
    embedder: Any | None = None,
    embedding_cache: dict[str, list[float]] | None = None,
) -> tuple[dict[str, MetricValue], str, bool | None]:
    """Compute non-LLM-judge generation metrics over a saved Stage 1 prediction."""
    actual_behavior, flags = classify_actual_behavior(pred)
    metrics: dict[str, MetricValue] = {}

    if actual_behavior in ("retrieval_only", "execution_error"):
        return metrics, actual_behavior, None

    assert pred.generated_answer is not None
    answer = pred.generated_answer
    clean_answer = strip_citations(answer)

    # Behavior match
    if record.expected_behavior == "answer":
        behavior_match = actual_behavior == "answer"
    elif record.expected_behavior == "abstain":
        behavior_match = actual_behavior == "abstain"
    elif record.expected_behavior == "partial_answer":
        # Must provide an answer (not abstain) and disclose missing part if expected
        behavior_match = actual_behavior == "answer"
    else:  # ask_clarification
        behavior_match = actual_behavior == "ask_clarification"

    metrics["abstained"] = MetricValue(
        value=1.0 if flags.get("abstained") else 0.0,
        method="rule_based",
        note=METRIC_DEFINITIONS["abstention_detection"]["limitation"],
    )
    if record.expected_behavior == "partial_answer":
        metrics["partial_missing_info_disclosed"] = MetricValue(
            value=1.0 if (not flags.get("abstained") and flags.get("partial_disclosure_cue")) else 0.0,
            method="rule_based",
            note="Rule-based check for explicit uncertainty/missing-info phrasing; does not verify absence of fabricated details.",
        )
    if record.expected_behavior == "ask_clarification":
        metrics["clarification_asked_final"] = MetricValue(
            value=1.0 if flags.get("clarified_final") else 0.0,
            method="rule_based",
            note="Rule-based clarification detection on final ChatResponse.answer.",
        )
        metrics["clarification_asked_raw_reply"] = MetricValue(
            value=1.0 if flags.get("clarified_raw") else 0.0,
            method="rule_based",
            note="Rule-based clarification detection on raw_reply before generator.py citation-gate stripping.",
        )

    # Exact Match & Token P/R/F1 (meaningful for expected non-abstention answers; still computed on answerable/partial)
    if record.answerability == "unanswerable":
        note = "Unanswerable query: reference-answer overlap omitted; scored via Abstention metrics."
        for mname in ("exact_match", "token_precision", "token_recall", "token_f1"):
            metrics[mname] = MetricValue(
                value=None, method="exact_mathematical", status="not_applicable", note=note
            )
    else:
        em = 1.0 if normalize_for_exact(clean_answer) == normalize_for_exact(record.golden_answer) else 0.0
        metrics["exact_match"] = MetricValue(
            value=em,
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["exact_match"]["limitation"],
        )

        pred_toks = tokenize_text(clean_answer)
        gold_toks = tokenize_text(record.golden_answer)
        if not pred_toks and not gold_toks:
            tp = tr = tf1 = 1.0
        elif not pred_toks or not gold_toks:
            tp = tr = tf1 = 0.0
        else:
            common = sum((Counter(pred_toks) & Counter(gold_toks)).values())
            tp = common / len(pred_toks)
            tr = common / len(gold_toks)
            tf1 = (2 * tp * tr / (tp + tr)) if (tp + tr) > 0 else 0.0

        metrics["token_precision"] = MetricValue(
            value=round(tp, 6),
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["token_precision"]["limitation"],
        )
        metrics["token_recall"] = MetricValue(
            value=round(tr, 6),
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["token_recall"]["limitation"],
        )
        metrics["token_f1"] = MetricValue(
            value=round(tf1, 6),
            method="exact_mathematical",
            note=METRIC_DEFINITIONS["token_f1"]["limitation"],
        )

    # Deterministic required_facts check
    if record.answerability == "unanswerable":
        metrics["required_facts_deterministic_recall"] = MetricValue(
            value=None,
            method="rule_based",
            status="not_applicable",
            note="Unanswerable query scored via Abstention metrics.",
        )
    else:
        rf_score, ver_total, unver_total = _check_required_facts(record, answer)
        if rf_score is None:
            metrics["required_facts_deterministic_recall"] = MetricValue(
                value=None,
                method="rule_based",
                status="not_applicable",
                note=f"All {unver_total} required_fact(s) are free-form text requiring manual review.",
            )
        else:
            metrics["required_facts_deterministic_recall"] = MetricValue(
                value=round(rf_score, 6),
                method="rule_based",
                note=(
                    f"Checked {ver_total} verifiable fact(s); {unver_total} free-form text fact(s) require manual review. "
                    + METRIC_DEFINITIONS["required_facts_deterministic_recall"]["limitation"]
                ),
            )

    # Numerical Accuracy
    gold_nums = set(extract_numbers(record.golden_answer))
    for rf in record.required_facts:
        gold_nums.update(extract_numbers(rf))
    if record.answerability == "unanswerable" or not gold_nums:
        metrics["numerical_accuracy"] = MetricValue(
            value=None,
            method="rule_based",
            status="not_applicable",
            note="No expected numerical values in golden reference or unanswerable query.",
        )
    else:
        pred_nums = set(extract_numbers(answer))
        _, _, num_f1 = _f1_sets(pred_nums, gold_nums)
        metrics["numerical_accuracy"] = MetricValue(
            value=round(num_f1, 6),
            method="rule_based",
            note=METRIC_DEFINITIONS["numerical_accuracy"]["limitation"],
        )

    # Entity Accuracy
    gold_ents = extract_entities(record.golden_answer)
    if record.answerability == "unanswerable" or not gold_ents:
        metrics["entity_accuracy"] = MetricValue(
            value=None,
            method="rule_based",
            status="not_applicable",
            note="No cataloged structured entities in golden reference or unanswerable query.",
        )
    else:
        pred_ents = extract_entities(answer)
        _, _, ent_f1 = _f1_sets(pred_ents, gold_ents)
        metrics["entity_accuracy"] = MetricValue(
            value=round(ent_f1, 6),
            method="rule_based",
            note=METRIC_DEFINITIONS["entity_accuracy"]["limitation"],
        )

    # Language Consistency & Code-Switching Quality
    metrics["language_consistency"] = _language_consistency(record, pred, answer)
    metrics["code_switching_quality"] = _code_switching_quality(record, answer)

    # Optional Embedding-Based Metrics (never proof of factual correctness)
    if embedder is None:
        metrics["embedding_semantic_similarity"] = MetricValue(
            value=None,
            method="embedding_based",
            status="skipped_disabled",
            note="Embedding metrics disabled for this evaluation run.",
        )
        metrics["embedding_answer_relevancy"] = MetricValue(
            value=None,
            method="embedding_based",
            status="skipped_disabled",
            note="Embedding metrics disabled for this evaluation run.",
        )
    elif record.answerability == "unanswerable":
        metrics["embedding_semantic_similarity"] = MetricValue(
            value=None,
            method="embedding_based",
            status="not_applicable",
            note="Unanswerable query scored via Abstention metrics.",
        )
        metrics["embedding_answer_relevancy"] = MetricValue(
            value=None,
            method="embedding_based",
            status="not_applicable",
            note="Unanswerable query scored via Abstention metrics.",
        )
    else:
        cache = embedding_cache if embedding_cache is not None else {}

        def _vec(txt: str) -> list[float]:
            if txt not in cache:
                cache[txt] = embedder.embed_query(txt)
            return cache[txt]

        v_ans = _vec(clean_answer or answer)
        v_gold = _vec(record.golden_answer)
        v_q = _vec(record.question)
        sim_gold = sum(a * b for a, b in zip(v_ans, v_gold))
        sim_q = sum(a * b for a, b in zip(v_ans, v_q))

        metrics["embedding_semantic_similarity"] = MetricValue(
            value=round(float(sim_gold), 6),
            method="embedding_based",
            note=METRIC_DEFINITIONS["embedding_semantic_similarity"]["limitation"],
        )
        metrics["embedding_answer_relevancy"] = MetricValue(
            value=round(float(sim_q), 6),
            method="embedding_based",
            note=METRIC_DEFINITIONS["embedding_answer_relevancy"]["limitation"],
        )

    return metrics, actual_behavior, behavior_match


def unavailable_metrics_block() -> dict[str, MetricValue]:
    """Return explicit unavailable markers for metrics requiring human/LLM evaluation."""
    return {
        name: MetricValue(
            value=None,
            method="unavailable_requires_manual_review",
            status="unavailable_requires_manual_review",
            note=explanation,
        )
        for name, explanation in UNAVAILABLE_METRIC_EXPLANATIONS.items()
    }


# ---------------------------------------------------------------------------
# Aggregation helpers (no single composite score; always report n & denominators)
# ---------------------------------------------------------------------------
def _aggregate_metric_dict(
    results: Sequence[QuestionEvalResult],
    attr: str,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[float]] = defaultdict(list)
    methods: dict[str, str] = {}
    statuses: dict[str, Counter[str]] = defaultdict(Counter)

    for res in results:
        mdict: dict[str, MetricValue] = getattr(res, attr)
        for mname, mv in mdict.items():
            methods[mname] = mv.method
            statuses[mname][mv.status] += 1
            if mv.status == "computed" and isinstance(mv.value, (int, float)):
                buckets[mname].append(float(mv.value))

    out: dict[str, dict[str, Any]] = {}
    all_names = sorted(set(methods.keys()))
    total_rows = len(results)
    for mname in all_names:
        vals = buckets.get(mname, [])
        out[mname] = {
            "mean": round(statistics.mean(vals), 4) if vals else None,
            "count": len(vals),
            "denominator": total_rows,
            "method": methods[mname],
            "status_counts": dict(statuses[mname]),
        }
    return out


def compute_abstention_summary(results: Sequence[QuestionEvalResult]) -> dict[str, Any]:
    """Compute Abstention, False Answer, False Abstention, Coverage, Partial & Clarification metrics."""
    valid = [r for r in results if r.execution_status == "ok"]
    unans = [r for r in valid if r.answerability == "unanswerable"]
    ans = [r for r in valid if r.answerability == "answerable"]
    partial = [r for r in valid if r.answerability == "partially_answerable"]
    ambig = [r for r in valid if r.answerability == "ambiguous"]

    abstention_acc = (
        round(sum(1 for r in unans if r.actual_behavior == "abstain") / len(unans), 4)
        if unans
        else None
    )
    false_answer_rate = (
        round(sum(1 for r in unans if r.actual_behavior != "abstain") / len(unans), 4)
        if unans
        else None
    )
    false_abstention_rate = (
        round(sum(1 for r in ans if r.actual_behavior == "abstain") / len(ans), 4)
        if ans
        else None
    )
    ans_unans = ans + unans
    coverage = (
        round(sum(1 for r in ans_unans if r.actual_behavior != "abstain") / len(ans_unans), 4)
        if ans_unans
        else None
    )
    answered_ans = [r for r in ans if r.actual_behavior != "abstain"]
    sel_fact_vals = [
        float(r.generation_metrics["required_facts_deterministic_recall"].value)
        for r in answered_ans
        if "required_facts_deterministic_recall" in r.generation_metrics
        and r.generation_metrics["required_facts_deterministic_recall"].status == "computed"
        and r.generation_metrics["required_facts_deterministic_recall"].value is not None
    ]
    selective_accuracy = (
        round(statistics.mean(sel_fact_vals), 4) if sel_fact_vals else None
    )

    partial_answered = sum(1 for r in partial if r.actual_behavior == "answer")
    partial_disclosed = sum(
        1
        for r in partial
        if "partial_missing_info_disclosed" in r.generation_metrics
        and r.generation_metrics["partial_missing_info_disclosed"].value == 1.0
    )

    ambig_final = sum(
        1
        for r in ambig
        if "clarification_asked_final" in r.generation_metrics
        and r.generation_metrics["clarification_asked_final"].value == 1.0
    )
    ambig_raw = sum(
        1
        for r in ambig
        if "clarification_asked_raw_reply" in r.generation_metrics
        and r.generation_metrics["clarification_asked_raw_reply"].value == 1.0
    )
    ambig_guessed = sum(1 for r in ambig if r.actual_behavior == "answer")

    return {
        "unanswerable": {
            "count": len(unans),
            "abstention_accuracy": abstention_acc,
            "false_answer_rate": false_answer_rate,
        },
        "answerable": {
            "count": len(ans),
            "false_abstention_rate": false_abstention_rate,
            "answered_count": len(answered_ans),
            "selective_deterministic_fact_accuracy": selective_accuracy,
            "selective_fact_checked_count": len(sel_fact_vals),
        },
        "overall_answerable_plus_unanswerable": {
            "count": len(ans_unans),
            "coverage": coverage,
        },
        "partially_answerable": {
            "count": len(partial),
            "answered_rate": round(partial_answered / len(partial), 4) if partial else None,
            "missing_info_disclosure_rate": round(partial_disclosed / len(partial), 4) if partial else None,
            "limitation_note": "Deterministic checks cannot confirm absence of fabricated unsupported details; manual review required.",
        },
        "ambiguous": {
            "count": len(ambig),
            "clarification_rate_final_answer": round(ambig_final / len(ambig), 4) if ambig else None,
            "clarification_rate_raw_reply": round(ambig_raw / len(ambig), 4) if ambig else None,
            "guessed_without_clarification_rate": round(ambig_guessed / len(ambig), 4) if ambig else None,
            "limitation_note": "Production generator.py strips uncited replies to refusal; check clarification_rate_raw_reply alongside final_answer.",
        },
    }


def compute_unanswerable_retrieval_diagnostics(results: Sequence[QuestionEvalResult]) -> dict[str, Any]:
    """Summarize retrieval behavior on unanswerable queries separately from Recall/Precision."""
    unans = [r for r in results if r.answerability == "unanswerable" and r.execution_status != "missing_or_failed"]
    if not unans:
        return {"count": 0}
    max_dense_vals = [
        r.context_gate_diagnostics["max_dense_score"]
        for r in unans
        if r.context_gate_diagnostics.get("max_dense_score") is not None
    ]
    below_gate = sum(
        1 for r in unans if r.context_gate_diagnostics.get("passed_gate_count", 0) == 0
    )
    return {
        "count": len(unans),
        "zero_passed_gate_count": below_gate,
        "zero_passed_gate_rate": round(below_gate / len(unans), 4),
        "mean_retrieved_count": round(
            statistics.mean(r.context_gate_diagnostics.get("retrieved_count", 0) for r in unans), 2
        ),
        "mean_passed_gate_count": round(
            statistics.mean(r.context_gate_diagnostics.get("passed_gate_count", 0) for r in unans), 2
        ),
        "mean_max_dense_score": round(statistics.mean(max_dense_vals), 4) if max_dense_vals else None,
    }


def compute_context_gate_summary(results: Sequence[QuestionEvalResult]) -> dict[str, Any]:
    """Summarize how production MIN_SCORE gating filtered retrieved chunks vs. supporting chunks."""
    valid = [r for r in results if r.context_gate_diagnostics]
    if not valid:
        return {"count": 0}
    with_sup = [r for r in valid if r.context_gate_diagnostics.get("supporting_total", 0) > 0 and r.answerability != "unanswerable"]
    return {
        "count": len(valid),
        "total_retrieved_chunks": sum(r.context_gate_diagnostics.get("retrieved_count", 0) for r in valid),
        "total_passed_gate_chunks": sum(r.context_gate_diagnostics.get("passed_gate_count", 0) for r in valid),
        "total_bm25_only_filtered_chunks": sum(r.context_gate_diagnostics.get("bm25_only_filtered_count", 0) for r in valid),
        "non_unanswerable_with_supporting_count": len(with_sup),
        "supporting_chunks_retrieved_total": sum(r.context_gate_diagnostics.get("supporting_retrieved_count", 0) for r in with_sup),
        "supporting_chunks_passed_gate_total": sum(r.context_gate_diagnostics.get("supporting_passed_gate_count", 0) for r in with_sup),
        "supporting_chunks_dropped_by_gate_total": sum(len(r.context_gate_diagnostics.get("supporting_dropped_by_gate_ids", [])) for r in with_sup),
    }


def aggregate_results(
    results: Sequence[QuestionEvalResult],
    *,
    mode: str,
) -> dict[str, Any]:
    """Build stratified aggregate report without combining metrics into a single score."""
    total = len(results)
    succeeded = [r for r in results if r.execution_status == "ok"]
    failed = [r for r in results if r.execution_status != "ok"]

    def _slice_summary(slice_rows: Sequence[QuestionEvalResult]) -> dict[str, Any]:
        ok_rows = [r for r in slice_rows if r.execution_status == "ok"]
        out: dict[str, Any] = {
            "total_questions": len(slice_rows),
            "succeeded_questions": len(ok_rows),
            "failed_questions": len(slice_rows) - len(ok_rows),
        }
        if mode in ("retrieval", "end_to_end"):
            out["retrieval_metrics"] = _aggregate_metric_dict(ok_rows, "retrieval_metrics")
            out["context_gate_diagnostics"] = compute_context_gate_summary(ok_rows)
            out["unanswerable_retrieval_diagnostics"] = compute_unanswerable_retrieval_diagnostics(ok_rows)
        if mode in ("generation", "end_to_end"):
            out["generation_metrics"] = _aggregate_metric_dict(ok_rows, "generation_metrics")
            out["abstention_and_behavior_metrics"] = compute_abstention_summary(ok_rows)
        return out

    by_lang: dict[str, list[QuestionEvalResult]] = defaultdict(list)
    by_qtype: dict[str, list[QuestionEvalResult]] = defaultdict(list)
    by_diff: dict[str, list[QuestionEvalResult]] = defaultdict(list)
    by_ans: dict[str, list[QuestionEvalResult]] = defaultdict(list)
    for r in results:
        by_lang[r.language].append(r)
        by_qtype[r.question_type].append(r)
        by_diff[r.difficulty].append(r)
        by_ans[r.answerability].append(r)

    return {
        "total_evaluated_questions": total,
        "succeeded_questions": len(succeeded),
        "failed_or_missing_questions": len(failed),
        "failed_question_ids": [r.id for r in failed],
        "overall_no_composite_score_notice": (
            "Individual metrics are reported with denominators and sample counts. "
            "No single composite score is computed because lexical, embedding, retrieval, "
            "and abstention metrics measure distinct aspects and cannot substitute for factual correctness."
        ),
        "overall": _slice_summary(results),
        "by_language": {k: _slice_summary(v) for k, v in sorted(by_lang.items())},
        "by_question_type": {k: _slice_summary(v) for k, v in sorted(by_qtype.items())},
        "by_difficulty": {k: _slice_summary(v) for k, v in sorted(by_diff.items())},
        "by_answerability": {k: _slice_summary(v) for k, v in sorted(by_ans.items())},
        "unavailable_metrics_count": len(UNAVAILABLE_METRIC_EXPLANATIONS),
        "unavailable_metrics": {
            k: {"status": "unavailable_requires_manual_review", "explanation": v}
            for k, v in UNAVAILABLE_METRIC_EXPLANATIONS.items()
        },
        "metric_definitions": METRIC_DEFINITIONS,
    }
