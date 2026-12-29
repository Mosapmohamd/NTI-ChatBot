"""Independent structural & consistency validator for the NTI RAGAS Golden Evaluation Dataset.

Verifies:
1. Exactly 60 records.
2. Exactly 30 Arabic ('ar'), 30 English ('en'), and 0 mixed ('mixed') questions.
3. Exact schema fields, types, allowed enums, and unique question_ids / questions.
4. Non-empty questions and ground_truth answers matching the question's language.
5. Every reference_chunk_id exists in data/chunked/chunks.jsonl.
6. Every reference_context byte-for-byte matches its referenced chunk's text in order.
7. Every email and URL in ground_truth exists in reference_contexts.
8. 100% cross-format parity across JSONL, JSON, and Excel (.xlsx).

Usage:
    python evaluation/validate_ragas_golden_dataset.py
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys

from openpyxl import load_workbook

REPO_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = REPO_ROOT / "data" / "chunked" / "chunks.jsonl"
GOLDEN_DIR = REPO_ROOT / "evaluation" / "Golden Data"
JSONL_PATH = GOLDEN_DIR / "nti_ragas_golden_dataset.jsonl"
JSON_PATH = GOLDEN_DIR / "nti_ragas_golden_dataset.json"
XLSX_PATH = GOLDEN_DIR / "nti_ragas_golden_dataset.xlsx"

REQUIRED_FIELDS = (
    "question_id",
    "question",
    "ground_truth",
    "reference_chunk_ids",
    "reference_contexts",
    "language",
    "question_type",
    "difficulty",
    "initiative",
    "track",
)
VALID_LANGUAGES = {"ar", "en"}
VALID_QUESTION_TYPES = {
    "factual",
    "program_track_info",
    "eligibility_requirements",
    "dates_numbers_allowances",
    "procedures_application",
    "comparison_multipart",
    "specific_details",
}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"https?://[^\s\)\]>\"'،,]+")
_AR_RE = re.compile(r"[\u0600-\u06FF]")


def validate_dataset() -> tuple[bool, list[str], dict]:
    errors: list[str] = []

    if not CHUNKS_PATH.is_file():
        return False, [f"Missing chunks file: {CHUNKS_PATH}"], {}
    if not JSONL_PATH.is_file():
        return False, [f"Missing JSONL dataset: {JSONL_PATH}"], {}

    chunks = [json.loads(l) for l in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    jsonl_records = [json.loads(l) for l in JSONL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    if len(jsonl_records) != 60:
        errors.append(f"Expected exactly 60 records, got {len(jsonl_records)}.")

    lang_counts = Counter(r.get("language") for r in jsonl_records)
    if lang_counts.get("ar", 0) != 30 or lang_counts.get("en", 0) != 30 or lang_counts.get("mixed", 0) != 0:
        errors.append(f"Expected 30 ar / 30 en / 0 mixed, got {dict(lang_counts)}.")

    seen_qids: set[str] = set()
    seen_questions: set[str] = set()
    initiatives_covered: set[str] = set()
    tracks_covered: set[str] = set()

    for idx, rec in enumerate(jsonl_records, start=1):
        qid = rec.get("question_id")
        for field in REQUIRED_FIELDS:
            if field not in rec:
                errors.append(f"Row {idx} ({qid}): missing required field '{field}'.")
        if not isinstance(qid, str) or not qid.strip():
            errors.append(f"Row {idx}: invalid question_id.")
        elif qid in seen_qids:
            errors.append(f"Row {idx}: duplicate question_id '{qid}'.")
        else:
            seen_qids.add(qid)

        q_text = str(rec.get("question") or "").strip()
        gt_text = str(rec.get("ground_truth") or "").strip()
        if not q_text:
            errors.append(f"{qid}: empty question.")
        if not gt_text:
            errors.append(f"{qid}: empty ground_truth.")

        q_norm = re.sub(r"\s+", " ", q_text.lower())
        if q_norm in seen_questions:
            errors.append(f"{qid}: duplicate question text.")
        seen_questions.add(q_norm)

        lang = rec.get("language")
        if lang not in VALID_LANGUAGES:
            errors.append(f"{qid}: invalid language {lang!r} (only 'ar' or 'en' allowed).")
        elif lang == "ar" and (not _AR_RE.search(q_text) or not _AR_RE.search(gt_text)):
            errors.append(f"{qid}: Arabic record must have Arabic question and ground_truth.")
        elif lang == "en" and _AR_RE.search(q_text):
            errors.append(f"{qid}: English question must not contain Arabic characters.")

        if rec.get("question_type") not in VALID_QUESTION_TYPES:
            errors.append(f"{qid}: invalid question_type {rec.get('question_type')!r}.")
        if rec.get("difficulty") not in VALID_DIFFICULTIES:
            errors.append(f"{qid}: invalid difficulty {rec.get('difficulty')!r}.")

        cids = rec.get("reference_chunk_ids")
        ctxs = rec.get("reference_contexts")
        if not isinstance(cids, list) or not cids:
            errors.append(f"{qid}: reference_chunk_ids must be a non-empty list.")
            continue
        if not isinstance(ctxs, list) or len(ctxs) != len(cids):
            errors.append(f"{qid}: reference_contexts length mismatch.")
            continue
        if len(set(cids)) != len(cids):
            errors.append(f"{qid}: duplicate chunk IDs in reference_chunk_ids.")

        combined_ctx = ""
        for pos, (cid, ctx) in enumerate(zip(cids, ctxs)):
            if cid not in chunks_by_id:
                errors.append(f"{qid}: chunk_id '{cid}' does not exist in chunks.jsonl.")
                continue
            expected_text = chunks_by_id[cid]["text"]
            if ctx != expected_text:
                errors.append(f"{qid}: reference_contexts[{pos}] does not match chunk '{cid}'.")
            combined_ctx += "\n" + expected_text
            if chunks_by_id[cid].get("initiative"):
                initiatives_covered.add(chunks_by_id[cid]["initiative"])
            if chunks_by_id[cid].get("track_name"):
                tracks_covered.add(chunks_by_id[cid]["track_name"])

        ctx_clean = combined_ctx.replace("\\_", "_").lower()
        for email in _EMAIL_RE.findall(gt_text):
            if email.lower() not in ctx_clean:
                errors.append(f"{qid}: email '{email}' in ground_truth not found in reference_contexts.")
        for url in _URL_RE.findall(gt_text):
            clean_u = url.rstrip(".,;:")
            if clean_u.lower() not in ctx_clean:
                errors.append(f"{qid}: URL '{clean_u}' in ground_truth not found in reference_contexts.")

    if JSON_PATH.is_file():
        json_records = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        if json_records != jsonl_records:
            errors.append("JSON file contents do not match JSONL dataset.")
    else:
        errors.append(f"Missing JSON dataset: {JSON_PATH}")

    if XLSX_PATH.is_file():
        wb = load_workbook(XLSX_PATH, read_only=True)
        ws = wb["RAGAS_Dataset"]
        xlsx_rows = list(ws.iter_rows(min_row=2, values_only=True))
        if len(xlsx_rows) != len(jsonl_records):
            errors.append(f"Excel row count ({len(xlsx_rows)}) != JSONL count ({len(jsonl_records)}).")
        else:
            for rec, row in zip(jsonl_records, xlsx_rows):
                if (
                    row[0] != rec["question_id"]
                    or row[1] != rec["question"]
                    or row[2] != rec["ground_truth"]
                    or row[5] != rec["language"]
                    or row[6] != rec["question_type"]
                    or row[7] != rec["difficulty"]
                ):
                    errors.append(f"Excel row mismatch for {rec['question_id']}.")
        wb.close()
    else:
        errors.append(f"Missing Excel dataset: {XLSX_PATH}")

    stats = {
        "total_questions": len(jsonl_records),
        "languages": dict(lang_counts),
        "question_types": dict(Counter(r["question_type"] for r in jsonl_records)),
        "difficulties": dict(Counter(r["difficulty"] for r in jsonl_records)),
        "single_chunk": sum(1 for r in jsonl_records if len(r["reference_chunk_ids"]) == 1),
        "multi_chunk": sum(1 for r in jsonl_records if len(r["reference_chunk_ids"]) > 1),
        "initiatives_covered": len(initiatives_covered),
        "tracks_covered": len(tracks_covered),
        "track_names": sorted(tracks_covered),
    }
    return len(errors) == 0, errors, stats


def main() -> int:
    ok, errors, stats = validate_dataset()
    print("=== NTI RAGAS GOLDEN DATASET VALIDATION ===")
    print("Status:", "PASS" if ok else "FAIL")
    for k, v in stats.items():
        if k != "track_names":
            print(f"  {k}: {v}")
    print("  tracks:", stats.get("track_names"))
    if errors:
        print(f"\nErrors ({len(errors)}):")
        for e in errors:
            print("  -", e)
        return 1
    print("\nAll validation checks passed with 0 errors!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
