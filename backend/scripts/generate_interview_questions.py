"""Offline LLM Question Generation Script for the NTI SQLite Interview Question Bank.

Completely separate from runtime retrieval (never imported or executed by the Interview Tool).

Workflow:
1. Syncs approved initiatives & tracks from ``programs.yaml`` and ``tracks.yaml``.
2. Calls the configured LLM provider (``app.chat.llm.make_llm()``) to generate practice
   interview questions + expected answers + categories + difficulties + topics per track.
3. Validates schema, allowed categories/difficulties, and non-empty fields.
4. Inserts generated questions with ``status = 'pending'`` and ``source_type = 'ai_generated_llm'``
   via ``UNIQUE(track_id, normalized_question)`` + ``INSERT OR IGNORE``.
5. NEVER overwrites existing approved or manually edited questions.

Usage:
    python backend/scripts/generate_interview_questions.py --track-id hireready-agentic-ai-developer --count 4
    python backend/scripts/generate_interview_questions.py --initiative-id hireready --count 4 --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.chat.llm import make_llm
from app.interview_bank.catalog_extractor import ExtractedTrack, extract_catalog_from_chunks
from app.interview_bank.db import (
    DEFAULT_DB_PATH,
    VALID_CATEGORIES,
    VALID_DIFFICULTIES,
    insert_question,
    sync_catalog_to_db,
)

_SYSTEM_PROMPT = f"""You generate high-quality AI practice interview questions for NTI (National Telecommunication Institute) training tracks.
Return ONLY a valid JSON array (no markdown fences, no commentary). Each element must be an object with exact keys:
- "question": string (clear, self-contained interview question)
- "expected_answer": string (concise, accurate model answer)
- "category": one of {list(VALID_CATEGORIES)}
- "difficulty": one of {list(VALID_DIFFICULTIES)}
- "topic": short topic label (3-6 words)
Do NOT claim these are actual past NTI interview questions."""


def _parse_json_array(raw: str) -> list[dict[str, Any]]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.IGNORECASE)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("LLM output did not contain a JSON array")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, list):
        raise ValueError("Parsed JSON is not a list")
    return [item for item in parsed if isinstance(item, dict)]


def generate_for_track(
    track: ExtractedTrack,
    *,
    llm,
    count: int = 4,
    language: str = "en",
) -> list[dict[str, str]]:
    cats = ", ".join(track.categories) if track.categories else "ICT"
    topics = ", ".join(track.topic_hints[:6]) if track.topic_hints else track.name
    lang_note = "Arabic" if language == "ar" else "English"
    user_prompt = (
        f"Generate {count} distinct interview practice questions in {lang_note} for the NTI track:\n"
        f"- Track Name: {track.name}\n"
        f"- Initiative ID: {track.initiative_id}\n"
        f"- Entry Type: {track.entry_type}\n"
        f"- Category: {cats}\n"
        f"- Curriculum Topics: {topics}\n"
        f"Cover a mix of categories and difficulty levels. Return ONLY the JSON array."
    )
    raw = llm([
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ])
    items = _parse_json_array(raw)
    valid: list[dict[str, str]] = []
    for item in items:
        q = str(item.get("question") or "").strip()
        a = str(item.get("expected_answer") or "").strip()
        cat = str(item.get("category") or "").strip()
        diff = str(item.get("difficulty") or "").strip()
        topic = str(item.get("topic") or "").strip()
        if not q or not a:
            continue
        if cat not in VALID_CATEGORIES or diff not in VALID_DIFFICULTIES:
            continue
        valid.append({
            "question": q,
            "expected_answer": a,
            "category": cat,
            "difficulty": diff,
            "topic": topic or track.name,
        })
    return valid


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline LLM generator for NTI Interview Question Bank.")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="SQLite DB path.")
    parser.add_argument("--initiative-id", type=str, default=None, help="Filter to one initiative ID.")
    parser.add_argument("--track-id", type=str, default=None, help="Filter to one track ID.")
    parser.add_argument("--count", type=int, default=4, help="Questions to generate per track.")
    parser.add_argument("--language", choices=("en", "ar"), default="en", help="Question language.")
    parser.add_argument("--dry-run", action="store_true", help="Print generated questions without inserting.")
    args = parser.parse_args()

    if not args.dry_run:
        sync_catalog_to_db(args.db)

    _inits, all_tracks = extract_catalog_from_chunks()
    tracks = [t for t in all_tracks if t.interview_eligible]
    if args.initiative_id:
        tracks = [t for t in tracks if t.initiative_id == args.initiative_id]
    if args.track_id:
        tracks = [t for t in tracks if t.id == args.track_id]

    if not tracks:
        print("No matching eligible tracks found in chunk catalog.")
        return 1

    llm = make_llm()
    inserted = 0
    skipped = 0
    errors = 0

    for tr in tracks:
        try:
            generated = generate_for_track(tr, llm=llm, count=args.count, language=args.language)
            for item in generated:
                if args.dry_run:
                    print(json.dumps({"track_id": tr.id, **item}, ensure_ascii=False))
                    continue
                ok = insert_question(
                    initiative_id=tr.initiative_id,
                    track_id=tr.id,
                    question=item["question"],
                    expected_answer=item["expected_answer"],
                    category=item["category"],
                    difficulty=item["difficulty"],
                    topic=item["topic"],
                    language=args.language,
                    status="pending",
                    source_type="ai_generated_llm",
                    db_path=args.db,
                )
                if ok:
                    inserted += 1
                else:
                    skipped += 1
        except Exception as exc:
            errors += 1
            print(f"[ERROR] track={tr.id}: {exc}", file=sys.stderr)

    print(
        f"Tracks processed: {len(tracks)} | Inserted (pending): {inserted} "
        f"| Duplicates skipped: {skipped} | Errors: {errors}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
