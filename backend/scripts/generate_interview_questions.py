"""Local Agent-Driven Interview Question Bank CLI (zero external LLM API calls).

Workflow:
  1. Inspect eligible tracks, curriculum topics, and target slots:
     python backend/scripts/generate_interview_questions.py --pilot --inspect

  2. The AI Coding Agent writes a structured JSON or JSONL batch file containing
     track-specific questions & expected answers.

  3. Validate the batch without touching SQLite:
     python backend/scripts/generate_interview_questions.py --import-batch batch.json --dry-run

  4. Import validated records safely (creates a timestamped backup; forces status='pending',
     source_type='ai_generated_agent'):
     python backend/scripts/generate_interview_questions.py --import-batch batch.json

  5. Check authoritative progress from SQLite:
     python backend/scripts/generate_interview_questions.py --pilot --progress

  6. Export pending questions for human review (read-only UTF-8-BOM CSV):
     python backend/scripts/generate_interview_questions.py --pilot --export
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.interview_bank.catalog_extractor import ExtractedTrack, extract_catalog_from_chunks
from app.interview_bank.db import DEFAULT_DB_PATH, VALID_CATEGORIES, VALID_DIFFICULTIES
from app.interview_bank.generation_pipeline import (
    DEFAULT_EXPORT_DIR,
    GENERATED_SOURCE_TYPE,
    GENERATED_STATUS,
    PILOT_TRACK_IDS,
    TARGET_MATRIX,
    TARGET_TOTAL_PER_TRACK,
    TrackProgress,
    compute_track_progress,
    export_questions_for_review,
    import_question_batch,
    load_batch_file,
)


def _select_tracks(
    all_tracks: list[ExtractedTrack],
    *,
    initiative_id: str | None = None,
    track_id: str | None = None,
    pilot: bool = False,
) -> list[ExtractedTrack]:
    tracks = [t for t in all_tracks if t.interview_eligible]
    if pilot:
        pilot_set = set(PILOT_TRACK_IDS)
        tracks = [t for t in tracks if t.id in pilot_set]
    if initiative_id:
        tracks = [t for t in tracks if t.initiative_id == initiative_id]
    if track_id:
        tracks = [t for t in tracks if t.id == track_id]
    return tracks


def _print_inspect(tracks: list[ExtractedTrack], db_path: str) -> int:
    by_init = Counter(t.initiative_id for t in tracks)
    zero_topics = [t.id for t in tracks if len(t.topic_hints) == 0]
    low_topics = [t.id for t in tracks if 1 <= len(t.topic_hints) < 4]
    rich_topics = [t.id for t in tracks if len(t.topic_hints) >= 4]

    payload = {
        "mode": "inspect",
        "external_api_required": False,
        "source_type": GENERATED_SOURCE_TYPE,
        "default_status": GENERATED_STATUS,
        "db_path": db_path,
        "db_exists": Path(db_path).is_file(),
        "target_questions_per_track": TARGET_TOTAL_PER_TRACK,
        "categories": list(VALID_CATEGORIES),
        "difficulties": list(VALID_DIFFICULTIES),
        "selected_eligible_tracks": len(tracks),
        "tracks_by_initiative": dict(sorted(by_init.items())),
        "curriculum_coverage": {
            "rich_4_plus_topics": len(rich_topics),
            "limited_1_to_3_topics": len(low_topics),
            "zero_extracted_topics_skipped": len(zero_topics),
            "zero_topic_track_ids": zero_topics,
            "limited_topic_track_ids": low_topics,
        },
        "tracks": [
            {
                "track_id": t.id,
                "initiative_id": t.initiative_id,
                "name": t.name,
                "entry_type": t.entry_type,
                "topics": list(t.topic_hints),
                "remaining_questions": compute_track_progress(t, db_path=db_path).remaining,
                "status": compute_track_progress(t, db_path=db_path).status,
            }
            for t in tracks
        ] if len(tracks) <= 10 else [],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _print_progress(tracks: list[ExtractedTrack], db_path: str) -> int:
    progress_list: list[TrackProgress] = [compute_track_progress(t, db_path=db_path) for t in tracks]
    total_target = sum(p.target for p in progress_list)
    total_saved = sum(p.saved for p in progress_list)
    total_remaining = sum(p.remaining for p in progress_list)
    overall_pct = round((total_saved / total_target) * 100.0, 1) if total_target > 0 else 0.0

    for p in progress_list:
        print(
            f"[{p.status.upper():9s}] {p.track_name} ({p.track_id}): "
            f"{p.saved}/{p.target} saved | {p.remaining} remaining | {p.completion_pct:.1f}%"
        )
        if p.skip_reason:
            print(f"            reason: {p.skip_reason}")
        for cat in VALID_CATEGORIES:
            cells = " ".join(
                f"{diff[:3]}:{min(p.slot_counts.get((cat, diff), 0), TARGET_MATRIX[(cat, diff)])}/{TARGET_MATRIX[(cat, diff)]}"
                for diff in VALID_DIFFICULTIES
            )
            print(f"            - {cat:16s} {cells}")

    print(
        f"\nOVERALL: {len(progress_list)} track(s) | "
        f"{total_saved}/{total_target} saved | {total_remaining} remaining | {overall_pct:.1f}%"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Local agent-driven validator/importer for the NTI Interview Question Bank (no external API)."
    )
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="SQLite DB path.")
    parser.add_argument("--initiative-id", type=str, default=None, help="Filter to one initiative ID.")
    parser.add_argument("--track-id", type=str, default=None, help="Filter to one track ID.")
    parser.add_argument("--pilot", action="store_true", help="Select the 3 representative pilot tracks.")
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect eligible tracks, extracted curriculum topics, and target slots (read-only).",
    )
    parser.add_argument(
        "--import-batch",
        type=str,
        default=None,
        help="Path to an agent-generated .json or .jsonl batch file to validate and import.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate --import-batch (or print remaining slot plan) without writing to SQLite.",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Display authoritative per-track and overall progress from SQLite (read-only).",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export saved ai_generated_agent questions to UTF-8-BOM CSV (read-only).",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default=str(DEFAULT_EXPORT_DIR),
        help="Directory for review export CSV files.",
    )
    parser.add_argument(
        "--include-approved",
        action="store_true",
        help="Include approved ai_generated_agent rows alongside pending rows in --export.",
    )
    args = parser.parse_args()

    _inits, all_tracks = extract_catalog_from_chunks()
    tracks = _select_tracks(
        all_tracks,
        initiative_id=args.initiative_id,
        track_id=args.track_id,
        pilot=args.pilot,
    )
    if not tracks:
        print("No matching eligible tracks found in chunk catalog.", file=sys.stderr)
        return 1

    if args.inspect:
        return _print_inspect(tracks, args.db)

    if args.progress:
        return _print_progress(tracks, args.db)

    if args.export:
        statuses = (GENERATED_STATUS, "approved") if args.include_approved else (GENERATED_STATUS,)
        out_path, row_count = export_questions_for_review(
            db_path=args.db,
            output_dir=args.export_dir,
            track_id=args.track_id,
            initiative_id=args.initiative_id,
            statuses=statuses,
            source_type=GENERATED_SOURCE_TYPE,
        )
        print(f"Exported {row_count} question(s) ({', '.join(statuses)}) to: {out_path}")
        return 0

    if args.import_batch:
        records = load_batch_file(args.import_batch)
        allowed_ids = {t.id for t in tracks} if (args.pilot or args.initiative_id or args.track_id) else None
        report = import_question_batch(
            records,
            db_path=args.db,
            dry_run=args.dry_run,
            create_backup=not args.dry_run,
            allowed_track_ids=allowed_ids,
        )
        print(
            json.dumps(
                {
                    "mode": "import_dry_run" if report.dry_run else "import",
                    "batch_file": args.import_batch,
                    "total_received": report.total_received,
                    "valid_count": report.valid_count,
                    "inserted_count": report.inserted_count,
                    "duplicate_count": report.duplicate_count,
                    "rejected_count": report.rejected_count,
                    "rejected_reasons": report.rejected_reasons,
                    "rejected_details": report.rejected_details,
                    "remaining_slots_by_track": report.remaining_slots_by_track,
                    "backup_path": report.backup_path,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.dry_run:
        return _print_inspect(tracks, args.db)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
