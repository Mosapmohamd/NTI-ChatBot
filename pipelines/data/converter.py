"""Convert a V3 NTI crawl into canonical JSONL, Markdown, and quality reports."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .hierarchical_scraper import CrawlRunner, _resolve_url
from .validation import validate_records


SCHEMA_VERSION = 3


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_jsonl(path):
    records = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    "Invalid JSON on line {} of {}".format(line_number, path)
                ) from error
            if not isinstance(record, dict):
                raise ValueError(
                    "Expected an object on line {} of {}".format(line_number, path)
                )
            records.append(record)
    return records


def _section_hash(record):
    hashed_fields = {
        key: record.get(key)
        for key in (
            "text",
            "metadata",
            "initiative_url",
            "category_url",
            "source_page_url",
            "recommendation_url",
            "apply_url",
            "links",
            "registration_status",
        )
    }
    serialized = json.dumps(
        hashed_fields, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha1(serialized.encode("utf-8")).hexdigest()[:16]


def finalize_records(records):
    finalized = []
    ids = set()
    modules = {
        record["id"]: CrawlRunner._duration_facts(record["text"])
        for record in records if record.get("record_type") == "shared_module"
    }
    for raw in records:
        record = dict(raw)
        record["schema_version"] = SCHEMA_VERSION
        record["source_url"] = record.get("source_page_url") or record.get("source_url")
        record["source_page_url"] = record.get("source_page_url") or record.get("source_url")
        if not record.get("id"):
            raise ValueError("Record is missing its stable id")
        if record["id"] in ids:
            raise ValueError("Duplicate record id: {}".format(record["id"]))
        ids.add(record["id"])
        if not isinstance(record.get("metadata"), dict):
            raise ValueError("Record metadata must be an object: {}".format(record["id"]))
        if not isinstance(record.get("links"), list):
            raise ValueError("Record links must be an array: {}".format(record["id"]))
        for link in record["links"]:
            if (link.get("url") or "").lower().startswith("mailto:"):
                link["url"] = _resolve_url(record.get("source_page_url") or "", link["url"])
        if record.get("record_type") in ("track", "shared_module") and record.get("text"):
            metadata = dict(record["metadata"])
            for field in (
                "duration_mentions", "duration_hours", "total_hours", "technical_hours",
                "soft_skills_hours", "shared_module_hours", "career_development_hours",
                "english_hours", "on_job_training_hours", "business_skills_hours", "duration_conflict",
            ):
                metadata.pop(field, None)
            metadata.update(CrawlRunner._duration_facts(record["text"]))
            shared_hours = sum(
                modules.get(ref["id"], {}).get("duration_hours", 0)
                for ref in metadata.get("shared_modules", [])
            )
            if shared_hours and not metadata.get("career_development_hours"):
                metadata["career_development_hours"] = shared_hours
                if metadata.get("duration_hours"):
                    metadata["total_hours"] = metadata["duration_hours"] + shared_hours
            record["metadata"] = metadata
        record["section_hash"] = _section_hash(record)
        finalized.append(record)
        if record.get("record_type") == "faq":
            text = record.get("text", "")
            marker_pattern = re.compile(
                r"(?ms)"
                r"(?<!\w)(?:Q\s*(\d+)\s*(?:[:.]|-)|(\d+)\.\s)"
            )
            markers = list(marker_pattern.finditer(text))
            for index, marker in enumerate(markers):
                number = marker.group(1) or marker.group(2)
                content_start = marker.end()
                content_end = (
                    markers[index + 1].start()
                    if index + 1 < len(markers)
                    else len(text)
                )
                block = text[content_start:content_end]
                if ">" in block:
                    question_part, answer_part = block.split(">", 1)
                else:
                    continue
                question = re.sub(r"\s+", " ", question_part).strip()
                answer = re.sub(r"(?m)^>\s*", "", answer_part)
                answer = re.sub(r"^\s*A\s*\d+\s*[:.-]\s*", "", answer, flags=re.I)
                answer = re.sub(r"\n{2,}", "\n", answer).strip()
                answer = re.sub(r"\s+", " ", answer).strip()
                if not question or not answer:
                    continue
                pair_id = "faq_pair-" + hashlib.sha1(
                    (
                        record["id"] + "\0" + question.casefold()
                    ).encode("utf-8")
                ).hexdigest()[:20]
                pair = dict(record)
                pair.update(
                    {
                        "id": pair_id,
                        "record_type": "faq_pair",
                        "section_type": "faq",
                        "title": question,
                        "text": "{}\n\nQ: {}\nA: {}".format(
                            record["heading_path"][-1] if record.get("heading_path") else "FAQ",
                            question,
                            answer,
                        ),
                        "parent_id": record["id"],
                        "heading_path": (record.get("heading_path") or []) + [
                            "FAQ",
                            question,
                        ],
                        "metadata": {
                            **record.get("metadata", {}),
                            "faq_index": int(number),
                            "question": question,
                            "answer": answer,
                        },
                    }
                )
                if pair_id in ids:
                    raise ValueError("Duplicate record id: {}".format(pair_id))
                pair["section_hash"] = _section_hash(pair)
                ids.add(pair_id)
                finalized.append(pair)
    return finalized


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=True) + "\n")


def _write_processed(records, output_dir):
    by_initiative = defaultdict(list)
    for record in records:
        by_initiative[record["initiative_id"]].append(record)
    output_dir.mkdir(parents=True, exist_ok=True)
    for initiative_id, group in by_initiative.items():
        lines = [
            "---",
            f"schema_version: {SCHEMA_VERSION}",
            "initiative_id: {}".format(json.dumps(initiative_id, ensure_ascii=False)),
            "initiative: {}".format(
                json.dumps(group[0]["initiative"], ensure_ascii=False)
            ),
            "---",
            "",
        ]
        for record in group:
            lines.extend(
                [
                    "## {}".format(record.get("title") or record["record_type"]),
                    "",
                    "**Record type:** {}".format(record["record_type"]),
                    "**Source page:** {}".format(record.get("source_page_url") or ""),
                    "**Recommendation:** {}".format(
                        record.get("recommendation_url") or ""
                    ),
                    "",
                    record.get("text", ""),
                    "",
                ]
            )
        (output_dir / "{}.md".format(initiative_id)).write_text(
            "\n".join(lines), encoding="utf-8"
        )


def _quality_markdown(report):
    counts = report["record_counts"]
    lines = [
        "# NTI V3 crawl quality report",
        "",
        "- Completed: `{}`".format(report["completed_at"]),
        "- Initiatives: **{}**".format(report["initiative_count"]),
        "- Records: **{}**".format(report["record_count"]),
        "- Unique archived pages: **{}**".format(report["unique_page_count"]),
        "- Categories: **{}**".format(report["category_count"]),
        "- Tracks: **{}**".format(report["track_count"]),
        "- Track-card occurrences: **{}**".format(report["track_occurrence_count"]),
        "- Popups extracted: **{}**".format(report["popup_success_count"]),
        "- Popups failed: **{}**".format(report["popup_failure_count"]),
        "- Crawl issues: **{}**".format(report["crawl_issue_count"]),
        "- Validation issues: **{}**".format(report["validation"]["issue_count"]),
        "- Missing source URLs: **{}**".format(
            report["validation"]["missing_source_urls"]
        ),
        "- Missing recommendation URLs: **{}**".format(
            report["validation"]["missing_recommendation_urls"]
        ),
        "- Unresolved links: **{}**".format(
            report["validation"]["unresolved_links"]
        ),
        "- Ambiguous provenance records: **{}**".format(
            report["validation"]["ambiguous_provenance_records"]
        ),
        "- Conflicting track statuses: **{}**".format(
            report["validation"]["track_status_conflicts"]
        ),
        "- Example track checks: **{}/{} passed**".format(
            report["validation"]["example_track_checks_passed"],
            report["validation"]["example_track_checks_total"],
        ),
        "",
        "## Records by type",
        "",
    ]
    lines.extend(
        "- `{}`: {}".format(name, count) for name, count in sorted(counts.items())
    )
    lines.extend(["", "## Example track checks", ""])
    for check in report["validation"]["example_track_checks"]:
        passed = all(
            value
            for key, value in check.items()
            if key not in ("initiative_id", "website_target_id")
        )
        lines.append(
            "- {} / target `{}`: {}".format(
                check["initiative_id"],
                check["website_target_id"],
                "PASS" if passed else "FAIL",
            )
        )
    lines.extend(["", "## Validation issues", ""])
    if report["validation"]["issues"]:
        lines.extend(
            "- `{}` — `{}`".format(issue["type"], issue.get("record_id", ""))
            for issue in report["validation"]["issues"]
        )
    else:
        lines.append("None.")
    if report.get("crawl_issues"):
        lines.extend(["", "## Crawl issues", ""])
        lines.extend(
            "- `{}` — `{}` — {}".format(
                issue.get("stage"), issue.get("url"), issue.get("error")
            )
            for issue in report["crawl_issues"]
        )
    return "\n".join(lines) + "\n"


def convert_crawl(crawl_records_path, output_root, previous_manifest=None):
    output_root = Path(output_root).resolve()
    raw_records = _read_jsonl(crawl_records_path)
    records = finalize_records(raw_records)
    crawl_manifest_path = output_root / "crawl_manifest.json"
    crawl_manifest = (
        json.loads(crawl_manifest_path.read_text(encoding="utf-8"))
        if crawl_manifest_path.exists()
        else {}
    )
    validation = validate_records(records, crawl_manifest)

    converted_dir = output_root / "converted"
    processed_dir = output_root / "processed"
    converted_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(converted_dir / "nti_records.jsonl", records)
    _write_processed(records, processed_dir)

    old = (
        json.loads(Path(previous_manifest).read_text(encoding="utf-8"))
        if previous_manifest
        else {}
    )
    current = {record["id"]: record["section_hash"] for record in records}
    delta = [
        dict(record, op="upsert")
        for record in records
        if old.get(record["id"]) != record["section_hash"]
    ]
    delta.extend(
        {"id": record_id, "op": "delete", "deleted": True}
        for record_id in old
        if record_id not in current
    )
    _write_jsonl(converted_dir / "nti_delta.jsonl", delta)
    (converted_dir / "manifest.json").write_text(
        json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "completed_at": _now(),
        "record_count": len(records),
        "initiative_count": len(
            {record["initiative_id"] for record in records}
        ),
        "record_counts": dict(Counter(record["record_type"] for record in records)),
        "section_type_counts": dict(
            Counter(record["section_type"] for record in records)
        ),
        "initiative_counts": dict(
            Counter(record["initiative_id"] for record in records)
        ),
        "unique_page_count": crawl_manifest.get("unique_pages", 0),
        "category_count": len(
            {
                (item.get("initiative_id"), item.get("category_id"), item.get("category_url"))
                for item in crawl_manifest.get("categories", [])
            }
        ),
        "track_count": sum(record["record_type"] == "track" for record in records),
        "track_occurrence_count": sum(
            len(item.get("occurrences", []))
            for item in crawl_manifest.get("track_occurrences", [])
        ),
        "popup_success_count": sum(
            bool(occurrence.get("popup_extracted"))
            for item in crawl_manifest.get("track_occurrences", [])
            for occurrence in item.get("occurrences", [])
        ),
        "popup_failure_count": sum(
            not bool(occurrence.get("popup_extracted"))
            for item in crawl_manifest.get("track_occurrences", [])
            for occurrence in item.get("occurrences", [])
        ),
        "crawl_issue_count": crawl_manifest.get("issue_count", 0),
        "crawl_issues": crawl_manifest.get("issues", []),
        "validation": validation,
        "outputs": {
            "records": "converted/nti_records.jsonl",
            "delta": "converted/nti_delta.jsonl",
            "manifest": "converted/manifest.json",
            "processed_markdown": "processed/",
        },
    }
    (output_root / "quality_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_root / "quality_report.md").write_text(
        _quality_markdown(report), encoding="utf-8"
    )
    crawl_manifest["conversion"] = {
        "record_count": len(records),
        "completed_at": report["completed_at"],
        "quality_report": "quality_report.json",
    }
    crawl_manifest_path.write_text(
        json.dumps(crawl_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--previous-manifest", type=Path)
    args = parser.parse_args()
    report = convert_crawl(
        args.input, args.output_root, previous_manifest=args.previous_manifest
    )
    print(
        "Converted {} records; {} validation issues; quality report: {}".format(
            report["record_count"],
            report["validation"]["issue_count"],
            (args.output_root / "quality_report.md").resolve(),
        )
    )
    if report["validation"]["issue_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
