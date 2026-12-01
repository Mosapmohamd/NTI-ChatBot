"""Replay fetched NTI snapshots and reconcile the resulting dataset."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import requests

from .converter import _read_jsonl, convert_crawl
from .hierarchical_scraper import CrawlRunner, default_output_root


class SnapshotSession:
    def __init__(self, source):
        self.source = source
        self.manifest = json.loads((source / "crawl_manifest.json").read_text(encoding="utf-8"))
        self.pages = {page["url"]: page for page in self.manifest["page_requests"]}
        self.headers = {}

    def get(self, url, timeout):
        page = self.pages.get(url)
        if not page or page["status_code"] is None:
            raise requests.ConnectionError((page or {}).get("error") or "URL absent from snapshot inventory")
        response = requests.Response()
        response.url = page.get("final_url") or url
        response.status_code = page["status_code"]
        response.encoding = page.get("encoding")
        response._content = (
            (self.source / page["raw_html_path"]).read_bytes()
            if page.get("raw_html_path") else b""
        )
        return response


def entity_key(record):
    metadata = record.get("metadata", {})
    kind = record.get("record_type")
    identity = {
        "track": record.get("website_target_id"),
        "faq_pair": metadata.get("question"),
    }.get(kind)
    return record.get("initiative_id"), kind, identity or (
        record.get("source_page_url") or record.get("source_url"),
        record.get("section_type"),
        record.get("title"),
    )


def summarize(records):
    return {
        "records": len(records),
        "types": dict(Counter(record.get("record_type") for record in records)),
        "initiatives": len({record.get("initiative_id") for record in records} - {None}),
        "sources": len({
            record.get("source_page_url") or record.get("source_url") for record in records
        } - {None}),
        "targets": len({record.get("website_target_id") for record in records} - {None}),
        "memberships": sum(len(record.get("category_memberships", [])) for record in records),
    }


def faq_pair(record):
    metadata = record.get("metadata", {})
    return (
        record.get("initiative_id"),
        " ".join(metadata.get("question", "").split()),
        " ".join(metadata.get("answer", "").split()),
    )


def reconcile(output, records, baseline, manifest):
    root = Path(__file__).resolve().parents[2] / "data"
    previous = {
        "v1": _read_jsonl(root / "converted/nti_records.jsonl"),
        "v2": _read_jsonl(root / "rebuild_runs/20261201T014528Z/converted/nti_records.jsonl"),
        "latest_v3": baseline,
    }
    historical = _read_jsonl(root / "rebuild_runs/20261201T014528Z/comparison/faq_pairs.jsonl")
    historical_faq = {
        (row["initiative_id"], " ".join(row["question"].split()), " ".join(row["answer"].split()))
        for row in historical if row["dataset_version"] == "v1"
    }
    historical_by_id = {
        row["source_record_id"]: (
            row["initiative_id"], " ".join(row["question"].split()), " ".join(row["answer"].split())
        )
        for row in historical if row["dataset_version"] == "v1"
    }
    faq_ids = {faq_pair(record): record["id"] for record in records if record["record_type"] == "faq_pair"}
    current = {record["id"]: record for record in records}
    by_entity = defaultdict(list)
    for record in records:
        by_entity[entity_key(record)].append(record["id"])
    comparisons = {}
    for name, old in previous.items():
        missing = []
        replacements = {}
        changed = []
        for record in old:
            identity = record["id"]
            if identity in current:
                if current[identity].get("section_hash") != record.get("section_hash"):
                    changed.append(identity)
                continue
            matches = by_entity.get(entity_key(record), [])
            if identity in historical_by_id and historical_by_id[identity] in faq_ids:
                matches = [faq_ids[historical_by_id[identity]]]
            if record.get("initiative_id") == "nti-ccie-mobile-lab" and record.get("record_type") == "initiative":
                matches = [r["id"] for r in records if r["initiative_id"] == "nti-ccie-mobile-lab"]
            reason = "No unique semantic match in the new extraction"
            if record.get("initiative_id") == "nti-news":
                reason = "News archive excluded from scope"
            elif name == "v1":
                reason = "Legacy section granularity requires manual alignment"
            if len(matches) == 1:
                replacements[identity] = matches[0]
            else:
                missing.append({
                    "id": identity,
                    "title": record.get("title"),
                    "source": record.get("source_page_url") or record.get("source_url"),
                    "reason": reason,
                })
        comparisons[name] = {
            **summarize(old),
            "added_ids": sorted(current.keys() - {r["id"] for r in old} - set(replacements.values())),
            "changed_ids": changed,
            "removed_or_unmatched": missing,
            "id_replacements": replacements,
        }

    old_faq = {faq_pair(record) for record in baseline if record["record_type"] == "faq_pair"}
    new_faq = {faq_pair(record) for record in records if record["record_type"] == "faq_pair"}
    counts = Counter(record["source_page_url"] for record in records)
    def memberships(items):
        return {
            (r["initiative_id"], r["website_target_id"], m["category_id"], m["category_url"])
            for r in items if r.get("record_type") == "track"
            for m in r.get("category_memberships", [])
        }
    def targets(items):
        return {(r["initiative_id"], r["website_target_id"])
                for r in items if r.get("record_type") == "track"}

    hashes = defaultdict(list)
    for record in records:
        text = record["text"].partition("\n\n")[2]
        if text:
            hashes[" ".join(text.split())].append(record["id"])
    report = {
        "current": summarize(records),
        "missing_baseline_memberships": sorted(memberships(baseline) - memberships(records)),
        "missing_baseline_targets": sorted(targets(baseline) - targets(records)),
        "scope_exclusions": manifest.get("scope_exclusions", {}),
        "corrected_sources": {
            "nti-ccie-mobile-lab": {
                "previous": "https://www.nti.sci.eg/labs.html",
                "current": "https://www.nti.sci.eg/ccie/",
            }
        },
        "comparisons": comparisons,
        "faq": {
            "preserved_normalized": len(old_faq & new_faq),
            "v1_reference_pairs": len(historical_faq),
            "v1_reference_preserved": len(historical_faq & new_faq),
            "v1_reference_missing": sorted(historical_faq - new_faq),
            "missing_or_changed": sorted(old_faq - new_faq),
            "new_or_changed": sorted(new_faq - old_faq),
        },
        "url_inventory": [
            {**page, "records": counts[page.get("final_url")]} for page in manifest["page_requests"]
        ],
        "discovered_only": sorted(set(manifest["discovered_urls"]) - {
            page["url"] for page in manifest["page_requests"]
        }),
        "fetch_and_extraction_issues": manifest["issues"],
        "exact_body_duplicates": [ids for ids in hashes.values() if len(ids) > 1],
        "duration_audit": [
            {
                "id": record["id"],
                "target": record["website_target_id"],
                "before": next((r["metadata"].get("total_hours") for r in baseline
                                if r["id"] == record["id"]), None),
                "after": record["metadata"].get("total_hours"),
                "conflict": record["metadata"].get("duration_conflict", False),
            }
            for record in records if record["record_type"] == "track"
        ],
    }
    dest = output / "reconciliation"
    dest.mkdir(exist_ok=True)
    (dest / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output-root", type=Path, default=default_output_root())
    args = parser.parse_args()
    session = SnapshotSession(args.source)
    runner = CrawlRunner(args.output_root, delay=0, session=session, discovery_enabled=True)
    runner.scraped_at = session.manifest["started_at"]
    manifest = runner.run()
    manifest["snapshot_run"] = str(args.source.resolve())
    manifest["page_requests"] = session.manifest["page_requests"]
    (args.output_root / "crawl_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = convert_crawl(
        args.output_root / "crawl_records.jsonl", args.output_root,
        args.baseline / "converted/manifest.json",
    )
    reconcile(
        args.output_root, _read_jsonl(args.output_root / "converted/nti_records.jsonl"),
        _read_jsonl(args.baseline / "converted/nti_records.jsonl"), manifest,
    )
    print(f"{args.output_root.resolve()} | {report['record_count']} records | {report['validation']['issue_count']} validation issues")
    return bool(report["validation"]["issue_count"])


if __name__ == "__main__":
    raise SystemExit(main())
