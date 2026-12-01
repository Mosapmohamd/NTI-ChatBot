"""Structural validation for canonical NTI records."""

import re
from urllib.parse import urlparse


EXPECTED_TRACKS = {
    ("nti-erp-courses", "11001"): {
        "name": "Odoo ERP Functional",
        "category": "Odoo",
    },
    ("dey-hireready", "5517"): {
        "name": "Agentic AI Developer",
        "code": "I017",
        "category": "Software Engineering",
        "category_id": "306",
    },
    ("dey-upskilling-evening", "2571"): {
        "name": "Internet of Things (IoT)",
        "category": "Embedded Systems, AI and IoT",
    },
    ("dey-upskilling-evening", "2581"): {
        "name": "Machine Learning",
        "category": "Embedded Systems, AI and IoT",
    },
    ("dey-upskilling-evening", "2591"): {
        "name": "Natural Language Processing (NLP)",
        "category": "Embedded Systems, AI and IoT",
    },
    ("dey-upskilling-evening", "2601"): {
        "name": "C and Embedded C programming",
        "category": "Embedded Systems, AI and IoT",
    },
    ("dey-upskilling-evening", "2602"): {
        "name": "Microcontroller Architecture and Interfacing with AVR",
        "category": "Embedded Systems, AI and IoT",
    },
    ("dey-upskilling-evening", "2603"): {
        "name": "Microcontroller Architecture and Interfacing with ARM Cortex",
        "category": "Embedded Systems, AI and IoT",
    },
    ("dey-upskilling-evening", "2604"): {
        "name": "RTOS and Automotive",
        "category": "Embedded Systems, AI and IoT",
    },
    ("dey-upskilling-evening", "2611"): {
        "name": "Embedded Linux",
        "category": "Embedded Systems, AI and IoT",
    },
    ("dey-upskilling-evening", "2661"): {
        "name": "Deep Learning for computer vision",
        "category": "Embedded Systems, AI and IoT",
    },
}


def validate_records(records, crawl_manifest=None):
    by_id = {record["id"]: record for record in records}
    ids = set(by_id)
    issues = []
    if len(ids) != len(records):
        issues.append({"type": "duplicate_record_ids"})
    categories = {
        (r.get("initiative_id"), r.get("category_id"), r.get("category_url"))
        for r in records if r.get("record_type") == "category"
    }
    for record in records:
        record_id = record["id"]
        if not record.get("text", "").strip():
            issues.append({"type": "empty_content", "record_id": record_id})
        if not record.get("source_page_url"):
            issues.append({"type": "missing_source_page_url", "record_id": record_id})
        if not record.get("initiative_url"):
            issues.append({"type": "missing_initiative_url", "record_id": record_id})
        if not record.get("recommendation_url"):
            issues.append(
                {"type": "missing_recommendation_url", "record_id": record_id}
            )
        parent_id = record.get("parent_id")
        if parent_id and parent_id not in ids:
            issues.append(
                {
                    "type": "missing_parent_record",
                    "record_id": record_id,
                    "parent_id": parent_id,
                }
            )
        seen = {record_id}
        ancestor_id = parent_id
        while ancestor_id in by_id:
            if ancestor_id in seen:
                issues.append({"type": "circular_parent", "record_id": record_id})
                break
            seen.add(ancestor_id)
            ancestor = by_id[ancestor_id]
            if ancestor.get("initiative_id") != record.get("initiative_id"):
                issues.append({"type": "cross_initiative_parent", "record_id": record_id})
                break
            ancestor_id = ancestor.get("parent_id")
        metadata = record.get("metadata", {})
        if record.get("record_type") == "faq_pair":
            if (by_id.get(parent_id, {}).get("record_type") != "faq"
                    or not metadata.get("question") or not metadata.get("answer")):
                issues.append({"type": "invalid_faq_pair", "record_id": record_id})
        for ref in metadata.get("shared_modules", []):
            module = by_id.get(ref.get("id"), {})
            if (module.get("record_type") != "shared_module"
                    or module.get("initiative_id") != record.get("initiative_id")):
                issues.append({"type": "invalid_shared_module", "record_id": record_id})
        for membership in record.get("category_memberships", []):
            category = (record.get("initiative_id"), membership.get("category_id"),
                        membership.get("category_url"))
            if category not in categories:
                issues.append({"type": "invalid_category_membership", "record_id": record_id})
        if record.get("record_type") == "track":
            for key in ("track_name", "website_target_id", "category_url"):
                if not record.get(key):
                    issues.append(
                        {
                            "type": "missing_track_field",
                            "field": key,
                            "record_id": record_id,
                        }
                    )
            if not record.get("category_id"):
                issues.append(
                    {"type": "missing_category_relationship", "record_id": record_id}
                )
        for link in record.get("links", []):
            target = link.get("url")
            if target is None and link.get("type") == "javascript_action":
                continue
            if not isinstance(target, str) or not urlparse(target).scheme:
                issues.append(
                    {
                        "type": "unresolved_link",
                        "record_id": record_id,
                        "href_original": link.get("href_original"),
                    }
                )

    by_target = {
        (record.get("initiative_id"), str(record.get("website_target_id"))): record
        for record in records
        if record.get("record_type") == "track"
    }
    example_checks = []
    requested_initiatives = set(
        (crawl_manifest or {}).get("initiative_ids_requested", [])
    )
    for (initiative_id, target_id), expected in EXPECTED_TRACKS.items():
        if requested_initiatives and initiative_id not in requested_initiatives:
            continue
        record = by_target.get((initiative_id, target_id))
        checks = {
            "initiative_id": initiative_id,
            "website_target_id": target_id,
            "found": record is not None,
        }
        if record:
            memberships = record.get("category_memberships", [])
            categories = [item.get("category", "") for item in memberships]
            category_ids = [str(item.get("category_id")) for item in memberships]
            checks["name_matches"] = record.get("track_name") == expected["name"]
            checks["category_matches"] = any(
                expected["category"].lower() in category.lower()
                for category in categories
            )
            if "code" in expected:
                checks["code_matches"] = record.get("track_code") == expected["code"]
            if "category_id" in expected:
                checks["category_id_matches"] = (
                    expected["category_id"] in category_ids
                )
            checks["recommendation_url_is_category_url"] = (
                record.get("recommendation_url") == record.get("category_url")
            )
        example_checks.append(checks)

    return {
        "issues": issues,
        "issue_count": len(issues),
        "duplicate_ids": len(records) - len(ids),
        "empty_content_records": sum(
            not record.get("text", "").strip() for record in records
        ),
        "missing_source_urls": sum(
            not record.get("source_page_url") for record in records
        ),
        "missing_recommendation_urls": sum(
            not record.get("recommendation_url") for record in records
        ),
        "tracks_missing_category": sum(
            record.get("record_type") == "track" and not record.get("category_id")
            for record in records
        ),
        "tracks_missing_target_id": sum(
            record.get("record_type") == "track"
            and not record.get("website_target_id")
            for record in records
        ),
        "unresolved_links": sum(issue["type"] == "unresolved_link" for issue in issues),
        "track_status_conflicts": sum(
            bool(record.get("metadata", {}).get("registration_status_conflict"))
            for record in records
        ),
        "ambiguous_provenance_records": sum(
            record.get("source_url") != record.get("source_page_url")
            for record in records
        ),
        "example_track_checks": example_checks,
        "example_track_checks_passed": sum(
            all(
                value
                for key, value in check.items()
                if key not in ("initiative_id", "website_target_id")
            )
            for check in example_checks
        ),
        "example_track_checks_total": len(example_checks),
        "crawl_issue_count": (crawl_manifest or {}).get("issue_count", 0),
    }
