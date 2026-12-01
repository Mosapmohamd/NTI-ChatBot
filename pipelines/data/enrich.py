"""Enrich a validated NTI run using targeted public response snapshots."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup

from .converter import _read_jsonl, _write_jsonl, convert_crawl
from .hierarchical_scraper import CrawlRunner, _is_site_url, _record_id, _resolve_url
from .replay import reconcile, summarize


SOCIAL = {"facebook.com", "linkedin.com", "instagram.com", "t.me"}
ACCOUNT_ACTIONS = {
    "reggradmenu.php": "create_graduate_profile",
    "regstumenu.php": "create_student_profile",
    "premenu.php": "create_diploma_account",
    "signin.php": "sign_in",
}
PARTNERS = {
    "/dey/images/partners-6m-1.png": ["MCS", "FABMISR", "VOIS", "WE", "e&", "iVolve"],
    "/images/details/partners-r5-2.jpg": [
        "WE", "Orange", "Vodafone", "e&", "AWS", "Appraid", "VMware", "Huawei",
        "Cisco", "IBM", "Brightskies", "Valeo", "Dell EMC", "Global Brands Group",
        "ZTE", "Valleysoft", "avelabs", "Sprints", "RAYA", "Fortinet", "AURA-TECH",
        "FEDIS", "IT Visionary", "Engineering Systems", "Intraconsult Telecom",
        "SECURICIP", "NEXT Career Development Academy", "HITS", "elharefa", "Atos",
        "CYBERX", "ALFA", "VECTOR", "Sophos", "Golden Technology", "TECHIP",
        "Intercom", "SEITECH", "OpenValley", "BTC Networks", "iBravura", "ConServ",
        "summit", "DIGITIZE", "Rawafed Tech", "Mentronix", "Almostakbal Technology",
        "Visioneering", "CYSHIELD", "UC Solutions", "Bargasy Motors", "Inspire Hub",
        "iVolve", "Zero&One", "Summit Technical Solutions", "zeroSploit", "STS",
        "TECH-HUB", "Geidea", "Swift Act", "Tejas Networks", "Albetity", "Kayan-IT",
        "bmb", "Koinonia Enterprises", "Click ITS", "Codinger", "inovasys",
        "EC-Council", "Career180", "BARQ Systems", "Splunk", "Hengtong Group",
        "Digital Fortress",
    ],
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def account_action(url):
    name = Path(urlparse(url).path).name.lower()
    if name in ACCOUNT_ACTIONS:
        return ACCOUNT_ACTIONS[name]
    if re.search(r"forgot|recover|reset", name):
        return "account_recovery"
    if name in {"help.html", "help.php"}:
        return "registration_help"
    return None


def official_pdfs(records):
    for record in records:
        if record["record_type"] not in {"initiative", "initiative_section"}:
            continue
        for link in record["links"]:
            url = link.get("url")
            if url and _is_site_url(url) and urlparse(url).path.lower().endswith(".pdf"):
                yield record, url


def pdf_pages(path):
    if not path.read_bytes().startswith(b"%PDF-"):
        raise ValueError("Response lacks a PDF signature")
    reviewed = path.with_suffix(".reviewed.md")
    if reviewed.is_file():
        return [reviewed.read_text(encoding="utf8")], "visual_review_transcription"
    result = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"], check=True, capture_output=True,
    )
    return result.stdout.decode("utf8").split("\f"), "poppler_layout"


def add_document(parent, entry, output):
    source = entry["url"]
    raw = output / entry["path"]
    pages, method = pdf_pages(raw)
    for number, body in enumerate(pages, 1):
        body = body.strip()
        if not body:
            continue
        title = body.splitlines()[0].lstrip("# ").strip()
        yield {
            **{key: parent.get(key) for key in (
                "initiative_id", "initiative", "initiative_url", "doc_id",
            )},
            "id": _record_id("initiative_section", f"{parent['initiative_id']}|pdf|{source}|{number}"),
            "record_type": "initiative_section", "section_type": "info",
            "title": title, "heading_path": [parent["initiative"], title],
            "text": f"{parent['initiative']} > {title}\n\n{body}",
            "parent_id": parent["id"], "source_page_url": source,
            "recommendation_url": source, "links": [],
            "language": CrawlRunner._record_language(body),
            "scraped_at": entry["fetched_at"],
            "raw_html_path": entry["path"],
            "content_hash": hashlib.sha256(raw.read_bytes()).hexdigest()[:16],
            "metadata": {
                "source_format": "pdf", "page_number": number, "extraction_method": method,
                "document_validity": "unknown",
                "financial_terms_current": None,
            },
        }


def verify_link(link, inventory):
    url = link.get("url")
    if not url or not _is_site_url(url):
        return
    parsed = urlparse(url)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    observed = inventory.get(path)
    if observed:
        status = observed.get("status")
        link["verification"] = {
            "status": "broken" if status in (404, 410) else
                      "reachable" if status == 200 else "unavailable",
            "http_status": status, "observed_at": observed.get("fetched_at"),
        }


def _news_urls(raw, archive_url):
    soup = BeautifulSoup(raw, "html.parser")
    return {
        url for link in CrawlRunner._structured_links(soup, archive_url)
        if (url := link.get("url")) and urlparse(url).hostname == urlparse(archive_url).hostname
        and urlparse(url).path == "/news_details.php" and parse_qs(urlparse(url).query).get("id")
    }


def news_collection(output, inventory):
    archive = inventory.get("/news.php", {})
    if not archive.get("path"):
        return {"status": "archive_snapshot_missing", "discovered": [], "written": 0}
    urls = _news_urls((output / archive["path"]).read_bytes(), archive["url"])
    articles = []
    for url in sorted(urls):
        parsed = urlparse(url)
        entry = inventory.get(f"{parsed.path}?{parsed.query}", {})
        if entry.get("status") != 200 or not entry.get("path"):
            continue
        raw = (output / entry["path"]).read_bytes()
        page = BeautifulSoup(raw, "html.parser")
        root = CrawlRunner._content_root(page)
        heading = root.find(["h1", "h2", "h3"])
        body = CrawlRunner._markdown(root, url)
        if not heading or len(root.get_text(" ", strip=True)) < 100:
            continue
        date = root.find("time")
        articles.append({
            "collection": "news", "article_id": parse_qs(parsed.query)["id"][0],
            "title": heading.get_text(" ", strip=True), "text": body,
            "publication_date": (date.get("datetime") or date.get_text(strip=True)) if date else None,
            "source_page_url": url, "raw_path": entry["path"],
            "fetched_at": entry["fetched_at"], "language": CrawlRunner._record_language(body),
            "content_hash": hashlib.sha256(raw).hexdigest(),
            "images": [link for link in CrawlRunner._structured_links(root, url) if link["type"] == "image"],
        })
    _write_jsonl(output / "news_records.jsonl", articles)
    return {"status": "separate_collection", "discovered": sorted(urls), "written": len(articles)}


def enrich(baseline, output, include_news=False):
    inventory = json.loads((output / "targeted_inventory.json").read_text(encoding="utf8"))
    manifest = json.loads((baseline / "crawl_manifest.json").read_text(encoding="utf8"))
    prior = _read_jsonl(baseline / "converted/nti_records.jsonl")
    records = _read_jsonl(baseline / "crawl_records.jsonl")
    shutil.copytree(baseline / "raw/pages", output / "raw/pages", dirs_exist_ok=True)
    contacts = next(r for r in records if r["initiative_id"] == "nti-contact")
    home = inventory.get("/", {})
    social_links = []
    if home.get("path"):
        soup = BeautifulSoup((output / home["path"]).read_bytes(), "html.parser")
        for link in CrawlRunner._structured_links(soup, home["url"]):
            host = urlparse(link.get("url") or "").hostname or ""
            if any(host == site or host.endswith("." + site) for site in SOCIAL):
                link.update(type="social", observed_at=home["fetched_at"])
                if link not in social_links:
                    social_links.append(link)
        contacts["links"].extend(social_links)

    pdf_report = {}
    discovered = dict((url, parent) for parent, url in official_pdfs(records))
    # The baseline can preserve the document as an image or navigation link.
    scoped = {"/ProGIG/labtop.pdf": "nti-progig", "/WazefaTech.pdf": "wazeefa-tech"}
    for path, initiative in scoped.items():
        entry = inventory.get(path, {})
        if entry.get("url"):
            parent = next(r for r in records if r["initiative_id"] == initiative
                          and r["record_type"] == "initiative")
            discovered[entry["url"]] = parent
    for url, parent in discovered.items():
        entry = inventory.get(urlparse(url).path, {})
        pdf_report[url] = {**entry, "records": 0}
        if entry.get("status") != 200 or not entry.get("path"):
            pdf_report[url]["extraction"] = "unavailable_or_not_targeted"
            continue
        try:
            docs = list(add_document(parent, entry, output))
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            pdf_report[url]["extraction"] = str(exc)
        else:
            records.extend(docs)
            pdf_report[url].update(records=len(docs), extraction="extracted" if docs else "no_text_layer")

    account_report = []
    for path, entry in inventory.items():
        action = account_action(path)
        if action not in ACCOUNT_ACTIONS.values() or not entry.get("path"):
            continue
        site_path = path.rsplit("/", 1)[0] + "/"
        soup = BeautifulSoup((output / entry["path"]).read_bytes(), "html.parser")
        heading = soup.find("h1")
        if not heading:
            continue
        links = [{
            "text": heading.get_text(" ", strip=True), "url": entry["url"], "type": action,
            "href_original": path, "source_page_url": entry["url"],
        }]
        for link in CrawlRunner._structured_links(soup, entry["url"]):
            related = account_action(link.get("url") or "")
            if related and related != action:
                links.append({**link, "type": related})
        instruction = heading.parent.find("h5")
        if instruction:
            links[0]["instructions"] = instruction.get_text(" ", strip=True)
        for form in soup.find_all("form", action=True):
            destination = _resolve_url(entry["url"], form["action"])
            form_link = {
                "text": heading.get_text(" ", strip=True), "url": destination,
                "type": "form_destination", "account_action": action,
                "href_original": form["action"], "source_page_url": entry["url"],
                "method": form.get("method", "get").lower(),
            }
            button = form.find("button", type="submit")
            if button and action != "sign_in":
                form_link["option_label"] = button.get_text(" ", strip=True)
            if destination and form_link not in links:
                links.append(form_link)
        associations = []
        for record in records:
            if record["record_type"] != "initiative":
                continue
            source_path = urlparse(record["source_page_url"]).path
            if source_path.startswith(site_path):
                record["links"].extend(links)
                associations.append(record["id"])
        account_report.append({"path": path, "action": action, "records": associations, "links": links})

    prior_observed_at = {
        page["url"]: page.get("fetched_at") for page in manifest["page_requests"]
        if page.get("status_code") == 200
    }
    for record in records:
        for link in record["links"]:
            verify_link(link, inventory)
            if (
                link.get("verification", {}).get("status") == "broken"
                and link.get("text", "").strip().casefold() == "back"
                and record.get("initiative_url") in prior_observed_at
            ):
                link["recommended_alternative_url"] = record["initiative_url"]
                link["alternative_observed_at"] = prior_observed_at[record["initiative_url"]]
        if record["record_type"] == "track":
            for observation in record["metadata"].get("registration_observations", []):
                observation.setdefault(
                    "observed_at", prior_observed_at.get(observation.get("category_url"))
                    or record.get("scraped_at"),
                )
                observation["freshness"] = "previous_verified_snapshot"
        if "partners" in record.get("title", "").lower():
            images = []
            for link in record["links"]:
                image_path = urlparse(link.get("url") or "").path
                entry = inventory.get(image_path, {})
                if image_path in PARTNERS and entry.get("path"):
                    names = PARTNERS[image_path]
                    images.append({
                        "source_page_url": link["url"], "raw_path": entry["path"],
                        "observed_at": entry["fetched_at"], "method": "visual_logo_review",
                        "confidence": "high_for_listed_names", "organizations": names,
                        "unresolved_logos": image_path.endswith("partners-r5-2.jpg"),
                    })
                    record["text"] += "\n\nOrganizations visible in the source image: " + ", ".join(names)
            if images:
                record["metadata"]["partner_image_evidence"] = images

    manifest.update(
        snapshot_run=str(baseline.resolve()), targeted_requests=inventory,
        baseline_content_freshness="previous_verified_snapshot",
        scope_exclusions={
            "https://www.nti.sci.eg/news.php":
            "Outside core scope. News export is enabled separately." if include_news
            else "Outside core scope. Separate news export disabled.",
        },
    )
    news = news_collection(output, inventory) if include_news else {"status": "disabled"}
    _write_jsonl(output / "crawl_records.jsonl", records)
    write_json(output / "crawl_manifest.json", manifest)
    quality = convert_crawl(output / "crawl_records.jsonl", output, baseline / "converted/manifest.json")
    current = _read_jsonl(output / "converted/nti_records.jsonl")
    reconcile(output, current, prior, manifest)
    audit = json.loads((output / "reconciliation/audit.json").read_text(encoding="utf8"))
    by_id = {record["id"]: record for record in current}
    groups = audit["exact_body_duplicates"]
    legitimate = [
        ids for ids in groups if all(by_id[i]["record_type"] == "faq_pair" for i in ids)
        and len({by_id[i]["initiative_id"] for i in ids}) == len(ids)
    ]
    links_report = {
        "pdfs": pdf_report, "social_links": social_links, "account_pages": account_report,
        "broken_navigation": [
            {"record_id": r["id"], **link} for r in current for link in r["links"]
            if link.get("verification", {}).get("status") == "broken"
        ],
        "broken_recommendations": [
            r["id"] for r in current if any(
                e.get("status") in (404, 410) and e.get("url") == r["recommendation_url"]
                for e in inventory.values()
            )
        ],
        "email_links": sorted({link["url"] for r in current for link in r["links"]
                               if (link.get("url") or "").startswith("mailto:")}),
        "telephone_links": sorted({link["url"] for r in current for link in r["links"]
                                   if (link.get("url") or "").startswith("tel:")}),
    }
    write_json(output / "reconciliation/link_pdf_report.json", links_report)
    tracks = [r for r in current if r["record_type"] == "track"]
    write_json(output / "reconciliation/duration_validation.json", [
        {"target": r["website_target_id"], "source": r["source_page_url"],
         "facts": {k: v for k, v in r["metadata"].items() if "duration" in k or k.endswith("_hours")}}
        for r in tracks
    ])
    summary = {
        "before": summarize(prior), "after": summarize(current),
        "track_hour_totals": sum("total_hours" in r["metadata"] for r in tracks),
        "track_duration_conflicts": [r["website_target_id"] for r in tracks if r["metadata"].get("duration_conflict")],
        "historical_faqs": audit["faq"], "missing_targets": audit["missing_baseline_targets"],
        "missing_memberships": audit["missing_baseline_memberships"],
        "legitimate_cross_initiative_faq_duplicates": legitimate,
        "other_duplicate_groups": [ids for ids in groups if ids not in legitimate],
        "targeted_statuses": dict(Counter(str(e.get("status")) for e in inventory.values())),
        "news": news,
        "baseline_snapshot_status": {
            "policy": "reuse_verified_baseline",
            "live_scope": "targeted_urls_only",
            "previous_reports_of_transient_failures": "No URL-level independent audit was supplied",
        },
        "partner_images": [
            image for r in current for image in r["metadata"].get("partner_image_evidence", [])
        ],
    }
    quality["enrichment"] = summary
    write_json(output / "quality_report.json", quality)
    with (output / "quality_report.md").open("a", encoding="utf8") as report:
        report.write(
            f"\n## Targeted enrichment\n\n"
            f"- Records: {len(prior)} before and {len(current)} after.\n"
            f"- Tracks with hour totals: {summary['track_hour_totals']} of {len(tracks)}.\n"
            f"- Historical FAQ pairs retained: {audit['faq']['preserved_normalized']}.\n"
            f"- Legitimate cross-initiative FAQ duplicate groups: {len(legitimate)}.\n"
            f"- New PDF child records: {sum(p['records'] for p in pdf_report.values())}.\n"
            f"- News: {news['status']}.\n"
            "- Baseline records reuse verified snapshots. Targeted HTTP observations are in the crawl inventory.\n"
        )
    print(json.dumps({"records": len(current), "validation_issues": quality["validation"]["issue_count"],
                      "hours": summary["track_hour_totals"]}))
    return quality["validation"]["issue_count"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-news", action="store_true")
    options = parser.parse_args()
    raise SystemExit(bool(enrich(options.baseline, options.output, options.include_news)))
