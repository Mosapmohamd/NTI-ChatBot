from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import parse_qs, urlparse
from urllib.robotparser import RobotFileParser

import requests

from .enrich import _news_urls, official_pdfs, write_json
from .converter import _read_jsonl


ORIGIN = "https://www.nti.sci.eg"
USER_AGENT = "NTI-Chatbot-Research-Crawler/3.0"
TARGETS = (
    "/", "/dey/multiskilled.html", "/dey/regGradMenu.php", "/dey/regStuMenu.php",
    "/dey/signin.php", "/dip/preMenu.php", "/eta/regGradMenu.php", "/eta/regStuMenu.php",
    "/erp/regGradMenu.php", "/erp/regStuMenu.php", "/summertraining/regStuMenu.php",
    "/pcbfab/signin.php", "/images/details/partners-r5-2.jpg",
    "/dey/images/partners-6m-1.png",
)


def fetch_snapshots(baseline, output, news_limit=0):
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "raw/targeted"
    raw.mkdir(parents=True, exist_ok=True)
    inventory_path = output / "targeted_inventory.json"
    inventory = (
        json.loads(inventory_path.read_text(encoding="utf8"))
        if inventory_path.exists() else {}
    )
    records = _read_jsonl(baseline / "crawl_records.jsonl")
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    def fetch(path, reuse=True):
        previous = inventory.get(path)
        if reuse and previous and previous.get("path") and (output / previous["path"]).is_file():
            return previous
        entry = {"url": ORIGIN + path}
        for attempt in range(1, 4):
            time.sleep(0.6 * attempt)
            entry.update(attempts=attempt, fetched_at=datetime.now(timezone.utc).isoformat())
            try:
                response = session.get(ORIGIN + path, timeout=(8, 15), allow_redirects=False)
            except requests.RequestException as exc:
                entry.update(status=None, error=str(exc))
                continue
            entry.pop("error", None)
            entry.update(status=response.status_code, type=response.headers.get("Content-Type"))
            if response.status_code == 200:
                digest = hashlib.sha256(response.content).hexdigest()[:16]
                suffix = Path(urlparse(path).path).suffix
                saved = raw / f"{digest}{suffix}"
                saved.write_bytes(response.content)
                entry.update(path=saved.relative_to(output).as_posix(), content_hash=digest)
            if response.status_code < 500 and response.status_code != 429:
                break
        inventory[path] = entry
        write_json(inventory_path, inventory)
        return entry

    policy = fetch("/robots.txt", reuse=False)
    if policy.get("status") not in (200, 404, 410):
        raise RuntimeError("Official robots policy unavailable")
    robot = RobotFileParser()
    if policy["status"] == 200:
        robot.parse((output / policy["path"]).read_text(encoding="utf8", errors="replace").splitlines())
    else:
        robot.parse([])

    def permitted_fetch(path, reuse=True):
        if robot.can_fetch(USER_AGENT, ORIGIN + path):
            return fetch(path, reuse=reuse)
        entry = {"url": ORIGIN + path, "extraction": "robots_disallowed"}
        inventory[path] = entry
        write_json(inventory_path, inventory)
        return entry

    paths = set(TARGETS)
    for _, url in official_pdfs(records):
        parsed = urlparse(url)
        if parsed.hostname == "www.nti.sci.eg":
            paths.add(parsed.path + (f"?{parsed.query}" if parsed.query else ""))
    for path in sorted(paths):
        permitted_fetch(path)
    if not news_limit:
        return
    archive = permitted_fetch("/news.php", reuse=False)
    if not archive.get("path"):
        return
    urls = _news_urls((output / archive["path"]).read_bytes(), archive["url"])
    def article_order(url):
        article_id = parse_qs(urlparse(url).query)["id"][0]
        return int(article_id) if article_id.isdigit() else -1

    missing = []
    for url in sorted(urls, key=article_order, reverse=True):
        parsed = urlparse(url)
        path = f"{parsed.path}?{parsed.query}"
        if not inventory.get(path, {}).get("path"):
            missing.append(path)
    for path in missing[:news_limit]:
        permitted_fetch(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch targeted public NTI source snapshots")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--news-limit", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.news_limit <= 30:
        parser.error("--news-limit must be between 0 and 30")
    fetch_snapshots(args.baseline, args.output, args.news_limit)
