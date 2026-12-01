"""
NTI Full-Site Scraper → Markdown (one file per initiative + one for NTI overview).

No browser/Playwright needed — all course details are static HTML fragments
loaded via jQuery .load(), so plain HTTP requests + BeautifulSoup are enough.

Setup:
    pip install requests beautifulsoup4 markdownify

Usage:
    python -m pipelines.data.scraper                    # scrape everything
    python -m pipelines.data.scraper --only hireready   # scrape one initiative
    python -m pipelines.data.scraper --list             # list available initiative keys

Output:
    data/raw/nti_overview.md
    data/raw/hireready.md
    data/raw/upskilling.md
    data/raw/creativa.md
    data/raw/career_launch.md
    data/raw/specialized_courses.md
    data/raw/international_academies.md
    data/raw/eta.md
    data/raw/summer_training.md
    data/raw/wazeefa_tech.md

Adding a new initiative = add one entry to INITIATIVES below.
"""

import argparse
import hashlib
import re
import time
from datetime import date
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as md

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SITE = "https://www.nti.sci.eg"
DEY = f"{SITE}/dey"
ETA = f"{SITE}/eta"
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
DELAY = 0.5  # polite delay between requests (seconds)

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "NTI-Chatbot-Scraper/1.0 (graduation-project)",
})

# ---------------------------------------------------------------------------
# 9 Capacity-Building initiatives  +  NTI overview
#
# type:
#   "static"       – single HTML page, convert to markdown
#   "static+cats"  – main HTML page  +  category index → course pages → module details
#   "nti_overview"  – combine About NTI + Objectives
# ---------------------------------------------------------------------------
INITIATIVES = {
    "nti_overview": {
        "name": "NTI – National Telecommunication Institute",
        "type": "nti_overview",
        "pages": [
            f"{SITE}/about_nti.html",
            f"{SITE}/nti_objectives.html",
            f"{SITE}/nti_sites.html",
        ],
        "language": "en",
    },
    "hireready": {
        "name": "Digital Egypt Youth (DEY) – HireReady",
        "type": "static+cats",
        "main_url": f"{DEY}/HireReady.html",
        "cat_index_url": f"{DEY}/cat4m.php",
        "courses_pattern": f"{DEY}/courses4m.php?catID={{catID}}",
        "module_base": f"{DEY}/pages/modules/",
        "shared_modules": ["careerDev4m.html"],   # appended once to every track
        "cat_param": "catID",
        "language": "en",
    },
    "upskilling": {
        "name": "Digital Egypt Youth (DEY) – Upskilling Programs",
        "type": "static+cats",
        "main_url": f"{DEY}/specialized_programs.html",
        "cat_index_url": f"{DEY}/catev.php",
        "courses_pattern": f"{DEY}/coursesev.php?catID={{catID}}",
        "module_base": f"{DEY}/pages/modules/",
        "shared_modules": [],
        "cat_param": "catID",
        "language": "en",
    },
    "creativa": {
        "name": "Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
        "type": "static+cats",
        "main_url": f"{DEY}/creativa.html",
        # Creativa has two category systems — by specialty and by location.
        # We scrape both.
        "cat_index_url": f"{DEY}/catcr.php",
        "courses_pattern": f"{DEY}/coursescr.php?catID={{catID}}",
        "module_base": f"{DEY}/pages/modules/",
        "shared_modules": [],
        "cat_param": "catID",
        # Second axis: by Creativa hub location
        "extra_cat_index_url": f"{DEY}/catcrloc.php",
        "extra_courses_pattern": f"{DEY}/coursescrloc.php?centerID={{catID}}",
        "extra_cat_param": "centerID",
        "language": "en",
    },
    "career_launch": {
        "name": "Digital Egypt Youth (DEY) – CIT Career Launch",
        "type": "static+cats",
        "main_url": f"{DEY}/CareerLaunch.html",
        "cat_index_url": f"{DEY}/cat6m.php",
        "courses_pattern": f"{DEY}/courses6m.php?catID={{catID}}",
        "module_base": f"{DEY}/pages/modules/",
        "shared_modules": [],
        "cat_param": "catID",
        "language": "en",
    },
    "specialized_courses": {
        "name": "NTI Specialized Courses",
        "type": "static",
        "main_url": f"{SITE}/specialized_courses.html",
        "language": "en",
    },
    "erp_courses": {
        "name": "NTI ERP Courses",
        "type": "static+cats",
        "main_url": f"{SITE}/erp/",
        "cat_index_url": None,
        "direct_courses_url": f"{SITE}/erp/courses.php?catID=701",
        "module_base": f"{SITE}/erp/pages/modules/",
        "shared_modules": [],
        "cat_param": "catID",
        "language": "en",
    },
    "international_academies": {
        "name": "NTI International Academies",
        "type": "static",
        "main_url": f"{SITE}/vendor_academies.html",
        "language": "en",
    },
    "eta": {
        "name": "NTI–Huawei Egyptian Talents Academy (ETA)",
        "type": "static+cats",
        "main_url": f"{ETA}/",
        "cat_index_url": None,  # single cat page, not an index
        "direct_courses_url": f"{ETA}/courses.php?catID=601",
        "module_base": f"{ETA}/pages/modules/",
        "shared_modules": [],
        "cat_param": "catID",
        # Also by location
        "extra_cat_index_url": f"{ETA}/cathuloc.php",
        "extra_courses_pattern": f"{ETA}/courseshuloc.php?centerID={{catID}}",
        "extra_cat_param": "centerID",
        "language": "en",
    },
    "summer_training": {
        "name": "NTI Summer Training / Internship Program",
        "type": "static+cats",
        "main_url": f"{SITE}/summertraining",
        "cat_index_url": f"{SITE}/summertraining/summermodules.php",
        "courses_pattern": f"{SITE}/summertraining/modulesSumm.php?catID={{catID}}",
        "module_base": f"{SITE}/summertraining/modules/",
        "shared_modules": [],
        "cat_param": "catID",
        "language": "en",
    },
    "wazeefa_tech": {
        "name": "Wazeefa-Tech Initiative",
        "type": "static",
        "main_url": f"{SITE}/wazeefa.html",
        "language": "en",
    },
    "postgraduate_diploma": {
        "name": "NTI Postgraduate Diploma",
        "type": "static",
        "main_url": f"{SITE}/dip/",
        "detail_pages": ["dipEng.html", "dipPro.html", "help.php"],
        "language": "en",
    },
    "progig": {
        "name": "NTI ProGIG Laptop Initiative",
        "type": "static",
        "main_url": f"{SITE}/ProGIG/",
        "language": "ar",
    },
    "ccie_mobile_lab": {
        "name": "NTI CCIE Mobile Lab",
        "type": "static",
        "main_url": f"{SITE}/ccie/",
        "content_selector": ".container.mb-5",
        "language": "en",
    },
    "scientific_departments": {
        "name": "NTI Scientific Departments",
        "type": "static",
        "main_url": f"{SITE}/scientific_departments.html",
        "language": "en",
    },
    "scientific_labs": {
        "name": "NTI Scientific Labs",
        "type": "static",
        "main_url": f"{SITE}/labs.html",
        "language": "en",
    },
    "consultation": {
        "name": "NTI Consultation",
        "type": "static",
        "main_url": f"{SITE}/consultation.html",
        "language": "en",
    },
    "publications": {
        "name": "NTI Publications",
        "type": "static",
        "main_url": f"{SITE}/puplication.html",
        "language": "en",
    },
    "dey_account_help": {
        "name": "DEY Account Help",
        "type": "static",
        "main_url": f"{SITE}/dey/help.html",
        "language": "en",
    },
    "eta_account_help": {
        "name": "ETA Account Help",
        "type": "static",
        "main_url": f"{ETA}/help.html",
        "language": "en",
    },
    "erp_account_help": {
        "name": "ERP Account Help",
        "type": "static",
        "main_url": f"{SITE}/erp/help.html",
        "language": "en",
    },
    "summer_account_help": {
        "name": "Summer Training Account Help",
        "type": "static",
        "main_url": f"{SITE}/summertraining/help.html",
        "language": "en",
    },
    "contact_us": {
        "name": "NTI Contact and Locations",
        "type": "static",
        "main_url": f"{SITE}/contact_us.html",
        "language": "en",
    },
    "pcb_fabrication": {
        "name": "NTI PCB Fabrication",
        "type": "static",
        "main_url": f"{SITE}/pcbfab/",
    },
    "isdt": {
        "name": "NTI ISDT",
        "type": "static",
        "main_url": f"{SITE}/isdt.html",
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def fetch(url: str) -> str:
    """GET a URL and return the response text. Raises on HTTP error."""
    time.sleep(DELAY)
    r = SESSION.get(url, timeout=30)
    r.raise_for_status()
    return r.text


def html_to_md(html: str, base_url: str = "") -> str:
    """Convert an HTML string to clean Markdown."""
    soup = BeautifulSoup(html, "html.parser")
    # Remove non-content elements
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header",
                     "svg", "link", "meta"]):
        tag.decompose()
    # Remove navigation/chrome divs
    for div in soup.find_all("div", id=lambda x: x and x in (
            "fixedMenuBlock", "header_file", "footer_file",
            "ActiveUserBlock", "popover-filter")):
        div.decompose()
    for div in soup.find_all("div", class_=lambda c: c and "fixedMenu" in str(c)):
        div.decompose()
    # Remove images (they carry no text for RAG)
    for img in soup.find_all("img"):
        img.decompose()
    # Convert
    target = soup.body or soup
    text = md(str(target), heading_style="ATX")
    # Clean up whitespace
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def page_to_md(url: str) -> str:
    """Fetch a page and convert it to Markdown."""
    return html_to_md(fetch(url), base_url=url)


# ---------------------------------------------------------------------------
# Category / course / module scraping
# ---------------------------------------------------------------------------
def parse_cat_links(html: str, param: str) -> list[tuple[str, str]]:
    """Extract (name, param_value) pairs from a category index page.

    E.g. <a href="courses4m.php?catID=301">Electronics and Embedded Systems</a>
    """
    soup = BeautifulSoup(html, "html.parser")
    results = []
    seen = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        m = re.search(rf"{param}=(\d+)", href)
        if m:
            val = m.group(1)
            if val not in seen:
                seen.add(val)
                name = re.sub(r"\s+", " ", a.get_text()).strip()
                if name and name.lower() not in ("back", "close"):
                    results.append((name, val))
    return results


def parse_course_tracks(html: str) -> list[tuple[str, str, bool]]:
    """From a courses page, extract (track_name, data_target, is_closed)."""
    soup = BeautifulSoup(html, "html.parser")
    tracks = []
    for a in soup.find_all("a", href=True):
        target = a.get("data-target")
        if not target or target == "0":
            continue
        raw_text = re.sub(r"\s+", " ", a.get_text()).strip()
        if not raw_text or raw_text.lower() in ("close", "apply", "back"):
            continue
        closed = bool(re.search(r"registration closed", raw_text, re.I))
        name = re.sub(r"\s*\(Registration closed.*?\)\s*$", "", raw_text, flags=re.I).strip()
        tracks.append((name, target, closed))
    return tracks


def fetch_module(base_url: str, target_id: str) -> str:
    """Fetch a module HTML fragment and convert to Markdown."""
    url = f"{base_url}{target_id}.html"
    try:
        html = fetch(url)
        return html_to_md(html)
    except requests.HTTPError as e:
        print(f"    ⚠ Could not fetch module {url}: {e}")
        return ""


def scrape_tracks_for_initiative(cfg: dict) -> str:
    """Scrape all categories → courses → module details for one initiative."""
    sections = []
    module_base = cfg["module_base"]
    shared = cfg.get("shared_modules", [])
    seen_modules: set[str] = set()

    # Shared module content (fetched once)
    shared_md_parts = []
    for sm in shared:
        url = f"{module_base}{sm}"
        try:
            shared_md_parts.append(html_to_md(fetch(url)))
        except Exception:
            pass

    def process_courses_page(courses_url: str, cat_name: str):
        """Process a single courses page (may contain multiple tracks)."""
        try:
            courses_html = fetch(courses_url)
        except requests.HTTPError as e:
            print(f"    ⚠ Could not fetch {courses_url}: {e}")
            return

        tracks = parse_course_tracks(courses_html)
        if not tracks:
            sections.append(f"*No tracks currently listed.*\n")
            return

        for track_name, target_id, closed in tracks:
            status = "🔴 Registration closed" if closed else "🟢 Open"
            sections.append(f"#### {track_name}\n\n- **Status:** {status}\n")

            if target_id not in seen_modules:
                seen_modules.add(target_id)
                mod_md = fetch_module(module_base, target_id)
                if mod_md:
                    sections.append(mod_md + "\n")
                if shared_md_parts:
                    sections.append("\n\n".join(shared_md_parts) + "\n")

    # --- Primary axis (by specialty/category) ---
    if cfg.get("cat_index_url"):
        cat_html = fetch(cfg["cat_index_url"])
        cats = parse_cat_links(cat_html, cfg["cat_param"])
        for cat_name, cat_val in cats:
            sections.append(f"### {cat_name}\n")
            courses_url = cfg["courses_pattern"].format(catID=cat_val)
            print(f"    Category: {cat_name} ({courses_url})")
            process_courses_page(courses_url, cat_name)

    elif cfg.get("direct_courses_url"):
        # ETA: single courses page, no category index
        sections.append("### Courses\n")
        print(f"    Direct courses: {cfg['direct_courses_url']}")
        process_courses_page(cfg["direct_courses_url"], "Courses")

    # --- Secondary axis (by location) ---
    if cfg.get("extra_cat_index_url"):
        extra_cat_html = fetch(cfg["extra_cat_index_url"])
        extra_cats = parse_cat_links(extra_cat_html, cfg["extra_cat_param"])
        sections.append("\n## By Location\n")
        for loc_name, loc_val in extra_cats:
            sections.append(f"### {loc_name}\n")
            courses_url = cfg["extra_courses_pattern"].format(catID=loc_val)
            print(f"    Location: {loc_name} ({courses_url})")
            try:
                courses_html = fetch(courses_url)
                tracks = parse_course_tracks(courses_html)
                for track_name, target_id, closed in tracks:
                    status = "🔴 Registration closed" if closed else "🟢 Open"
                    sections.append(f"#### {track_name}\n\n- **Status:** {status}\n")
                    # Only include module details if not already seen
                    if target_id not in seen_modules:
                        seen_modules.add(target_id)
                        mod_md = fetch_module(module_base, target_id)
                        if mod_md:
                            sections.append(mod_md + "\n")
                    else:
                        sections.append(f"*(See details above)*\n")
                if not tracks:
                    sections.append("*No tracks currently listed.*\n")
            except requests.HTTPError:
                sections.append("*Could not load courses for this location.*\n")

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Build output files
# ---------------------------------------------------------------------------
def build_nti_overview(cfg: dict) -> str:
    """Build the NTI overview file from multiple About pages."""
    parts = []
    for url in cfg["pages"]:
        print(f"  Fetching {url}")
        try:
            parts.append(page_to_md(url))
        except requests.HTTPError as e:
            print(f"    ⚠ Could not fetch {url}: {e}")
    return "\n\n---\n\n".join(parts)


def build_static(cfg: dict) -> str:
    """Build a file from a single static page."""
    print(f"  Fetching {cfg['main_url']}")
    return page_to_md(cfg["main_url"])


def build_static_cats(cfg: dict) -> str:
    """Build a file from a static main page + its category/course tree."""
    # 1. Main page content
    print(f"  Fetching main page: {cfg['main_url']}")
    main_md = page_to_md(cfg["main_url"])

    # 2. Tracks tree
    print(f"  Scraping tracks/courses...")
    tracks_md = scrape_tracks_for_initiative(cfg)

    body = f"{main_md}\n\n## Available Tracks & Courses\n\n{tracks_md}"
    return body


def build_file(key: str, cfg: dict) -> str:
    """Build the full Markdown file for one initiative."""
    init_type = cfg["type"]

    if init_type == "nti_overview":
        body_md = build_nti_overview(cfg)
    elif init_type == "static":
        body_md = build_static(cfg)
    elif init_type == "static+cats":
        body_md = build_static_cats(cfg)
    else:
        raise ValueError(f"Unknown initiative type: {init_type}")

    # Front-matter
    content_hash = hashlib.sha256(body_md.encode("utf-8")).hexdigest()[:16]
    source = cfg.get("main_url") or cfg["pages"][0]
    front = (
        "---\n"
        f"source_url: {source}\n"
        f"initiative: {cfg['name']}\n"
        f"language: {cfg['language']}\n"
        f"scraped_at: {date.today()}\n"
        f"content_hash: {content_hash}\n"
        "---\n\n"
        f"# {cfg['name']}\n\n"
    )
    return front + body_md


# ---------------------------------------------------------------------------
# Change detection
# ---------------------------------------------------------------------------
def old_hash(path: Path):
    if not path.exists():
        return None
    m = re.search(r"^content_hash: (\w+)$", path.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else None


def new_hash(text: str):
    m = re.search(r"^content_hash: (\w+)$", text, re.M)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="NTI website scraper for RAG chatbot")
    ap.add_argument("--only", help="Scrape only this initiative key")
    ap.add_argument("--list", action="store_true", help="List available keys")
    ap.add_argument("--force", action="store_true", help="Overwrite even if unchanged")
    ap.add_argument("--clean", action="store_true", help="Run the Markdown cleaner after scraping")
    args = ap.parse_args()

    if args.list:
        for key, cfg in INITIATIVES.items():
            print(f"  {key:25s}  {cfg['name']}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for key, cfg in INITIATIVES.items():
        if args.only and key != args.only:
            continue

        print(f"\n{'='*60}")
        print(f"Scraping: {cfg['name']}  [{key}]")
        print(f"{'='*60}")

        try:
            text = build_file(key, cfg)
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            continue

        path = OUT_DIR / f"{key}.md"
        if not args.force and old_hash(path) == new_hash(text):
            print(f"  ✓ Unchanged: {path}")
        else:
            path.write_text(text, encoding="utf-8")
            print(f"  ✓ UPDATED: {path}")

    print(f"\nDone! Files are in {OUT_DIR.resolve()}")

    if args.clean:
        from .cleaner import run_after_scrape
        run_after_scrape(raw_dir=OUT_DIR)


if __name__ == "__main__":
    main()
