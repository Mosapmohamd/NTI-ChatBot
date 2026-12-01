"""Crawl NTI initiative/category/track pages into an isolated V3 snapshot."""

import argparse
import hashlib
import json
import logging
import re
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlparse

import yaml
import requests
from bs4 import BeautifulSoup
from markdownify import markdownify

from .scraper import INITIATIVES


ROOT = Path(__file__).resolve().parents[2]
INITIATIVE_CONFIG = Path(__file__).with_name("initiatives.yaml")
SITE_HOST = "www.nti.sci.eg"
SCHEMA_VERSION = 3
LOG = logging.getLogger("nti_hierarchical_scraper")


def _sha(value, length=20):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _record_id(record_type, key):
    return "{}-{}".format(record_type, _sha("{}\0{}".format(record_type, key)))


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize_space(value):
    return re.sub(r"\s+", " ", value or "").strip()


def _is_site_url(url):
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and (
        parsed.hostname == "nti.sci.eg"
        or (parsed.hostname or "").endswith(".nti.sci.eg")
    )


def _resolve_url(base_url, href):
    href = (href or "").strip()
    if not href or href.lower().startswith(("javascript:", "data:")):
        return None
    if href.lower().startswith("mailto:"):
        destination, separator, query = href[7:].partition("?")
        destination = destination.rstrip(".,;:!?")
        return "mailto:" + destination + separator + query
    return urljoin(base_url, href)


def _safe_key(value):
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", str(value)).strip("-") or "page"


class CrawlRunner:
    def __init__(
        self,
        output_root,
        delay=0.5,
        session=None,
        initiatives=None,
        discovery_enabled=False,
        discovery_limit=300,
    ):
        self.output_root = Path(output_root).resolve()
        if self.output_root.exists():
            raise FileExistsError(
                "Output path already exists; choose a new crawl directory: {}".format(
                    self.output_root
                )
            )
        self.raw_pages = self.output_root / "raw" / "pages"
        self.raw_pages.mkdir(parents=True)
        self.delay = delay
        self.session = session or requests.Session()
        self.session.headers.update(
            {"User-Agent": "NTI-Chatbot-Research-Crawler/3.0"}
        )
        self.initiatives = initiatives or INITIATIVES
        self.defaults = yaml.safe_load(
            INITIATIVE_CONFIG.read_text(encoding="utf-8")
        ) or {}
        self.last_request = 0.0
        self.page_cache = {}
        self.pages = []
        self.records = []
        self.issues = []
        self.categories = []
        self.track_occurrences = {}
        self.scraped_at = _now()
        self.discovery_enabled = discovery_enabled
        self.discovery_limit = discovery_limit
        self.discovered_urls = []

    def _wait(self):
        remaining = self.delay - (time.monotonic() - self.last_request)
        if remaining > 0:
            time.sleep(remaining)

    def fetch(self, url, purpose, context=None):
        if not _is_site_url(url):
            raise ValueError("Refusing to fetch outside the NTI domain: {}".format(url))
        if url in self.page_cache:
            return self.page_cache[url]

        attempts = 0
        response = None
        error_text = None
        while attempts < 4:
            attempts += 1
            self._wait()
            self.last_request = time.monotonic()
            try:
                response = self.session.get(url, timeout=(15, 45))
                if response.status_code >= 500 and attempts < 4:
                    time.sleep(0.5 * attempts)
                    continue
                response.raise_for_status()
                break
            except requests.RequestException as error:
                error_text = "{}: {}".format(type(error).__name__, error)
                response = getattr(error, "response", None)
                if response is not None and response.status_code < 500 and response.status_code != 429:
                    break
                if attempts < 4:
                    time.sleep(0.5 * attempts)
            except Exception:
                raise

        if response is None or response.status_code >= 400:
            entry = {
                "url": url,
                "final_url": getattr(response, "url", url),
                "purpose": purpose,
                "context": context or {},
                "status_code": getattr(response, "status_code", None),
                "attempts": attempts,
                "error": error_text or "HTTP request failed",
                "fetched_at": _now(),
            }
            self.pages.append(entry)
            raise requests.HTTPError(entry["error"], response=response)

        body = response.content
        encoding = (
            BeautifulSoup(body, "html.parser").original_encoding
            or response.encoding
            or "utf-8"
        )
        html = body.decode(encoding, errors="replace")
        digest = hashlib.sha256(body).hexdigest()
        suffix = Path(urlparse(response.url).path).suffix.lower()
        if suffix not in (".html", ".htm", ".js", ".css", ".php"):
            suffix = ".html"
        relative_path = Path("raw") / "pages" / (digest[:24] + suffix)
        destination = self.output_root / relative_path
        if not destination.exists():
            destination.write_bytes(body)
        page = {
            "url": url,
            "final_url": response.url,
            "html": html,
            "encoding": encoding,
            "language": (
                re.search(
                    r"<html\b[^>]*\blang=[\"']([^\"']+)",
                    response.text[:4096],
                    re.I,
                ).group(1).split("-")[0].lower()
                if re.search(
                    r"<html\b[^>]*\blang=[\"']([^\"']+)",
                    response.text[:4096],
                    re.I,
                )
                else "en"
            ),
            "content_hash": digest[:16],
            "raw_html_path": relative_path.as_posix(),
            "status_code": response.status_code,
        }
        self.pages.append(
            {
                "url": url,
                "final_url": response.url,
                "purpose": purpose,
                "context": context or {},
                "status_code": response.status_code,
                "attempts": attempts,
                "content_hash": digest[:16],
                "encoding": encoding,
                "raw_html_path": relative_path.as_posix(),
                "fetched_at": _now(),
            }
        )
        self.page_cache[url] = page
        return page

    def note_issue(self, stage, url, context, error):
        issue = {
            "stage": stage,
            "url": url,
            "context": context or {},
            "error": "{}: {}".format(type(error).__name__, error),
            "recorded_at": _now(),
        }
        self.issues.append(issue)
        LOG.error("%s failed for %s (%s): %s", stage, url, context, error)

    @staticmethod
    def _page_soup(page):
        return BeautifulSoup(page["html"], "html.parser")

    @staticmethod
    def _content_root(soup):
        for selector in (
            ".emeTracks",
            ".diploma_content",
            ".eme",
            "main",
            "article:not(.regForm)",
        ):
            node = soup.select_one(selector)
            if node is not None:
                return node
        return soup.body or soup

    @staticmethod
    def _structured_links(root, source_url):
        links = []
        for anchor in root.find_all("a", href=True):
            href = anchor.get("href", "").strip()
            text = _normalize_space(anchor.get_text(" ", strip=True))
            target_id = anchor.get("data-target")
            lower_text = text.lower()
            if href.lower().startswith("javascript:"):
                kind = "javascript_action"
            elif href.lower().startswith("mailto:") or "contact" in lower_text:
                kind = "contact"
            elif re.search(r"\b(apply|register|registration)\b", lower_text):
                kind = "application"
            else:
                destination = _resolve_url(source_url, href)
                kind = (
                    "external_resource"
                    if destination
                    and urlparse(destination).hostname != urlparse(source_url).hostname
                    else "navigation"
                )
            links.append(
                {
                    "text": text or href,
                    "url": _resolve_url(source_url, href),
                    "href_original": href,
                    "type": kind,
                    "source_page_url": source_url,
                    **({"website_target_id": str(target_id)} if target_id else {}),
                }
            )
        for image in root.find_all("img", src=True):
            src = image.get("src", "").strip()
            links.append(
                {
                    "text": _normalize_space(image.get("alt", "")) or "image",
                    "url": _resolve_url(source_url, src),
                    "href_original": src,
                    "type": "image",
                    "source_page_url": source_url,
                }
            )
        for element in root.find_all(onclick=True):
            if element.name == "a":
                continue
            onclick = _normalize_space(element.get("onclick", ""))
            if not onclick:
                continue
            text = _normalize_space(element.get_text(" ", strip=True))
            if not text and element.name == "img":
                text = _normalize_space(element.get("alt", "")) or "image"
            target_id = element.get("data-target")
            links.append(
                {
                    "text": text or element.name,
                    "url": None,
                    "href_original": None,
                    "onclick_original": onclick,
                    "type": "javascript_action",
                    "source_page_url": source_url,
                    **(
                        {"website_target_id": str(target_id)}
                        if target_id
                        else {}
                    ),
                }
            )
        unique = []
        seen = set()
        for link in links:
            key = (
                link["text"],
                link["url"],
                link["href_original"],
                link["type"],
                link.get("website_target_id"),
                link.get("onclick_original"),
            )
            if key not in seen:
                unique.append(link)
                seen.add(key)
        return unique

    @staticmethod
    def _markdown(root, source_url):
        clone = BeautifulSoup(str(root), "html.parser")
        for tag in clone(["script", "style", "noscript", "svg"]):
            tag.decompose()
        for selector in (
            "#fixedMenuBlock",
            "#header_file",
            "#footer_file",
            "#ActiveUserBlock",
            "#popover-filter",
        ):
            for tag in clone.select(selector):
                tag.decompose()
        for anchor in clone.find_all("a", href=True):
            href = anchor.get("href", "")
            resolved = _resolve_url(source_url, href)
            if resolved:
                anchor["href"] = resolved
        for image in clone.find_all("img", src=True):
            resolved = _resolve_url(source_url, image.get("src", ""))
            if resolved:
                image["src"] = resolved
        result = markdownify(str(clone), heading_style="ATX")
        result = re.sub(r"[ \t]+\n", "\n", result)
        return re.sub(r"\n{3,}", "\n\n", result).strip()

    @staticmethod
    def _record_language(text):
        body = text.partition("\n\n")[2] or text
        body = re.sub(r"https?://[^\s)]+|mailto:[^\s)]+", "", body)
        arabic = sum(char.isalpha() and "\u0600" <= char <= "\u08ff" for char in body)
        latin = len(re.findall(r"[A-Za-z]", body))
        if not arabic:
            return "en"
        return "mixed" if latin >= 5 else "ar"

    def _add_record(
        self,
        *,
        key,
        record_type,
        section_type,
        title,
        text,
        initiative_id,
        initiative,
        initiative_url,
        page,
        parent_id=None,
        category_id=None,
        category=None,
        category_type=None,
        category_url=None,
        track_id=None,
        track_name=None,
        track_code=None,
        website_target_id=None,
        recommendation_url=None,
        apply_url=None,
        registration_status=None,
        heading_path=None,
        links=None,
        metadata=None,
    ):
        record = {
            "id": _record_id(record_type, key),
            "doc_id": _safe_key(initiative_id),
            "parent_id": parent_id,
            "initiative_id": initiative_id,
            "initiative": initiative,
            "category_id": category_id,
            "category": category,
            "category_type": category_type,
            "track_id": track_id,
            "track_name": track_name,
            "track_code": track_code,
            "website_target_id": website_target_id,
            "record_type": record_type,
            "section_type": section_type,
            "title": title,
            "text": text,
            "initiative_url": initiative_url,
            "category_url": category_url,
            "source_page_url": page["final_url"],
            "source_url": page["final_url"],
            "recommendation_url": recommendation_url,
            "apply_url": apply_url,
            "registration_status": registration_status,
            "heading_path": heading_path or [initiative, title],
            "links": links or [],
            "metadata": metadata or {},
            "language": self._record_language(text),
            "scraped_at": self.scraped_at,
            "schema_version": SCHEMA_VERSION,
            "content_hash": page["content_hash"],
            "section_hash": None,
            "raw_html_path": page["raw_html_path"],
        }
        if record["id"] in {item["id"] for item in self.records}:
            raise ValueError("Duplicate stable record id: {}".format(record["id"]))
        self.records.append(record)
        return record

    @staticmethod
    def _modal_title(modal):
        for selector in (".modal-title", "h1", "h2", "h3", "h4", "h5", "h6"):
            node = modal.select_one(selector)
            if node:
                title = _normalize_space(node.get_text(" ", strip=True))
                if title.lower() != "close":
                    return title
        return "Additional information"

    def _add_initiative_records(
        self, key, cfg, initiative_id, page_url, page, initiative_record_id=None
    ):
        soup = self._page_soup(page)
        root = soup.select_one(cfg["content_selector"]) if cfg.get("content_selector") else None
        if root is None:
            root = self._content_root(soup)
        initiative_name = cfg["name"]
        defaults = {
            name: value
            for name, value in self.defaults.get(key, {}).items()
            if name != "initiative_id" and not name.startswith("_")
        }

        modal_records = []
        for modal in soup.select(".modal-content"):
            title = self._modal_title(modal)
            modal_soup = BeautifulSoup(str(modal), "html.parser")
            for element in modal_soup.select(".modal-header, .close, button"):
                element.decompose()
            meaningful_text = _normalize_space(modal_soup.get_text(" ", strip=True))
            meaningful_images = modal_soup.find_all("img")
            if not meaningful_text and not modal_soup.find("a", href=True) and not meaningful_images:
                continue
            markdown = self._markdown(modal_soup, page_url)
            if not markdown and not meaningful_images:
                continue
            modal_wrapper = modal.find_parent(class_="modal")
            modal_id = modal_wrapper.get("id") if modal_wrapper else None
            modal_records.append((title, modal_soup, markdown, modal_id))
        academy_records = []
        for index, section in enumerate(root.select(".myacademy")):
            section_soup = BeautifulSoup(str(section), "html.parser")
            markdown = self._markdown(section_soup, page_url)
            plain_text = _normalize_space(section.get_text(" ", strip=True))
            if not markdown or not plain_text:
                continue
            title = re.split(r"(?<=[.!?])\s+", plain_text, maxsplit=1)[0]
            if len(title) > 160:
                title = title[:157].rstrip() + "..."
            academy_records.append(
                (index, section.get("id"), title, section_soup, markdown)
            )
        root_clone = BeautifulSoup(str(root), "html.parser")
        for modal in root_clone.select(".modal-content, .modal"):
            modal.decompose()
        for section in root_clone.select(".myacademy, .mobile_academies"):
            section.decompose()
        content = self._markdown(root_clone, page_url)
        record = self._add_record(
            key="{}|initiative|{}".format(initiative_id, page_url),
            record_type="initiative",
            section_type="overview",
            title=initiative_name,
            text="{} > {}\n\n{}".format(initiative_name, initiative_name, content),
            initiative_id=initiative_id,
            initiative=initiative_name,
            initiative_url=cfg.get("main_url") or cfg.get("pages", [page_url])[0],
            page=page,
            recommendation_url=page["final_url"],
            heading_path=[initiative_name],
            links=self._structured_links(root, page_url),
            metadata=deepcopy(defaults),
        )
        for index, section_id, title, section_soup, markdown in academy_records:
            self._add_record(
                key="{}|academy|{}|{}".format(
                    initiative_id, page_url, section_id or index
                ),
                record_type="initiative_section",
                section_type="info",
                title=title,
                text="{} > {}\n\n{}".format(initiative_name, title, markdown),
                initiative_id=initiative_id,
                initiative=initiative_name,
                initiative_url=record["initiative_url"],
                page=page,
                parent_id=record["id"],
                recommendation_url=page["final_url"],
                heading_path=[initiative_name, title],
                links=self._structured_links(section_soup, page_url),
                metadata={
                    **deepcopy(defaults),
                    **({"page_section_id": section_id} if section_id else {}),
                },
            )
        for index, (title, modal_soup, markdown, modal_id) in enumerate(modal_records):
            modal_text = _normalize_space(modal_soup.get_text(" ", strip=True))
            content_kind = (
                "image_only"
                if re.search(r"industry partners|partners", title, re.I)
                and modal_soup.find("img")
                and not modal_text
                else "mixed"
                if modal_soup.find("img") and modal_text
                else "text"
            )
            is_faq = bool(re.search(r"\bfaq\b|frequently asked", title, re.I))
            section_type = (
                "faq"
                if is_faq
                else "terms"
                if re.search(r"term|condition|regulation", title, re.I)
                else "info"
            )
            self._add_record(
                key="{}|modal|{}|{}".format(initiative_id, page_url, f"{modal_id or ''}|{_safe_key(title)}"),
                record_type="faq" if is_faq else "initiative_section",
                section_type=section_type,
                title=title,
                text="{} > {}\n\n{}".format(initiative_name, title, markdown),
                initiative_id=initiative_id,
                initiative=initiative_name,
                initiative_url=record["initiative_url"],
                page=page,
                parent_id=record["id"],
                recommendation_url=page["final_url"],
                heading_path=[initiative_name, title],
                links=self._structured_links(modal_soup, page_url),
                metadata={
                    **deepcopy(defaults),
                    "content_kind": content_kind,
                    "modal_index": index,
                    "modal_id": modal_id,
                },
            )
        return record, soup, defaults

    @staticmethod
    def _navigation_candidates(soup, base_url):
        candidates = []
        roots = soup.select(".eme, .diploma_content, main, article")
        for root in roots or [soup]:
            for anchor in root.find_all("a", href=True):
                href = anchor.get("href", "").strip()
                text = _normalize_space(anchor.get_text(" ", strip=True))
                if not href or href.lower().startswith("javascript:"):
                    continue
                if re.search(r"track|course|categor|module|detail", text, re.I):
                    target = _resolve_url(base_url, href)
                    if target and _is_site_url(target):
                        candidates.append(target)
        return list(dict.fromkeys(candidates))

    def _detail_page_candidates(self, soup, base_url):
        root = self._content_root(soup)
        candidates = []
        for anchor in root.find_all("a", href=True):
            href = anchor.get("href", "").strip()
            text = _normalize_space(anchor.get_text(" ", strip=True))
            target = _resolve_url(base_url, href)
            if not target or not _is_site_url(target):
                continue
            parsed = urlparse(target)
            if parsed.path == urlparse(base_url).path:
                continue
            if Path(parsed.path).suffix.lower() in (
                ".pdf",
                ".jpg",
                ".jpeg",
                ".png",
                ".gif",
                ".svg",
                ".zip",
            ):
                continue
            if re.search(
                r"more info|learn more|course details|program details|track details",
                text,
                re.I,
            ):
                candidates.append(
                    {
                        "url": target,
                        "title": text,
                        "href_original": href,
                    }
                )
        return list(
            {
                item["url"]: item
                for item in candidates
            }.values()
        )

    def _scrape_initiative_details(
        self, initiative_id, initiative_name, initiative_url, page_url, soup, parent, detail_pages=()
    ):
        candidates = {item["url"]: item for item in self._detail_page_candidates(soup, page_url)}
        for href in detail_pages:
            target = urljoin(page_url, href)
            candidates.setdefault(target, {"url": target, "title": href, "href_original": href})
        for item in candidates.values():
            context = {
                "initiative_id": initiative_id,
                "detail_link_text": item["title"],
                "parent_page_url": page_url,
            }
            try:
                page = self.fetch(item["url"], "initiative_detail", context)
            except Exception as error:
                self.note_issue("initiative_detail", item["url"], context, error)
                continue
            detail_soup = self._page_soup(page)
            root = self._content_root(detail_soup)
            heading = root.find(["h1", "h2", "h3"])
            title = (
                _normalize_space(heading.get_text(" ", strip=True))
                if heading
                else item["title"]
            )
            markdown = self._markdown(root, page["final_url"])
            self._add_record(
                key="{}|detail|{}".format(initiative_id, page["final_url"]),
                record_type="initiative_section",
                section_type="info",
                title=title,
                text="{} > {}\n\n{}".format(initiative_name, title, markdown),
                initiative_id=initiative_id,
                initiative=initiative_name,
                initiative_url=initiative_url,
                page=page,
                parent_id=parent["id"],
                recommendation_url=page["final_url"],
                heading_path=[initiative_name, title],
                links=self._structured_links(root, page["final_url"]),
                metadata={
                    "discovered_from": page_url,
                    "source_link_text": item["title"],
                    "source_href_original": item["href_original"],
                },
            )

    @staticmethod
    def _category_links(soup, index_url):
        entries = []
        seen = set()
        for anchor in soup.find_all("a", href=True):
            href = anchor.get("href", "").strip()
            resolved = _resolve_url(index_url, href)
            if not resolved or not _is_site_url(resolved):
                continue
            parsed = urlparse(resolved)
            query = parse_qs(parsed.query)
            identifier = next(
                (
                    values[0]
                    for name, values in query.items()
                    if name.lower() in ("catid", "centerid") and values
                ),
                None,
            )
            if not identifier:
                continue
            name = _normalize_space(anchor.get_text(" ", strip=True))
            if not name or name.lower() in ("back", "close"):
                continue
            param = next(
                name for name in query if name.lower() in ("catid", "centerid")
            )
            identity = (param.lower(), identifier, resolved)
            if identity in seen:
                continue
            seen.add(identity)
            entries.append(
                {
                    "name": name,
                    "id": identifier,
                    "param": param,
                    "url": resolved,
                    "category_type": (
                        "location" if param.lower() == "centerid" else "category"
                    ),
                }
            )
        return entries

    @staticmethod
    def _listing_category(soup, listing_url, axis="category"):
        heading = soup.select_one(".emeTracks h4")
        name = _normalize_space(heading.get_text(" ", strip=True)) if heading else ""
        name = re.sub(r"^Category:\s*", "", name, flags=re.I)
        if not name:
            heading = soup.select_one(".emeTracks h1")
            name = _normalize_space(heading.get_text(" ", strip=True)) if heading else ""
        query = parse_qs(urlparse(listing_url).query)
        category_id = next(
            (
                values[0]
                for param, values in query.items()
                if param.lower() in ("catid", "centerid") and values
            ),
            None,
        )
        return name or "Unlabeled listing", category_id, axis

    @staticmethod
    def _track_cards(soup):
        cards = []
        for anchor in soup.select("div.courseLinks a[data-target]"):
            target = _normalize_space(anchor.get("data-target"))
            if not target or target == "0":
                continue
            name_node = anchor.select_one("div")
            name = _normalize_space(
                name_node.get_text(" ", strip=True)
                if name_node
                else anchor.get_text(" ", strip=True)
            )
            status_text = _normalize_space(
                " ".join(node.get_text(" ", strip=True) for node in anchor.select(".closed, .open"))
            )
            lower_status = status_text.lower()
            status = (
                "closed"
                if "closed" in lower_status
                else "open"
                if re.search(r"\bopen\b", lower_status)
                else "unknown"
            )
            cards.append(
                {
                    "name": name,
                    "target_id": target,
                    "registration_status": status,
                    "status_text": status_text,
                    "href_original": anchor.get("href", ""),
                }
            )
        return cards

    def _popup_template(self, soup, listing_url, cfg):
        for script_tag in soup.find_all("script", src=True):
            script_url = _resolve_url(listing_url, script_tag.get("src", ""))
            if not script_url or not _is_site_url(script_url):
                continue
            if not re.search(r"popup|course|module", urlparse(script_url).path, re.I):
                continue
            try:
                script_page = self.fetch(
                    script_url, "popup_script", {"listing_url": listing_url}
                )
            except Exception as error:
                self.note_issue(
                    "popup_script", script_url, {"listing_url": listing_url}, error
                )
                continue
            match = re.search(
                r"""['"]([^'"]*pages/modules/)['"]\s*\+\s*[^;]*?getAttribute\(\s*['"]data-target['"]\s*\)\s*\+\s*['"]([^'"]*)['"]""",
                script_page["html"],
                re.I | re.S,
            )
            if match:
                return match.group(1), match.group(2), script_url
        module_base = cfg.get("module_base")
        if module_base:
            return module_base, ".html", "configured_fallback"
        raise ValueError("No popup fragment URL template discovered in listing page")

    def _popup_url(self, listing_url, template, target_id):
        prefix, suffix, _ = template
        url = urljoin(listing_url, "{}{}{}".format(prefix, target_id, suffix))
        parsed = urlparse(url)
        if parsed.query:
            url = parsed._replace(query="").geturl()
        if not _is_site_url(url):
            raise ValueError("Popup fragment URL resolved outside NTI: {}".format(url))
        return url

    @staticmethod
    def _apply_url(soup, listing_url):
        for anchor in soup.select("#popover-menu a[href]"):
            text = _normalize_space(anchor.get_text(" ", strip=True))
            if re.search(r"\bapply\b|register", text, re.I):
                return _resolve_url(listing_url, anchor.get("href"))
        for anchor in soup.find_all("a", href=True):
            text = _normalize_space(anchor.get_text(" ", strip=True))
            if re.search(r"\bapply\b|register", text, re.I):
                return _resolve_url(listing_url, anchor.get("href"))
        return None

    @staticmethod
    def _duration_facts(text):
        units = {
            "hours": r"hours?|hrs?|ساعة|ساعات",
            "days": r"days?|يوم|أيام",
            "weeks": r"weeks?|أسبوع|أسابيع",
            "months": r"months?|شهر|أشهر|شهور",
        }
        unit_pattern = "|".join(
            f"(?P<{name}>{pattern})" for name, pattern in units.items()
        )
        pattern = re.compile(
            rf"(?<![\w.,٫])(?P<value>\d+(?:[.٫]\d+)?)\s*(?:{unit_pattern})(?!\w)",
            re.I,
        )
        mentions = []
        stack = []
        previous_heading = ""
        for line_number, line in enumerate(text.splitlines(), 1):
            heading = re.match(r"^(#{1,6})\s+", line)
            if heading:
                level = len(heading[1])
                while stack and stack[-1][0] >= level:
                    stack.pop()
            if not heading and not re.match(
                r"^\s*(?:\*\*)?(?:(?:total|module|technical module|business skills)\s+)?(?:duration|المدة)\b", line, re.I
            ):
                continue
            for match in pattern.finditer(line):
                value = float(match["value"].replace("٫", "."))
                label = _normalize_space(
                    line[heading.end() if heading else 0:match.start()].strip("* :-(")
                )
                kind = "other"
                for candidate, marker in (
                    ("total", r"\btotal\b|إجمالي|^module name:"),
                    ("career_development", r"career development|shared module"),
                    ("business_skills", r"business skills?"),
                    ("soft_skills", r"soft skills?|professional skills?|career success"),
                    ("english", r"\benglish\b"),
                    ("on_job_training", r"on[- ](?:the[- ])?job"),
                    ("technical", r"technical|تقني"),
                ):
                    if re.search(marker, label, re.I):
                        kind = candidate
                        break
                if kind == "other":
                    if re.fullmatch(r"(?:total |module )duration", label, re.I):
                        kind = "total"
                    elif re.fullmatch(r"duration", label, re.I) and re.search(
                        r"business skills?", previous_heading, re.I
                    ):
                        kind = "business_skills"
                    elif heading and level == 1:
                        kind = "total"
                mention = {
                    "label": label,
                    "value": value,
                    "unit": match.lastgroup,
                    "kind": kind,
                    "evidence": line.strip(),
                    "line": line_number,
                    "number_span": list(match.span("value")),
                    "preceding_heading": previous_heading,
                }
                if match.lastgroup == "hours":
                    mention["hours"] = value
                if heading and kind != "total":
                    if any(parent["unit"] == match.lastgroup for _, parent in stack):
                        mention["nested"] = True
                    stack.append((level, mention))
                mentions.append(mention)
            if heading:
                previous_heading = line[heading.end():]
        if not mentions:
            return {}
        facts = {"duration_mentions": mentions}
        components = {}
        totals = set()
        hour_mentions = [
            m for m in mentions if m["unit"] == "hours"
            and m["value"] > 0 and not m.get("nested")
        ]
        explicit = {m["value"] for m in hour_mentions if m["kind"] == "total"}
        parts = [m for m in hour_mentions if m["kind"] != "total"]
        if len(explicit) == 1:
            excess = sum(m["value"] for m in parts) - next(iter(explicit))
            titles = [
                set(re.findall(r"\w+", m["label"].casefold()))
                for m in hour_mentions if m["kind"] == "total"
                and m["label"].casefold().startswith("module name:")
            ]
            repeated = [
                m for m in parts if m["kind"] == "other"
                and re.fullmatch(r"duration", m["label"], re.I)
                and len(words := set(re.findall(r"\w+", m["preceding_heading"].casefold()))) >= 2
                and any(words <= title for title in titles)
                and m["value"] == excess
                and sum(p["kind"] == "technical" and p["value"] == m["value"]
                        and p["line"] < m["line"] for p in parts) == 1
            ]
            if len(repeated) == 1:
                repeated[0]["aggregation"] = "repeated_component"
        for unit in ("days", "weeks", "months"):
            values = {m["value"] for m in mentions if m["unit"] == unit
                      and m["kind"] == "total" and m["value"] > 0}
            if len(values) == 1:
                facts[f"duration_{unit}"] = next(iter(values))
        for mention in mentions:
            if mention["unit"] != "hours" or mention["value"] <= 0:
                continue
            kind = mention["kind"]
            if kind == "total":
                totals.add(mention["value"])
            elif not mention.get("nested") and not mention.get("aggregation"):
                components[kind] = components.get(kind, 0) + mention["value"]
        for kind, value in components.items():
            if kind != "other":
                facts[f"{kind}_hours"] = value
        component_sum = sum(components.values())
        if len(totals) > 1 or (totals and component_sum > max(totals)):
            facts["duration_conflict"] = True
        elif totals or component_sum:
            facts["duration_hours"] = facts["total_hours"] = (
                next(iter(totals)) if totals else component_sum
            )
        return facts

    @staticmethod
    def _track_facts(soup, rendered_text, defaults):
        metadata = deepcopy(defaults)
        metadata.update(CrawlRunner._duration_facts(rendered_text))

        for heading in soup.find_all(re.compile(r"^h[1-6]$")):
            label = _normalize_space(heading.get_text(" ", strip=True)).lower()
            if not re.search(r"prerequisite|job profile|certification|target audience", label):
                continue
            items = []
            for sibling in heading.find_all_next():
                if sibling.name and re.fullmatch(r"h[1-6]", sibling.name):
                    break
                if sibling.name == "li":
                    value = _normalize_space(sibling.get_text(" ", strip=True))
                    if value and value not in items:
                        items.append(value)
            if items:
                key = (
                    "prerequisites"
                    if "prerequisite" in label
                    else "job_profiles"
                    if "job profile" in label
                    else "certifications"
                    if "certification" in label
                    else "target_audience"
                )
                metadata[key] = items
        return metadata

    def _add_index_record(self, initiative_id, initiative_name, initiative_url, index_url, page, parent_id, defaults):
        soup = self._page_soup(page)
        root = self._content_root(soup)
        title_node = next(
            (
                heading
                for heading in root.find_all(["h1", "h2", "h3"])
                if _normalize_space(heading.get_text(" ", strip=True))
                and not re.fullmatch(
                    r"loading(?:\s*\.{1,3})?|categories",
                    _normalize_space(heading.get_text(" ", strip=True)),
                    re.I,
                )
            ),
            None,
        )
        title = _normalize_space(title_node.get_text(" ", strip=True)) if title_node else "Category index"
        text = self._markdown(root, index_url)
        return self._add_record(
            key="{}|category-index|{}".format(initiative_id, index_url),
            record_type="category",
            section_type="category_index",
            title=title,
            text="{} > {}\n\n{}".format(initiative_name, title, text),
            initiative_id=initiative_id,
            initiative=initiative_name,
            initiative_url=initiative_url,
            page=page,
            parent_id=parent_id,
            recommendation_url=index_url,
            heading_path=[initiative_name, title],
            links=self._structured_links(root, index_url),
            metadata=deepcopy(defaults),
        )

    def _scrape_listing(
        self,
        *,
        initiative_key,
        cfg,
        initiative_id,
        initiative_name,
        initiative_url,
        defaults,
        listing,
        index_record_id,
        axis="category",
    ):
        url = listing["url"]
        context = {
            "initiative_id": initiative_id,
            "category_id": listing.get("id"),
            "category": listing.get("name"),
        }
        try:
            page = self.fetch(url, "category_listing", context)
        except Exception as error:
            self.note_issue("category_listing", url, context, error)
            return
        soup = self._page_soup(page)
        name, category_id, category_type = self._listing_category(soup, url, axis)
        if listing.get("name") and name in ("Unlabeled listing", "Courses"):
            name = listing["name"]
        category_id = category_id or listing.get("id")
        category_type = listing.get("category_type") or category_type
        root = self._content_root(soup)
        category_md = self._markdown(root, url)
        category_record = self._add_record(
            key="{}|category|{}|{}".format(initiative_id, category_id, url),
            record_type="category",
            section_type="category",
            title=name,
            text="{} > {}\n\n{}".format(initiative_name, name, category_md),
            initiative_id=initiative_id,
            initiative=initiative_name,
            initiative_url=initiative_url,
            page=page,
            parent_id=index_record_id,
            category_id=category_id,
            category=name,
            category_type=category_type,
            category_url=url,
            recommendation_url=url,
            heading_path=[initiative_name, name],
            links=self._structured_links(root, url),
            metadata={
                **deepcopy(defaults),
                "category_id": category_id,
                "category_type": category_type,
                "discovered_from": listing.get("discovered_from"),
            },
        )
        self.categories.append(
            {
                "initiative_id": initiative_id,
                "category_id": category_id,
                "category": name,
                "category_type": category_type,
                "category_url": url,
                "index_url": listing.get("index_url"),
                "record_id": category_record["id"],
            }
        )
        try:
            template = self._popup_template(soup, url, cfg)
        except Exception as error:
            self.note_issue("popup_template", url, context, error)
            template = None
        apply_url = self._apply_url(soup, url)
        cards = self._track_cards(soup)
        for card in cards:
            target_id = card["target_id"]
            try:
                detail_url = (
                    self._popup_url(url, template, target_id) if template else None
                )
            except Exception as error:
                detail_url = None
                self.note_issue(
                    "popup_url",
                    url,
                    {
                        **context,
                        "track_name": card["name"],
                        "website_target_id": target_id,
                    },
                    error,
                )
            occurrence_key = (initiative_id, target_id)
            occurrence = {
                "card": card,
                "category_id": category_id,
                "category": name,
                "category_type": category_type,
                "category_url": url,
                "source_page_url": detail_url,
                "apply_url": apply_url,
                "category_record_id": category_record["id"],
                "listing_page_url": page["final_url"],
            }
            self.track_occurrences.setdefault(occurrence_key, []).append(occurrence)
            if not detail_url:
                if template is None:
                    self.note_issue(
                        "popup_url",
                        url,
                        {
                            **context,
                            "track_name": card["name"],
                            "website_target_id": target_id,
                        },
                        ValueError("No popup URL template"),
                    )
                occurrence["popup_extracted"] = False
                continue
            try:
                result = self._scrape_track(
                    cfg=cfg,
                    initiative_id=initiative_id,
                    initiative_name=initiative_name,
                    initiative_url=initiative_url,
                    defaults=defaults,
                    category_record=category_record,
                    listing=occurrence,
                )
                occurrence["popup_extracted"] = result is not None
            except Exception as error:
                occurrence["popup_extracted"] = False
                self.note_issue(
                    "track_popup",
                    detail_url,
                    context
                    | {
                        "track_name": card["name"],
                        "website_target_id": target_id,
                    },
                    error,
                )

    def _scrape_track(
        self,
        *,
        cfg,
        initiative_id,
        initiative_name,
        initiative_url,
        defaults,
        category_record,
        listing,
    ):
        card = listing["card"]
        target_id = card["target_id"]
        detail_url = listing["source_page_url"]
        context = {
            "initiative_id": initiative_id,
            "track_name": card["name"],
            "website_target_id": target_id,
            "category_url": listing["category_url"],
            "category_id": listing["category_id"],
        }
        try:
            page = self.fetch(detail_url, "track_popup", context)
        except Exception as error:
            self.note_issue("track_popup", detail_url, context, error)
            return
        soup = self._page_soup(page)
        title_node = soup.find(["h1", "h2"])
        rendered_title = (
            _normalize_space(title_node.get_text(" ", strip=True))
            if title_node
            else card["name"]
        )
        code_match = re.search(r"\bCode:\s*([A-Z0-9][A-Z0-9._/-]*)", rendered_title, re.I)
        track_code = code_match.group(1) if code_match else None
        content_root = soup.body or soup
        markdown = self._markdown(content_root, detail_url)
        track_id = "track-{}".format(_sha("{}|{}".format(initiative_id, target_id)))
        text = "{} > {} > {}\n\n{}\n\nRegistration status: {}".format(
            initiative_name,
            listing["category"],
            card["name"],
            markdown,
            card["status_text"] or card["registration_status"],
        )
        track_links = self._structured_links(content_root, detail_url)
        entry_links = [
            {
                "text": card["name"],
                "url": None,
                "href_original": card["href_original"],
                "type": "javascript_action",
                "source_page_url": listing["listing_page_url"],
                "website_target_id": target_id,
            }
        ]
        metadata = self._track_facts(soup, text, defaults)
        metadata.update(
            {
                "track_name": card["name"],
                "track_code": track_code,
                "website_target_id": target_id,
                "registration_status": card["registration_status"],
                "registration_status_text": card["status_text"],
                "category_ids": [listing["category_id"]],
                "category_urls": [listing["category_url"]],
            }
        )
        existing = next(
            (
                item
                for item in self.records
                if item.get("record_type") == "track"
                and item.get("initiative_id") == initiative_id
                and item.get("website_target_id") == target_id
            ),
            None,
        )
        if existing:
            self._merge_track_membership(existing, listing)
            source_pages = existing["metadata"].setdefault("source_page_urls", [])
            if detail_url not in source_pages:
                source_pages.append(detail_url)
            status_observations = existing["metadata"].setdefault(
                "registration_observations", []
            )
            status_observation = {
                "status": card["registration_status"],
                "text": card["status_text"],
                "category_url": listing["category_url"],
            }
            if status_observation not in status_observations:
                status_observations.append(status_observation)
            known_statuses = {
                item["status"]
                for item in status_observations
                if item["status"] != "unknown"
            }
            if len(known_statuses) > 1:
                existing["registration_status"] = "unknown"
                existing["metadata"]["registration_status_conflict"] = True
            existing_links = existing["links"]
            known_links = {
                (item.get("url"), item.get("href_original"), item.get("text"))
                for item in existing_links
            }
            existing_links.extend(
                link
                for link in entry_links + track_links
                if (link.get("url"), link.get("href_original"), link.get("text"))
                not in known_links
            )
            return existing
        record = self._add_record(
            key="{}|track|{}".format(initiative_id, target_id),
            record_type="track",
            section_type="course",
            title=card["name"],
            text=text,
            initiative_id=initiative_id,
            initiative=initiative_name,
            initiative_url=initiative_url,
            page=page,
            parent_id=category_record["id"],
            category_id=listing["category_id"],
            category=listing["category"],
            category_type=listing["category_type"],
            category_url=listing["category_url"],
            track_id=track_id,
            track_name=card["name"],
            track_code=track_code,
            website_target_id=target_id,
            recommendation_url=listing["category_url"],
            apply_url=listing["apply_url"],
            registration_status=card["registration_status"],
            heading_path=[initiative_name, listing["category"], card["name"]],
            links=entry_links + track_links,
            metadata=metadata,
        )
        record["metadata"]["source_page_urls"] = [detail_url]
        record["metadata"]["registration_observations"] = [
            {
                "status": card["registration_status"],
                "text": card["status_text"],
                "category_url": listing["category_url"],
            }
        ]
        self._merge_track_membership(record, listing)
        return record

    @staticmethod
    def _merge_track_membership(record, listing):
        metadata = record["metadata"]
        category_ids = metadata.setdefault("category_ids", [])
        category_urls = metadata.setdefault("category_urls", [])
        if listing["category_id"] not in category_ids:
            category_ids.append(listing["category_id"])
        if listing["category_url"] not in category_urls:
            category_urls.append(listing["category_url"])
        record.setdefault("category_memberships", [])
        membership = {
            "category_id": listing["category_id"],
            "category": listing["category"],
            "category_type": listing["category_type"],
            "category_url": listing["category_url"],
        }
        if membership not in record["category_memberships"]:
            record["category_memberships"].append(membership)

    def _add_shared_modules(
        self, key, cfg, initiative_id, initiative_name, initiative_url, parent_id, defaults
    ):
        for filename in cfg.get("shared_modules", []):
            module_base = cfg.get("module_base", "")
            module_url = urljoin(module_base, filename)
            context = {"initiative_id": initiative_id, "shared_module": filename}
            try:
                page = self.fetch(module_url, "shared_module", context)
            except Exception as error:
                self.note_issue("shared_module", module_url, context, error)
                continue
            soup = self._page_soup(page)
            root = soup.body or soup
            title_node = root.find(["h1", "h2"])
            title = (
                _normalize_space(title_node.get_text(" ", strip=True))
                if title_node
                else Path(filename).stem
            )
            content = self._markdown(root, module_url)
            record = self._add_record(
                key="{}|shared|{}".format(initiative_id, module_url),
                record_type="shared_module",
                section_type="shared_module",
                title=title,
                text="{} > Shared modules > {}\n\n{}".format(
                    initiative_name, title, content
                ),
                initiative_id=initiative_id,
                initiative=initiative_name,
                initiative_url=initiative_url,
                page=page,
                parent_id=parent_id,
                track_name=None,
                recommendation_url=initiative_url,
                heading_path=[initiative_name, "Shared modules", title],
                links=self._structured_links(root, module_url),
                metadata={**deepcopy(defaults), **self._duration_facts(content), "shared_module_file": filename},
            )
            for occurrence_key, occurrences in self.track_occurrences.items():
                if occurrence_key[0] != initiative_id:
                    continue
                target_id = occurrence_key[1]
                track = next(
                    (
                        item
                        for item in self.records
                        if item.get("record_type") == "track"
                        and item.get("initiative_id") == initiative_id
                        and item.get("website_target_id") == target_id
                    ),
                    None,
                )
                if track:
                    shared_refs = track["metadata"].setdefault("shared_modules", [])
                    if record["id"] not in [item["id"] for item in shared_refs]:
                        module_hours = record["metadata"].get("duration_hours")
                        track_facts = track["metadata"]
                        if module_hours and not track_facts.get("career_development_hours"):
                            track_facts["career_development_hours"] = module_hours
                            if track_facts.get("duration_hours"):
                                track_facts["total_hours"] = track_facts["duration_hours"] + module_hours
                        shared_refs.append(
                            {"id": record["id"], "title": title, "source_page_url": module_url}
                        )

    def crawl_initiative(self, key, cfg):
        initiative_id = self.defaults.get(key, {}).get("initiative_id", key)
        initiative_name = cfg["name"]
        page_urls = cfg.get("pages") or [cfg.get("main_url")]
        page_urls = [url for url in page_urls if url]
        if not page_urls:
            raise ValueError("Initiative has no landing URL: {}".format(key))
        initiative_url = cfg.get("main_url") or page_urls[0]
        initiative_records = []
        first_soup = None
        defaults = {}
        for page_url in page_urls:
            try:
                page = self.fetch(
                    page_url,
                    "initiative_page",
                    {"initiative_id": initiative_id},
                )
            except Exception as error:
                self.note_issue(
                    "initiative_page", page_url, {"initiative_id": initiative_id}, error
                )
                continue
            record, soup, defaults = self._add_initiative_records(
                key, cfg, initiative_id, page_url, page
            )
            initiative_records.append(record)
            if first_soup is None and page_url == initiative_url:
                first_soup = soup
        if not initiative_records:
            return
        parent_id = initiative_records[0]["id"]
        if cfg.get("type") in ("static", "nti_overview"):
            if first_soup is not None:
                self._scrape_initiative_details(
                    initiative_id,
                    initiative_name,
                    initiative_url,
                    initiative_url,
                    first_soup,
                    initiative_records[0],
                    cfg.get("detail_pages", ()),
                )
            return

        index_urls = []
        if first_soup is not None:
            index_urls.extend(self._navigation_candidates(first_soup, initiative_url))
        configured_index = cfg.get("cat_index_url")
        if configured_index:
            if not index_urls:
                index_urls.append(configured_index)
            elif configured_index not in index_urls:
                index_urls.append(configured_index)
        extra_index = cfg.get("extra_cat_index_url")
        if extra_index and extra_index not in index_urls:
            index_urls.append(extra_index)
        index_urls = list(dict.fromkeys(index_urls))
        if not index_urls and cfg.get("direct_courses_url"):
            index_urls.append(cfg["direct_courses_url"])
        if not index_urls:
            self.note_issue(
                "navigation_discovery",
                initiative_url,
                {"initiative_id": initiative_id},
                ValueError("No category or course navigation page found"),
            )
            return

        for index_url in index_urls:
            context = {"initiative_id": initiative_id, "index_url": index_url}
            try:
                index_page = self.fetch(index_url, "category_index", context)
            except Exception as error:
                self.note_issue("category_index", index_url, context, error)
                continue
            index_soup = self._page_soup(index_page)
            entries = self._category_links(index_soup, index_url)
            direct_listing = index_url == cfg.get("direct_courses_url") or any(
                entry["url"] == index_url for entry in entries
            )
            index_record_id = parent_id
            if not direct_listing:
                index_record = self._add_index_record(
                    initiative_id,
                    initiative_name,
                    initiative_url,
                    index_url,
                    index_page,
                    parent_id,
                    defaults,
                )
                index_record_id = index_record["id"]
            if not entries and cfg.get("direct_courses_url") == index_url:
                name, category_id, _ = self._listing_category(
                    index_soup, index_url, "category"
                )
                entries = [
                    {
                        "name": name,
                        "id": category_id or "direct",
                        "param": "catID",
                        "url": index_url,
                        "category_type": "category",
                        "index_url": index_url,
                        "discovered_from": "direct_courses_page",
                    }
                ]
            for entry in entries:
                entry.setdefault("index_url", index_url)
                entry.setdefault("discovered_from", index_url)
                axis = (
                    "location"
                    if entry.get("category_type") == "location"
                    else "category"
                )
                self._scrape_listing(
                    initiative_key=key,
                    cfg=cfg,
                    initiative_id=initiative_id,
                    initiative_name=initiative_name,
                    initiative_url=initiative_url,
                    defaults=defaults,
                    listing=entry,
                    index_record_id=index_record_id,
                    axis=axis,
                )
        self._add_shared_modules(
            key,
            cfg,
            initiative_id,
            initiative_name,
            initiative_url,
            parent_id,
            defaults,
        )

    def run(self, only=None):
        selected = self.initiatives
        if only:
            if only not in selected:
                raise ValueError("Unknown initiative key: {}".format(only))
            selected = {only: selected[only]}
        if self.discovery_enabled:
            for url in (
                "https://www.nti.sci.eg/",
                "https://www.nti.sci.eg/navbar.html",
                "https://www.nti.sci.eg/footer.html",
                "https://www.nti.sci.eg/fixedMenu.html",
                "https://www.nti.sci.eg/slider.html",
            ):
                try:
                    page = self.fetch(url, "discovery")
                    soup = self._page_soup(page)
                    discovered = []
                    for anchor in soup.find_all("a", href=True):
                        target = _resolve_url(url, anchor.get("href", ""))
                        if target and _is_site_url(target):
                            discovered.append(target)
                    self.discovered_urls.extend(
                        target for target in discovered
                        if target not in self.discovered_urls
                        and len(self.discovered_urls) < self.discovery_limit
                    )
                except Exception as error:
                    self.note_issue("discovery", url, {}, error)
        for key, cfg in selected.items():
            LOG.info("Crawling initiative %s (%s)", cfg["name"], key)
            try:
                self.crawl_initiative(key, cfg)
            except Exception as error:
                self.note_issue("initiative", cfg.get("main_url"), {"key": key}, error)
        records_path = self.output_root / "crawl_records.jsonl"
        with records_path.open("w", encoding="utf-8", newline="\n") as output:
            for record in self.records:
                output.write(json.dumps(record, ensure_ascii=True) + "\n")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "started_at": self.scraped_at,
            "completed_at": _now(),
            "site": "https://www.nti.sci.eg",
            "initiatives_requested": list(selected),
            "initiative_ids_requested": [
                self.defaults.get(key, {}).get("initiative_id", key)
                for key in selected
            ],
            "discovery_enabled": self.discovery_enabled,
            "scope_exclusions": {"https://www.nti.sci.eg/news.php": "News archive outside knowledge base scope"},
            "discovered_urls": self.discovered_urls,
            "page_requests": self.pages,
            "categories": self.categories,
            "track_occurrences": [
                {
                    "initiative_id": key[0],
                    "website_target_id": key[1],
                    "occurrences": occurrences,
                }
                for key, occurrences in sorted(self.track_occurrences.items())
            ],
            "records_path": "crawl_records.jsonl",
            "record_count": len(self.records),
            "unique_pages": len(self.page_cache),
            "category_count": len(self.categories),
            "unique_track_count": sum(
                1
                for record in self.records
                if record["record_type"] == "track"
            ),
            "issues": self.issues,
            "issue_count": len(self.issues),
        }
        (self.output_root / "crawl_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return manifest


def default_output_root():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return ROOT / "data" / "rebuild_runs" / stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=default_output_root())
    parser.add_argument("--only", help="Crawl one configured initiative key")
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--discover",
        action="store_true",
        help="Fetch the homepage and shared navigation includes before crawling",
    )
    parser.add_argument("--discovery-limit", type=int, default=300)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.list:
        for key, config in INITIATIVES.items():
            print("{}\t{}".format(key, config["name"]))
        return
    if args.delay < 0.5:
        parser.error("--delay must be at least 0.5 seconds")
    runner = CrawlRunner(
        args.output_root,
        delay=args.delay,
        discovery_enabled=args.discover,
        discovery_limit=args.discovery_limit,
    )
    manifest = runner.run(only=args.only)
    print(
        "Crawled {} unique pages; wrote {} records with {} issues to {}".format(
            manifest["unique_pages"],
            manifest["record_count"],
            manifest["issue_count"],
            args.output_root.resolve(),
        )
    )
    if manifest["issue_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
