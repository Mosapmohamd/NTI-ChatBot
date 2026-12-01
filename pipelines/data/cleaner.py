"""
cleaner.py
==============
Reusable, idempotent data-cleaning pipeline for NTI RAG knowledge base.

Workflow
--------
  raw/*.md  →  cleaner.py  →  processed/*.md

The pipeline never modifies raw files.

Usage
-----
  python -m pipelines.data.cleaner                        # clean all files
  python -m pipelines.data.cleaner --dry-run              # preview changes only
  python -m pipelines.data.cleaner --file hireready.md    # clean one file
  python -m pipelines.data.cleaner --raw-dir custom/raw   # custom directories

Each run appends a timestamped JSON + human-readable report to
  cleaning_logs/

Dependencies
------------
  Standard library only (no pip installs needed beyond Python 3.9+).
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Configuration import (from same package / directory)
# ---------------------------------------------------------------------------
from .cleaning_config import (
    CENTRALIZE_LINKS_CONFIG,
    CLEANING_CONFIG,
    CONTACT_FOOTER_CONFIG,
    DUPLICATE_SECTIONS_CONFIG,
    ENCODING_CONFIG,
    FILE_CONFIG,
    INDUSTRY_PARTNERS_CONFIG,
    NAVIGATION_CONFIG,
    NORMALIZE_CONFIG,
    SOCIAL_LINK_CONFIG,
    STATUS_EMOJI_CONFIG,
    UI_ELEMENT_PATTERNS,
)

# ---------------------------------------------------------------------------
# Default directory layout (relative to data/)
# ---------------------------------------------------------------------------
DATA_DIR      = Path(__file__).resolve().parents[2] / "data"
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
LOGS_DIR      = DATA_DIR / "cleaning_logs"


# ===========================================================================
# Cleaning statistics  (per file)
# ===========================================================================
@dataclass
class CleaningStats:
    file: str = ""
    status: str = "ok"
    encoding_repairs: int = 0
    html_entities_decoded: bool = False
    ui_elements_removed: int = 0
    social_links_removed: int = 0
    contact_footer_removed: int = 0
    industry_partners_removed: int = 0
    general_links_preserved: int = 0
    general_links_centralized: int = 0
    general_links_removed: int = 0
    navigation_links_removed: int = 0
    duplicate_sections_removed: int = 0
    preserved_cross_track_sections: int = 0
    status_lines_removed: int = 0
    removed_duplicate_headings: list[str] = field(default_factory=list)
    preserved_links: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    review_flags: list[str] = field(default_factory=list)
    output_created: bool = False
    output_updated: bool = False
    chars_before: int = 0
    chars_after: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "status": self.status,
            "encoding_repairs": self.encoding_repairs,
            "html_entities_decoded": self.html_entities_decoded,
            "ui_elements_removed": self.ui_elements_removed,
            "social_links_removed": self.social_links_removed,
            "contact_footer_removed": self.contact_footer_removed,
            "industry_partners_removed": self.industry_partners_removed,
            "general_links_preserved": self.general_links_preserved,
            "general_links_centralized": self.general_links_centralized,
            "general_links_removed": self.general_links_removed,
            "navigation_links_removed": self.navigation_links_removed,
            "duplicate_sections_removed": self.duplicate_sections_removed,
            "preserved_cross_track_sections": self.preserved_cross_track_sections,
            "status_lines_removed": self.status_lines_removed,
            "removed_duplicate_headings": self.removed_duplicate_headings,
            "preserved_links": self.preserved_links,
            "warnings": self.warnings,
            "errors": self.errors,
            "review_flags": self.review_flags,
            "output_created": self.output_created,
            "output_updated": self.output_updated,
            "chars_before": self.chars_before,
            "chars_after": self.chars_after,
        }


# ===========================================================================
# A.  Encoding correction
# ===========================================================================

def _count_suspicious(text: str) -> int:
    """Count known mojibake signatures, C1 control chars, and replacement chars."""
    count = text.count("\ufffd")
    count += sum(1 for ch in text if 0x80 <= ord(ch) <= 0x9F)
    for sig in ENCODING_CONFIG["mojibake_signatures"]:
        count += text.count(sig)
    return count


def _replacement_char_fraction(text: str) -> float:
    if not text:
        return 0.0
    return text.count("\ufffd") / len(text)


# Matches contiguous non-ASCII runs so mixed UTF-8 files (with emojis, en-dashes,
# or valid Arabic alongside Latin-1/cp1252 mojibake segments) can be repaired
# segment by segment without failing on unrelated valid Unicode characters.
_NON_ASCII_RUN_RE = re.compile(r"[^\x00-\x7f]+")


def _is_clean_decoded_segment(repaired: str) -> bool:
    """Return True if a repaired segment contains only safe, printable Unicode."""
    for ch in repaired:
        if ch == "\ufffd":
            return False
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Co", "Cs"):
            return False
    return True


def _repair_segment(segment: str) -> str | None:
    """
    Attempt to repair a single contiguous non-ASCII mojibake segment.
    Returns the repaired string if valid and strictly cleaner, else None.
    """
    orig_suspicious = _count_suspicious(segment)
    for src_enc in ("latin-1", "cp1252"):
        try:
            raw_bytes = segment.encode(src_enc)
            repaired = raw_bytes.decode("utf-8", errors="strict")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue

        if repaired == segment:
            continue
        if not _is_clean_decoded_segment(repaired):
            continue
        if _count_suspicious(repaired) < orig_suspicious or any(
            0x80 <= ord(c) <= 0x9F for c in segment
        ):
            return repaired
    return None


def repair_encoding(text: str, stats: CleaningStats) -> str:
    """
    Conservatively repair mojibake (UTF-8 bytes mis-decoded as Latin-1 /
    Windows-1252 and re-encoded as UTF-8).

    Strategy
    --------
    1. Count suspicious sequences in the original.
    2. If none found -> return unchanged (fast-path).
    3. Try segment-by-segment repair on contiguous non-ASCII runs using
       strict latin-1 / cp1252 -> utf-8 round-tripping. Accept a segment
       repair ONLY when it decodes cleanly (no U+FFFD, no control/PUA chars)
       and strictly reduces suspicious sequences.
    4. If any suspicious sequences remain unresolved after safe repair,
       preserve them untouched and flag the file for manual review.
    """
    pua_map: dict[str, str] = ENCODING_CONFIG.get("known_pua_replacements", {})
    has_known_pua = any(k in text for k in pua_map)

    original_suspicious = _count_suspicious(text)
    if original_suspicious == 0 and not has_known_pua:
        return text

    repairs_applied = 0

    def _replace_match(match: re.Match[str]) -> str:
        nonlocal repairs_applied
        seg = match.group(0)
        fixed = _repair_segment(seg)
        if fixed is not None:
            repairs_applied += 1
            return fixed
        return seg

    repaired_text = _NON_ASCII_RUN_RE.sub(_replace_match, text) if original_suspicious > 0 else text

    for artifact, replacement in pua_map.items():
        if artifact in repaired_text:
            count = repaired_text.count(artifact)
            repaired_text = repaired_text.replace(artifact, replacement)
            repairs_applied += count

    if repairs_applied > 0:
        stats.encoding_repairs += repairs_applied

    remaining_suspicious = _count_suspicious(repaired_text)
    if remaining_suspicious > 0:
        stats.warnings.append(
            f"Unresolved encoding issue ({remaining_suspicious} suspicious "
            f"sequences remain) — preserved original segments."
        )
        stats.review_flags.append(
            "Possible encoding issue: manual review recommended."
        )

    return repaired_text


# ===========================================================================
# B.  HTML entity decoding
# ===========================================================================

def decode_html_entities(text: str, stats: CleaningStats) -> str:
    """Decode HTML entities such as &#x20;, &amp;, &quot;, &#39;."""
    decoded = html.unescape(text)
    if decoded != text:
        stats.html_entities_decoded = True
    return decoded


# ===========================================================================
# C.  Remove unnecessary UI elements
# ===========================================================================

# Pre-compile UI patterns
_UI_REGEXES = [re.compile(p, re.IGNORECASE) for p in UI_ELEMENT_PATTERNS]

# Multi-line block: "About\nthe initiative" or "Industry\nPartners"
_SPLIT_LABEL_PATTERNS = [
    re.compile(r"^About\s*\nthe\s+initiative\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^Industry\s*\nPartners\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^Terms\s+and\s*\nConditions\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^Terms\s+and\s*\nRegulations\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^Tracks\s*\nDetails\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^Courses\s*\nby Governorate\s*$", re.IGNORECASE | re.MULTILINE),
]


def _is_standalone_line(lines: list[str], idx: int) -> bool:
    """
    Return True if lines[idx] is a standalone line — meaning both the
    preceding and following non-blank lines do not turn this into part of a
    sentence or list continuation.
    """
    # Walk backward to find the previous non-blank line
    prev_text = ""
    for i in range(idx - 1, -1, -1):
        s = lines[i].strip()
        if s:
            prev_text = s
            break

    # Walk forward to find the next non-blank line
    next_text = ""
    for i in range(idx + 1, len(lines)):
        s = lines[i].strip()
        if s:
            next_text = s
            break

    # If the line's content looks like it continues a sentence (no blank line
    # before it and prev line doesn't end with punctuation that closes a
    # sentence) → NOT standalone.
    # We use a simple heuristic: if prev ends with comma / colon / open paren
    # → likely part of a list continuation.
    if prev_text and prev_text.endswith((",", ":", "(")):
        return False

    return True


def remove_ui_elements(text: str, stats: CleaningStats) -> str:
    """
    Remove standalone UI-only elements (modal close buttons, breadcrumbs,
    tab-navigation labels) while preserving meaningful content.
    """
    # First handle multi-line split labels
    for pat in _SPLIT_LABEL_PATTERNS:
        new_text, n = pat.subn("", text)
        if n:
            stats.ui_elements_removed += n
            text = new_text

    lines = text.split("\n")
    result = []
    removed = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()
        matched = False
        for regex in _UI_REGEXES:
            if regex.match(stripped):
                if _is_standalone_line(lines, idx):
                    removed += 1
                    matched = True
                    break
        if not matched:
            result.append(line)

    stats.ui_elements_removed += removed
    return "\n".join(result)


# ===========================================================================
# D.  Remove repeated social media footer links
# ===========================================================================

# Markdown list-item link: "* [Label](url)" or "- [Label](url)"
_MD_LINK_RE = re.compile(
    r"^\s*[-*]\s+\[([^\]]+)\]\(([^)]+)\)\s*$",
    re.IGNORECASE,
)


def _is_social_link(label: str, url: str) -> bool:
    label_lower = label.lower().strip()
    url_lower = url.lower()
    label_match = any(
        label_lower == s for s in SOCIAL_LINK_CONFIG["labels"]
    )
    domain_match = any(
        d in url_lower for d in SOCIAL_LINK_CONFIG["domains"]
    )
    return label_match or domain_match


def remove_repeated_social_links(text: str, stats: CleaningStats) -> str:
    """
    Identify repeated social-media footer link clusters and remove all but
    the first occurrence.

    A "cluster" is a contiguous block of list items that are ALL social links.
    If the same cluster (same set of links) appears 2+ times, all copies
    after the first are removed.
    """
    min_reps = SOCIAL_LINK_CONFIG["min_repetitions"]
    lines = text.split("\n")

    # Find all contiguous social-link clusters
    clusters: list[tuple[int, int, frozenset]] = []  # (start, end, key)
    i = 0
    while i < len(lines):
        m = _MD_LINK_RE.match(lines[i])
        if m and _is_social_link(m.group(1), m.group(2)):
            start = i
            block_links: list[str] = []
            while i < len(lines):
                m2 = _MD_LINK_RE.match(lines[i])
                if m2 and _is_social_link(m2.group(1), m2.group(2)):
                    block_links.append(f"{m2.group(1).lower()}|{m2.group(2).lower()}")
                    i += 1
                elif lines[i].strip() == "":
                    i += 1
                    break
                else:
                    break
            end = i
            if len(block_links) >= 1:
                clusters.append((start, end, frozenset(block_links)))
        else:
            i += 1

    # Group clusters by their link-set key
    from collections import Counter
    key_to_occurrences: dict[frozenset, list[tuple[int, int]]] = {}
    for start, end, key in clusters:
        key_to_occurrences.setdefault(key, []).append((start, end))

    # Mark lines to remove (all occurrences after the first)
    lines_to_remove: set[int] = set()
    removed = 0
    for key, occurrences in key_to_occurrences.items():
        if len(occurrences) >= min_reps:
            for start, end in occurrences[1:]:  # keep first, remove rest
                for ln in range(start, end):
                    lines_to_remove.add(ln)
                removed += (end - start)

    if lines_to_remove:
        stats.social_links_removed += removed
        result = [l for idx, l in enumerate(lines) if idx not in lines_to_remove]
        return "\n".join(result)
    return text


# ===========================================================================
# E.  Remove repeated Contact-Us footer elements
# ===========================================================================

_CONTACT_FOOTER_NAV_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in CONTACT_FOOTER_CONFIG["nav_url_patterns"]
]


def _is_contact_nav_link(label: str, url: str) -> bool:
    label_lower = label.lower().strip()
    label_match = any(
        label_lower == nav for nav in CONTACT_FOOTER_CONFIG["nav_labels"]
    )
    if not label_match:
        return False
    url_match = any(p.search(url) for p in _CONTACT_FOOTER_NAV_PATTERNS)
    return url_match


def remove_repeated_contact_footer(text: str, stats: CleaningStats) -> str:
    """
    Remove repeated generic "Contact Us" navigation links.

    Preserves:
      - Email addresses (mailto:)
      - Phone numbers
      - Actual support-info paragraphs
    Only removes list-item links like: * [Contact Us](contact_us.html)
    that appear 2+ times.
    """
    min_reps = CONTACT_FOOTER_CONFIG["min_repetitions"]
    lines = text.split("\n")

    # Find all matching lines
    occurrences: list[int] = []
    for idx, line in enumerate(lines):
        m = _MD_LINK_RE.match(line)
        if m and _is_contact_nav_link(m.group(1), m.group(2)):
            occurrences.append(idx)

    removed = 0
    if len(occurrences) >= min_reps:
        # Remove all but the first occurrence
        to_remove = set(occurrences[1:])
        result = [l for idx, l in enumerate(lines) if idx not in to_remove]
        removed = len(to_remove)
        stats.contact_footer_removed += removed
        return "\n".join(result)
    return text


# ===========================================================================
# F.  Remove UI-only Industry Partners section
# ===========================================================================

_IP_HEADING_RE = re.compile(
    INDUSTRY_PARTNERS_CONFIG["heading_pattern"],
    re.IGNORECASE,
)
_NEXT_HEADING_RE = re.compile(r"^#{1,4}\s+\S")


def _section_body_is_ui_only(body_lines: list[str], stats: CleaningStats) -> bool:
    """
    Return True if the body of an Industry Partners section is UI-only
    (empty, contains only "Close", blank lines, or nav link list items).
    """
    preserve_phrases = INDUSTRY_PARTNERS_CONFIG["preserve_if_contains"]
    max_chars = INDUSTRY_PARTNERS_CONFIG["max_ui_body_chars"]

    substantive_chars = 0
    for line in body_lines:
        s = line.strip()
        if not s:
            continue
        # Check preserve phrases
        s_lower = s.lower()
        for phrase in preserve_phrases:
            if phrase.lower() in s_lower:
                stats.review_flags.append(
                    f"Industry Partners section contains preserve phrase '{phrase}'. "
                    f"Flagged for manual review."
                )
                return False  # Keep section — has meaningful content
        # "Close" is a known UI element
        if s.lower() == "close":
            continue
        # Markdown link list items (social/nav)
        m = _MD_LINK_RE.match(line)
        if m:
            continue
        substantive_chars += len(s)

    return substantive_chars < max_chars


def remove_industry_partners_ui(text: str, stats: CleaningStats) -> str:
    """
    Remove UI-only Industry Partners sections (empty logo carousels, etc.).
    Preserve sections that contain meaningful partner descriptions.
    """
    lines = text.split("\n")
    result = []
    i = 0
    removed_sections = 0

    while i < len(lines):
        line = lines[i]
        if _IP_HEADING_RE.match(line.strip()):
            # Collect the body until the next same-or-higher heading or EOF
            heading_level = len(line) - len(line.lstrip("#"))
            body_lines = []
            j = i + 1
            while j < len(lines):
                next_line = lines[j]
                if _NEXT_HEADING_RE.match(next_line.strip()):
                    # Check if the next heading is same level or higher
                    next_level = len(next_line) - len(next_line.lstrip("#"))
                    if next_level <= heading_level:
                        break
                body_lines.append(next_line)
                j += 1

            if _section_body_is_ui_only(body_lines, stats):
                # Remove the heading + body
                removed_sections += 1
                i = j  # skip to after the section
            else:
                # Preserve the section
                result.append(line)
                i += 1
        else:
            result.append(line)
            i += 1

    stats.industry_partners_removed += removed_sections
    return "\n".join(result)


# ===========================================================================
# F2.  Status emoji line removal
# ===========================================================================

# Pre-compile the status-line patterns once at module load.
_STATUS_LINE_PATTERNS: list[re.Pattern[str]] = []


def _get_status_patterns() -> list[re.Pattern[str]]:
    """Return compiled status-line patterns (lazy, cached)."""
    global _STATUS_LINE_PATTERNS
    if not _STATUS_LINE_PATTERNS:
        _STATUS_LINE_PATTERNS = [
            re.compile(p, re.MULTILINE)
            for p in STATUS_EMOJI_CONFIG["status_line_patterns"]
        ]
    return _STATUS_LINE_PATTERNS


def remove_status_emoji_lines(text: str, stats: CleaningStats) -> str:
    """
    Remove transient status badge lines (e.g. "- **Status:** 🔴 Registration closed").

    Registration open/closed status changes constantly and is not stable
    knowledge for the RAG knowledge base.  Only lines that match the explicit
    "- **Status:** <emoji> …" pattern are removed; emojis appearing elsewhere
    in running prose are left untouched.

    Controlled by STATUS_EMOJI_CONFIG["remove_full_line"]:
      True  → remove the entire matching line (default, recommended for RAG).
      False → strip only the emoji character and preserve the rest of the line.
    """
    cfg = STATUS_EMOJI_CONFIG

    if not cfg.get("remove_full_line", True):
        # Soft mode: strip only the emoji character, preserve text.
        for emoji in cfg["status_emojis"]:
            text = text.replace(emoji, "")
        return text

    patterns = _get_status_patterns()
    removed = 0
    for pat in patterns:
        new_text, n = pat.subn("", text)
        removed += n
        text = new_text

    # Collapse any double-blank-lines produced by line removal —
    # but ONLY when we actually removed something, to avoid silently
    # changing whitespace that belongs to the document structure.
    if removed > 0:
        text = re.sub(r"\n{3,}", "\n\n", text)

    stats.status_lines_removed += removed
    return text


# ===========================================================================
# G.  Markdown and whitespace normalisation
# ===========================================================================

def normalize_markdown(text: str, stats: CleaningStats) -> str:  # noqa: ARG001
    """
    Normalise Markdown formatting without changing content meaning.

    - Normalize CRLF/CR to LF.
    - Strip trailing whitespace per line.
    - Collapse runs of 3+ blank lines to exactly 2 blank lines.
    - Ensure the file ends with exactly one newline.
    """
    cfg = NORMALIZE_CONFIG

    if cfg["normalize_line_endings"]:
        text = text.replace("\r\n", "\n").replace("\r", "\n")

    if cfg["strip_trailing_whitespace"]:
        lines = text.split("\n")
        lines = [l.rstrip() for l in lines]
        text = "\n".join(lines)

    max_blanks = cfg["max_consecutive_blank_lines"]
    # Collapse consecutive blank lines
    text = re.sub(r"\n{%d,}" % (max_blanks + 2), "\n" * (max_blanks + 1), text)

    if cfg["ensure_final_newline"]:
        text = text.rstrip("\n") + "\n"

    return text


# ===========================================================================
# H.  Centralize General Contact and Social Media Links
# ===========================================================================

_STANDALONE_OR_LIST_LINK_RE = re.compile(
    r"^\s*(?:[-*]\s+)?\[([^\]]+)\]\(([^)]+)\)\s*$"
)
_INLINE_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def _normalize_url_key(url: str) -> str:
    """Normalize a URL for comparison while keeping the original intact."""
    return url.strip().rstrip("/").lower()


def _is_program_specific_contact(label: str, url: str) -> bool:
    """Return True for program-specific emails, phones, or mailto/tel links."""
    url_low = url.strip().lower()
    lbl_low = label.strip().lower()
    if url_low.startswith(("mailto:", "tel:")):
        return True
    if "@" in lbl_low or "@" in url_low:
        return True
    return False


def _is_known_official_social_url(url: str) -> bool:
    url_low = url.strip().lower()
    return any(
        known in url_low
        for known in CENTRALIZE_LINKS_CONFIG.get("known_official_social_urls", [])
    )


def identify_general_contact_links(text: str) -> list[dict[str, str]]:
    """
    Identify candidate general NTI contact and social media links in a document.

    Returns a list of dicts with keys: category ('social' | 'contact_nav' | 'ambiguous'),
    label, url, url_key. Never treats mailto:/tel:/program emails as general links.
    """
    found: list[dict[str, str]] = []
    in_code_block = False

    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue

        m = _STANDALONE_OR_LIST_LINK_RE.match(line)
        if m:
            label = re.sub(r"\s+", " ", m.group(1)).strip()
            url = m.group(2).strip()
            if _is_program_specific_contact(label, url):
                continue

            if _is_contact_nav_link(label, url):
                found.append({
                    "category": "contact_nav",
                    "label": label,
                    "url": url,
                    "url_key": _normalize_url_key(url),
                })
            elif label.lower() in CONTACT_FOOTER_CONFIG["nav_labels"]:
                # Contact Us label with an unfamiliar URL — check if official nti.sci.eg
                if "nti.sci.eg" in url.lower() and "contact" in url.lower():
                    found.append({
                        "category": "contact_nav",
                        "label": label,
                        "url": url,
                        "url_key": _normalize_url_key(url),
                    })
                else:
                    found.append({
                        "category": "ambiguous",
                        "label": label,
                        "url": url,
                        "url_key": _normalize_url_key(url),
                    })
            elif _is_social_link(label, url):
                found.append({
                    "category": "social",
                    "label": label,
                    "url": url,
                    "url_key": _normalize_url_key(url),
                })
        else:
            # Check inline links only if they match known official NTI social URLs
            for m_in in _INLINE_MD_LINK_RE.finditer(line):
                label = re.sub(r"\s+", " ", m_in.group(1)).strip()
                url = m_in.group(2).strip()
                if _is_known_official_social_url(url) and label.lower() in SOCIAL_LINK_CONFIG["labels"]:
                    found.append({
                        "category": "social",
                        "label": label,
                        "url": url,
                        "url_key": _normalize_url_key(url),
                    })

    return found


def _build_centralized_section(
    contact_links: list[tuple[str, str]],
    social_links: list[tuple[str, str]],
) -> str:
    """Build the clean Markdown section for centralized general links."""
    cfg = CENTRALIZE_LINKS_CONFIG
    parts = [cfg["section_heading"], ""]
    if contact_links:
        parts.append(cfg["contact_subheading"])
        parts.append("")
        for label, url in contact_links:
            parts.append(f"- [{label}]({url})")
        parts.append("")
    if social_links:
        parts.append(cfg["social_subheading"])
        parts.append("")
        for label, url in social_links:
            parts.append(f"- [{label}]({url})")
        parts.append("")
    return "\n".join(parts).rstrip()


def _extract_centralized_section_range(lines: list[str]) -> tuple[int, int] | None:
    """Return (start_idx, end_idx) of ## Official NTI Contact & Social Media if present."""
    heading = CENTRALIZE_LINKS_CONFIG["section_heading"].strip()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == heading:
            start = i
            break
    if start is None:
        return None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if re.match(r"^#{1,2}\s+\S", lines[j].strip()):
            end = j
            break
    return start, end


def centralize_general_links(
    documents: dict[Path, tuple[str, CleaningStats]],
    overview_filename: str | None = None,
) -> set[str]:
    """
    Identify general website contact & social media links across all documents,
    centralize one canonical copy in nti_overview.md, and return the set of
    normalized URL keys to remove from all other files.
    """
    cfg = CENTRALIZE_LINKS_CONFIG
    target_name = overview_filename or cfg["overview_filename"]
    min_occ = cfg["min_cross_file_occurrences"]

    # Gather links per document
    doc_links: dict[Path, list[dict[str, str]]] = {}
    url_doc_presence: dict[str, set[Path]] = {}
    ambiguous_seen: dict[Path, list[dict[str, str]]] = {}

    for path, (text, _stats) in documents.items():
        links = identify_general_contact_links(text)
        doc_links[path] = links
        for item in links:
            if item["category"] == "ambiguous":
                ambiguous_seen.setdefault(path, []).append(item)
            else:
                url_doc_presence.setdefault(item["url_key"], set()).add(path)

    # Flag ambiguous contact links for manual review (never remove them)
    for path, items in ambiguous_seen.items():
        _, st = documents[path]
        for item in items:
            st.review_flags.append(
                f"Ambiguous contact link preserved for manual review: "
                f"[{item['label']}]({item['url']})"
            )

    # Locate overview document
    overview_path: Path | None = None
    for path in documents:
        if path.name == target_name:
            overview_path = path
            break

    # Determine confirmed general links (appears in >= min_occ files, OR
    # is a known official social URL, OR is in overview + another file)
    confirmed: dict[str, dict[str, str]] = {}

    # Prefer overview's original label/URL casing if present there
    ordered_paths = ([overview_path] if overview_path else []) + [
        p for p in sorted(documents) if p != overview_path
    ]
    for path in ordered_paths:
        for item in doc_links.get(path, []):
            if item["category"] == "ambiguous":
                continue
            ukey = item["url_key"]
            if ukey in confirmed:
                continue
            occ_count = len(url_doc_presence.get(ukey, set()))
            if (
                occ_count >= min_occ
                or _is_known_official_social_url(item["url"])
                or (overview_path is not None and overview_path in url_doc_presence.get(ukey, set()))
            ):
                confirmed[ukey] = item

    if not confirmed:
        return set()

    centralized_keys = set(confirmed.keys())

    # Update nti_overview.md if present in this batch
    if overview_path is not None:
        ov_text, ov_stats = documents[overview_path]
        ov_existing_keys = {
            item["url_key"]
            for item in doc_links.get(overview_path, [])
            if item["category"] != "ambiguous"
        }

        lines = ov_text.split("\n")
        sec_range = _extract_centralized_section_range(lines)

        contact_items: list[tuple[str, str]] = []
        social_items: list[tuple[str, str]] = []
        for ukey, item in confirmed.items():
            pair = (item["label"], item["url"])
            if item["category"] == "contact_nav":
                contact_items.append(pair)
            else:
                social_items.append(pair)

        already_in_ov = len(ov_existing_keys & centralized_keys)
        added_to_ov = len(centralized_keys - ov_existing_keys)
        ov_stats.general_links_preserved += already_in_ov
        ov_stats.general_links_centralized += added_to_ov

        if sec_range is not None:
            # Section already exists — only rebuild it if new links were missing
            if added_to_ov > 0:
                start, end = sec_range
                new_section = _build_centralized_section(contact_items, social_items)
                updated_lines = lines[:start] + new_section.split("\n") + [""] + lines[end:]
                ov_text = "\n".join(updated_lines)
        else:
            # Remove unheaded raw general link cluster(s) from overview to replace
            # with one organized canonical section without duplicating links.
            cleaned_lines: list[str] = []
            for line in lines:
                m = _STANDALONE_OR_LIST_LINK_RE.match(line)
                if m and _normalize_url_key(m.group(2)) in centralized_keys:
                    continue
                cleaned_lines.append(line)

            new_section = _build_centralized_section(contact_items, social_items)
            # Insert right after the first H1 title (and front-matter) if found
            insert_idx = None
            in_frontmatter = False
            for idx, line in enumerate(cleaned_lines):
                s = line.strip()
                if idx == 0 and s == "---":
                    in_frontmatter = True
                    continue
                if in_frontmatter:
                    if s == "---":
                        in_frontmatter = False
                    continue
                if s.startswith("# "):
                    insert_idx = idx + 1
                    break

            if insert_idx is not None:
                updated_lines = (
                    cleaned_lines[:insert_idx]
                    + ["", *new_section.split("\n"), ""]
                    + cleaned_lines[insert_idx:]
                )
            else:
                updated_lines = cleaned_lines + ["", *new_section.split("\n")]
            ov_text = "\n".join(updated_lines)

        # Normalize whitespace so triple-blank-lines from insertion don't
        # break idempotency on the second pipeline run.
        ov_text = normalize_markdown(ov_text, ov_stats)
        documents[overview_path] = (ov_text, ov_stats)

    return centralized_keys


def remove_centralized_general_links(
    text: str,
    centralized_url_keys: set[str],
    stats: CleaningStats,
) -> str:
    """
    Remove centralized general contact and social media links from non-overview
    Markdown files while preserving program-specific contact information.
    """
    if not centralized_url_keys:
        return text

    lines = text.split("\n")
    result: list[str] = []
    removed = 0
    in_code_block = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_code_block = not in_code_block
            result.append(line)
            continue
        if in_code_block:
            result.append(line)
            continue

        m = _STANDALONE_OR_LIST_LINK_RE.match(line)
        if m:
            label = m.group(1).strip()
            url = m.group(2).strip()
            if (
                not _is_program_specific_contact(label, url)
                and _normalize_url_key(url) in centralized_url_keys
            ):
                removed += 1
                continue
        result.append(line)

    stats.general_links_removed += removed
    return "\n".join(result)


# ===========================================================================
# I.  Remove Unnecessary Website Navigation Links
# ===========================================================================

_NAV_URL_REGEXES = [
    re.compile(p, re.IGNORECASE) for p in NAVIGATION_CONFIG["nav_url_patterns"]
]
_MULTILINE_STANDALONE_LINK_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*][ \t]+)?\[([^\]]*\n[^\]]*)\]\(([^)]+)\)[ \t]*$"
)


def is_navigation_link(label: str, url: str, context: str = "standalone") -> tuple[str, str]:
    """
    Classify a Markdown link as ('remove' | 'preserve' | 'review', reason)
    using label, URL, and surrounding context together.
    """
    norm_label = re.sub(r"\s+", " ", label).strip().lower()
    url_clean = url.strip()
    url_low = url_clean.lower()

    # 1. Always preserve email/phone contacts
    if _is_program_specific_contact(norm_label, url_clean):
        return "preserve", "program_or_support_contact"

    # 2. Always preserve downloadable documents / brochures
    url_no_query = url_low.split("?", 1)[0].split("#", 1)[0]
    if any(url_no_query.endswith(ext) for ext in NAVIGATION_CONFIG["preserve_url_extensions"]):
        return "preserve", "downloadable_document"

    # 3. Always preserve application forms, guidelines, opportunities, resources
    for kw in NAVIGATION_CONFIG["preserve_keywords"]:
        if kw in norm_label or kw in url_low:
            return "preserve", f"useful_resource_keyword:{kw}"

    # 4. Preserve inline prose links (unless literally a pure nav-only button)
    if context == "inline_prose":
        if norm_label in ("home", "contact us") and any(r.search(url_clean) for r in _NAV_URL_REGEXES):
            return "remove", "inline_nav_button"
        return "preserve", "inline_contextual_reference"

    # 5. Standalone/list-item navigation labels
    if norm_label in NAVIGATION_CONFIG["nav_labels"]:
        return "remove", "navigation_label"

    # 6. Internal navigation URL patterns (with short non-descriptive labels)
    if any(r.search(url_clean) for r in _NAV_URL_REGEXES):
        return "remove", "navigation_url_pattern"

    # 7. External HTTP(S) informational resources -> preserve
    if url_low.startswith(("http://", "https://")):
        return "preserve", "external_resource"

    # 8. Unclear relative link -> preserve and flag for manual review
    return "review", "unclear_internal_link"


def remove_navigation_links(
    text: str,
    stats: CleaningStats,
    protect_centralized_section: bool = False,
) -> str:
    """
    Remove website navigation links while preserving useful document, form,
    application, and informational links.
    """
    # First handle multi-line standalone links like [Tracks\nDetails](cat4m.php)
    def _multiline_sub(match: re.Match[str]) -> str:
        label = match.group(1)
        url = match.group(2)
        decision, _reason = is_navigation_link(label, url, context="standalone")
        if decision == "remove":
            stats.navigation_links_removed += 1
            return ""
        return match.group(0)

    text = _MULTILINE_STANDALONE_LINK_RE.sub(_multiline_sub, text)

    lines = text.split("\n")
    protected_range: tuple[int, int] | None = (
        _extract_centralized_section_range(lines) if protect_centralized_section else None
    )

    result: list[str] = []
    in_code_block = False
    in_frontmatter = False

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if idx == 0 and stripped == "---":
            in_frontmatter = True
            result.append(line)
            continue
        if in_frontmatter:
            if stripped == "---":
                in_frontmatter = False
            result.append(line)
            continue

        if stripped.startswith(("```", "~~~")):
            in_code_block = not in_code_block
            result.append(line)
            continue
        if in_code_block:
            result.append(line)
            continue

        if protected_range is not None and protected_range[0] <= idx < protected_range[1]:
            result.append(line)
            continue

        m = _STANDALONE_OR_LIST_LINK_RE.match(line)
        if m:
            label = re.sub(r"\s+", " ", m.group(1)).strip()
            url = m.group(2).strip()
            decision, _reason = is_navigation_link(label, url, context="standalone")
            if decision == "remove":
                stats.navigation_links_removed += 1
                continue
            elif decision == "review":
                flag = f"Unclear link preserved for manual review: [{label}]({url})"
                if flag not in stats.review_flags:
                    stats.review_flags.append(flag)
            else:
                link_repr = f"[{label}]({url})"
                if link_repr not in stats.preserved_links:
                    stats.preserved_links.append(link_repr)
            result.append(line)
            continue

        # Record any inline links that are preserved in prose
        for m_in in _INLINE_MD_LINK_RE.finditer(line):
            label = re.sub(r"\s+", " ", m_in.group(1)).strip()
            url = m_in.group(2).strip()
            decision, _reason = is_navigation_link(label, url, context="inline_prose")
            if decision == "preserve":
                link_repr = f"[{label}]({url})"
                if link_repr not in stats.preserved_links:
                    stats.preserved_links.append(link_repr)
        result.append(line)

    return "\n".join(result)


# ===========================================================================
# J.  Remove Exact Duplicate Sections Within the Same File
# ===========================================================================

_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _normalize_section_for_comparison(text: str) -> str:
    """
    Normalize only irrelevant formatting differences (trailing whitespace,
    excessive blank lines, and optionally prose line wraps) without altering
    the actual textual content.
    """
    lines = [l.rstrip() for l in text.replace("\r\n", "\n").split("\n")]
    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    if not DUPLICATE_SECTIONS_CONFIG.get("normalize_prose_linewraps", True):
        return cleaned

    # Normalize soft line wraps inside plain prose paragraphs only
    blocks = re.split(r"\n\s*\n", cleaned)
    norm_blocks: list[str] = []
    for block in blocks:
        b_lines = block.split("\n")
        if (
            len(b_lines) > 1
            and not any(
                bl.lstrip().startswith(("#", "-", "*", "+", ">", "|", "```", "~~~"))
                or re.match(r"^\s*\d+\.\s+", bl)
                for bl in b_lines
            )
        ):
            norm_blocks.append(re.sub(r"\s+", " ", block).strip())
        else:
            norm_blocks.append(block.strip())
    return "\n\n".join(norm_blocks)


def extract_markdown_sections(text: str) -> list[dict[str, Any]]:
    """
    Extract Markdown sections together with their enclosing Track/parent scope
    so duplicate detection can preserve Track context (Strict Rule 2).
    """
    lines = text.split("\n")
    headings: list[dict[str, Any]] = []
    in_code_block = False
    in_frontmatter = False

    heading_stack: list[tuple[int, str]] = []
    active_track: str | None = None
    active_location: str | None = None
    in_by_location = False
    in_module = False

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if idx == 0 and stripped == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if stripped == "---":
                in_frontmatter = False
            continue
        if stripped.startswith(("```", "~~~")):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue

        m = _HEADING_LINE_RE.match(stripped)
        if not m:
            continue

        lvl = len(m.group(1))
        title = m.group(2).strip()

        # Maintain Track & Location context across NTI's embedded H1 module fragments
        if lvl == 2:
            if title.lower() == "by location":
                in_by_location = True
                active_location = None
                active_track = None
                in_module = False
            elif title.lower() == "available tracks & courses":
                in_by_location = False
                active_location = None
                active_track = None
                in_module = False
        elif lvl == 3 and not in_module:
            # An H3 is a Category/Location container (resetting active_track) only
            # when it has no substantive body before the next H4 Track (or empty msg).
            is_container = False
            for look_idx in range(idx + 1, len(lines)):
                look_s = lines[look_idx].strip()
                if not look_s:
                    continue
                if look_s.startswith("#### "):
                    is_container = True
                elif look_s.startswith("*No tracks") or look_s.startswith("*Could not load"):
                    is_container = True
                break
            if is_container:
                if in_by_location:
                    active_location = title
                active_track = None
        elif lvl == 4:
            active_track = title
            in_module = False
        elif lvl == 1 and active_track is not None:
            in_module = True

        while heading_stack and heading_stack[-1][0] >= lvl:
            heading_stack.pop()

        parent_chain = tuple(h for _l, h in heading_stack)
        # Scope combines Track/Location context with structural parent chain
        scope = (
            active_location or "",
            active_track or "",
            parent_chain,
        )

        headings.append({
            "index": len(headings),
            "level": lvl,
            "heading": stripped,
            "title": title,
            "start_line": idx,
            "active_track": active_track or "",
            "track_key": (active_location or "", active_track or ""),
            "scope": scope,
            "has_track_scope": bool(active_track or active_location or parent_chain),
        })
        heading_stack.append((lvl, stripped))

    # Compute subtree end_line for each heading
    for i, sec in enumerate(headings):
        lvl = sec["level"]
        end_line = len(lines)
        for j in range(i + 1, len(headings)):
            hj = headings[j]
            if hj["level"] <= lvl:
                end_line = hj["start_line"]
                break
            if sec["active_track"] and hj["track_key"] != sec["track_key"]:
                end_line = hj["start_line"]
                break
        sec["end_line"] = end_line
        sec["raw_block"] = "\n".join(lines[sec["start_line"]:end_line]).strip()
        sec["normalized"] = _normalize_section_for_comparison(sec["raw_block"])

    return headings


def find_exact_duplicate_sections(
    sections: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """
    Identify exact duplicate sections within the same file and same scope.

    Strict rules:
      - Only exact normalized text matches (heading + full content).
      - Preserve identical content appearing under different Track/Location/parent
        headings (returns cross_track_preserved count for reporting).
    """
    preserve_tracks = DUPLICATE_SECTIONS_CONFIG.get("preserve_across_different_tracks", True)

    seen_same_scope: dict[tuple[Any, str], dict[str, Any]] = {}
    seen_any_scope: dict[str, dict[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []
    cross_track_preserved = 0

    for sec in sections:
        norm = sec["normalized"]
        if not norm:
            continue

        scope_key = (sec["scope"], norm)
        if scope_key in seen_same_scope:
            duplicates.append(sec)
        else:
            seen_same_scope[scope_key] = sec
            if norm in seen_any_scope:
                if preserve_tracks and sec["has_track_scope"]:
                    cross_track_preserved += 1
                elif not preserve_tracks:
                    duplicates.append(sec)
            else:
                seen_any_scope[norm] = sec

    # Prune nested duplicates whose enclosing ancestor is already marked for removal
    top_duplicates: list[dict[str, Any]] = []
    covered_ranges: list[tuple[int, int]] = []
    for sec in sorted(duplicates, key=lambda s: s["start_line"]):
        s_start, s_end = sec["start_line"], sec["end_line"]
        if any(a <= s_start and s_end <= b for a, b in covered_ranges):
            continue
        covered_ranges.append((s_start, s_end))
        top_duplicates.append(sec)

    return top_duplicates, cross_track_preserved


def _remove_intra_section_duplicate_paragraphs(
    text: str,
    stats: CleaningStats,
) -> str:
    """
    Remove exact duplicate multi-sentence prose paragraphs appearing within the
    SAME heading's direct body (e.g. duplicated vendor descriptions inside
    international_academies.md or repeated message paragraphs in nti_overview.md).
    """
    min_chars = DUPLICATE_SECTIONS_CONFIG.get("min_paragraph_chars", 80)
    lines = text.split("\n")

    # Find boundaries between headings (each direct body belongs to one heading)
    heading_indices: list[tuple[int, str]] = []
    in_code = False
    in_fm = False
    for idx, line in enumerate(lines):
        s = line.strip()
        if idx == 0 and s == "---":
            in_fm = True
            continue
        if in_fm:
            if s == "---":
                in_fm = False
            continue
        if s.startswith(("```", "~~~")):
            in_code = not in_code
            continue
        if in_code:
            continue
        if _HEADING_LINE_RE.match(s):
            heading_indices.append((idx, s))

    if not heading_indices:
        return text

    remove_line_indices: set[int] = set()
    for pos, (h_idx, h_title) in enumerate(heading_indices):
        body_start = h_idx + 1
        body_end = (
            heading_indices[pos + 1][0]
            if pos + 1 < len(heading_indices)
            else len(lines)
        )
        if body_start >= body_end:
            continue

        # Split direct body into contiguous non-blank blocks with line indices
        blocks: list[tuple[int, int, list[str]]] = []
        cur_start: int | None = None
        cur_lines: list[str] = []
        in_blk_code = False
        for li in range(body_start, body_end):
            ln = lines[li]
            st = ln.strip()
            if st.startswith(("```", "~~~")):
                in_blk_code = not in_blk_code
            if st == "" and not in_blk_code:
                if cur_start is not None:
                    blocks.append((cur_start, li, cur_lines))
                    cur_start = None
                    cur_lines = []
            else:
                if cur_start is None:
                    cur_start = li
                cur_lines.append(ln)
        if cur_start is not None:
            blocks.append((cur_start, body_end, cur_lines))

        seen_paras: set[str] = set()
        for b_start, b_end, b_lines in blocks:
            raw_blk = "\n".join(b_lines).strip()
            # Only deduplicate plain prose paragraphs above minimum length
            if any(
                bl.lstrip().startswith(("#", "|", "```", "~~~", "---", ">", "-", "*", "+"))
                or re.match(r"^\s*\d+\.\s+", bl)
                for bl in b_lines
            ):
                continue
            norm_para = re.sub(r"\s+", " ", raw_blk).strip()
            if len(norm_para) < min_chars:
                continue
            if norm_para in seen_paras:
                for li in range(b_start, b_end):
                    remove_line_indices.add(li)
                stats.duplicate_sections_removed += 1
                stats.removed_duplicate_headings.append(
                    f"{h_title} (duplicate paragraph)"
                )
            else:
                seen_paras.add(norm_para)

    if not remove_line_indices:
        return text

    kept = [ln for idx, ln in enumerate(lines) if idx not in remove_line_indices]
    return "\n".join(kept)


def remove_duplicate_sections(text: str, stats: CleaningStats) -> str:
    """
    Remove exact duplicate sections (and exact duplicate prose paragraphs within
    the same section) inside a single Markdown file, while preserving identical
    shared content across different Track or Location headings.
    """
    if DUPLICATE_SECTIONS_CONFIG.get("deduplicate_headings", True):
        sections = extract_markdown_sections(text)
        dups, cross_track_count = find_exact_duplicate_sections(sections)
        stats.preserved_cross_track_sections += cross_track_count

        if dups:
            lines = text.split("\n")
            remove_indices: set[int] = set()
            for sec in dups:
                for li in range(sec["start_line"], sec["end_line"]):
                    remove_indices.add(li)
                stats.duplicate_sections_removed += 1
                stats.removed_duplicate_headings.append(sec["heading"])
            text = "\n".join(
                ln for idx, ln in enumerate(lines) if idx not in remove_indices
            )

    if DUPLICATE_SECTIONS_CONFIG.get("deduplicate_intra_section_paragraphs", True):
        text = _remove_intra_section_duplicate_paragraphs(text, stats)

    return text


# ===========================================================================
# Main pipeline
# ===========================================================================

def _pre_centralize_clean(text: str, stats: CleaningStats) -> str:
    """
    Run single-document pre-centralization steps (steps 2-5):
      1. Encoding correction
      2. HTML entity decoding
      3. UI element removal
      4. Repeated within-file social & contact footer cleanup
      5. UI-only Industry Partners section removal
    """
    cfg = CLEANING_CONFIG

    if NORMALIZE_CONFIG.get("normalize_line_endings", True):
        text = text.replace("\r\n", "\n").replace("\r", "\n")

    if cfg.get("repair_encoding"):
        text = repair_encoding(text, stats)

    if cfg.get("decode_html_entities"):
        text = decode_html_entities(text, stats)

    if cfg.get("remove_ui_elements"):
        text = remove_ui_elements(text, stats)

    if cfg.get("remove_repeated_social_links"):
        text = remove_repeated_social_links(text, stats)

    if cfg.get("remove_repeated_contact_footer"):
        text = remove_repeated_contact_footer(text, stats)

    if cfg.get("remove_industry_partners_ui"):
        text = remove_industry_partners_ui(text, stats)

    if cfg.get("remove_status_emoji_lines"):
        text = remove_status_emoji_lines(text, stats)

    return text


def _post_centralize_clean(
    text: str,
    stats: CleaningStats,
    protect_centralized_section: bool = False,
) -> str:
    """
    Run single-document post-centralization steps (steps 8-10):
      8. Remove unnecessary website navigation links
      9. Remove exact duplicate sections within the same file
     10. Normalize Markdown and whitespace
    """
    cfg = CLEANING_CONFIG

    if cfg.get("remove_navigation_links"):
        text = remove_navigation_links(
            text,
            stats,
            protect_centralized_section=protect_centralized_section,
        )

    if cfg.get("remove_exact_duplicate_sections"):
        text = remove_duplicate_sections(text, stats)

    if cfg.get("normalize_markdown"):
        text = normalize_markdown(text, stats)

    return text


def clean_document(text: str, stats: CleaningStats) -> str:
    """
    Apply all single-document cleaning steps in the canonical order.
    (Cross-file link centralization runs in process_directory across all docs.)
    """
    text = _pre_centralize_clean(text, stats)
    text = _post_centralize_clean(text, stats, protect_centralized_section=False)
    return text


# ===========================================================================
# File I/O
# ===========================================================================

def read_file_safely(file_path: Path, stats: CleaningStats) -> str | None:
    """
    Read a Markdown file by inspecting its raw bytes, supporting UTF-8 BOM
    and falling back through candidate encodings.
    Returns the decoded text or None on failure.
    """
    try:
        raw_bytes = file_path.read_bytes()
    except OSError as e:
        stats.errors.append(f"Cannot read file: {e}")
        stats.status = "error"
        return None

    candidate_encodings = ENCODING_CONFIG.get(
        "candidate_encodings",
        ["utf-8-sig", "utf-8", "windows-1252", "latin-1", "cp1256"],
    )
    # Inspect BOM first so utf-8-sig is prioritized when BOM is present
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        ordered = ["utf-8-sig"] + [e for e in candidate_encodings if e != "utf-8-sig"]
    else:
        ordered = ["utf-8", "utf-8-sig"] + [
            e for e in candidate_encodings if e not in ("utf-8", "utf-8-sig")
        ]

    for enc in ordered:
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue

    stats.errors.append(
        f"Could not decode {file_path} with any of {ordered}."
    )
    stats.status = "error"
    return None


def _write_processed_output(
    output_path: Path,
    cleaned_text: str,
    stats: CleaningStats,
    dry_run: bool,
) -> None:
    """Write cleaned_text to output_path (unless dry_run) and update status."""
    stats.chars_after = len(cleaned_text)
    if dry_run:
        stats.status = "dry_run"
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    existed = output_path.exists()
    old_content = output_path.read_text(encoding="utf-8") if existed else None

    if old_content == cleaned_text:
        stats.status = "unchanged"
    else:
        output_path.write_text(
            cleaned_text,
            encoding=FILE_CONFIG["output_encoding"],
        )
        if existed:
            stats.output_updated = True
            stats.status = "updated"
        else:
            stats.output_created = True
            stats.status = "created"


def process_file(
    input_path: Path,
    output_path: Path,
    stats: CleaningStats,
    dry_run: bool = False,
) -> CleaningStats:
    """
    Read → clean → write one Markdown file.
    Never modifies input_path.
    """
    stats.file = str(input_path)

    raw_text = read_file_safely(input_path, stats)
    if raw_text is None:
        return stats

    if not raw_text.strip():
        stats.warnings.append("File is empty or contains only whitespace.")
        stats.status = "skipped_empty"
        return stats

    stats.chars_before = len(raw_text)
    cleaned_text = clean_document(raw_text, stats)
    _write_processed_output(output_path, cleaned_text, stats, dry_run)
    return stats


def process_directory(
    raw_dir: Path,
    processed_dir: Path,
    dry_run: bool = False,
    single_file: str | None = None,
) -> list[CleaningStats]:
    """
    Process all Markdown files inside raw_dir recursively.
    Preserves directory hierarchy in processed_dir.
    Runs cross-file general link centralization into nti_overview.md before
    navigation link removal, exact duplicate section removal, and normalization.
    Returns a list of CleaningStats (one per file).
    """
    glob = FILE_CONFIG["input_glob"]
    all_md = sorted(raw_dir.glob(glob))

    if not all_md:
        logging.warning("No Markdown files found in %s", raw_dir)
        return []

    overview_name = CENTRALIZE_LINKS_CONFIG["overview_filename"]
    cfg = CLEANING_CONFIG

    # Phase 1: Read and run pre-centralization cleaning on all files
    docs: dict[Path, tuple[str, CleaningStats]] = {}
    early_results: dict[Path, CleaningStats] = {}

    for md_path in all_md:
        rel = md_path.relative_to(raw_dir)
        stats = CleaningStats(file=str(md_path))
        try:
            raw_text = read_file_safely(md_path, stats)
            if raw_text is None:
                early_results[rel] = stats
                continue
            if not raw_text.strip():
                stats.warnings.append("File is empty or contains only whitespace.")
                stats.status = "skipped_empty"
                early_results[rel] = stats
                continue
            stats.chars_before = len(raw_text)
            pre_text = _pre_centralize_clean(raw_text, stats)
            docs[rel] = (pre_text, stats)
        except Exception as exc:  # noqa: BLE001
            stats.status = "error"
            stats.errors.append(f"Unexpected error: {exc}")
            logging.exception("Error reading/pre-cleaning %s", md_path)
            early_results[rel] = stats

    # Phase 2: Centralize general contact & social links into nti_overview.md
    centralized_keys: set[str] = set()
    if cfg.get("centralize_general_links") and docs:
        centralized_keys = centralize_general_links(docs, overview_filename=overview_name)

        for rel in list(docs.keys()):
            if rel.name == overview_name:
                continue
            text, stats = docs[rel]
            text = remove_centralized_general_links(text, centralized_keys, stats)
            docs[rel] = (text, stats)

    # Phase 3: Post-centralization cleaning + write outputs
    all_stats: list[CleaningStats] = []
    for md_path in all_md:
        rel = md_path.relative_to(raw_dir)
        if single_file and md_path.name != single_file:
            continue

        if rel in early_results:
            all_stats.append(early_results[rel])
            continue

        if rel not in docs:
            continue

        text, stats = docs[rel]
        output_path = processed_dir / rel
        is_overview = rel.name == overview_name
        try:
            cleaned_text = _post_centralize_clean(
                text,
                stats,
                protect_centralized_section=is_overview,
            )
            _write_processed_output(output_path, cleaned_text, stats, dry_run)
        except Exception as exc:  # noqa: BLE001
            stats.status = "error"
            stats.errors.append(f"Unexpected error: {exc}")
            logging.exception("Error post-cleaning/writing %s", md_path)

        all_stats.append(stats)

    return all_stats


# ===========================================================================
# Logging and reporting
# ===========================================================================

def _setup_logging(logs_dir: Path) -> Path:
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = logs_dir / f"cleaning_{ts}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    return log_file


def _write_reports(
    all_stats: list[CleaningStats],
    logs_dir: Path,
    dry_run: bool,
) -> None:
    """Write JSON + human-readable cleaning reports."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "dry_run" if dry_run else "run"

    # JSON report
    json_path = logs_dir / f"report_{mode}_{ts}.json"
    report_data = {
        "generated_at": datetime.now().isoformat(),
        "dry_run": dry_run,
        "files_processed": len(all_stats),
        "files": [s.to_dict() for s in all_stats],
    }
    json_path.write_text(
        json.dumps(report_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Human-readable summary
    txt_path = logs_dir / f"report_{mode}_{ts}.txt"
    lines = [
        "=" * 70,
        f"NTI Data Cleaning Report — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Mode: {'DRY RUN (no files written)' if dry_run else 'LIVE RUN'}",
        "=" * 70,
        "",
    ]

    total_ui = total_social = total_contact = total_ip = 0
    total_gen_preserved = total_gen_centralized = total_gen_removed = 0
    total_nav_removed = total_dup_removed = total_cross_track = 0
    errors = []
    reviews = []

    for s in all_stats:
        total_ui += s.ui_elements_removed
        total_social += s.social_links_removed
        total_contact += s.contact_footer_removed
        total_ip += s.industry_partners_removed
        total_gen_preserved += s.general_links_preserved
        total_gen_centralized += s.general_links_centralized
        total_gen_removed += s.general_links_removed
        total_nav_removed += s.navigation_links_removed
        total_dup_removed += s.duplicate_sections_removed
        total_cross_track += s.preserved_cross_track_sections

        lines.append(f"FILE: {Path(s.file).name}")
        lines.append(f"  Status                      : {s.status}")
        lines.append(f"  Chars before/after          : {s.chars_before} → {s.chars_after}")
        lines.append(f"  Encoding repairs            : {s.encoding_repairs}")
        lines.append(f"  HTML entities               : {'yes' if s.html_entities_decoded else 'no'}")
        lines.append(f"  UI elements removed         : {s.ui_elements_removed}")
        lines.append(f"  Social links removed (local): {s.social_links_removed}")
        lines.append(f"  Contact footer rem. (local) : {s.contact_footer_removed}")
        lines.append(f"  Industry Partners removed   : {s.industry_partners_removed}")
        lines.append(f"  General links preserved     : {s.general_links_preserved}")
        lines.append(f"  General links centralized   : {s.general_links_centralized}")
        lines.append(f"  General links removed       : {s.general_links_removed}")
        lines.append(f"  Navigation links removed    : {s.navigation_links_removed}")
        lines.append(f"  Duplicate sections removed  : {s.duplicate_sections_removed}")
        lines.append(f"  Cross-track shared kept     : {s.preserved_cross_track_sections}")
        if s.removed_duplicate_headings:
            lines.append(
                f"  Removed duplicate headings  : {', '.join(s.removed_duplicate_headings[:15])}"
                + (f" (+{len(s.removed_duplicate_headings) - 15} more)" if len(s.removed_duplicate_headings) > 15 else "")
            )
        if s.preserved_links:
            lines.append(f"  Preserved useful links      : {', '.join(s.preserved_links)}")
        if s.warnings:
            lines.append(f"  Warnings: {'; '.join(s.warnings)}")
        if s.errors:
            lines.extend([f"  ERROR: {e}" for e in s.errors])
            errors.append(s.file)
        if s.review_flags:
            lines.append(f"  ⚑ Review flags: {'; '.join(s.review_flags)}")
            reviews.append((s.file, s.review_flags))
        lines.append("")

    lines += [
        "=" * 70,
        "SUMMARY",
        "=" * 70,
        f"  Files processed             : {len(all_stats)}",
        f"  UI elements removed         : {total_ui}",
        f"  Social links removed (local): {total_social}",
        f"  Contact footer rem. (local) : {total_contact}",
        f"  Industry Partners removed   : {total_ip}",
        f"  General links preserved     : {total_gen_preserved}",
        f"  General links centralized   : {total_gen_centralized}",
        f"  General links removed       : {total_gen_removed}",
        f"  Navigation links removed    : {total_nav_removed}",
        f"  Duplicate sections removed  : {total_dup_removed}",
        f"  Cross-track shared kept     : {total_cross_track}",
        f"  Files with errors           : {len(errors)}",
        f"  Files needing review        : {len(reviews)}",
        "",
    ]

    if reviews:
        lines.append("FILES FLAGGED FOR MANUAL REVIEW")
        lines.append("-" * 40)
        for fname, flags in reviews:
            lines.append(f"  {Path(fname).name}")
            for flag in flags:
                lines.append(f"    ⚑ {flag}")
        lines.append("")

    if errors:
        lines.append("FILES WITH ERRORS")
        lines.append("-" * 40)
        for fname in errors:
            lines.append(f"  {fname}")
        lines.append("")

    txt_path.write_text("\n".join(lines), encoding="utf-8")
    logging.info("Reports written to %s", logs_dir)
    logging.info("  JSON : %s", json_path.name)
    logging.info("  Text : %s", txt_path.name)


# ===========================================================================
# Integration hook for nti_scraper.py
# ===========================================================================

def run_after_scrape(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    logs_dir: Path | None = None,
) -> list[CleaningStats]:
    """
    Optional integration point: call this after nti_scraper.py finishes.

    Example usage in nti_scraper.py (or run `python nti_scraper.py --clean`):

        from pipelines.data.cleaner import run_after_scrape
        run_after_scrape(raw_dir=OUT_DIR)

    Parameters default to the standard data/ layout.
    """
    _raw = raw_dir or RAW_DIR
    _processed = processed_dir or PROCESSED_DIR
    _logs = logs_dir or LOGS_DIR
    _setup_logging(_logs)
    logging.info("Post-scrape cleaning triggered.")
    all_stats = process_directory(_raw, _processed)
    _write_reports(all_stats, _logs, dry_run=False)
    return all_stats


# ===========================================================================
# CLI entry-point
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="NTI data-cleaning pipeline for RAG knowledge base.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m pipelines.data.cleaner
  python -m pipelines.data.cleaner --dry-run
  python -m pipelines.data.cleaner --file hireready.md
  python -m pipelines.data.cleaner --raw-dir ../data --processed-dir ../data/processed
        """,
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Show proposed changes without writing any files.",
    )
    ap.add_argument(
        "--file",
        metavar="FILENAME",
        help="Process only this filename (e.g. hireready.md).",
    )
    ap.add_argument(
        "--raw-dir",
        metavar="DIR",
        default=str(RAW_DIR),
        help=f"Raw input directory (default: {RAW_DIR}).",
    )
    ap.add_argument(
        "--processed-dir",
        metavar="DIR",
        default=str(PROCESSED_DIR),
        help=f"Processed output directory (default: {PROCESSED_DIR}).",
    )
    ap.add_argument(
        "--logs-dir",
        metavar="DIR",
        default=str(LOGS_DIR),
        help=f"Logs directory (default: {LOGS_DIR}).",
    )
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    logs_dir = Path(args.logs_dir)

    if not raw_dir.exists():
        print(f"ERROR: raw directory does not exist: {raw_dir}", file=sys.stderr)
        sys.exit(1)

    log_file = _setup_logging(logs_dir)
    logging.info("NTI Cleaning Pipeline starting.")
    logging.info("  Raw dir      : %s", raw_dir)
    logging.info("  Processed dir: %s", processed_dir)
    logging.info("  Logs dir     : %s", logs_dir)
    logging.info("  Dry run      : %s", args.dry_run)
    if args.file:
        logging.info("  Single file  : %s", args.file)

    all_stats = process_directory(
        raw_dir,
        processed_dir,
        dry_run=args.dry_run,
        single_file=args.file,
    )

    _write_reports(all_stats, logs_dir, dry_run=args.dry_run)

    # Print quick summary to stdout
    created  = sum(1 for s in all_stats if s.output_created)
    updated  = sum(1 for s in all_stats if s.output_updated)
    unchanged = sum(1 for s in all_stats if s.status == "unchanged")
    errors   = sum(1 for s in all_stats if s.status == "error")
    skipped  = sum(1 for s in all_stats if s.status.startswith("skipped"))

    print("\n" + "=" * 50)
    print("Pipeline complete.")
    print(f"  Created   : {created}")
    print(f"  Updated   : {updated}")
    print(f"  Unchanged : {unchanged}")
    print(f"  Skipped   : {skipped}")
    print(f"  Errors    : {errors}")
    print(f"  Log file  : {log_file}")
    print("=" * 50)

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
