"""Deterministic Initiative & Track Catalog Extractor grounded in ``data/chunked/chunks.jsonl``.

Primary source of truth:
- ``data/chunked/chunks.jsonl`` (read-only; never modified).
- ``backend/app/catalog/programs.yaml`` (used read-only to enrich Arabic display names and URLs).

Classifies every discovered entry explicitly:
- ``training_track``         (interview_eligible=True)  — 137 structured tracks from ``record_type="track"`` chunks.
- ``diploma_specialization`` (interview_eligible=True)  — 7 official specializations extracted from
  ``nti-postgraduate-diploma`` ``initiative_section`` chunks (Engineering Diploma: 4, Professional Diploma: 3).
- ``academy_program``        (interview_eligible=False) — 12 vendor academies under ``nti-international-academies``
  (partner certification umbrellas, not individual NTI interview tracks).
- ``exam_specialization``    (interview_eligible=False) — 7 Cisco CCIE lab exam tracks under ``nti-ccie-mobile-lab``
  (external certification exam hosting event).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Literal

import yaml

EntryType = Literal[
    "training_track",
    "diploma_specialization",
    "academy_program",
    "exam_specialization",
]

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHUNKS_PATH: Path = _REPO_ROOT / "data" / "chunked" / "chunks.jsonl"
_PROGRAMS_YAML: Path = Path(__file__).resolve().parents[1] / "catalog" / "programs.yaml"

# Non-program institutional / account-help initiative_ids in chunks.jsonl (excluded from Initiatives catalog).
_NON_PROGRAM_INITIATIVE_IDS: frozenset[str] = frozenset({
    "nti-about",
    "nti-scientific-labs",
    "nti-scientific-departments",
    "nti-consultation",
    "nti-contact",
    "nti-publications",
    "isdt",
    "pcb_fabrication",
    "dey-account-help",
    "erp-account-help",
    "eta-account-help",
    "summer-account-help",
})

# Canonical mapping from chunks.jsonl initiative_id -> stable SQLite initiative_id.
_CHUNK_INIT_TO_ID: dict[str, str] = {
    "dey-hireready": "hireready",
    "dey-creativa": "creativa",
    "dey-career-launch": "career-launch",
    "dey-upskilling-evening": "upskilling",
    "nti-summer-training": "summer-training",
    "nti-huawei-eta": "eta",
    "nti-erp-courses": "erp",
    "nti-international-academies": "international-academies",
    "nti-specialized-courses": "specialized-courses",
    "wazeefa-tech": "wazeefa-tech",
    "nti-progig": "progig",
    "nti-ccie-mobile-lab": "ccie-mobile-lab",
}

_MODULE_HEADING_RE = re.compile(
    r"(?im)^(?:#{2,4}\s*|\*\s*|\+\s*)(?:Module\s*\d*\s*[:\-–]|Part\s*\d*\s*[:\-–]|Course\s+Topics\s*:?)?\s*([^\n]{4,95})$"
)


@dataclass(frozen=True)
class ExtractedInitiative:
    id: str
    chunk_initiative_id: str
    name_en: str
    name_ar: str
    kind: str
    source_url: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedTrack:
    id: str
    initiative_id: str
    name: str
    entry_type: EntryType
    interview_eligible: bool
    code: str | None = None
    categories: tuple[str, ...] = ()
    url: str = ""
    source_chunk_id: str = ""
    topic_hints: tuple[str, ...] = ()
    overview_snippet: str = ""


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return re.sub(r"-{2,}", "-", s)


_SYLLABUS_HEADING_RE = re.compile(
    r"(?:contents?|course\s+topics?|topics?|outline|syllabus|curriculum|modules?|learning\s+units?|technical\s+content|program\s+structure|covered\s+topics?)",
    re.IGNORECASE,
)
_EXCLUDED_HEADING_RE = re.compile(
    r"(?:target\s+audience|who\s+should|pre-?requisites?|requirements?|eligibility|scope|overview|objectives?|program\s+aims?|duration|schedule|facilities|certific|business\s+skills|freelanc|career\s+development|soft\s+skills|registration|how\s+to\s+apply|terms\s+and\s+conditions|tuition|fees|attributes|payment)",
    re.IGNORECASE,
)
_NOISE_PREFIXES: tuple[str, ...] = (
    "anyone who", "students", "graduates", "participants", "applicants", "engineers working",
    "professionals", "upon completion", "after completing", "by the end of", "this course",
    "this program", "this track", "the program", "the course", "the track", "spanning ",
    "to equip", "to make ", "to prepare", "to develop", "to provide", "provide hands-on",
    "develop necessary", "graduation certificate", "successfully completed",
    "knowledge basic", "fair knowledge", "basic knowledge", "good knowledge",
    "minimum software", "each module", "consists of", "divided into", "first stage",
    "second stage", "apply the acquired", "identify professional", "note:", "important",
    "for ", "in this course", "in this program", "in this track", "understanding of",
    "knowledge of", "ability to", "familiarity with", "experience with", "experience in",
)
_NOISE_SUBSTRINGS: tuple[str, ...] = (
    "http://", "https://", "www.", "![", "hours", "hrs", "weeks", "months", "credit hour",
    "certificate", "tuition", "registration", "mandatory", "prerequisite", "pre-requisite",
    "freelanc", "soft skills", "business skills", "consists of", "divided into",
    "target audience", "graduation project", "will be able to", "will have the following",
    "will develop", "is required", "is preferred", "is recommended", "are required",
    "who wants to", "who want to", "participants will", "students will",
)
_EXACT_NOISE: frozenset[str] = frozenset({
    "overview", "module description", "objectives", "prerequisites", "pre-requisites",
    "target audience", "target audiences", "duration", "hours", "facilities",
    "business skills", "freelancing", "career development", "soft skills",
    "part 1", "part 2", "technical program", "registration", "terms and conditions",
    "contents", "course contents", "course topics", "scope", "introduction",
    "project", "capstone project", "final project", "hands-on labs", "labs",
})


def _clean_topic_candidate(raw_line: str, track_name: str) -> str | None:
    """Clean a candidate curriculum line; return None if it is prose/noise rather than a real topic."""
    line = raw_line.strip()
    if not line or line.startswith("![") or ">" in line:
        return None
    # Strip markdown prefixes, bold/italic wrappers, and numbering
    clean = re.sub(r"^[#*\-•+\s]+", "", line).strip()
    clean = clean.replace("**", "").replace("__", "").replace("`", "").strip()
    clean = re.sub(r"^\d+[\.\)\-]\s*", "", clean).strip()
    clean = re.sub(
        r"^(?:module|unit|session|topic|level|phase|part|week|day)\s*\d*\s*[:\-–|]\s*",
        "",
        clean,
        flags=re.IGNORECASE,
    ).strip()
    # Drop trailing duration / day tags like "(90 hours)" or "| Days 1 - 7"
    clean = re.sub(r"\s*\|\s*days?\b.*$", "", clean, flags=re.IGNORECASE).strip()
    clean = re.sub(r"\s*\(\s*\d+\s*(?:hours?|hrs?|days?|weeks?|months?)\s*\)\s*$", "", clean, flags=re.IGNORECASE).strip()
    # If line is "Topic Name: long explanation...", keep the concise topic name before the colon
    if ":" in clean:
        left, _, right = clean.partition(":")
        if 3 <= len(left.strip()) <= 65 and len(right.strip()) > 25:
            clean = left.strip()
    clean = clean.strip(" .,:;-–—|*")
    if not (3 <= len(clean) <= 72):
        return None
    if "*" in clean or "|" in clean or clean.startswith("#"):
        return None
    # Reject truncated lines ending with dangling articles/conjunctions/prepositions
    words = clean.split()
    if len(words) > 9 or words[-1].lower() in {
        "and", "or", "the", "a", "an", "of", "in", "to", "for", "with", "their", "its", "by", "on", "at",
    }:
        return None
    low = clean.lower()
    if low in _EXACT_NOISE or low == track_name.strip().lower():
        return None
    if any(low.startswith(pref) for pref in _NOISE_PREFIXES):
        return None
    if any(sub in low for sub in _NOISE_SUBSTRINGS):
        return None
    return clean


def _extract_topic_hints(texts: list[str], track_name: str) -> tuple[str, ...]:
    """Extract clean curriculum/module topic phrases strictly from syllabus sections of the track's chunks.

    Returns an empty tuple ``()`` if no reliable curriculum topics exist — never invents topics.
    """
    syllabus_hints: list[str] = []
    fallback_hints: list[str] = []
    seen: set[str] = set()

    for txt in texts:
        section_mode: Literal["neutral", "syllabus", "excluded"] = "neutral"
        for raw_line in (txt or "").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            # Detect markdown headings (##, ###, ####) to track section context
            if stripped.startswith("#"):
                heading = stripped.lstrip("#").replace("**", "").strip(" :.-")
                if _EXCLUDED_HEADING_RE.search(heading):
                    section_mode = "excluded"
                elif _SYLLABUS_HEADING_RE.search(heading):
                    section_mode = "syllabus"
                else:
                    section_mode = "neutral"
                continue

            if section_mode == "excluded":
                continue

            is_bullet_or_module = bool(
                re.match(r"^(?:[*+\-•]|\d+[\.\)])\s+", stripped)
                or re.match(r"^(?:module|unit|session|topic|level|phase)\s*\d*\s*[:\-–]", stripped.lstrip("*# "), re.IGNORECASE)
            )
            if not is_bullet_or_module:
                continue

            cleaned = _clean_topic_candidate(stripped, track_name)
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            if section_mode == "syllabus":
                syllabus_hints.append(cleaned)
            else:
                fallback_hints.append(cleaned)

    combined = syllabus_hints[:6]
    if len(combined) < 4:
        for h in fallback_hints:
            if len(combined) >= 6:
                break
            combined.append(h)
    return tuple(combined)


def _extract_overview_snippet(texts: list[str]) -> str:
    for txt in texts:
        for line in (txt or "").splitlines():
            clean = re.sub(r"^[#*\-•+\s]+", "", line).strip()
            if len(clean) >= 35 and not clean.startswith("![") and "http" not in clean and ">" not in clean:
                return clean[:220]
    return ""


def _load_programs_yaml_meta() -> dict[str, dict]:
    if not _PROGRAMS_YAML.is_file():
        return {}
    raw = yaml.safe_load(_PROGRAMS_YAML.read_text(encoding="utf-8")) or {}
    return {
        str(p["id"]): p
        for p in (raw.get("programs") or [])
        if isinstance(p, dict) and p.get("id")
    }


def _extract_diploma_specializations(
    diploma_chunks: list[dict],
) -> list[ExtractedTrack]:
    """Extract the 4 Engineering Diploma and 3 Professional Diploma specializations from chunk text."""
    results: list[ExtractedTrack] = []
    for c in diploma_chunks:
        meta = c.get("metadata") or {}
        if (meta.get("record_type") or c.get("record_type")) != "initiative_section":
            continue
        title = str(meta.get("title") or c.get("title") or "").strip()
        text = str(c.get("text") or "")
        cid = str(c.get("id") or c.get("chunk_id") or "")

        if title == "Engineering Diploma":
            init_id = "diploma-engineering"
            url = "https://www.nti.sci.eg/dip/dipEng.html"
        elif title == "Professional Diploma in Engineering":
            init_id = "diploma-professional"
            url = "https://www.nti.sci.eg/dip/dipPro.html"
        else:
            continue

        # Parse bullet items under "specializations:" (`+ Name.`)
        m_sec = re.search(r"specializations\s*:\s*\n((?:\s+\+\s+[^\n]+\n?)+)", text, re.I)
        if not m_sec:
            continue
        for raw_line in m_sec.group(1).splitlines():
            spec = re.sub(r"^\s*\+\s*", "", raw_line).strip().rstrip(".")
            spec = re.sub(r"-\s+", "-", spec)  # normalize "AI- Powered" -> "AI-Powered"
            if not spec:
                continue
            tid = f"{init_id}-{_slugify(spec)}"
            # Only extract real topics present in the diploma chunk; do NOT invent synthetic topics.
            extracted_topics = _extract_topic_hints([text], spec)
            results.append(
                ExtractedTrack(
                    id=tid,
                    initiative_id=init_id,
                    name=spec,
                    entry_type="diploma_specialization",
                    interview_eligible=True,
                    categories=(title,),
                    url=url,
                    source_chunk_id=cid,
                    topic_hints=extracted_topics,
                    overview_snippet=f"Postgraduate {title} specialization in {spec} (30/24 credit hours, technical interview required).",
                )
            )
    return results


def _extract_international_academies(academy_chunks: list[dict]) -> list[ExtractedTrack]:
    """Extract the 12 vendor academy programs from ``nti-international-academies`` chunks (classified as academy_program)."""
    results: list[ExtractedTrack] = []
    patterns = (
        ("Red Hat Academy", "Red Hat Academy"),
        ("VMware IT Academy", "VMware IT Academy"),
        ("AWS Academy", "AWS Academy"),
        ("Cisco Networking Academy Program (CNAP)", "Cisco Networking Academy"),
        ("Huawei ICT Academy", "Huawei ICT Academy"),
        ("Fortinet Network Security Expert (NSE)", "Fortinet Network Security Expert"),
        ("IBM Skills Build for Academia", "IBM Skills Build"),
        ("Splunk Academic Alliance", "Splunk Academic Alliance"),
        ("Tejas Networks Training", "Tejas Networks"),
        ("EC-Council Academy", "EC-Council"),
        ("Koinonia Academy", "KOINONIA ENTERPRISES"),
        ("Sophos Academy", "Sophos training programs"),
    )
    seen: set[str] = set()
    for c in academy_chunks:
        meta = c.get("metadata") or {}
        if (meta.get("record_type") or c.get("record_type")) != "initiative_section":
            continue
        text = str(c.get("text") or "")
        cid = str(c.get("id") or c.get("chunk_id") or "")
        for display_name, marker in patterns:
            if marker.lower() in text.lower() and display_name not in seen:
                seen.add(display_name)
                results.append(
                    ExtractedTrack(
                        id=f"international-academies-{_slugify(display_name)}",
                        initiative_id="international-academies",
                        name=display_name,
                        entry_type="academy_program",
                        interview_eligible=False,
                        categories=("International Academies",),
                        url="https://www.nti.sci.eg/vendor_academies.html",
                        source_chunk_id=cid,
                        overview_snippet=_extract_overview_snippet([text]),
                    )
                )
                break
    return results


def _extract_ccie_exam_tracks(ccie_chunks: list[dict]) -> list[ExtractedTrack]:
    """Extract the 7 CCIE exam tracks from ``nti-ccie-mobile-lab`` chunks (classified as exam_specialization)."""
    results: list[ExtractedTrack] = []
    for c in ccie_chunks:
        text = str(c.get("text") or "")
        cid = str(c.get("id") or c.get("chunk_id") or "")
        m_sec = re.search(
            r"following\s+technology\s+tracks\s*:\s*\n+((?:\*\s+[^\n]+\n?)+)",
            text,
            re.I,
        )
        if not m_sec:
            continue
        for raw_line in m_sec.group(1).splitlines():
            name = re.sub(r"^\*\s+", "", raw_line).strip().rstrip(".")
            if not name:
                continue
            results.append(
                ExtractedTrack(
                    id=f"ccie-mobile-lab-{_slugify(name)}",
                    initiative_id="ccie-mobile-lab",
                    name=name,
                    entry_type="exam_specialization",
                    interview_eligible=False,
                    categories=("CCIE Lab Exam",),
                    url="https://www.nti.sci.eg/ccie.html",
                    source_chunk_id=cid,
                    overview_snippet=f"Cisco CCIE Mobile Lab certification exam track: {name}.",
                )
            )
    return results


def extract_catalog_from_chunks(
    chunks_path: Path | str | None = None,
) -> tuple[list[ExtractedInitiative], list[ExtractedTrack]]:
    """Extract all valid Initiatives and classified Tracks/Specializations directly from ``chunks.jsonl``."""
    path = Path(chunks_path) if chunks_path is not None else DEFAULT_CHUNKS_PATH
    chunks = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prog_meta = _load_programs_yaml_meta()

    by_chunk_init: dict[str, list[dict]] = {}
    for c in chunks:
        meta = c.get("metadata") or {}
        ciid = str(meta.get("initiative_id") or c.get("initiative_id") or "").strip()
        if not ciid or ciid in _NON_PROGRAM_INITIATIVE_IDS:
            continue
        by_chunk_init.setdefault(ciid, []).append(c)

    initiatives: list[ExtractedInitiative] = []
    seen_init_ids: set[str] = set()

    def _add_init(pid: str, ciid: str, fallback_en: str, fallback_ar: str = "", fallback_kind: str = "program") -> None:
        if pid in seen_init_ids:
            return
        seen_init_ids.add(pid)
        pm = prog_meta.get(pid) or {}
        initiatives.append(
            ExtractedInitiative(
                id=pid,
                chunk_initiative_id=ciid,
                name_en=str(pm.get("name_en") or fallback_en).strip(),
                name_ar=str(pm.get("name_ar") or fallback_ar or fallback_en).strip(),
                kind=str(pm.get("kind") or fallback_kind).strip(),
                source_url=str(pm.get("source_url") or "").strip(),
            )
        )

    for ciid, clist in sorted(by_chunk_init.items()):
        if ciid == "nti-postgraduate-diploma":
            _add_init("diploma-engineering", ciid, "Engineering Diploma", "البرنامج الهندسي", "program")
            _add_init("diploma-professional", ciid, "Professional Diploma in Engineering", "البرنامج المهني", "program")
            continue
        pid = _CHUNK_INIT_TO_ID.get(ciid, ciid)
        sample_name = next(
            (str((c.get("metadata") or {}).get("initiative") or c.get("initiative") or "").strip() for c in clist if (c.get("metadata") or {}).get("initiative") or c.get("initiative")),
            pid,
        )
        _add_init(pid, ciid, sample_name, fallback_ar=("مختبر CCIE المتنقل" if pid == "ccie-mobile-lab" else sample_name))

    # 1. Structured training tracks (`record_type == "track"`)
    grouped_tracks: dict[tuple[str, str], list[dict]] = {}
    for ciid, clist in by_chunk_init.items():
        pid = _CHUNK_INIT_TO_ID.get(ciid)
        if not pid:
            continue
        for c in clist:
            meta = c.get("metadata") or {}
            if (meta.get("record_type") or c.get("record_type")) != "track":
                continue
            tname = str(meta.get("track_name") or c.get("track_name") or "").strip()
            if not tname:
                continue
            grouped_tracks.setdefault((pid, tname), []).append(c)

    tracks: list[ExtractedTrack] = []
    used_track_ids: set[str] = set()

    for (pid, tname), tchunks in sorted(grouped_tracks.items()):
        tid = f"{pid}-{_slugify(tname)}"
        if tid in used_track_ids:
            continue
        used_track_ids.add(tid)
        first_meta = tchunks[0].get("metadata") or {}
        code = first_meta.get("track_code") or tchunks[0].get("track_code")
        cats = tuple(
            dict.fromkeys(
                str((c.get("metadata") or {}).get("category") or c.get("category") or "").strip()
                for c in tchunks
                if ((c.get("metadata") or {}).get("category") or c.get("category"))
            )
        )
        url = str(
            first_meta.get("url")
            or first_meta.get("source_url")
            or tchunks[0].get("url")
            or ""
        ).strip()
        cid = str(tchunks[0].get("id") or tchunks[0].get("chunk_id") or "")
        texts = [str(c.get("text") or "") for c in tchunks]
        tracks.append(
            ExtractedTrack(
                id=tid,
                initiative_id=pid,
                name=tname,
                entry_type="training_track",
                interview_eligible=True,
                code=str(code).strip() if code else None,
                categories=cats,
                url=url,
                source_chunk_id=cid,
                topic_hints=_extract_topic_hints(texts, tname),
                overview_snippet=_extract_overview_snippet(texts),
            )
        )

    # 2. Text-extracted diploma specializations (7 eligible), vendor academies (12 excluded), CCIE exam tracks (7 excluded)
    for extra in (
        *_extract_diploma_specializations(by_chunk_init.get("nti-postgraduate-diploma", [])),
        *_extract_international_academies(by_chunk_init.get("nti-international-academies", [])),
        *_extract_ccie_exam_tracks(by_chunk_init.get("nti-ccie-mobile-lab", [])),
    ):
        if extra.id not in used_track_ids:
            used_track_ids.add(extra.id)
            tracks.append(extra)

    return initiatives, tracks
