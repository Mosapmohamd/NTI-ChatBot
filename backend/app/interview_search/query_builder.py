"""Strict NTI program & track resolution backed by the official catalog, plus multi-query construction.

Primary source of truth (read-only):
- ``backend/app/catalog/programs.yaml`` (approved official NTI programs)
- ``backend/app/catalog/tracks.yaml`` (approved official tracks per program)

Guarantees:
- Never prefixes unknown/unrelated names (e.g., "Google") with "NTI".
- Distinguishes ``resolved``, ``ambiguous_program``, and ``unsupported_program``.
- Supports alternative official naming conventions without hardcoding only HireReady.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Literal

import yaml

from app.interview_search.models import InterviewType
from app.interview_search.track_catalog import ChunkTrackEntry, load_chunk_track_catalog

ResolutionStatus = Literal["resolved", "ambiguous_program", "unsupported_program"]

_CATALOG_DIR = Path(__file__).resolve().parents[1] / "catalog"
_PROGRAMS_YAML = _CATALOG_DIR / "programs.yaml"
_TRACKS_YAML = _CATALOG_DIR / "tracks.yaml"

# Explicit additional aliases mapped strictly to catalog program IDs.
# Supplements official ``name_en`` and ``name_ar`` from programs.yaml.
_CATALOG_EXTRA_ALIASES: dict[str, tuple[str, ...]] = {
    "hireready": ("hireready", "hire ready", "dey hireready", "digital egypt youth hireready", "هاير ريدي", "هير ريدي"),
    "creativa": ("creativa", "creativa innovation hubs", "كرياتيفا", "كريتيفا", "مراكز ابداع"),
    "eta": ("eta", "huawei eta", "huawei talent academy", "egyptian talents academy", "nti huawei", "هواوي", "اكاديمية المواهب"),
    "wazeefa-tech": ("wazeefa tech", "wazeefatech", "وظيفة تك"),
    "career-launch": ("career launch", "cit career launch", "كارير لانش"),
    "progig": ("progig", "pro gig", "بروجيج", "برو جيج", "تمويل اللاب توب"),
    "summer-training": ("summer training", "summer internship", "summer internships", "التدريب الصيفي", "تدريب صيفي"),
    "upskilling": ("upskilling", "upskilling programs", "ابسكيلنج", "أبسكيلنج", "رفع المهارات"),
    "diploma-engineering": ("engineering diploma", "4 month", "4 months", "4 month diploma", "دبلومة 4 شهور", "البرنامج الهندسي"),
    "diploma-professional": ("professional diploma", "9 month", "9 months", "9 month diploma", "دبلومة 9 شهور", "البرنامج المهني"),
    "international-academies": ("international academies", "international ict academies", "الاكاديميات الدولية"),
    "specialized-courses": ("specialized courses", "الكورسات المتخصصة"),
    "erp": ("odoo erp", "nti odoo", "erp training", "erp"),
}

# Broad parent initiatives that map to multiple programs (trigger clarification when given alone).
_AMBIGUOUS_MULTI_PROGRAM_TERMS: dict[str, tuple[str, ...]] = {
    "dey": ("hireready", "creativa", "career-launch", "upskilling"),
    "digital egypt youth": ("hireready", "creativa", "career-launch", "upskilling"),
    "شباب مصر الرقمية": ("hireready", "creativa", "career-launch", "upskilling"),
    "diploma": ("diploma-engineering", "diploma-professional"),
    "دبلومة": ("diploma-engineering", "diploma-professional"),
}

_AMBIGUOUS_GENERIC_TERMS = frozenset(
    {
        "",
        "nti",
        "national telecommunication institute",
        "program",
        "programs",
        "track",
        "tracks",
        "course",
        "courses",
        "training",
        "scholarship",
        "interview",
        "البرنامج",
        "برنامج",
        "تراك",
        "المعهد",
    }
)

# Common short aliases for track categories/names.
_TRACK_SHORT_ALIASES: dict[str, tuple[str, ...]] = {
    "artificial intelligence": ("ai", "artificial intelligence", "ml", "machine learning", "الذكاء الاصطناعي"),
    "cybersecurity": ("cybersecurity", "cyber security", "security", "الأمن السيبراني", "أمن سيبراني"),
    "data science": ("data science", "data analysis", "data analytics", "علوم البيانات", "تحليل البيانات"),
    "devops engineering": ("devops", "dev ops", "devops engineering"),
    "software engineering": ("software engineering", "software development", "web development", "هندسة البرمجيات"),
    "cloud computing": ("cloud", "cloud computing", "cloud solutions", "الحوسبة السحابية"),
    "electronics and embedded systems": ("embedded", "embedded systems", "electronics", "pcb", "الأنظمة المدمجة"),
    "network infrastructure and enablers": ("network", "networks", "networking", "ccna", "شبكات"),
    "telecom engineering": ("telecom", "telecommunications", "mobile networks", "5g", "اتصالات"),
}

_INTERVIEW_TYPE_MAP: dict[str, InterviewType] = {
    "technical": "technical",
    "tech": "technical",
    "تقني": "technical",
    "english": "english",
    "انجليزي": "english",
    "إنجليزي": "english",
    "personal": "personal",
    "شخصي": "personal",
    "hr": "hr",
    "behavioral": "hr",
    "soft skills": "hr",
    "other": "other",
}


def _normalize_lookup_text(text: str) -> str:
    """Normalize harmless variations in case, whitespace, dashes, and punctuation."""
    s = (text or "").strip().lower()
    # Replace en/em dashes, hyphens, underscores, slashes, colons with spaces.
    s = re.sub(r"[–—\-_/:,()]+", " ", s)
    # Strip Arabic Alef/diacritics variations.
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = re.sub(r"[\u064b-\u065f\u0640]", "", s)
    # Strip leading "nti " prefix only during alias lookup (NOT to invent NTI programs!).
    s = re.sub(r"\s+", " ", s).strip()
    return s


@dataclass(frozen=True)
class CatalogProgramEntry:
    program_id: str
    canonical_name: str
    name_en: str
    name_ar: str
    aliases: tuple[str, ...]
    track_categories: tuple[str, ...]
    known_tracks: tuple[str, ...]


@lru_cache(maxsize=1)
def load_catalog_programs() -> dict[str, CatalogProgramEntry]:
    """Load approved official NTI programs and tracks read-only from YAML catalogs."""
    if not _PROGRAMS_YAML.is_file():
        return {}

    raw_programs = yaml.safe_load(_PROGRAMS_YAML.read_text(encoding="utf-8")) or {}
    raw_tracks = yaml.safe_load(_TRACKS_YAML.read_text(encoding="utf-8")) if _TRACKS_YAML.is_file() else {}
    raw_tracks = raw_tracks or {}

    tracks_by_prog: dict[str, list[str]] = {}
    for tr in raw_tracks.get("tracks") or []:
        if not isinstance(tr, dict):
            continue
        if not tr.get("approved") or tr.get("needs_review"):
            continue
        pid = str(tr.get("program") or "").strip()
        tname = str(tr.get("name") or "").strip()
        if pid and tname:
            tracks_by_prog.setdefault(pid, []).append(tname)

    entries: dict[str, CatalogProgramEntry] = {}
    for prog in raw_programs.get("programs") or []:
        if not isinstance(prog, dict):
            continue
        if not prog.get("approved") or prog.get("needs_review"):
            continue
        pid = str(prog.get("id") or "").strip()
        name_en = str(prog.get("name_en") or "").strip()
        name_ar = str(prog.get("name_ar") or "").strip()
        if not pid or not name_en:
            continue

        # Build concise canonical display name matching repo conventions.
        if pid == "hireready":
            canonical = "NTI HireReady"
        elif pid == "creativa":
            canonical = "NTI Creativa"
        elif pid == "upskilling":
            canonical = "NTI Upskilling"
        elif pid == "summer-training":
            canonical = "NTI Summer Training"
        elif pid == "career-launch":
            canonical = "NTI Career Launch"
        elif pid == "diploma-engineering":
            canonical = "NTI Engineering Diploma (4-Month)"
        elif pid == "diploma-professional":
            canonical = "NTI Professional Diploma (9-Month)"
        elif name_en.lower().startswith("nti"):
            canonical = name_en
        else:
            canonical = f"NTI {name_en}"

        chunk_catalog = load_chunk_track_catalog()
        chunk_tracks = [t.official_name for t in chunk_catalog.tracks_for_program(pid)]
        chunk_cats = list(chunk_catalog.categories_for_program(pid))

        track_field = str(prog.get("track") or "")
        categories = tuple(
            dict.fromkeys(
                part.strip()
                for part in (*re.split(r"[,;]", track_field), *chunk_cats)
                if part.strip()
            )
        )
        known_tracks = tuple(dict.fromkeys([*chunk_tracks, *tracks_by_prog.get(pid, [])]))

        extra = _CATALOG_EXTRA_ALIASES.get(pid, ())
        aliases = tuple(
            dict.fromkeys(
                a.strip()
                for a in (canonical, name_en, name_ar, pid.replace("-", " "), *extra)
                if a and a.strip()
            )
        )

        entries[pid] = CatalogProgramEntry(
            program_id=pid,
            canonical_name=canonical,
            name_en=name_en,
            name_ar=name_ar,
            aliases=aliases,
            track_categories=categories,
            known_tracks=known_tracks,
        )
    return entries


@dataclass(frozen=True)
class ProgramResolution:
    """Result of strictly validating and resolving user-supplied program/track/type inputs."""

    ok: bool
    resolution_status: ResolutionStatus = "unsupported_program"
    program_id: str | None = None
    canonical_program: str | None = None
    official_name_en: str | None = None
    alternative_names: tuple[str, ...] = ()
    normalized_track: str | None = None
    track_aliases: tuple[str, ...] = ()
    known_tracks: tuple[str, ...] = ()
    track_categories: tuple[str, ...] = ()
    interview_type: InterviewType | None = None
    clarification_message: str | None = None
    resolved_track_entry: ChunkTrackEntry | None = None


def normalize_interview_type(interview_type: str | None) -> InterviewType | None:
    if not interview_type or not interview_type.strip():
        return None
    cleaned = interview_type.strip().lower()
    return _INTERVIEW_TYPE_MAP.get(cleaned, "other")


def _build_track_aliases(track_name: str, entry: CatalogProgramEntry | None) -> tuple[str, ...]:
    norm_t = _normalize_lookup_text(track_name)
    aliases: list[str] = [track_name.strip()]

    for canonical_cat, short_list in _TRACK_SHORT_ALIASES.items():
        norm_short = {_normalize_lookup_text(s) for s in short_list}
        if norm_t == _normalize_lookup_text(canonical_cat) or norm_t in norm_short:
            aliases.append(canonical_cat)
            aliases.extend(short_list)

    if entry is not None:
        # Add matching catalog track names belonging to this category/track.
        for kt in entry.known_tracks:
            norm_kt = _normalize_lookup_text(kt)
            if norm_t == norm_kt or (len(norm_t) >= 2 and re.search(rf"\b{re.escape(norm_t)}\b", norm_kt)):
                aliases.append(kt)
        for cat in entry.track_categories:
            norm_cat = _normalize_lookup_text(cat)
            if norm_t == norm_cat or (len(norm_t) >= 2 and re.search(rf"\b{re.escape(norm_t)}\b", norm_cat)):
                aliases.append(cat)

    return tuple(dict.fromkeys(a.strip() for a in aliases if a and a.strip()))


def resolve_program(
    program_name: str | None,
    track_name: str | None = None,
    interview_type: str | None = None,
) -> ProgramResolution:
    """Strictly resolve an NTI program name against ``programs.yaml``.

    - Unknown or unrelated names (e.g., "Google") are NEVER prefixed with "NTI".
    - Generic or multi-program names (e.g., "NTI", "DEY") return ``ambiguous_program``.
    """
    raw = re.sub(r"\s+", " ", (program_name or "").strip())
    norm = _normalize_lookup_text(raw)
    norm_no_nti = re.sub(r"^nti\s+", "", norm).strip()
    norm_track = re.sub(r"\s+", " ", (track_name or "").strip()) or None
    norm_type = normalize_interview_type(interview_type)

    catalog = load_catalog_programs()

    if not raw or norm in _AMBIGUOUS_GENERIC_TERMS or len(norm_no_nti) < 2:
        examples = ", ".join(
            p.canonical_name.removeprefix("NTI ")
            for pid, p in catalog.items()
            if pid in ("hireready", "creativa", "upskilling", "summer-training", "diploma-engineering")
        ) or "HireReady, Creativa, Upskilling, Summer Training"
        return ProgramResolution(
            ok=False,
            resolution_status="ambiguous_program",
            normalized_track=norm_track,
            interview_type=norm_type,
            clarification_message=(
                f"Please specify the exact official NTI program name (for example: {examples}) "
                "so I can search for relevant published interview experiences."
            ),
        )

    # Delegate program matching to the centralized Shared Program Resolver.
    from app.catalog.program_resolver import resolve_program as shared_resolve_program

    shared_res = shared_resolve_program(raw)
    if shared_res.status == "ambiguous":
        options = [
            catalog[c.program_id].canonical_name
            for c in shared_res.candidates
            if c.program_id in catalog
        ]
        options_str = ", ".join(options) if options else "HireReady, Creativa, Career Launch, Upskilling"
        return ProgramResolution(
            ok=False,
            resolution_status="ambiguous_program",
            normalized_track=norm_track,
            interview_type=norm_type,
            clarification_message=(
                f"'{raw}' refers to multiple NTI programs. Please specify which one you mean: {options_str}."
            ),
        )

    if shared_res.status == "multiple":
        options = [
            catalog[m.program_id].canonical_name
            for m in shared_res.matches
            if m.program_id in catalog
        ]
        options_str = ", ".join(options)
        return ProgramResolution(
            ok=False,
            resolution_status="ambiguous_program",
            normalized_track=norm_track,
            interview_type=norm_type,
            clarification_message=(
                f"'{raw}' mentions multiple NTI programs ({options_str}). Please specify one program."
            ),
        )

    matched_entry: CatalogProgramEntry | None = None
    if shared_res.status == "resolved" and shared_res.program_id in catalog:
        matched_entry = catalog[shared_res.program_id]

    if matched_entry is None:
        return ProgramResolution(
            ok=False,
            resolution_status="unsupported_program",
            normalized_track=norm_track,
            interview_type=norm_type,
            clarification_message=(
                f"'{raw}' does not match any recognized official NTI program in the catalog. "
                "Please specify an official NTI program such as HireReady, Creativa, Career Launch, "
                "Upskilling, Summer Training, Engineering Diploma, Professional Diploma, or Huawei ETA."
            ),
        )

    short_name = matched_entry.canonical_name.removeprefix("NTI ").strip()
    alts = tuple(
        dict.fromkeys(
            a
            for a in (short_name, matched_entry.name_en, *matched_entry.aliases)
            if a and a.lower() != matched_entry.canonical_name.lower()
        )
    )
    # Resolve specific official track against the chunk-derived catalog (e.g. "Agentic AI" -> "Agentic AI Developer")
    # while preserving exact broad category aliases like "AI", "Data Science", "Cybersecurity".
    resolved_track_entry: ChunkTrackEntry | None = None
    resolved_track_name = norm_track
    if norm_track:
        chunk_catalog = load_chunk_track_catalog()
        norm_t_key = _normalize_lookup_text(norm_track)
        is_broad_category_alias = any(
            norm_t_key == _normalize_lookup_text(cat)
            or norm_t_key in {_normalize_lookup_text(s) for s in shorts}
            for cat, shorts in _TRACK_SHORT_ALIASES.items()
        )
        track_match = chunk_catalog.resolve_track(norm_track, program_id=matched_entry.program_id)
        if track_match is not None:
            resolved_track_entry = track_match
            if not is_broad_category_alias:
                resolved_track_name = track_match.official_name

    t_aliases = _build_track_aliases(resolved_track_name, matched_entry) if resolved_track_name else ()
    if resolved_track_entry is not None:
        extra_t_aliases = [
            *resolved_track_entry.aliases,
            *resolved_track_entry.categories,
        ]
        if norm_track and norm_track not in extra_t_aliases:
            extra_t_aliases.append(norm_track)
        t_aliases = tuple(dict.fromkeys([*t_aliases, *extra_t_aliases]))

    return ProgramResolution(
        ok=True,
        resolution_status="resolved",
        program_id=matched_entry.program_id,
        canonical_program=matched_entry.canonical_name,
        official_name_en=matched_entry.name_en,
        alternative_names=alts,
        normalized_track=resolved_track_name,
        track_aliases=t_aliases,
        known_tracks=matched_entry.known_tracks,
        track_categories=matched_entry.track_categories,
        interview_type=norm_type,
        resolved_track_entry=resolved_track_entry,
    )


def build_search_queries(
    resolution: ProgramResolution,
    *,
    language: str | None = None,
    max_queries: int = 6,
) -> list[str]:
    """Construct diverse, language-independent multilingual Path A queries.

    The ``language`` parameter is retained for backward compatibility and does NOT
    restrict search queries to the user's message language. Every request searches
    across Arabic, English, and mixed Arabic-English NTI candidate experiences
    while retaining required NTI/program anchors.
    """
    if not resolution.ok or not resolution.canonical_program:
        return []

    prog = resolution.canonical_program
    short_prog = prog.removeprefix("NTI ").removeprefix("nti ").strip()
    alt = resolution.alternative_names[0] if resolution.alternative_names else short_prog
    track = resolution.normalized_track
    itype = resolution.interview_type

    # English primary & complementary variants (always retaining NTI/program anchors).
    en_primary = (
        f'"{prog}" "{track}" Egypt interview experience'
        if track
        else f'"{prog}" Egypt interview experience'
    )

    if itype == "technical":
        en_type = f'"{prog}" technical interview questions'
    elif itype == "english":
        en_type = f'"{prog}" English interview experience questions'
    elif itype in ("personal", "hr"):
        en_type = f'"{prog}" personal HR interview questions'
    else:
        en_type = f'"{prog}" interview questions'

    # Alternative official naming convention query.
    if resolution.program_id in ("hireready", "creativa", "career-launch", "upskilling"):
        en_alt = f'"Digital Egypt Youth" "{short_prog}" interview'
    elif resolution.official_name_en and resolution.official_name_en.lower() != prog.lower():
        en_alt = f'"{resolution.official_name_en}" interview experience'
    elif alt and alt.lower() != prog.lower():
        en_alt = f'NTI "{alt}" interview questions experience'
    else:
        en_alt = f'"{prog}" interview questions'

    en_candidates: list[str] = [
        en_primary,
        en_type,
        en_alt,
        f'site:linkedin.com/posts "{short_prog}" NTI interview',
    ]
    if track:
        en_candidates.append(f'"{short_prog}" NTI {track} technical interview')
    if not track:
        en_candidates.append(f'"{prog}" actual interview questions')

    # Arabic / mixed Arabic-English variants (always retaining NTI + program anchors).
    ar_primary = (
        f'تجربتي انترفيو NTI "{short_prog}" "{track}" أسئلة'
        if track
        else f'تجربتي انترفيو NTI "{short_prog}" أسئلة'
    )
    ar_secondary = f'مقابلة NTI "{short_prog}" أسئلة انترفيو'

    # Language-independent deterministic interleaving regardless of ``language``:
    #   budget 1 -> [AR/mixed primary]
    #   budget 2 -> [AR/mixed primary, EN primary]
    #   budget 3 -> [AR/mixed primary, EN primary, AR secondary]
    #   budget 4+ -> remaining EN variants (type, official alt, LinkedIn, track)
    candidates = [ar_primary, en_candidates[0], ar_secondary, *en_candidates[1:]]

    deduped: list[str] = []
    seen: set[str] = set()
    for q in candidates:
        norm = re.sub(r"\s+", " ", q.strip()).lower()
        if norm and norm not in seen:
            seen.add(norm)
            deduped.append(q.strip())
        if len(deduped) >= max(1, max_queries):
            break
    return deduped


# Supported track-specific topic templates for independent Path B (Common Interview Questions).
# Deliberately excludes NTI/HireReady anchors so general high-quality track prep sources are retrieved.
# Unsupported tracks return [] (never silently mapped to AI or Data Science).
_COMMON_TRACK_QUERY_TOPICS: dict[str, tuple[str, ...]] = {
    "artificial intelligence": (
        "common AI machine learning technical interview questions",
        "frequently asked deep learning NLP interview questions",
    ),
    "data science": (
        "common data science statistics python SQL interview questions",
        "frequently asked machine learning data analysis interview questions",
    ),
    "cybersecurity": (
        "common cybersecurity technical interview questions",
        "frequently asked network security SOC interview questions",
    ),
    "devops engineering": (
        "common DevOps Docker Kubernetes CI/CD interview questions",
        "frequently asked Linux cloud DevOps interview questions",
    ),
    "cloud computing": (
        "common cloud computing AWS Azure technical interview questions",
        "frequently asked cloud architecture interview questions",
    ),
    "software engineering": (
        "common software engineering OOP data structures interview questions",
        "frequently asked backend system design interview questions",
    ),
    "electronics and embedded systems": (
        "common embedded systems microcontroller technical interview questions",
        "frequently asked C firmware RTOS interview questions",
    ),
    "network infrastructure and enablers": (
        "common computer networking CCNA TCP IP interview questions",
        "frequently asked routing switching network interview questions",
    ),
    "telecom engineering": (
        "common telecom wireless mobile networks 5G interview questions",
        "frequently asked telecommunications engineering interview questions",
    ),
}


_COMMON_TRACK_QUERY_TOPICS_AR: dict[str, tuple[str, ...]] = {
    "artificial intelligence": (
        "أسئلة مقابلات الذكاء الاصطناعي وتعلم الآلة الشائعة",
        "أسئلة انترفيو AI machine learning تقنية",
    ),
    "data science": (
        "أسئلة مقابلات علم البيانات وتحليل البيانات الشائعة",
        "أسئلة انترفيو data science SQL python تقنية",
    ),
    "cybersecurity": (
        "أسئلة مقابلات الأمن السيبراني الشائعة",
    ),
    "devops engineering": (
        "أسئلة مقابلات DevOps Docker Kubernetes الشائعة",
    ),
    "cloud computing": (
        "أسئلة مقابلات الحوسبة السحابية الشائعة",
    ),
    "software engineering": (
        "أسئلة مقابلات هندسة البرمجيات وهياكل البيانات الشائعة",
    ),
    "electronics and embedded systems": (
        "أسئلة مقابلات الأنظمة المدمجة والإلكترونيات الشائعة",
    ),
    "network infrastructure and enablers": (
        "أسئلة مقابلات الشبكات CCNA الشائعة",
    ),
    "telecom engineering": (
        "أسئلة مقابلات هندسة الاتصالات الشائعة",
    ),
}


def build_common_search_queries(
    resolution: ProgramResolution,
    *,
    language: str | None = None,
    max_queries: int = 2,
) -> list[str]:
    """Build independent, language-independent multilingual Path B queries.

    - The ``language`` parameter is retained for backward compatibility and does NOT
      restrict retrieval to Arabic or English.
    - Interleaves English and Arabic/mixed track-specific interview-question queries.
    - NEVER requires NTI or HireReady mentions.
    - Returns ``[]`` if no track is specified or if the track does not match a known
      supported track/category (never silently maps unsupported tracks to AI/Data Science).
    """
    if not resolution.ok or not resolution.normalized_track or max_queries <= 0:
        return []

    norm_t = _normalize_lookup_text(resolution.normalized_track)
    matched_key: str | None = None

    for canonical_cat, short_list in _TRACK_SHORT_ALIASES.items():
        if canonical_cat not in _COMMON_TRACK_QUERY_TOPICS:
            continue
        norm_short = {_normalize_lookup_text(s) for s in short_list}
        if norm_t == _normalize_lookup_text(canonical_cat) or norm_t in norm_short:
            matched_key = canonical_cat
            break

    # Also match official catalog categories/track names only when unambiguous.
    if matched_key is None:
        for cat_key in _COMMON_TRACK_QUERY_TOPICS:
            norm_cat = _normalize_lookup_text(cat_key)
            if norm_t == norm_cat:
                matched_key = cat_key
                break

    if matched_key is None:
        # Generic chunk-catalog fallback: allow ANY valid official track extracted from
        # chunks.jsonl to generate multilingual Common Search queries using its official name
        # (never silently mapping unknown/unsupported tracks).
        track_entry = resolution.resolved_track_entry
        if track_entry is None:
            track_entry = load_chunk_track_catalog().resolve_track(
                resolution.normalized_track,
                program_id=resolution.program_id,
            )
        if track_entry is None:
            return []

        official_track = track_entry.official_name
        en_topics = [
            f"common {official_track} technical interview questions",
            f"frequently asked {official_track} interview questions",
        ]
        ar_topics = [
            f"أسئلة مقابلات {official_track} الشائعة",
        ]
        if resolution.interview_type == "english":
            en_topics.insert(0, "common English technical interview introduction questions")
    else:
        en_topics = list(_COMMON_TRACK_QUERY_TOPICS[matched_key])
        ar_topics = list(_COMMON_TRACK_QUERY_TOPICS_AR.get(matched_key, ()))
        # Honor requested interview type hint gently when English/HR is explicitly requested.
        if resolution.interview_type == "english":
            en_topics.insert(0, "common English technical interview introduction questions")

    # Language-independent interleaving: [EN primary, AR/mixed primary, EN secondary, AR secondary].
    topics: list[str] = []
    max_len = max(len(en_topics), len(ar_topics))
    for i in range(max_len):
        if i < len(en_topics):
            topics.append(en_topics[i])
        if i < len(ar_topics):
            topics.append(ar_topics[i])

    # Never duplicate; respect budget.
    deduped: list[str] = []
    seen: set[str] = set()
    for q in topics:
        norm_q = re.sub(r"\s+", " ", q.strip()).lower()
        if norm_q and norm_q not in seen:
            seen.add(norm_q)
            deduped.append(q.strip())
        if len(deduped) >= max_queries:
            break
    return deduped


def allocate_dual_path_queries(
    resolution: ProgramResolution,
    *,
    language: str | None = None,
    max_queries: int = 6,
) -> tuple[list[str], list[str]]:
    """Deterministically allocate ``max_queries`` across ``(actual_queries, common_queries)``.

    Allocation table (when a supported track is resolved):
      - budget 1 -> 1 actual, 0 common
      - budget 2 -> 1 actual, 1 common
      - budget 3 -> 2 actual, 1 common
      - budget 4 -> 2 actual, 2 common
      - budget 5 -> 3 actual, 2 common
      - budget 6 -> 4 actual, 2 common (default)
    If no supported track is resolved, all budget goes to ``actual_queries``.
    """
    budget = max(1, int(max_queries))
    common_candidates = build_common_search_queries(resolution, language=language, max_queries=2)
    if not common_candidates or budget == 1:
        return build_search_queries(resolution, language=language, max_queries=budget), []

    if budget == 2:
        common_budget = 1
    elif budget == 3:
        common_budget = 1
    else:
        common_budget = min(2, len(common_candidates))

    actual_budget = budget - common_budget
    actual_queries = build_search_queries(resolution, language=language, max_queries=actual_budget)
    common_queries = common_candidates[:common_budget]
    return actual_queries, common_queries
