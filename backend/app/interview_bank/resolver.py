"""General-purpose deterministic Initiative & Track Resolver for the Interview Question Bank.

Design principles:
- Dynamic SQLite-backed catalog: reads Initiatives and eligible Tracks/Specializations
  directly from SQLite on every call (zero in-memory caching of DB rows), so rows added
  or edited via DB Browser for SQLite or SQL resolve immediately without modifying Python code.
- Zero special-case rules for any single Track or Initiative: works uniformly across all
  initiatives and eligible tracks/specializations using ``terminology.py``.
- Strictly deterministic 5-tier matching hierarchy (NO unrestricted fuzzy matching):
  1. Exact normalized official name.
  2. Exact normalized stored alias / track code.
  3. Exact match using dynamically derived aliases (original + bilingual-expanded query).
  4. Generic technical terminology & Arabic transliteration matching.
  5. Controlled multi-token overlap (>= 2 distinctive technical tokens).
- Clear session memory priority:
  1. Explicit Track mentioned in the current message / ``track_hint`` (NEVER silently falls
     back to a stale ``held_track_id`` if unresolved!).
  2. Valid clarification selection from initiative-scoped ``held_candidate_track_ids``.
  3. Previously selected ``held_track_id`` ONLY when no new Track is requested and the
     initiative matches.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

from app.interview_bank.catalog_extractor import extract_catalog_from_chunks
from app.interview_bank.db import (
    DEFAULT_DB_PATH,
    InitiativeRecord,
    TrackRecord,
    list_initiatives_from_db,
    list_tracks_from_db,
)
from app.interview_bank.terminology import (
    GENERIC_TECH_TERMINOLOGY,
    arabic_token_variants,
    expand_bilingual_query,
    extract_canonical_tech_terms,
    normalize_tech_text,
    phrase_in_tokens,
)
from app.retrieval.normalize import load_aliases

ResolutionStatus = Literal[
    "resolved",
    "ambiguous_track",
    "ambiguous_initiative",
    "need_initiative",
    "need_track",
    "unknown_track",
]

_PAREN_RE = re.compile(r"\(([^()]{2,40})\)")
_DURATION_TAG_RE = re.compile(r"\(\s*\d+\s*(?:hours?|hrs?|days?|weeks?|months?)\s*\)", re.IGNORECASE)
_ROLE_SUFFIX_RE = re.compile(
    r"\s+(?:developer|engineer|engineering|specialist|administrator|architect|analyst|technician|professional)$",
    re.IGNORECASE,
)

# Overly generic words that must NEVER stand alone as derived track aliases or trigger Tier-5 overlap.
_GENERIC_STOP_TOKENS: frozenset[str] = frozenset({
    "introduction", "fundamentals", "fundamental", "basics", "basic", "advanced",
    "professional", "applied", "engineering", "technology", "technologies", "development",
    "design", "management", "program", "programs", "course", "courses", "track", "tracks",
    "level", "part", "skills", "essentials", "core", "modern", "enterprise", "solutions",
    "systems", "system", "services", "operations", "specialist", "developer", "engineer",
    "for", "and", "the", "with", "using", "in", "of", "to", "on", "by", "from", "an", "a",
    "career", "accelerator", "freelance", "bootcamp", "training", "industry",
})

# Conversational filler words (Arabic & English) stripped when detecting whether a user message
# contains an explicit new Track request vs. a pure filter/follow-up (e.g., "هاتلي أسئلة Advanced").
_RAW_CONVERSATIONAL_FILLERS: tuple[str, ...] = (
    # Arabic
    "عايز", "عايزه", "عاوزه", "عاوز", "اريد", "محتاج", "محتاجه", "ممكن", "لو", "سمحت", "طيب", "تمام", "ماشي", "يلا",
    "هات", "هاتلي", "اعطني", "اديني", "اجهز", "أجهز", "اتجهز", "أستعد", "استعد", "اتدرب", "أتدرب", "نجهز", "نتدرب",
    "أسئلة", "اسئله", "سؤال", "انترفيو", "للانترفيو", "مقابلة", "المقابلة", "للمقابلة", "تراك", "التراك", "مسار",
    "المسار", "برنامج", "البرنامج", "منحة", "مبادرة", "في", "من", "عن", "على", "الى", "ل",
    "عنها", "عنه", "فيه", "فيها", "مستوى", "نوع", "كمان", "تاني", "ثانية", "اكتر", "اكثر",
    "غيرها", "بتدريب", "تدريب", "تدريبية", "شائعة", "المعهد", "nti",
    # English
    "i", "want", "need", "give", "me", "show", "get", "some", "more", "please", "can", "you",
    "interview", "question", "questions", "practice", "prep", "preparation", "track", "tracks",
    "program", "initiative", "for", "in", "of", "on", "about", "the", "a", "an", "to", "with",
    "level", "category", "type", "only", "just", "filter", "by", "from",
)
_CONVERSATIONAL_FILLERS: frozenset[str] = frozenset(
    tok for w in _RAW_CONVERSATIONAL_FILLERS for tok in normalize_tech_text(w).split() if tok
)

# Mapping from aliases.yaml normalized English keys -> canonical SQLite initiative IDs.
_ALIASES_YAML_KEY_TO_ID: dict[str, str] = {
    "hireready": "hireready",
    "upskilling programs": "upskilling",
    "international academies": "international-academies",
    "creativa innovation hubs": "creativa",
    "wazeefa tech": "wazeefa-tech",
    "progig": "progig",
    "cit career launch": "career-launch",
    "specialized courses": "specialized-courses",
    "nti huawei egyptian talents academy": "eta",
    "summer internships program": "summer-training",
}

# Verified Arabic & English aliases per canonical initiative ID.
_INITIATIVE_EXTRA_ALIASES: dict[str, tuple[str, ...]] = {
    "hireready": ("hireready", "hire ready", "nti hireready", "dey hireready", "هاير ريدي", "هير ريدي", "ترين تو هاير"),
    "creativa": ("creativa", "nti creativa", "dey creativa", "creativa hubs", "كرياتيفا", "كريتيفا", "مراكز ابداع"),
    "eta": ("eta", "huawei eta", "nti huawei", "هواوي", "اكاديمية هواوي", "اكاديمية المواهب", "ايتا"),
    "wazeefa-tech": ("wazeefa tech", "wazeefatech", "wazeefa", "وظيفة تك", "وظيفة تيك"),
    "career-launch": ("career launch", "cit career launch", "كارير لانش", "كرير لانش", "كارير لونش"),
    "progig": ("progig", "pro gig", "بروجيج", "برو جيج", "تمويل اللاب توب", "تمويل اللابتوب"),
    "summer-training": ("summer training", "summer internship", "summer internships", "التدريب الصيفي", "تدريب صيفي", "سمر تريننج", "سمر ترينينج"),
    "upskilling": ("upskilling", "upskilling programs", "evening upskilling", "ابسكيلنج", "ابسكيلينج", "اب سكيلنج", "رفع المهارات", "التدريب المسائي"),
    "diploma-engineering": ("engineering diploma", "4 month", "4 months", "4 month diploma", "دبلومة 4 شهور", "الدبلومة الهندسية", "البرنامج الهندسي", "دبلوم هندسة الاتصالات"),
    "diploma-professional": ("professional diploma", "9 month", "9 months", "9 month diploma", "دبلومة 9 شهور", "الدبلومة المهنية", "البرنامج المهني"),
    "international-academies": ("international academies", "الاكاديميات الدولية", "الاكاديميات العالمية"),
    "specialized-courses": ("specialized courses", "الكورسات المتخصصة", "كورسات متخصصة"),
    "erp": ("erp", "odoo erp", "nti odoo", "nti erp", "كورسات erp", "كورسات اودو"),
    "ccie-mobile-lab": ("ccie", "ccie mobile lab", "معمل ccie", "اختبار ccie"),
}

_AMBIGUOUS_UMBRELLAS: dict[str, tuple[str, ...]] = {
    "dey": ("hireready", "creativa", "career-launch", "upskilling"),
    "digital egypt youth": ("hireready", "creativa", "career-launch", "upskilling"),
    "شباب مصر الرقمية": ("hireready", "creativa", "career-launch", "upskilling"),
    "diploma": ("diploma-engineering", "diploma-professional"),
    "دبلومة": ("diploma-engineering", "diploma-professional"),
    "الدبلومة": ("diploma-engineering", "diploma-professional"),
    "الدراسات العليا": ("diploma-engineering", "diploma-professional"),
    "postgraduate diploma": ("diploma-engineering", "diploma-professional"),
}

_CATEGORY_FILTER_MAP: dict[str, tuple[str, ...]] = {
    "Fundamentals": ("fundamentals", "fundamental", "basics", "basic", "اساسيات", "الاساسيات"),
    "Technical": ("technical", "tech", "تقني", "تقنية", "تكنيكال"),
    "Practical": ("practical", "hands on", "scenario", "عملي", "عملية", "تطبيقي"),
    "Problem Solving": ("problem solving", "coding", "algorithm", "algorithms", "حل المشكلات", "خوارزميات"),
    "HR & Behavioral": ("hr", "behavioral", "behavioural", "soft skills", "personal", "شخصي", "سلوكي", "اتش ار"),
}

_DIFFICULTY_FILTER_MAP: dict[str, tuple[str, ...]] = {
    "Beginner": ("beginner", "easy", "junior", "entry", "مبتدئ", "سهل", "سهلة"),
    "Intermediate": ("intermediate", "medium", "mid", "متوسط", "متوسطة"),
    "Advanced": ("advanced", "hard", "senior", "expert", "متقدم", "متقدمة", "صعب", "صعبة"),
}

_FILTER_PHRASE_TOKENS: frozenset[str] = frozenset(
    tok
    for mp in (_CATEGORY_FILTER_MAP, _DIFFICULTY_FILTER_MAP)
    for phrases in mp.values()
    for ph in phrases
    for tok in normalize_tech_text(ph).split()
)


def normalize_text(text: str) -> str:
    """Normalize Arabic/English text while preserving technical tokens (C#, C++, .NET, UI/UX)."""
    return normalize_tech_text(text)


def resolve_category_filter(text: str | None) -> str | None:
    """Extract an optional question category filter from user text or structured argument."""
    norm = normalize_text(text or "")
    if not norm:
        return None
    toks = norm.split()
    vsets = [arabic_token_variants(t) for t in toks]
    for canonical, phrases in _CATEGORY_FILTER_MAP.items():
        for ph in phrases:
            pt = tuple(normalize_text(ph).split())
            if phrase_in_tokens(pt, toks, vsets):
                return canonical
    return None


def resolve_difficulty_filter(text: str | None) -> str | None:
    """Extract an optional difficulty filter from user text or structured argument."""
    norm = normalize_text(text or "")
    if not norm:
        return None
    toks = norm.split()
    vsets = [arabic_token_variants(t) for t in toks]
    for canonical, phrases in _DIFFICULTY_FILTER_MAP.items():
        for ph in phrases:
            pt = tuple(normalize_text(ph).split())
            if phrase_in_tokens(pt, toks, vsets):
                return canonical
    return None


@dataclass(frozen=True)
class _TrackMatchData:
    official_norm: str
    stored_aliases: tuple[str, ...]
    derived_aliases: tuple[str, ...]
    distinctive_tokens: frozenset[str]
    category_text: str


@dataclass(frozen=True)
class _CatalogIndex:
    initiatives_by_id: dict[str, InitiativeRecord]
    tracks_by_id: dict[str, TrackRecord]
    tracks_by_initiative: dict[str, tuple[TrackRecord, ...]]
    init_phrases: list[tuple[tuple[str, ...], str]]
    init_compact: dict[str, str]
    umbrella_phrases: list[tuple[tuple[str, ...], tuple[str, ...]]]
    track_data_by_id: dict[str, _TrackMatchData]


def _is_valid_derived_alias(norm_alias: str, official_norm: str) -> bool:
    if not norm_alias or norm_alias == official_norm:
        return False
    toks = norm_alias.split()
    # Reject single generic stopwords or 1-char tokens
    if len(norm_alias) < 2:
        return False
    if len(toks) == 1 and (len(toks[0]) < 3 and toks[0] not in {"ai", "ml", "dl", "cv", "bi", "qa", "ui", "ux", "2d", "3d", "5g", "4g"}):
        return False
    if len(toks) == 1 and toks[0] in _GENERIC_STOP_TOKENS:
        return False
    if all(t in _GENERIC_STOP_TOKENS for t in toks):
        return False
    return True


def derive_track_aliases(track: TrackRecord) -> tuple[str, ...]:
    """Dynamically derive normalized aliases from a Track's official name (zero hardcoding)."""
    official_norm = normalize_text(track.name)
    cleaned_name = _DURATION_TAG_RE.sub("", track.name).strip()

    raw: list[str] = []
    if cleaned_name and cleaned_name != track.name:
        raw.append(cleaned_name)

    # Strip parentheticals & extract inner acronyms (e.g., "Natural Language Processing (NLP)" -> "NLP")
    stripped = re.sub(r"\s*\([^()]*\)\s*", " ", cleaned_name).strip()
    if stripped and stripped.lower() != cleaned_name.lower():
        raw.append(stripped)
    for m in _PAREN_RE.finditer(cleaned_name):
        inner = m.group(1).strip()
        if (
            len(inner) >= 2
            and not re.match(r"^\d+\s*(?:hours?|hrs?|days?|weeks?)$", inner, re.I)
            and not re.match(r"^(?:level|part|phase|stage|module|unit)\s*(?:\d+|[ivx]+)$", inner, re.I)
        ):
            raw.append(inner)

    # Colon prefix/suffix (e.g. "SecOps: Threat Hunting..." -> "SecOps", "SAP ERP: ...")
    if ":" in cleaned_name:
        pref, _, suf = cleaned_name.partition(":")
        if len(pref.strip()) >= 3:
            raw.append(pref.strip())
        if len(suf.strip()) >= 5:
            raw.append(suf.strip())

    # Role-suffix stripped base ("Agentic AI Developer" -> "Agentic AI", "AIOps Engineer" -> "AIOps")
    for base in (cleaned_name, stripped):
        no_role = _ROLE_SUFFIX_RE.sub("", base).strip()
        if no_role and no_role.lower() != base.lower():
            raw.append(no_role)

    # Leading distinctive phrase before " for " / " using " / " and "
    # e.g., "Machine Learning for Data Analysis" -> "Machine Learning"
    # e.g., "Frontend Developer using React.JS" -> "Frontend Developer", "Frontend", "React.JS"
    for sep_re in (r"\s+for\s+", r"\s+using\s+", r"\s+and\s+"):
        if re.search(sep_re, stripped, re.IGNORECASE):
            parts = re.split(sep_re, stripped, maxsplit=1, flags=re.IGNORECASE)
            left = parts[0].strip()
            right = parts[1].strip() if len(parts) > 1 else ""
            if len(left) >= 4:
                raw.append(left)
                left_no_role = _ROLE_SUFFIX_RE.sub("", left).strip()
                if left_no_role and left_no_role.lower() != left.lower():
                    raw.append(left_no_role)
            # For "using <Tech>" (e.g. "using React.JS", "using PHP"), also derive the tech if concise
            if sep_re == r"\s+using\s+" and 3 <= len(right) <= 30 and len(right.split()) <= 3:
                raw.append(right)

    seen: set[str] = set()
    out: list[str] = []
    for a in raw:
        na = normalize_text(a)
        if _is_valid_derived_alias(na, official_norm) and na not in seen:
            seen.add(na)
            out.append(na)
    return tuple(out)


def _build_track_match_data(track: TrackRecord) -> _TrackMatchData:
    official_norm = normalize_text(track.name)
    stored_raw = list(track.aliases)
    if track.code:
        stored_raw.append(track.code)
    stored_aliases = tuple(
        dict.fromkeys(
            na for a in stored_raw if (na := normalize_text(a)) and na != official_norm
        )
    )
    derived_aliases = tuple(
        a for a in derive_track_aliases(track) if a not in stored_aliases
    )
    all_name_toks = [
        t for t in official_norm.split()
        if t not in _GENERIC_STOP_TOKENS and (len(t) >= 3 or t in {"ai", "ml", "dl", "cv", "bi", "qa", "ui", "ux", "2d", "3d", "5g", "4g"})
    ]
    cat_text = " ".join(normalize_text(c) for c in track.categories)
    return _TrackMatchData(
        official_norm=official_norm,
        stored_aliases=stored_aliases,
        derived_aliases=derived_aliases,
        distinctive_tokens=frozenset(all_name_toks),
        category_text=cat_text,
    )


def _load_catalog_rows(
    db_path: Path | str | None = None,
) -> tuple[list[InitiativeRecord], list[TrackRecord]]:
    """Load initiatives and interview-eligible tracks dynamically from SQLite (zero cache)."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if path.exists():
        inits = list_initiatives_from_db(path)
        tracks = list_tracks_from_db(path, eligible_only=True)
        if inits:
            return inits, tracks

    ext_inits, ext_tracks = extract_catalog_from_chunks()
    inits = [
        InitiativeRecord(
            id=i.id,
            name_en=i.name_en,
            name_ar=i.name_ar,
            kind=i.kind,
            source_url=i.source_url,
            aliases=i.aliases,
        )
        for i in ext_inits
    ]
    tracks = [
        TrackRecord(
            id=t.id,
            initiative_id=t.initiative_id,
            name=t.name,
            entry_type=t.entry_type,
            interview_eligible=t.interview_eligible,
            code=t.code,
            categories=t.categories,
            url=t.url,
            aliases=(),
            source_chunk_id=t.source_chunk_id,
        )
        for t in ext_tracks
        if t.interview_eligible
    ]
    return inits, tracks


def _load_index(db_path: Path | str | None = None) -> _CatalogIndex:
    initiatives, tracks = _load_catalog_rows(db_path)
    initiatives_by_id = {p.id: p for p in initiatives}
    tracks_by_id = {t.id: t for t in tracks}

    by_init: dict[str, list[TrackRecord]] = {}
    for t in tracks:
        by_init.setdefault(t.initiative_id, []).append(t)
    tracks_by_initiative = {pid: tuple(lst) for pid, lst in by_init.items()}

    yaml_by_pid: dict[str, list[str]] = {}
    for norm_en, spellings in load_aliases():
        pid = _ALIASES_YAML_KEY_TO_ID.get(norm_en)
        if pid:
            yaml_by_pid.setdefault(pid, []).append(norm_en)
            yaml_by_pid[pid].extend(spellings)

    init_phrases: list[tuple[tuple[str, ...], str]] = []
    init_compact: dict[str, str] = {}
    compact_collisions: set[str] = set()
    for p in initiatives:
        raw_aliases = [
            p.name_en,
            p.name_ar,
            p.id.replace("-", " "),
            *p.aliases,
            *yaml_by_pid.get(p.id, ()),
            *_INITIATIVE_EXTRA_ALIASES.get(p.id, ()),
        ]
        seen_a: set[str] = set()
        for a in raw_aliases:
            na = normalize_text(a)
            if not na or na in seen_a:
                continue
            seen_a.add(na)
            toks = tuple(na.split())
            init_phrases.append((toks, p.id))
            ck = na.replace(" ", "")
            if len(ck) >= 5:
                if ck in init_compact and init_compact[ck] != p.id:
                    compact_collisions.add(ck)
                else:
                    init_compact[ck] = p.id
    for ck in compact_collisions:
        init_compact.pop(ck, None)
    init_phrases.sort(key=lambda item: (len(item[0]), sum(len(t) for t in item[0])), reverse=True)

    umbrella_phrases: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for raw_u, pids in _AMBIGUOUS_UMBRELLAS.items():
        nu = normalize_text(raw_u)
        if nu:
            umbrella_phrases.append((tuple(nu.split()), pids))
    umbrella_phrases.sort(key=lambda item: len(item[0]), reverse=True)

    track_data_by_id = {t.id: _build_track_match_data(t) for t in tracks}
    return _CatalogIndex(
        initiatives_by_id=initiatives_by_id,
        tracks_by_id=tracks_by_id,
        tracks_by_initiative=tracks_by_initiative,
        init_phrases=init_phrases,
        init_compact=init_compact,
        umbrella_phrases=umbrella_phrases,
        track_data_by_id=track_data_by_id,
    )


def _detect_initiatives(text: str, idx: _CatalogIndex) -> tuple[list[str], tuple[str, ...] | None]:
    """Return ``(matched_initiative_ids, ambiguous_umbrella_pids_or_None)``."""
    norm = normalize_text(text)
    if not norm:
        return [], None
    toks = norm.split()
    vsets = [arabic_token_variants(t) for t in toks]

    matched: list[str] = []
    for atoks, pid in idx.init_phrases:
        if pid in matched:
            continue
        if phrase_in_tokens(atoks, toks, vsets):
            matched.append(pid)

    for i, vs in enumerate(vsets):
        for v in vs:
            if len(v) >= 5 and v in idx.init_compact:
                pid = idx.init_compact[v]
                if pid not in matched:
                    matched.append(pid)
        if i + 1 < len(vsets):
            for v1 in vs:
                for v2 in vsets[i + 1]:
                    pair = f"{v1}{v2}"
                    if len(pair) >= 5 and pair in idx.init_compact:
                        pid = idx.init_compact[pair]
                        if pid not in matched:
                            matched.append(pid)

    if matched:
        return matched, None

    for utoks, cand_pids in idx.umbrella_phrases:
        if phrase_in_tokens(utoks, toks, vsets):
            return [], cand_pids
    return [], None


def _extract_residual_track_phrase(message: str, idx: _CatalogIndex) -> str | None:
    """Detect if ``message`` contains substantive text beyond initiative names, filters, and fillers.

    Used to distinguish a pure follow-up filter (e.g. ``"هاتلي أسئلة Advanced"`` -> ``None``)
    from an explicit new Track request (e.g. ``"عايز أسئلة تراك بلوك تشين في كرياتيفا"`` -> ``"بلوك تشين"``)
    so a stale ``held_track_id`` is NEVER reused when the user asked for a different Track!
    """
    norm = normalize_text(message)
    if not norm:
        return None
    toks = norm.split()
    vsets = [arabic_token_variants(t) for t in toks]
    consumed: set[int] = set()

    # Mark tokens belonging to any matched initiative phrase or compact initiative alias
    for atoks, _pid in idx.init_phrases:
        n = len(atoks)
        for i in range(len(toks) - n + 1):
            if atoks[0] in vsets[i] and all(
                atoks[j] == toks[i + j] or atoks[j] in vsets[i + j] for j in range(1, n)
            ):
                consumed.update(range(i, i + n))
    for i, vs in enumerate(vsets):
        if any(len(v) >= 5 and v in idx.init_compact for v in vs):
            consumed.add(i)
        if i + 1 < len(vsets):
            if any(len(f"{v1}{v2}") >= 5 and f"{v1}{v2}" in idx.init_compact for v1 in vs for v2 in vsets[i + 1]):
                consumed.add(i)
                consumed.add(i + 1)

    residual: list[str] = []
    for i, tok in enumerate(toks):
        if i in consumed:
            continue
        variants = vsets[i]
        if any(v in _CONVERSATIONAL_FILLERS or v in _FILTER_PHRASE_TOKENS for v in variants):
            continue
        if len(tok) <= 1 or tok.isdigit():
            continue
        residual.append(tok)

    if not residual:
        return None
    return " ".join(residual)


def _match_phrase_tier(
    toks: list[str],
    vsets: list[tuple[str, ...]],
    pool: list[TrackRecord],
    get_phrases,
    *,
    min_len: int = 2,
) -> list[TrackRecord]:
    """Match tracks in ``pool`` against a phrase list; longest matching phrase wins (ties preserved)."""
    hits: list[tuple[int, int, TrackRecord]] = []
    for tr in pool:
        best_toks = 0
        best_len = 0
        for ph in get_phrases(tr):
            if len(ph) < min_len:
                continue
            ptoks = tuple(ph.split())
            if phrase_in_tokens(ptoks, toks, vsets):
                if (len(ptoks), len(ph)) > (best_toks, best_len):
                    best_toks, best_len = len(ptoks), len(ph)
        if best_len > 0:
            hits.append((best_toks, best_len, tr))
    if not hits:
        return []
    max_key = max((h[0], h[1]) for h in hits)
    seen: set[str] = set()
    return [h[2] for h in hits if (h[0], h[1]) == max_key and not (h[2].id in seen or seen.add(h[2].id))]


def _match_tracks_in_pool(
    text: str,
    pool: list[TrackRecord],
    idx: _CatalogIndex,
) -> tuple[list[TrackRecord], bool]:
    """Safe 5-tier deterministic matching hierarchy within ``pool``.

    Returns ``(matching_tracks, is_exact_track_match)``:
    1. Exact normalized official name.
    2. Exact normalized stored alias / track code.
    3. Exact match using dynamically derived aliases (original + bilingual-expanded query).
    4. Generic technical terminology & Arabic transliteration matching against track names & categories.
    5. Controlled multi-token overlap (>= 2 distinctive technical tokens; no weak partial matches).
    """
    norm = normalize_text(text)
    if not norm or not pool:
        return [], False

    expanded = expand_bilingual_query(norm)
    arabic_expanded = expand_bilingual_query(norm, arabic_only=True)
    orig_toks = norm.split()
    orig_vsets = [arabic_token_variants(t) for t in orig_toks]
    exp_toks = expanded.split()
    ar_exp_toks = arabic_expanded.split()
    ar_exp_vsets = [arabic_token_variants(t) for t in ar_exp_toks]

    # Tier 1: Exact normalized official name
    t1 = _match_phrase_tier(
        orig_toks, orig_vsets, pool, lambda tr: (idx.track_data_by_id[tr.id].official_norm,)
    )
    if t1:
        return t1, True

    # Tier 2: Exact normalized stored alias / code (from SQLite tracks.aliases & tracks.code)
    t2 = _match_phrase_tier(
        orig_toks, orig_vsets, pool, lambda tr: idx.track_data_by_id[tr.id].stored_aliases
    )
    if t2:
        return t2, True

    # Tier 3: Dynamically derived aliases (tested on original text first, then Arabic-transliterated expansion
    # so 2-char ASCII domain acronyms like "AI" / "ML" flow cleanly to Tier 4 category-wide matching)
    t3 = _match_phrase_tier(
        orig_toks, orig_vsets, pool, lambda tr: idx.track_data_by_id[tr.id].derived_aliases, min_len=3
    )
    if t3:
        return t3, True

    if arabic_expanded != norm:
        t3_exp = _match_phrase_tier(
            ar_exp_toks, ar_exp_vsets, pool,
            lambda tr: (idx.track_data_by_id[tr.id].official_norm, *idx.track_data_by_id[tr.id].derived_aliases),
            min_len=3,
        )
        if t3_exp:
            return t3_exp, True

    # Tier 4: Generic technical terminology & Arabic transliteration matching
    canonical_terms = list(extract_canonical_tech_terms(norm))

    # Also match directly against actual category names present in this pool
    for tr in pool:
        for cat in tr.categories:
            ncat = normalize_text(cat)
            if len(ncat) >= 4 and phrase_in_tokens(tuple(ncat.split()), orig_toks, orig_vsets):
                if ncat not in canonical_terms:
                    canonical_terms.append(ncat)

    if canonical_terms:
        # Build matching token sets for each canonical term (canonical + short English equivalents)
        term_variants: list[tuple[str, tuple[str, ...]]] = []
        for ct in canonical_terms:
            syns = [ct]
            for v in GENERIC_TECH_TERMINOLOGY.get(ct, ()):
                nv = normalize_text(v)
                if nv and nv.isascii() and len(nv) >= 2 and nv not in syns:
                    syns.append(nv)
            term_variants.append((ct, tuple(syns)))

        # Score tracks by how many distinct detected canonical terms match (name/category),
        # keeping all tracks that tie on the highest term match count.
        scored: list[tuple[int, TrackRecord]] = []
        for tr in pool:
            td = idx.track_data_by_id[tr.id]
            name_padded = f" {td.official_norm} "
            cat_padded = f" {td.category_text} "
            combined_toks = set(td.official_norm.split()) | set(td.category_text.split())
            matched_count = 0
            for _ct, syns in term_variants:
                hit = False
                for s in syns:
                    if " " in s:
                        if f" {s} " in name_padded or f" {s} " in cat_padded:
                            hit = True
                            break
                    else:
                        if s in combined_toks:
                            hit = True
                            break
                if hit:
                    matched_count += 1
            if matched_count > 0:
                scored.append((matched_count, tr))

        if scored:
            best_score = max(s for s, _ in scored)
            top = [tr for s, tr in scored if s == best_score]
            # If multiple tracks tie on a broad terminology concept (e.g. "security", "datacom", "firewall"),
            # refine ONLY when additional distinctive tokens from the query match a strict subset
            # (e.g., "Defensive Security" -> narrows 3 security tracks to Defensive Security Solutions,
            # while bare "Security" keeps all 3 for clarification).
            if len(top) > 1:
                matched_term_toks = {tok for ct in canonical_terms for tok in ct.split()}
                q_dist = {
                    t for t in orig_toks
                    if t not in _GENERIC_STOP_TOKENS
                    and t not in _CONVERSATIONAL_FILLERS
                    and t not in matched_term_toks
                    and len(t) >= 3
                }
                if q_dist:
                    refined = [(len(q_dist & idx.track_data_by_id[tr.id].distinctive_tokens), tr) for tr in top]
                    max_ref = max(c for c, _ in refined)
                    if max_ref > 0:
                        narrowed = [tr for c, tr in refined if c == max_ref]
                        if len(narrowed) < len(top):
                            top = narrowed
            return top, False

    # Tier 5: Controlled multi-token overlap (>= 2 distinctive technical tokens; no weak partial matches)
    query_distinctive = {
        t for t in exp_toks
        if t not in _GENERIC_STOP_TOKENS and t not in _CONVERSATIONAL_FILLERS and len(t) >= 3
    }
    if len(query_distinctive) >= 2:
        overlap_scored: list[tuple[int, TrackRecord]] = []
        for tr in pool:
            td = idx.track_data_by_id[tr.id]
            common = query_distinctive & td.distinctive_tokens
            if len(common) >= 2:
                overlap_scored.append((len(common), tr))
        if overlap_scored:
            best_ov = max(c for c, _ in overlap_scored)
            top_ov = [tr for c, tr in overlap_scored if c == best_ov]
            return top_ov, False

    return [], False


@dataclass(frozen=True)
class InterviewResolution:
    """Deterministic resolution result for an interview question request."""

    status: ResolutionStatus
    initiative: InitiativeRecord | None = None
    track: TrackRecord | None = None
    candidate_initiatives: tuple[InitiativeRecord, ...] = ()
    candidate_tracks: tuple[TrackRecord, ...] = ()
    unrecognized_track_text: str | None = None


def resolve_initiative_and_track(
    *,
    message: str,
    initiative_hint: str | None = None,
    track_hint: str | None = None,
    held_initiative_id: str | None = None,
    held_track_id: str | None = None,
    held_candidate_track_ids: tuple[str, ...] = (),
    memory_program: str | None = None,
    use_residual_fallback: bool = True,
    db_path: Path | str | None = None,
) -> InterviewResolution:
    """Resolve ``(initiative, track)`` deterministically from SQLite catalog & session context.

    Resolution priority:
    1. Explicit Track in current message / ``track_hint`` (NEVER silently falls back to stale ``held_track_id``).
    2. Initiative-scoped clarification selection from ``held_candidate_track_ids``.
    3. Previously held ``held_track_id`` ONLY when no new Track is requested and initiative matches.
    """
    idx = _load_index(db_path=db_path)

    # 1. Resolve initiative
    explicit_init_ids, umbrella_pids = _detect_initiatives(
        f"{initiative_hint or ''} {message or ''}".strip(), idx
    )
    resolved_init_id: str | None = None
    ambiguous_init_ids: tuple[str, ...] = ()

    if len(explicit_init_ids) == 1:
        resolved_init_id = explicit_init_ids[0]
    elif len(explicit_init_ids) > 1:
        ambiguous_init_ids = tuple(explicit_init_ids)
    elif umbrella_pids:
        ambiguous_init_ids = umbrella_pids
    elif held_initiative_id and held_initiative_id in idx.initiatives_by_id:
        resolved_init_id = held_initiative_id
    elif memory_program:
        mem_ids, _ = _detect_initiatives(memory_program, idx)
        if len(mem_ids) == 1:
            resolved_init_id = mem_ids[0]

    # 2. If initiative is ambiguous, ask initiative first (one clarification at a time).
    if ambiguous_init_ids:
        cands = tuple(
            idx.initiatives_by_id[pid]
            for pid in ambiguous_init_ids
            if pid in idx.initiatives_by_id and idx.tracks_by_initiative.get(pid)
        )
        return InterviewResolution(
            status="ambiguous_initiative",
            candidate_initiatives=cands,
        )

    # 3. Resolve track (strictly initiative-scoped whenever an initiative is known!)
    track_search_text = f"{track_hint or ''} {message or ''}".strip()

    if resolved_init_id:
        init_obj = idx.initiatives_by_id[resolved_init_id]
        pool = list(idx.tracks_by_initiative.get(resolved_init_id, ()))
        if not pool:
            return InterviewResolution(status="unknown_track", initiative=init_obj)

        # Scope any held clarification candidates EXCLUSIVELY to the selected initiative!
        scoped_held = [
            idx.tracks_by_id[tid]
            for tid in held_candidate_track_ids
            if tid in idx.tracks_by_id and idx.tracks_by_id[tid].initiative_id == resolved_init_id
        ]

        # 3a. Pending clarification candidates for this initiative (e.g. Turn 1 "AI" -> Turn 2 "HireReady")
        if scoped_held:
            held_matches, _ = _match_tracks_in_pool(track_search_text, scoped_held, idx)
            if len(held_matches) == 1:
                return InterviewResolution(status="resolved", initiative=init_obj, track=held_matches[0])
            if len(held_matches) > 1:
                return InterviewResolution(
                    status="ambiguous_track",
                    initiative=init_obj,
                    candidate_tracks=tuple(held_matches),
                )

            # Check if the user explicitly switched to a different track/category within this initiative
            init_matches, _ = _match_tracks_in_pool(track_search_text, pool, idx)
            if len(init_matches) == 1:
                return InterviewResolution(status="resolved", initiative=init_obj, track=init_matches[0])
            if len(init_matches) > 1:
                return InterviewResolution(
                    status="ambiguous_track",
                    initiative=init_obj,
                    candidate_tracks=tuple(init_matches),
                )

            # User replied with only the initiative name to narrow Turn 1's cross-initiative candidates
            if len(scoped_held) == 1:
                return InterviewResolution(status="resolved", initiative=init_obj, track=scoped_held[0])
            return InterviewResolution(
                status="ambiguous_track",
                initiative=init_obj,
                candidate_tracks=tuple(scoped_held),
            )

        # 3b. Priority 1: Match explicit track in current message / track_hint within this initiative
        matches, _is_exact = _match_tracks_in_pool(track_search_text, pool, idx)
        if len(matches) == 1:
            return InterviewResolution(status="resolved", initiative=init_obj, track=matches[0])
        if len(matches) > 1:
            return InterviewResolution(
                status="ambiguous_track",
                initiative=init_obj,
                candidate_tracks=tuple(matches),
            )

        # Detect whether the user explicitly asked for a new/unrecognized Track!
        # If so, NEVER silently fall back to a stale held_track_id from an earlier turn.
        explicit_unmatched = (track_hint or "").strip() or (
            _extract_residual_track_phrase(message, idx) if use_residual_fallback else ""
        )
        if explicit_unmatched:
            # Never treat the selected initiative's own name/alias as an unrecognized track name
            # (e.g. LLM passing track="Creativa" or track="HireReady" alongside the initiative).
            unmatched_init_ids, unmatched_umbrella = _detect_initiatives(explicit_unmatched, idx)
            if resolved_init_id in unmatched_init_ids or resolved_init_id in (unmatched_umbrella or ()):
                explicit_unmatched = ""
        if explicit_unmatched:
            return InterviewResolution(
                status="unknown_track",
                initiative=init_obj,
                candidate_tracks=tuple(pool),
                unrecognized_track_text=explicit_unmatched,
            )

        # 3c. Priority 3: Reuse held_track_id ONLY when no new Track was requested
        #     (e.g., follow-up filter like "هاتلي أسئلة Advanced") AND initiative matches!
        if held_track_id and held_track_id in idx.tracks_by_id:
            held_tr = idx.tracks_by_id[held_track_id]
            if held_tr.initiative_id == resolved_init_id:
                return InterviewResolution(status="resolved", initiative=init_obj, track=held_tr)

        return InterviewResolution(
            status="need_track",
            initiative=init_obj,
            candidate_tracks=tuple(pool),
        )

    # 3d. No initiative resolved yet, but user is replying to a prior track-candidate list
    if held_candidate_track_ids:
        cand_pool = [idx.tracks_by_id[tid] for tid in held_candidate_track_ids if tid in idx.tracks_by_id]
        cand_matches, _ = _match_tracks_in_pool(track_search_text, cand_pool, idx)
        if len(cand_matches) == 1:
            tr = cand_matches[0]
            return InterviewResolution(
                status="resolved",
                initiative=idx.initiatives_by_id[tr.initiative_id],
                track=tr,
            )
        if len(cand_matches) > 1:
            owning_pids = list(dict.fromkeys(t.initiative_id for t in cand_matches))
            if len(owning_pids) > 1:
                return InterviewResolution(
                    status="ambiguous_initiative",
                    candidate_initiatives=tuple(
                        idx.initiatives_by_id[pid] for pid in owning_pids if pid in idx.initiatives_by_id
                    ),
                    candidate_tracks=tuple(cand_matches),
                )
            only_init = idx.initiatives_by_id[owning_pids[0]]
            return InterviewResolution(
                status="ambiguous_track",
                initiative=only_init,
                candidate_tracks=tuple(cand_matches),
            )

    # 4. No initiative yet — check if the user named a track globally across all initiatives!
    all_tracks = list(idx.tracks_by_id.values())
    global_matches, is_exact = _match_tracks_in_pool(track_search_text, all_tracks, idx)
    if global_matches:
        owning_pids = list(dict.fromkeys(t.initiative_id for t in global_matches))
        if len(global_matches) == 1 and is_exact:
            tr = global_matches[0]
            return InterviewResolution(
                status="resolved",
                initiative=idx.initiatives_by_id[tr.initiative_id],
                track=tr,
            )
        if len(owning_pids) > 1:
            return InterviewResolution(
                status="ambiguous_initiative",
                candidate_initiatives=tuple(
                    idx.initiatives_by_id[pid] for pid in owning_pids if pid in idx.initiatives_by_id
                ),
                candidate_tracks=tuple(global_matches),
            )
        only_init = idx.initiatives_by_id[owning_pids[0]]
        return InterviewResolution(
            status="ambiguous_track",
            initiative=only_init,
            candidate_tracks=tuple(global_matches),
        )

    # 5. Neither initiative nor track identified -> ask for initiative first.
    inits_with_tracks = tuple(
        p for p in idx.initiatives_by_id.values() if idx.tracks_by_initiative.get(p.id)
    )
    return InterviewResolution(
        status="need_initiative",
        candidate_initiatives=inits_with_tracks,
    )
