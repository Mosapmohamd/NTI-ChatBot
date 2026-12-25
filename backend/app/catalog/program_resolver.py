"""Centralized Shared Program Resolver for NTI Chatbot tools and Session Memory.

Design guarantees:
- Lightweight and independent: zero dependency on Qdrant, LangGraph, LLM providers,
  or the RAG retrieval pipeline (``QueryProcessor``, ``Retriever``, ``RagPipeline``).
- Reuses existing pure Arabic normalization (``normalize``) and alias loading
  (``load_aliases``) from ``app.retrieval.normalize`` without duplicating character
  normalization tables and without altering RAG behavior.
- Loads all 13 approved official programs from ``backend/app/catalog/programs.yaml``
  with explicit, distinct ``program_id`` and ``initiative_id`` mappings (never merges
  distinct programs that share an ``initiative_id``, e.g., the two diploma programs).
- Deterministic 3-tier resolution (zero fuzzy guessing):
  1. Exact / normalized whole-phrase & prefix-aware matching (longest alias wins).
  2. Space-collapsed compact matching (e.g., ``هايرريدي``, ``كاريرلانش``, ``وظيفةتك``).
  3. Ambiguous multi-program umbrella detection (e.g., ``DEY``, ``دبلومة`` -> ``ambiguous``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Literal

import yaml

# Reuse pure text normalization & alias loading from app.retrieval.normalize
# (stdlib + PyYAML only; zero RAG/Qdrant/LLM dependencies).
from app.retrieval.normalize import load_aliases, normalize as _base_normalize

MatchStatus = Literal["resolved", "multiple", "ambiguous", "none"]
MatchMethod = Literal["exact", "normalized", "compact"]

_PROGRAMS_YAML = Path(__file__).with_name("programs.yaml")

# Extended Arabic/Persian transliteration letters commonly typed by Egyptian users
# (e.g., "كرياتيڤا" -> "كرياتيفا") applied before delegating to app.retrieval.normalize().
_EXTRA_TRANSLIT_TRANS = str.maketrans({
    "ڤ": "ف",
    "پ": "ب",
    "گ": "ج",
    "چ": "ج",
})

# Arabic↔Latin boundary splitting (reuses the same technique as query_processor.py).
_AR_TO_LATIN_RE = re.compile(r"([\u0621-\u064A\u066E-\u06D3])([A-Za-z0-9])")
_LATIN_TO_AR_RE = re.compile(r"([A-Za-z0-9])([\u0621-\u064A\u066E-\u06D3])")

# Arabic clitic prefixes (longest first) that may attach to a program name
# (e.g., "بهاير ريدي", "بكرياتيفا", "للتدريب الصيفي", "والابسكيلنج").
_AR_CLITIC_PREFIXES: tuple[str, ...] = ("وال", "بال", "فال", "كال", "لل", "ال", "و", "ب", "ف", "ل", "ك")
_AR_CHAR_RE = re.compile(r"[\u0621-\u064A]")

# Explicit verified mapping: catalog program_id -> Qdrant/RAG initiative_id.
# Distinct programs (like the 4-Month and 9-Month diplomas) keep separate program_ids.
PROGRAM_TO_INITIATIVE_ID: dict[str, str] = {
    "hireready": "dey-hireready",
    "creativa": "dey-creativa",
    "eta": "nti-huawei-eta",
    "wazeefa-tech": "wazeefa-tech",
    "career-launch": "dey-career-launch",
    "progig": "nti-progig",
    "summer-training": "nti-summer-training",
    "upskilling": "dey-upskilling-evening",
    "diploma-engineering": "nti-postgraduate-diploma",
    "diploma-professional": "nti-postgraduate-diploma",
    "international-academies": "nti-international-academies",
    "specialized-courses": "nti-specialized-courses",
    "erp": "nti-erp-courses",
}

# Explicit mapping from aliases.yaml normalized English keys -> catalog program_id.
# Note: "post graduate diploma" is intentionally omitted here because it is an
# umbrella covering BOTH diploma-engineering and diploma-professional.
_ALIASES_YAML_KEY_TO_PROGRAM_ID: dict[str, str] = {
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

# Concise canonical short labels (for Session Memory & concise display).
PROGRAM_SHORT_NAMES: dict[str, str] = {
    "hireready": "HireReady",
    "creativa": "Creativa",
    "eta": "Huawei ETA",
    "wazeefa-tech": "Wazeefa-Tech",
    "career-launch": "Career Launch",
    "progig": "ProGIG",
    "summer-training": "Summer Training",
    "upskilling": "Upskilling",
    "diploma-engineering": "4-Month Diploma",
    "diploma-professional": "9-Month Diploma",
    "international-academies": "International Academies",
    "specialized-courses": "Specialized Courses",
    "erp": "Odoo ERP",
}

# Supplementary verified Arabic & English aliases per program_id (combined with
# programs.yaml name_en/name_ar and aliases.yaml).
_SUPPLEMENTARY_ALIASES: dict[str, tuple[str, ...]] = {
    "hireready": (
        "hireready", "hire ready", "nti hireready", "dey hireready",
        "digital egypt youth hireready", "هاير ريدي", "هير ريدي", "هاي ريدي",
        "ترين تو هاير", "ترين تو هير",
    ),
    "creativa": (
        "creativa", "nti creativa", "dey creativa", "creativa hubs",
        "creativa innovation hubs", "كرياتيفا", "كريتيفا", "مراكز ابداع",
        "مراكز ابداع مصر الرقمية",
    ),
    "eta": (
        "eta", "huawei eta", "nti huawei", "huawei talent academy",
        "huawei talents academy", "egyptian talents academy", "هواوي",
        "اكاديمية هواوي", "اكاديمية المواهب", "اكاديمية المواهب المصرية", "ايتا",
    ),
    "wazeefa-tech": (
        "wazeefa tech", "wazeefatech", "wazeefa", "وظيفة تك", "وظيفة تيك",
        "مبادرة وظيفة تك",
    ),
    "career-launch": (
        "career launch", "nti career launch", "cit career launch",
        "dey career launch", "كارير لانش", "كرير لانش", "كارير لونش", "كاريير لانش",
    ),
    "progig": (
        "progig", "pro gig", "بروجيج", "برو جيج", "تمويل اللاب توب",
        "تمويل اللابتوب", "مبادرة تمويل اللاب توب", "مبادرة الحاسب المحمول",
        "الحاسب المحمول", "الحاسب الالي المحمول",
    ),
    "summer-training": (
        "summer training", "nti summer training", "summer internship",
        "summer internships", "summer internships program",
        "التدريب الصيفي", "تدريب صيفي", "سمر تريننج", "سمر ترينينج",
        "سامر تريننج", "سامر ترينينج", "سمر ترينج",
    ),
    "upskilling": (
        "upskilling", "nti upskilling", "upskilling programs",
        "evening upskilling", "dey upskilling", "ابسكيلنج", "ابسكيلينج",
        "اب سكيلنج", "اب سكيلينج", "رفع المهارات", "التدريب المسائي",
        "البرنامج المسائي", "النسخة المسائية",
    ),
    "diploma-engineering": (
        "engineering diploma", "nti engineering diploma", "4 month", "4 months",
        "4 month diploma", "دبلومة 4 شهور", "دبلومة ال 4 شهور",
        "الدبلومة الهندسية", "دبلومة هندسية", "البرنامج الهندسي",
    ),
    "diploma-professional": (
        "professional diploma", "professional diploma in engineering",
        "nti professional diploma", "9 month", "9 months", "9 month diploma",
        "دبلومة 9 شهور", "دبلومة ال 9 شهور", "الدبلومة المهنية",
        "دبلومة مهنية", "البرنامج المهني",
    ),
    "international-academies": (
        "international academies", "nti international academies",
        "international ict academies", "الاكاديميات الدولية",
        "الاكاديميات العالمية", "اكاديميات دولية",
    ),
    "specialized-courses": (
        "specialized courses", "nti specialized courses",
        "الكورسات المتخصصة", "كورسات متخصصة", "الدورات المتخصصة", "دورات متخصصة",
    ),
    "erp": (
        "erp", "odoo erp", "nti odoo", "nti erp", "nti erp courses",
        "erp training", "nti odoo erp training", "كورسات erp", "تدريب erp", "اودو",
    ),
}

# Multi-program umbrella terms that MUST return status="ambiguous" when no specific
# program matched (never silently guess one child program).
_AMBIGUOUS_UMBRELLAS: dict[str, tuple[str, ...]] = {
    "dey": ("hireready", "creativa", "career-launch", "upskilling"),
    "digital egypt youth": ("hireready", "creativa", "career-launch", "upskilling"),
    "شباب مصر الرقمية": ("hireready", "creativa", "career-launch", "upskilling"),
    "مبادرة شباب مصر الرقمية": ("hireready", "creativa", "career-launch", "upskilling"),
    "diploma": ("diploma-engineering", "diploma-professional"),
    "postgraduate diploma": ("diploma-engineering", "diploma-professional"),
    "post graduate diploma": ("diploma-engineering", "diploma-professional"),
    "دبلومة": ("diploma-engineering", "diploma-professional"),
    "الدبلومة": ("diploma-engineering", "diploma-professional"),
    "دبلوم": ("diploma-engineering", "diploma-professional"),
    "الدبلوم": ("diploma-engineering", "diploma-professional"),
    "دبلوم الدراسات العليا": ("diploma-engineering", "diploma-professional"),
}


@dataclass(frozen=True)
class ProgramDefinition:
    """Canonical program record loaded from ``programs.yaml`` + centralized aliases."""

    program_id: str
    initiative_id: str
    canonical_name_en: str
    canonical_name_ar: str
    short_name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class ProgramMatch:
    """One resolved program match with provenance."""

    program_id: str
    initiative_id: str
    canonical_name_en: str
    canonical_name_ar: str
    short_name: str
    matched_alias: str
    match_method: MatchMethod


@dataclass(frozen=True)
class ProgramMatchResult:
    """Structured output of ``resolve_program(text)``."""

    status: MatchStatus
    match: ProgramMatch | None = None
    matches: tuple[ProgramMatch, ...] = ()
    ambiguous_term: str | None = None
    candidates: tuple[ProgramDefinition, ...] = ()

    @property
    def program_id(self) -> str | None:
        return self.match.program_id if self.match else None

    @property
    def initiative_id(self) -> str | None:
        return self.match.initiative_id if self.match else None

    @property
    def canonical_name_en(self) -> str | None:
        return self.match.canonical_name_en if self.match else None

    @property
    def canonical_name_ar(self) -> str | None:
        return self.match.canonical_name_ar if self.match else None

    @property
    def matched_alias(self) -> str | None:
        return self.match.matched_alias if self.match else None

    @property
    def match_method(self) -> MatchMethod | None:
        return self.match.match_method if self.match else None


def normalize_program_text(text: str) -> str:
    """Normalize Arabic/English text for program matching by reusing ``app.retrieval.normalize``.

    Adds:
    - Transliteration variants (``ڤ→ف``, ``پ→ب``, ``گ→ج``, ``چ→ج``).
    - Arabic↔Latin boundary separation (``لHireReady`` → ``ل hireready``).
    - Full base normalization (NFKC, diacritics, tatweel, ``أإآٱ→ا``, ``ى→ي``, ``ة→ه``,
      ``ؤ→و``, ``ئ→ي``, Arabic-Indic digits, punctuation→space, lowercase).
    """
    if not text:
        return ""
    pre = str(text).translate(_EXTRA_TRANSLIT_TRANS)
    pre = _AR_TO_LATIN_RE.sub(r"\1 \2", pre)
    pre = _LATIN_TO_AR_RE.sub(r"\1 \2", pre)
    return _base_normalize(pre)


def _compact_key(normalized_text: str) -> str:
    return normalized_text.replace(" ", "")


def _strip_arabic_clitic_prefix(token: str) -> str:
    """Strip a single leading Arabic clitic prefix from an Arabic token when safe."""
    if not token or not _AR_CHAR_RE.search(token):
        return token
    for pref in _AR_CLITIC_PREFIXES:
        if token.startswith(pref) and len(token) - len(pref) >= 3:
            return token[len(pref):]
    return token


def _token_variants(token: str) -> tuple[str, ...]:
    """Return ``(token,)`` plus prefix-stripped form(s) for Arabic clitics."""
    if not token or not _AR_CHAR_RE.search(token):
        return (token,)
    out: list[str] = [token]
    for pref in _AR_CLITIC_PREFIXES:
        if token.startswith(pref) and len(token) - len(pref) >= 3:
            stripped = token[len(pref):]
            if stripped not in out:
                out.append(stripped)
            # Also handle "لل" -> "ال" (e.g., "للتدريب" -> "التدريب" and "تدريب").
            if pref == "لل":
                with_al = f"ال{stripped}"
                if with_al not in out:
                    out.append(with_al)
    return tuple(out)


@lru_cache(maxsize=1)
def load_program_definitions() -> dict[str, ProgramDefinition]:
    """Load all approved official programs from ``programs.yaml`` + ``aliases.yaml``."""
    raw = yaml.safe_load(_PROGRAMS_YAML.read_text(encoding="utf-8")) or {}

    # Index aliases.yaml spellings by program_id via explicit mapping.
    yaml_aliases_by_pid: dict[str, list[str]] = {}
    for norm_en_key, spellings in load_aliases():
        pid = _ALIASES_YAML_KEY_TO_PROGRAM_ID.get(norm_en_key)
        if pid:
            yaml_aliases_by_pid.setdefault(pid, []).append(norm_en_key)
            yaml_aliases_by_pid[pid].extend(spellings)

    defs: dict[str, ProgramDefinition] = {}
    for prog in raw.get("programs") or []:
        if not isinstance(prog, dict):
            continue
        if not prog.get("approved") or prog.get("needs_review"):
            continue
        pid = str(prog.get("id") or "").strip()
        name_en = str(prog.get("name_en") or "").strip()
        name_ar = str(prog.get("name_ar") or "").strip()
        if not pid or not name_en:
            continue
        init_id = PROGRAM_TO_INITIATIVE_ID.get(pid, pid)
        short_name = PROGRAM_SHORT_NAMES.get(pid, name_en)

        raw_aliases = [
            name_en,
            name_ar,
            short_name,
            pid.replace("-", " "),
            *yaml_aliases_by_pid.get(pid, ()),
            *_SUPPLEMENTARY_ALIASES.get(pid, ()),
        ]
        # Deduplicate preserving order
        seen_norm: set[str] = set()
        aliases: list[str] = []
        for a in raw_aliases:
            na = normalize_program_text(a)
            if not na or na in seen_norm:
                continue
            seen_norm.add(na)
            aliases.append(a.strip())

        defs[pid] = ProgramDefinition(
            program_id=pid,
            initiative_id=init_id,
            canonical_name_en=name_en,
            canonical_name_ar=name_ar,
            short_name=short_name,
            aliases=tuple(aliases),
        )
    return defs


@lru_cache(maxsize=1)
def _compiled_alias_index() -> tuple[
    list[tuple[str, tuple[str, ...], str, ProgramDefinition]],
    dict[str, tuple[str, ProgramDefinition]],
    list[tuple[str, tuple[str, ...], tuple[str, ...]]],
]:
    """Build deterministic lookup tables:
    1. Phrase table sorted longest-first: ``(norm_alias, alias_tokens, raw_alias, ProgramDefinition)``
    2. Compact table (space-removed, len >= 5): ``compact_alias -> (raw_alias, ProgramDefinition)``
    3. Umbrella table sorted longest-first: ``(norm_umbrella, umbrella_tokens, candidate_pids)``
    """
    defs = load_program_definitions()
    phrase_entries: list[tuple[str, tuple[str, ...], str, ProgramDefinition]] = []
    compact_map: dict[str, tuple[str, ProgramDefinition]] = {}
    compact_collisions: set[str] = set()

    for pdef in defs.values():
        for raw_alias in pdef.aliases:
            na = normalize_program_text(raw_alias)
            toks = tuple(na.split())
            if not toks:
                continue
            phrase_entries.append((na, toks, raw_alias, pdef))
            ck = _compact_key(na)
            if len(ck) >= 5:
                if ck in compact_map and compact_map[ck][1].program_id != pdef.program_id:
                    compact_collisions.add(ck)
                else:
                    compact_map[ck] = (raw_alias, pdef)

    for ck in compact_collisions:
        compact_map.pop(ck, None)

    phrase_entries.sort(key=lambda item: (len(item[1]), len(item[0])), reverse=True)

    umbrella_entries: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    seen_u: set[str] = set()
    for raw_u, pids in _AMBIGUOUS_UMBRELLAS.items():
        nu = normalize_program_text(raw_u)
        if not nu or nu in seen_u:
            continue
        seen_u.add(nu)
        umbrella_entries.append((nu, tuple(nu.split()), pids))
    umbrella_entries.sort(key=lambda item: (len(item[1]), len(item[0])), reverse=True)

    return phrase_entries, compact_map, umbrella_entries


def _phrase_matches_tokens(
    alias_tokens: tuple[str, ...],
    text_tokens: list[str],
    token_variant_sets: list[tuple[str, ...]],
) -> bool:
    """Return True if ``alias_tokens`` occurs contiguously in ``text_tokens`` (prefix-aware on token 0)."""
    n = len(alias_tokens)
    m = len(text_tokens)
    if n == 0 or n > m:
        return False
    first_alias = alias_tokens[0]
    rest_alias = alias_tokens[1:]
    for i in range(m - n + 1):
        # Allow Arabic clitic prefix on the first token of a phrase (e.g. "بهاير ريدي", "بكرياتيفا", "للتدريب الصيفي").
        if first_alias not in token_variant_sets[i]:
            continue
        if all(
            rest_alias[j] == text_tokens[i + 1 + j]
            or rest_alias[j] in token_variant_sets[i + 1 + j]
            for j in range(len(rest_alias))
        ):
            return True
    return False


def resolve_program(text: str) -> ProgramMatchResult:
    """Deterministically resolve NTI program mention(s) in ``text`` to canonical official identifiers.

    Returns a ``ProgramMatchResult`` with ``status`` in:
    - ``"resolved"``: exactly one official program identified.
    - ``"multiple"``: 2+ distinct official programs explicitly mentioned.
    - ``"ambiguous"``: multi-program umbrella term (e.g., ``DEY``, ``دبلومة``).
    - ``"none"``: no official program matched.
    """
    raw = (text or "").strip()
    norm = normalize_program_text(raw)
    if not norm:
        return ProgramMatchResult(status="none")

    defs = load_program_definitions()
    phrase_entries, compact_map, umbrella_entries = _compiled_alias_index()

    text_tokens = norm.split()
    token_variant_sets = [_token_variants(tok) for tok in text_tokens]
    raw_lower = raw.lower()

    # ---- Tier 1: Exact / Normalized whole-phrase & prefix-aware matching ----
    matched_by_pid: dict[str, ProgramMatch] = {}
    for norm_alias, alias_tokens, raw_alias, pdef in phrase_entries:
        if pdef.program_id in matched_by_pid:
            continue
        if _phrase_matches_tokens(alias_tokens, text_tokens, token_variant_sets):
            method: MatchMethod = "exact" if raw_lower == raw_alias.lower() else "normalized"
            matched_by_pid[pdef.program_id] = ProgramMatch(
                program_id=pdef.program_id,
                initiative_id=pdef.initiative_id,
                canonical_name_en=pdef.canonical_name_en,
                canonical_name_ar=pdef.canonical_name_ar,
                short_name=pdef.short_name,
                matched_alias=raw_alias,
                match_method=method,
            )

    # ---- Tier 2: Compact (space-removed) matching on single tokens & adjacent pairs ----
    # Handles "هايرريدي", "هيرريدي", "كاريرلانش", "وظيفةتك", "بهايرريدي", etc.
    for i, variants in enumerate(token_variant_sets):
        for v in variants:
            if len(v) >= 5 and v in compact_map:
                raw_alias, pdef = compact_map[v]
                if pdef.program_id not in matched_by_pid:
                    matched_by_pid[pdef.program_id] = ProgramMatch(
                        program_id=pdef.program_id,
                        initiative_id=pdef.initiative_id,
                        canonical_name_en=pdef.canonical_name_en,
                        canonical_name_ar=pdef.canonical_name_ar,
                        short_name=pdef.short_name,
                        matched_alias=raw_alias,
                        match_method="compact",
                    )
        if i + 1 < len(token_variant_sets):
            for v1 in variants:
                for v2 in token_variant_sets[i + 1]:
                    pair_compact = f"{v1}{v2}"
                    if len(pair_compact) >= 5 and pair_compact in compact_map:
                        raw_alias, pdef = compact_map[pair_compact]
                        if pdef.program_id not in matched_by_pid:
                            matched_by_pid[pdef.program_id] = ProgramMatch(
                                program_id=pdef.program_id,
                                initiative_id=pdef.initiative_id,
                                canonical_name_en=pdef.canonical_name_en,
                                canonical_name_ar=pdef.canonical_name_ar,
                                short_name=pdef.short_name,
                                matched_alias=raw_alias,
                                match_method="compact",
                            )

    if len(matched_by_pid) == 1:
        only = next(iter(matched_by_pid.values()))
        return ProgramMatchResult(status="resolved", match=only, matches=(only,))
    if len(matched_by_pid) > 1:
        all_matches = tuple(matched_by_pid.values())
        return ProgramMatchResult(
            status="multiple",
            match=None,
            matches=all_matches,
            candidates=tuple(defs[m.program_id] for m in all_matches if m.program_id in defs),
        )

    # ---- Tier 3: Ambiguous multi-program umbrella detection ----
    for norm_u, u_tokens, cand_pids in umbrella_entries:
        if _phrase_matches_tokens(u_tokens, text_tokens, token_variant_sets):
            cands = tuple(defs[pid] for pid in cand_pids if pid in defs)
            return ProgramMatchResult(
                status="ambiguous",
                ambiguous_term=norm_u,
                candidates=cands,
            )

    return ProgramMatchResult(status="none")
