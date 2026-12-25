"""Deterministic NTI Program & Track Catalog extracted directly from RAG chunks.

Single source of truth:
- ``data/chunked/chunks.jsonl`` (read-only; never modified).

Design guarantees:
- Extracts all official programs/initiatives and tracks directly from ``chunks.jsonl``
  using ``initiative_id``, ``initiative``, ``track_name``, ``track_code``, ``category``,
  and overview/description text.
- Never invents tracks or guesses program-track relationships.
- Cached by ``(resolved_path, mtime_ns)`` so updating ``chunks.jsonl`` automatically
  refreshes the catalog without stale hardcoded lists.
- Also runnable as a CLI to export a reproducible JSON snapshot:
      python -m app.interview_search.track_catalog --output <path.json>
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHUNKS_PATH: Path = _REPO_ROOT / "data" / "chunked" / "chunks.jsonl"

# Canonical mapping from chunks.jsonl ``initiative_id`` -> catalog ``program_id`` (programs.yaml).
INITIATIVE_TO_PROGRAM_ID: dict[str, str] = {
    "dey-hireready": "hireready",
    "dey-creativa": "creativa",
    "dey-career-launch": "career-launch",
    "dey-upskilling-evening": "upskilling",
    "nti-huawei-eta": "eta",
    "nti-erp-courses": "erp",
    "nti-summer-training": "summer-training",
    "nti-postgraduate-diploma": "diploma-engineering",
    "nti-progig": "progig",
    "nti-international-academies": "international-academies",
    "nti-specialized-courses": "specialized-courses",
    "wazeefa-tech": "wazeefa-tech",
}

_GEO_CATEGORY_RE = re.compile(r"^(?:governorate|hub|branch|location)\s*:", re.IGNORECASE)
_ROLE_SUFFIX_RE = re.compile(
    r"\s+(?:developer|engineer|engineering|specialist|administrator|architect|analyst|technician|professional)$",
    re.IGNORECASE,
)
_PAREN_RE = re.compile(r"\(([^()]{2,40})\)")
_OVERVIEW_SECTION_RE = re.compile(
    r"(?im)^#{2,4}\s*(?:overview|module\s+description|objectives|scope)\s*:?\s*\n+(.*?)(?=\n#{2,4}\s+|\Z)",
    re.DOTALL,
)
_AR_NORM_TRANS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
_AR_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def normalize_track_key(text: str) -> str:
    """Normalize track/program text for case-, punctuation-, and Arabic-Alef-insensitive lookup."""
    s = (text or "").strip().lower()
    s = _AR_DIACRITICS_RE.sub("", s).translate(_AR_NORM_TRANS)
    s = re.sub(r"[–—\-_/:,()]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _extract_short_description(texts: list[str]) -> str | None:
    """Extract a concise, grounded 1-sentence description from the track's own chunks."""
    for text in texts:
        m = _OVERVIEW_SECTION_RE.search(text or "")
        if not m:
            continue
        body = m.group(1)
        lines = [
            re.sub(r"^\s*[-*•+]\s*", "", ln).strip()
            for ln in body.splitlines()
            if ln.strip() and not ln.strip().startswith("![")
        ]
        joined = " ".join(ln for ln in lines if ln)
        joined = re.sub(r"\s+", " ", joined).strip()
        if len(joined) >= 20:
            return joined[:220].rstrip(" ,;:-")
    return None


def _derive_aliases(official_name: str, track_code: str | None) -> tuple[str, ...]:
    """Derive deterministic aliases strictly from the track's own official name and code."""
    aliases: list[str] = [official_name.strip()]

    # 1. Version with parentheticals stripped + parenthetical contents (e.g., "NLP", "SOC", "AI").
    stripped_paren = re.sub(r"\s*\([^()]*\)\s*", " ", official_name).strip()
    stripped_paren = re.sub(r"\s+", " ", stripped_paren)
    if stripped_paren and stripped_paren.lower() != official_name.lower():
        aliases.append(stripped_paren)
    for m in _PAREN_RE.finditer(official_name):
        inner = m.group(1).strip()
        if len(inner) >= 2 and not re.fullmatch(r"\d+\s*(?:hours?|hrs?|days?)", inner, re.I):
            aliases.append(inner)

    # 2. Colon-prefixed short name (e.g., "SAP ERP: ..." -> "SAP ERP", "M-NOVA: ..." -> "M-NOVA").
    if ":" in official_name:
        prefix, _, suffix = official_name.partition(":")
        prefix = prefix.strip()
        if len(prefix) >= 3:
            aliases.append(prefix)
        suffix = suffix.strip()
        if len(suffix) >= 6:
            aliases.append(suffix)

    # 3. Role-suffix stripped base (e.g., "Agentic AI Developer" -> "Agentic AI", "AIOps Engineer" -> "AIOps").
    for base_candidate in (official_name, stripped_paren):
        without_role = _ROLE_SUFFIX_RE.sub("", base_candidate).strip()
        if (
            without_role
            and without_role.lower() != base_candidate.lower()
            and (len(without_role) >= 4 or " " in without_role)
        ):
            aliases.append(without_role)

    # 4. Official track code (e.g., "I017") when present.
    if track_code and track_code.strip():
        aliases.append(track_code.strip())

    # Deduplicate preserving order.
    deduped: list[str] = []
    seen: set[str] = set()
    for a in aliases:
        k = normalize_track_key(a)
        if k and k not in seen:
            seen.add(k)
            deduped.append(a)
    return tuple(deduped)


@dataclass(frozen=True)
class ChunkTrackEntry:
    """Single official NTI track extracted directly from ``chunks.jsonl``."""

    official_name: str
    program_id: str | None
    initiative_id: str
    initiative_name: str
    track_code: str | None = None
    categories: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    description: str | None = None


@dataclass(frozen=True)
class ChunkProgramSummary:
    """Initiative/program discovered in ``chunks.jsonl``."""

    initiative_id: str
    program_id: str | None
    initiative_name: str
    tracks: tuple[ChunkTrackEntry, ...]


class ChunkTrackCatalog:
    """In-memory indexed catalog of all NTI programs and tracks extracted from ``chunks.jsonl``."""

    def __init__(
        self,
        *,
        source_path: Path,
        programs: dict[str, ChunkProgramSummary],
        tracks: list[ChunkTrackEntry],
    ) -> None:
        self.source_path = source_path
        self.programs_by_initiative = programs
        self.tracks = tuple(tracks)

        self._by_program_id: dict[str, list[ChunkTrackEntry]] = defaultdict(list)
        self._by_official_norm: dict[str, list[ChunkTrackEntry]] = defaultdict(list)
        self._by_alias_norm: dict[str, list[ChunkTrackEntry]] = defaultdict(list)

        for entry in self.tracks:
            if entry.program_id:
                self._by_program_id[entry.program_id].append(entry)
            self._by_official_norm[normalize_track_key(entry.official_name)].append(entry)
            for alias in entry.aliases:
                self._by_alias_norm[normalize_track_key(alias)].append(entry)

    def tracks_for_program(self, program_id: str) -> tuple[ChunkTrackEntry, ...]:
        return tuple(self._by_program_id.get(program_id, ()))

    def categories_for_program(self, program_id: str) -> tuple[str, ...]:
        seen: list[str] = []
        seen_keys: set[str] = set()
        for entry in self._by_program_id.get(program_id, ()):
            for cat in entry.categories:
                k = normalize_track_key(cat)
                if k and k not in seen_keys:
                    seen_keys.add(k)
                    seen.append(cat)
        return tuple(seen)

    def shared_track_names(self) -> dict[str, tuple[str, ...]]:
        """Return track names that appear under more than one initiative."""
        out: dict[str, tuple[str, ...]] = {}
        for entries in self._by_official_norm.values():
            inits = tuple(sorted({e.initiative_id for e in entries}))
            if len(inits) > 1:
                out[entries[0].official_name] = inits
        return out

    def resolve_track(
        self,
        track_query: str | None,
        *,
        program_id: str | None = None,
    ) -> ChunkTrackEntry | None:
        """Resolve a user/LLM track query against official chunk tracks and their aliases.

        Priority:
        1. Exact official name match (program-scoped first, then global).
        2. Exact derived alias match (program-scoped first, then global).
        3. Unambiguous whole-phrase containment match for queries of length >= 4.
        """
        norm = normalize_track_key(track_query or "")
        if not norm or len(norm) < 2:
            return None

        def _pick(matches: list[ChunkTrackEntry]) -> ChunkTrackEntry | None:
            if not matches:
                return None
            if program_id:
                scoped = [m for m in matches if m.program_id == program_id]
                if scoped:
                    return scoped[0]
            return matches[0]

        # 1. Exact official track name
        exact = _pick(self._by_official_norm.get(norm, []))
        if exact is not None:
            return exact

        # 2. Exact alias match
        alias_hit = _pick(self._by_alias_norm.get(norm, []))
        if alias_hit is not None:
            return alias_hit

        # 3. Whole-phrase containment against official track names (for queries >= 4 chars)
        if len(norm) >= 4:
            pool = self._by_program_id.get(program_id, []) if program_id else list(self.tracks)
            if not pool:
                pool = list(self.tracks)
            pat = re.compile(rf"(?<!\w){re.escape(norm)}(?!\w)")
            contained = [
                entry for entry in pool if pat.search(normalize_track_key(entry.official_name))
            ]
            if len(contained) == 1:
                return contained[0]
            if contained:
                # Prefer shortest official name containing the phrase (most specific match).
                contained.sort(key=lambda e: len(e.official_name))
                return contained[0]

        return None

    def match_in_text(
        self,
        text: str,
        *,
        program_id: str | None = None,
    ) -> ChunkTrackEntry | None:
        """Find the most specific official chunk track explicitly mentioned in free text."""
        norm_text = normalize_track_key(text or "")
        if not norm_text:
            return None

        pool = list(self._by_program_id.get(program_id, ())) if program_id else list(self.tracks)
        if not pool:
            pool = list(self.tracks)

        best: tuple[int, ChunkTrackEntry] | None = None
        for entry in pool:
            for alias in entry.aliases:
                na = normalize_track_key(alias)
                if len(na) < 4:
                    continue
                if re.search(rf"(?<!\w){re.escape(na)}(?!\w)", norm_text):
                    if best is None or len(na) > best[0]:
                        best = (len(na), entry)
        return best[1] if best is not None else None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the catalog into a deterministic JSON-compatible structure."""
        by_program: dict[str, list[dict[str, Any]]] = {}
        for iid in sorted(self.programs_by_initiative):
            prog = self.programs_by_initiative[iid]
            if not prog.tracks:
                continue
            by_program[prog.initiative_name] = [
                {
                    "official_name": t.official_name,
                    "program_id": t.program_id,
                    "initiative_id": t.initiative_id,
                    "track_code": t.track_code,
                    "categories": list(t.categories),
                    "aliases": list(t.aliases),
                    "description": t.description,
                }
                for t in prog.tracks
            ]
        return {
            "source_chunks": str(self.source_path),
            "program_count_with_tracks": len(by_program),
            "total_program_track_pairs": len(self.tracks),
            "unique_track_names": len(self._by_official_norm),
            "programs": by_program,
        }


def build_track_catalog(chunks_path: str | Path = DEFAULT_CHUNKS_PATH) -> ChunkTrackCatalog:
    """Deterministically build the complete NTI track catalog from ``chunks.jsonl``."""
    path = Path(chunks_path)
    if not path.is_file():
        return ChunkTrackCatalog(source_path=path, programs={}, tracks=[])

    init_names: dict[str, str] = {}
    grouped_tracks: dict[tuple[str, str], dict[str, Any]] = {}

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            iid = str(rec.get("initiative_id") or "").strip()
            iname = str(rec.get("initiative") or "").strip()
            if iid and iname:
                init_names[iid] = iname

            tname = str(rec.get("track_name") or "").strip()
            if not tname or not iid:
                continue

            key = (iid, tname)
            bucket = grouped_tracks.get(key)
            if bucket is None:
                bucket = {
                    "initiative_id": iid,
                    "initiative_name": iname or init_names.get(iid, iid),
                    "official_name": tname,
                    "track_code": None,
                    "categories": [],
                    "cat_seen": set(),
                    "texts": [],
                }
                grouped_tracks[key] = bucket

            tcode = str(rec.get("track_code") or "").strip()
            if tcode and not bucket["track_code"]:
                bucket["track_code"] = tcode

            cat = str(rec.get("category") or "").strip()
            if cat and not _GEO_CATEGORY_RE.match(cat):
                ck = normalize_track_key(cat)
                if ck and ck not in bucket["cat_seen"]:
                    bucket["cat_seen"].add(ck)
                    bucket["categories"].append(cat)

            txt = str(rec.get("text") or "")
            if txt:
                bucket["texts"].append(txt)

    entries_by_init: dict[str, list[ChunkTrackEntry]] = defaultdict(list)
    all_entries: list[ChunkTrackEntry] = []

    for (iid, _tname), bucket in sorted(grouped_tracks.items(), key=lambda kv: (kv[0][0], kv[0][1].lower())):
        entry = ChunkTrackEntry(
            official_name=bucket["official_name"],
            program_id=INITIATIVE_TO_PROGRAM_ID.get(iid),
            initiative_id=iid,
            initiative_name=bucket["initiative_name"],
            track_code=bucket["track_code"],
            categories=tuple(bucket["categories"]),
            aliases=_derive_aliases(bucket["official_name"], bucket["track_code"]),
            description=_extract_short_description(bucket["texts"]),
        )
        entries_by_init[iid].append(entry)
        all_entries.append(entry)

    programs: dict[str, ChunkProgramSummary] = {}
    for iid, iname in sorted(init_names.items()):
        programs[iid] = ChunkProgramSummary(
            initiative_id=iid,
            program_id=INITIATIVE_TO_PROGRAM_ID.get(iid),
            initiative_name=iname,
            tracks=tuple(entries_by_init.get(iid, ())),
        )

    return ChunkTrackCatalog(source_path=path, programs=programs, tracks=all_entries)


@lru_cache(maxsize=4)
def _load_cached(resolved_path: str, mtime_ns: int) -> ChunkTrackCatalog:
    return build_track_catalog(Path(resolved_path))


def load_chunk_track_catalog(chunks_path: str | Path = DEFAULT_CHUNKS_PATH) -> ChunkTrackCatalog:
    """Load the chunk-derived catalog, automatically refreshing if ``chunks.jsonl`` changes."""
    path = Path(chunks_path)
    if not path.is_file():
        return ChunkTrackCatalog(source_path=path, programs={}, tracks=[])
    stat = path.stat()
    return _load_cached(str(path.resolve()), stat.st_mtime_ns)


if __name__ == "__main__":  # pragma: no cover - CLI helper for inspection/export
    import argparse

    parser = argparse.ArgumentParser(description="Build/inspect the NTI track catalog from chunks.jsonl")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS_PATH), help="Path to chunks.jsonl")
    parser.add_argument("--output", default="", help="Optional path to write JSON catalog snapshot")
    args = parser.parse_args()

    cat = build_track_catalog(args.chunks)
    payload = json.dumps(cat.to_dict(), ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(payload, encoding="utf-8")
        print(f"Wrote {len(cat.tracks)} program-track entries to {args.output}")
    else:
        print(payload)
