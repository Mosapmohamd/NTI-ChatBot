"""Load the hand-written catalog (`programs.yaml`) into `Program` objects.

Only approved entries are returned, and an approved entry must pass every check below, so a typo
fails loudly when the catalog is loaded instead of showing a visitor a wrong deadline or link.
`checked_on`, `apply_url_external` and `registration_seen_on` are YAML-only fields: they are
removed before `Program` is built, and `Program` (contract.py) only gained `registration_open`
and `max_qualification`.
"""

import re
from datetime import date, datetime
from pathlib import Path

import yaml
from pydantic import ValidationError

from app.catalog.qualifications import FIELD_CODES, QUALIFICATION_RANK
from app.contract import Program
from app.urls import host_allowed, host_of

DEFAULT_PATH = Path(__file__).with_name("programs.yaml")

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_EMAIL = re.compile(r"(?P<name>[A-Za-z0-9._%+-]+)@(?P<host>[A-Za-z0-9.-]+)")
_YAML_ONLY_FIELDS = ("checked_on", "apply_url_external", "registration_seen_on")
_KNOWN_FIELDS = set(Program.model_fields) | set(_YAML_ONLY_FIELDS)


class CatalogError(Exception):
    """The catalog file is malformed or an approved entry breaks a rule."""


def load_programs(path: Path | None = None, allowed_domain: str = "nti.sci.eg") -> list[Program]:
    """Return the approved entries of `path` (default: the packaged programs.yaml), in file order.

    Skipped without error: `approved: false` (or absent) and `needs_review: true`. Raises
    CatalogError, naming the entry id (or `programs[N]` when it has none), for a malformed file or
    an approved entry that has no valid `checked_on` date, a `registration_open` that is not null
    without a valid `registration_seen_on` date, a source_url or apply_url outside
    `allowed_domain`, a duplicate id, an unknown min_qualification, max_qualification or field,
    a min_qualification ranking above max_qualification, opens_on after closes_on, a contact_email
    that is not one address on `allowed_domain`, or any value `Program` rejects.
    """
    entries = _read_entries(Path(path) if path else DEFAULT_PATH)
    _check_unique_ids(entries)

    domain = allowed_domain.lower()
    programs: list[Program] = []
    for index, entry in enumerate(entries):
        label = _label(entry, index)
        if not isinstance(entry, dict):
            raise CatalogError(f"{label}: an entry must be a mapping of fields")
        approved = _flag(entry, "approved", label)
        needs_review = _flag(entry, "needs_review", label)
        if approved and not needs_review:
            programs.append(_build_program(entry, label, domain))
    return programs


def program_ids(path: Path | None = None) -> set[str]:
    """The `id` of every entry of the catalog file, approved or not (a track may belong to a
    program that is still a draft)."""
    entries = _read_entries(Path(path) if path else DEFAULT_PATH)
    return {entry["id"] for entry in entries if isinstance(entry, dict) and "id" in entry}


def _read_entries(path: Path) -> list:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CatalogError(f"{path.name} is not valid YAML: {exc}") from exc
    if data is None:
        return []
    if not isinstance(data, dict):
        raise CatalogError(f"{path.name} must be a mapping with a top-level `programs:` list")
    unknown = [str(key) for key in data if key != "programs"]
    if unknown:  # `program:` would otherwise load as an empty catalog without a word
        raise CatalogError(
            f"unknown top-level key(s) in {path.name}: {', '.join(unknown)} "
            "(the only top-level key is `programs:`)"
        )
    entries = data.get("programs")
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise CatalogError(f"`programs:` in {path.name} must be a list of entries")
    return entries


def _label(entry, index: int) -> str:
    entry_id = entry.get("id") if isinstance(entry, dict) else None
    return entry_id if isinstance(entry_id, str) and entry_id else f"programs[{index}]"


def _check_unique_ids(entries: list) -> None:
    seen: dict[str, int] = {}
    for index, entry in enumerate(entries):
        entry_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(entry_id, str) or not entry_id:
            continue
        if entry_id in seen:
            raise CatalogError(
                f"{entry_id}: duplicate id (programs[{seen[entry_id]}] and programs[{index}])"
            )
        seen[entry_id] = index


def _flag(entry: dict, key: str, label: str) -> bool:
    value = entry.get(key, False)
    if not isinstance(value, bool):
        raise CatalogError(f"{label}: {key} must be true or false, got {value!r}")
    return value


def _build_program(entry: dict, label: str, domain: str) -> Program:
    fields = dict(entry)
    checked_on = fields.pop("checked_on", None)
    external = fields.pop("apply_url_external", False)
    has_seen_on = "registration_seen_on" in fields
    seen_on = fields.pop("registration_seen_on", None)

    if checked_on is None:
        raise CatalogError(f"{label}: an approved entry needs checked_on (YYYY-MM-DD)")
    if not _is_date(checked_on):
        raise CatalogError(f"{label}: checked_on {checked_on!r} is not a valid date (YYYY-MM-DD)")
    if fields.get("registration_open") is not None and not has_seen_on:
        raise CatalogError(
            f"{label}: registration_open needs registration_seen_on (YYYY-MM-DD, the day the page "
            "was read)"
        )
    if has_seen_on and not _is_date(seen_on):
        raise CatalogError(
            f"{label}: registration_seen_on {seen_on!r} is not a valid date (YYYY-MM-DD)"
        )
    if not isinstance(external, bool):
        raise CatalogError(f"{label}: apply_url_external must be true or false, got {external!r}")
    unknown = sorted(str(key) for key in fields if key not in Program.model_fields)
    if unknown:
        raise CatalogError(f"{label}: unknown field(s): {', '.join(unknown)}")

    try:
        program = Program.model_validate(fields)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        raise CatalogError(f"{label}: invalid entry ({problems})") from exc

    if not host_allowed(program.source_url, domain):
        raise CatalogError(
            f"{label}: source_url {program.source_url!r} is not on {domain} or www.{domain}"
        )
    if external:
        if not host_of(program.apply_url):
            raise CatalogError(f"{label}: apply_url {program.apply_url!r} is not an http(s) URL")
    elif not host_allowed(program.apply_url, domain):
        raise CatalogError(
            f"{label}: apply_url {program.apply_url!r} is not on {domain} or www.{domain} "
            "(set apply_url_external: true only for another official NTI host)"
        )
    if program.contact_email is not None:
        found = _EMAIL.fullmatch(program.contact_email)
        if not found or found.group("host").lower() != domain:
            raise CatalogError(
                f"{label}: contact_email {program.contact_email!r} must be one address on "
                f"{domain} (name@{domain})"
            )
    for name in ("min_qualification", "max_qualification"):
        qualification = getattr(program, name)
        if qualification is not None and qualification not in QUALIFICATION_RANK:
            raise CatalogError(
                f"{label}: {name} {qualification!r} is not one of {', '.join(QUALIFICATION_RANK)}"
            )
    lowest, highest = program.min_qualification, program.max_qualification
    if (
        lowest is not None
        and highest is not None
        and (QUALIFICATION_RANK[lowest] > QUALIFICATION_RANK[highest])
    ):
        raise CatalogError(
            f"{label}: min_qualification {lowest!r} ranks above max_qualification {highest!r}"
        )
    unknown_fields = [value for value in program.allowed_fields if value not in FIELD_CODES]
    if unknown_fields:
        raise CatalogError(
            f"{label}: allowed_fields {', '.join(repr(value) for value in unknown_fields)} "
            f"is not one of {', '.join(FIELD_CODES)}"
        )
    if program.opens_on and program.closes_on and program.opens_on > program.closes_on:
        raise CatalogError(
            f"{label}: opens_on {program.opens_on} is after closes_on {program.closes_on}"
        )
    return program


def _is_date(value) -> bool:
    if isinstance(value, datetime):
        return False
    if isinstance(value, date):
        return True
    if isinstance(value, str) and _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return False
        return True
    return False
