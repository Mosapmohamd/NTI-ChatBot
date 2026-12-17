"""Eligibility, recommendation and application rules over the catalog.

Every function here is pure: no I/O and no clock (`today` is always passed in). These rules decide
who is eligible for what; the LLM only explains their output."""

from collections.abc import Sequence
from datetime import date

from app.catalog.qualifications import QUALIFICATION_RANK
from app.contract import ApplicationPrep, Eligibility, Profile, Program, Recommendation
from app.retrieval.normalize import normalize, tokens

CORE_FIELDS = ["qualification", "age", "field_of_study"]

_CLOSED = "program is closed"


def is_open(program: Program, today: date) -> bool:
    """Open from `opens_on` to `closes_on`, both days included; a missing end is not a limit.

    `registration_open is False` (the page says "Registration closed") closes the program whatever
    the dates say; `True` and `None` change nothing, the dates decide."""
    if program.registration_open is False:
        return False
    started = program.opens_on is None or program.opens_on <= today
    not_ended = program.closes_on is None or program.closes_on >= today
    return started and not_ended


# --- eligibility ------------------------------------------------------------------------------
# Each check returns None (the program asks nothing here), "met", "unmet" or "missing".


def _check_qualification(profile: Profile, program: Program) -> str | None:
    """`min_qualification` and `max_qualification` are both inclusive; either may be None."""
    lowest, highest = program.min_qualification, program.max_qualification
    if lowest is None and highest is None:
        return None
    have = profile.qualification
    if have not in QUALIFICATION_RANK:  # None, blank or an unknown value is never guessed at
        return "missing"
    rank = QUALIFICATION_RANK[have]
    if lowest is not None and rank < QUALIFICATION_RANK[lowest]:
        return "unmet"
    if highest is not None and rank > QUALIFICATION_RANK[highest]:
        return "unmet"
    return "met"


def _check_age(profile: Profile, program: Program) -> str | None:
    if program.max_age is None:
        return None
    if profile.age is None:
        return "missing"
    return "met" if profile.age <= program.max_age else "unmet"


def _check_field_of_study(profile: Profile, program: Program) -> str | None:
    if not program.allowed_fields:  # empty means any field
        return None
    have = normalize(profile.field_of_study or "")
    if not have:
        return "missing"
    return "met" if have in {normalize(field) for field in program.allowed_fields} else "unmet"


_CHECKS = {
    "qualification": _check_qualification,
    "age": _check_age,
    "field_of_study": _check_field_of_study,
}


def evaluate_eligibility(profile: Profile, program: Program, today: date) -> Eligibility:
    """Check the three core fields. Skills and free-text conditions never change the status, and
    neither does whether the program is open (see `is_open`)."""
    results = {field: _CHECKS[field](profile, program) for field in CORE_FIELDS}
    met = [f for f in CORE_FIELDS if results[f] == "met"]
    unmet = [f for f in CORE_FIELDS if results[f] == "unmet"]
    missing = [f for f in CORE_FIELDS if results[f] == "missing"]
    status = "not_eligible" if unmet else "unknown" if missing else "eligible"
    return Eligibility(status=status, met=met, unmet=unmet, missing=missing)


# --- recommendation ---------------------------------------------------------------------------


def _token_set(*texts: str) -> set[str]:
    found: set[str] = set()
    for text in texts:
        found.update(tokens(text))
    return found


def recommend(
    profile: Profile, programs: Sequence[Program], today: date, limit: int = 3
) -> list[Recommendation]:
    """Open, not-ineligible programs ranked by score, best first (ties by program id).

    score = 2.0 if eligible else 1.0, +1.0 per matched interest/goal token, +0.5 per matched skill.
    reasons = "eligible" or one "needs: <field>" per missing field, then "interest: <token>"
    (sorted), then "skill: <skill>" (program order)."""
    profile_tokens = _token_set(*profile.interests, profile.goal or "")
    profile_skills = {normalize(skill) for skill in profile.skills} - {""}

    ranked: list[Recommendation] = []
    for program in programs:
        if not is_open(program, today):
            continue
        eligibility = evaluate_eligibility(profile, program, today)
        if eligibility.status == "not_eligible":
            continue

        program_tokens = _token_set(
            program.name_en, program.name_ar, program.track, *program.required_skills
        )
        matched_tokens = sorted(profile_tokens & program_tokens)
        matched_skills: list[str] = []
        seen: set[str] = set()
        for skill in program.required_skills:
            key = normalize(skill)
            if key in profile_skills and key not in seen:
                seen.add(key)
                matched_skills.append(skill)

        score = (
            (2.0 if eligibility.status == "eligible" else 1.0)
            + 1.0 * len(matched_tokens)
            + 0.5 * len(matched_skills)
        )
        reasons = (
            ["eligible"]
            if eligibility.status == "eligible"
            else [f"needs: {field}" for field in eligibility.missing]
        )
        reasons += [f"interest: {token}" for token in matched_tokens]
        reasons += [f"skill: {skill}" for skill in matched_skills]
        ranked.append(
            Recommendation(
                program_id=program.id, score=score, reasons=reasons, eligibility=eligibility
            )
        )

    ranked.sort(key=lambda r: (-r.score, r.program_id))
    return ranked[: max(limit, 0)]


# --- application preparation -------------------------------------------------------------------


def prepare_application(profile: Profile, program: Program, today: date) -> ApplicationPrep:
    """What to prepare before applying. The bot never submits anything."""
    missing_info = list(evaluate_eligibility(profile, program, today).missing)
    if not is_open(program, today):  # closed, or not open yet
        missing_info.append(_CLOSED)
    return ApplicationPrep(
        checklist=[*program.conditions, *(f"skill: {skill}" for skill in program.required_skills)],
        missing_info=missing_info,
        apply_url=program.apply_url,
    )


# --- listing ----------------------------------------------------------------------------------


def list_available(programs: Sequence[Program], kind: str | None, today: date) -> list[Program]:
    """Open programs, in input order. `kind=None` is every kind; an unknown kind matches none."""
    return [p for p in programs if (kind is None or p.kind == kind) and is_open(p, today)]
