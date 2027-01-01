"""What the visitor says about themself: extracted, validated in code and merged into the session.

The LLM only reads the visitor's own message. Whatever it returns is checked here against fixed
codes, so a wrong or hostile reply can drop a value but never invent one. A qualification or a field
of study is also kept only when the message holds a cue for it (`_stated`): the model proposes, the
code checks the evidence."""

import json
import re
from collections.abc import Sequence
from datetime import date
from typing import NamedTuple

from app.catalog.qualifications import FIELD_CODES, QUALIFICATION_RANK
from app.catalog.rules import CORE_FIELDS, is_open
from app.chat.llm_support import LLMError, traced_complete
from app.chat.prompts import SYSTEM_PROFILE
from app.contract import LLMClient, Message, Profile, Program
from app.retrieval.normalize import normalize
from app.retrieval.spellcheck import correct_typos

__all__ = [
    "PROFILE_SCHEMA",
    "Gaps",
    "extract_profile",
    "extract_profile_checked",
    "missing_for_recommendation",
    "required_fields",
]

PROFILE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["qualification", "age", "field_of_study", "skills", "interests", "goal"],
    "properties": {
        "qualification": {"enum": [*QUALIFICATION_RANK, None]},
        "age": {"type": ["integer", "null"]},
        "field_of_study": {"enum": [*FIELD_CODES, None]},
        "skills": {"type": "array", "items": {"type": "string"}},
        "interests": {"type": "array", "items": {"type": "string"}},
        "goal": {"type": ["string", "null"]},
    },
}

MIN_AGE, MAX_AGE = 14, 70

# Run on normalize(text): digits are Latin, ة is ه, punctuation is a space ("I'm" is "i m").
# "25 سنة خبرة" and "5 years experience" count years of work, not of life: a number that is
# followed by an experience word (with or without the unit and "of" between) is not an age.
_UNIT = r"(?:سنه|سنين|عام|years?|yrs?)"
_EXPERIENCE = rf"(?!\s*(?:{_UNIT}\s*)?(?:of\s+)?(?:خبره|experience))"
_AGE = re.compile(
    rf"(?<!\d)(\d{{1,2}})\s*{_UNIT}(?!\w){_EXPERIENCE}"
    rf"|(?<!\w)(?:[وف]?(?:عندي|عمري)|i\s?a?m)\s+(\d{{1,2}})(?!\d){_EXPERIENCE}"
)


def _age_from_text(text: str) -> int | None:
    """The first age in the message that is between 14 and 70; other numbers are not ages."""
    for match in _AGE.finditer(normalize(text)):
        age = int(match.group(1) or match.group(2))
        if MIN_AGE <= age <= MAX_AGE:
            return age
    return None


def _valid_age(value: object) -> int | None:
    # a bool is an int to Python, but True and False are never within 14..70
    if isinstance(value, int) and MIN_AGE <= value <= MAX_AGE:
        return value
    return None


def _from_the_llm(text: str, llm: LLMClient) -> dict:
    """The model's JSON object, or {} when it fails or does not return one."""
    try:
        raw = traced_complete(
            llm,
            SYSTEM_PROFILE,
            [Message(role="user", content=text)],
            PROFILE_SCHEMA,
            schema_name="profile",
        )
        data = json.loads(raw)
    except (LLMError, TypeError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _code(value: object, allowed: Sequence[str]) -> str | None:
    return value if isinstance(value, str) and value in allowed else None


# What a model writes when the visitor said nothing, in the form `normalize` gives ("n/a" is "n a").
# Workers AI answered "goal": "unknown" for a message with no goal (2026-12-06). A value that is only
# one of these is no value: the goal, a skill or an interest that is a placeholder is dropped.
PLACEHOLDERS = frozenset(
    {
        "unknown",
        "none",
        "null",
        "n a",
        "na",
        "not specified",
        "not mentioned",
        "غير معروف",
        "لا يوجد",
        "مش معروف",
    }
)


def _text(value: object) -> str | None:
    """The stripped string, or None for anything else, an empty text and a placeholder."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return None if not text or normalize(text) in PLACEHOLDERS else text


def _union(old: list[str], new: object) -> list[str]:
    """`old` then the new strings, without normalized duplicates and blanks, in first-seen order."""
    merged = list(old)
    seen = {normalize(item) for item in old}
    for item in new if isinstance(new, list) else []:
        text = _text(item)
        key = normalize(text or "")
        if key and key not in seen:
            seen.add(key)
            merged.append(text)  # type: ignore[arg-type]  # a non-empty key means text is a str
    return merged


# What the visitor must have written for a qualification or a field of study to count, in the form
# `normalize` gives (ة is ه, أ and إ are ا, ى is ي, punctuation is a space). An AI word alone ("ai",
# "ذكاء اصطناعي", "بزاكر ai") is neither a qualification nor a field of study, so it is no cue.
QUALIFICATION_CUES: dict[str, tuple[str, ...]] = {
    "secondary": ("ثانوي", "ثانويه", "ثانويه عامه", "high school", "secondary"),
    "technical_diploma": ("دبلوم", "معهد فني", "diploma"),
    "undergraduate": ("طالب", "طالبه", "في سنه", "في الكليه", "student", "undergraduate"),
    "bachelor": (
        "خريج",
        "خريجه",
        "اتخرجت",
        "بكالوريوس",
        "ليسانس",
        "graduate",
        "graduated",
        "bachelor",
    ),
    "master": ("ماجستير", "master", "masters"),
    "phd": ("دكتوراه", "phd", "doctorate"),
}
FIELD_CUES: dict[str, tuple[str, ...]] = {
    "computer_science": (
        "حاسبات",
        "علوم حاسب",
        "حاسب",
        "نظم معلومات",
        "تكنولوجيا المعلومات",
        "كليه ذكاء اصطناعي",
        "computer science",
        "cs",
        "information systems",
        "it faculty",
        "faculty of ai",
        # an AI word with a study word is a field (Mosap's message of 2026-12-07: "graduated from AI
        # departement"); an AI word alone is not
        "ai department",
        "ai departement",
        "department of ai",
        "department of artificial intelligence",
        "artificial intelligence department",
        "faculty of artificial intelligence",
        "artificial intelligence faculty",
        "major is ai",
        "major in ai",
        "degree in ai",
        "قسم ذكاء اصطناعي",
        "قسم الذكاء الاصطناعي",
        "قسم ai",
        "كليه الذكاء الاصطناعي",
        "تخصص ذكاء اصطناعي",
        "تخصص ai",
        "تخصصي ai",
    ),
    "engineering": ("هندسه", "مهندس", "engineering", "engineer"),
    # "علوم" alone is a cue only outside a longer cue of another field ("علوم حاسب", "دار علوم")
    "science": (
        "كليه علوم",
        "علوم",
        "science faculty",
        "faculty of science",
        "physics",
        "chemistry",
        "biology",
        "فيزياء",
        "كيمياء",
        "احياء",
    ),
    "commerce": (
        "تجاره",
        "محاسبه",
        "اداره اعمال",
        "commerce",
        "accounting",
        "business administration",
    ),
    "arts_humanities": (
        "اداب",
        "حقوق",
        "الالسن",  # الألسن, normalized: the bare word "السن" is also "age"
        "لغات",
        "اعلام",
        "تربيه",  # but not "تربيه نوعيه", which is `other` (see _SUBSUMED)
        "دار علوم",
        "arts",
        "law",
        "languages",
        "mass communication",
        "education",
        "humanities",
    ),
    # a faculty with no code of its own is `other`; its name is the cue
    "other": (
        "كليه",
        "faculty",
        "تخصص",
        "major",
        "اتخرجت من",
        # medicine is named as a study: the bare "طب" is the Egyptian "well" ("طب والتقديم امتى؟")
        "خريج طب",
        "خريجه طب",
        "طالب طب",
        "طالبه طب",
        "دارس طب",
        "دارسه طب",
        "درست طب",
        "خريج الطب",
        "طالب الطب",
        "دارس الطب",
        "درست الطب",
        "طب بشري",
        "الطب البشري",
        "طب اسنان",
        "طب الاسنان",
        "صيدله",
        "اسنان",
        "تمريض",
        "زراعه",
        "بيطري",
        "سياحه وفنادق",
        "سياحه",
        "فنون جميله",
        "فنون تطبيقيه",
        "تربيه نوعيه",
        "رياضه",
        "خدمه اجتماعيه",
        "medicine",
        "medical school",
        "pharmacy",
        "dentistry",
        "nursing",
        "agriculture",
        "veterinary",
        "tourism",
        "fine arts",
    ),
}
# What a visitor writes before the job they want to have, in the form `normalize` gives. Shared with
# the intent rules: a goal and a stated background together are a request for a recommendation (R3).
GOAL_CUES: tuple[str, ...] = tuple(
    dict.fromkeys(
        normalize(phrase)
        for phrase in (
            "عايز ابقى",
            "عاوز ابقى",
            "عايزه ابقى",
            "عاوزه ابقى",
            "نفسي ابقى",
            "عايز اكون",
            "عاوز اكون",
            "نفسي اكون",
            "عايز اشتغل",
            "عاوز اشتغل",
            "عايزه اشتغل",
            "عاوزه اشتغل",
            "نفسي اشتغل",
            "hoping to become",
            "hoping to be",
            "hope to become",
            "want to be",
            "want to become",
            "wanna be",
            "wanna become",
            "want to work as",
            "want to work in",
        )
    )
)
_ARABIC = re.compile("[؀-ۿ]")
# an Arabic cue may follow "و", "ف", "ب", "ل" or the article ("وخريج", "من الهندسه", "بالهندسه")
_CLITIC = r"(?:[وفبل]?ال|[وفبل])?"


def _alternatives(cues: Sequence[str]) -> str:
    return "|".join((_CLITIC if _ARABIC.match(cue) else "") + re.escape(cue) for cue in cues)


def _cue_pattern(cues: Sequence[str]) -> re.Pattern[str]:
    """The cues as whole words (or whole phrases) of a normalized message."""
    return re.compile(rf"(?<!\w)(?:{_alternatives(cues)})(?!\w)")


def states_background(message: str) -> bool:
    """Did the visitor say they are a student or a graduate (any qualification cue)?"""
    text = f" {normalize(message)} "
    return any(pattern.search(text) for pattern in _QUALIFICATION_CUES.values())


def states_goal(message: str) -> bool:
    """Did the visitor say what they want to be or to work as ("عايز ابقى", "want to be")?"""
    return _GOAL.search(f" {normalize(message)} ") is not None


_GOAL = _cue_pattern(GOAL_CUES)
_QUALIFICATION_CUES = {code: _cue_pattern(cues) for code, cues in QUALIFICATION_CUES.items()}
_FIELD_CUES = {code: _cue_pattern(cues) for code, cues in FIELD_CUES.items()}
# Phrases that are blanked out of the message before a field's cues are looked for, because a longer
# phrase says another field: "علوم حاسب" and "دار علوم" are not the faculty of science, and "تربيه
# نوعيه" is not education.
# "engineer" is the job the visitor wants after a goal phrase ("want to be an AI engineer", "عايز ابقى
# مهندس AI"), not their faculty: the goal phrase, up to three words and the word are blanked. A word
# that starts the visitor's own sentence ("i m", "انا") ends the span, so "... want to be an AI
# developer, I'm an engineer" still says engineering.
_ENGINEER_GOAL = re.compile(
    rf"(?<!\w)(?:{_alternatives(GOAL_CUES)})\s+(?:(?!(?:i|m|am|انا|وانا)\s)\S+\s+){{0,3}}"
    rf"(?:engineer|{_CLITIC}مهندس)(?!\w)"
)
_NEGATED_FACULTY = re.compile(
    r"(?<!\w)(?:[وف]?(?:مش|ما|مبقولش|مقولتش|مقلتش|معرفش|مفيش)|لا|بدون|من\s+غير|"
    r"not|don\s+t|do\s+not|won\s+t|will\s+not|can\s+t|cannot|refuse|prefer\s+not|no)"
    r"(?:\s+\S+){0,4}\s+"
    r"(?:اسم\s+)?(?:(?:ال)?(?:كليه|تخصص)|faculty|major|degree)(?!\w)",
    re.IGNORECASE,
)
_SUBSUMED = {
    "science": _cue_pattern((*FIELD_CUES["computer_science"], "دار علوم")),
    "arts_humanities": _cue_pattern(("تربيه نوعيه",)),
    "engineering": _ENGINEER_GOAL,
    "other": _NEGATED_FACULTY,
}


def _stated(message: str, code: str, cues: dict[str, re.Pattern[str]]) -> bool:
    """Did the visitor write something that says `code`? Whole words of the normalized message.

    The model that reads the message (a 4B one, run locally) invents facts: for "رشحلي تراك مناسب",
    which says nothing about the visitor, it returned a qualification and a field twice in a row. The
    asks of the recommendation depend on these two fields, so its value is kept only when the message
    holds a cue for it. A cue for a different level or field does not count."""
    text = f" {normalize(message)} "
    if cues is _FIELD_CUES and code in _SUBSUMED:
        text = _SUBSUMED[code].sub(" ", text)
    return cues[code].search(text) is not None


def _single_cue(message: str, cues: dict[str, re.Pattern[str]]) -> str | None:
    """The one code whose cue the message holds, or None when it holds none or several.

    The other half of the check above: the 4B model also misses or mislabels what the visitor did
    say (Ollama eval, 2026-12-07: "I graduated from the AI department ..." came back once as
    "undergraduate", which was dropped, and the bot asked "student or graduate?"). A message that
    names exactly one level (or one field) gives that level itself."""
    found = [code for code in cues if _stated(message, code, cues)]
    return found[0] if len(found) == 1 else None


def extract_profile_checked(
    text: str, current: Profile, llm: LLMClient
) -> tuple[Profile, dict[str, str]]:
    """`extract_profile`, and the model's values that were dropped because the message does not say
    them: `{"qualification": ..., "field_of_study": ...}` for those that were (codes, never text)."""
    cleaned_text = correct_typos(text).corrected
    data = _from_the_llm(cleaned_text, llm)
    age = _age_from_text(cleaned_text) or _valid_age(data.get("age"))
    qualification = _code(data.get("qualification"), tuple(QUALIFICATION_RANK))
    field = _code(data.get("field_of_study"), FIELD_CODES)
    dropped: dict[str, str] = {}
    if qualification is not None and not _stated(cleaned_text, qualification, _QUALIFICATION_CUES):
        dropped["qualification"], qualification = qualification, None
    if field is not None and not _stated(cleaned_text, field, _FIELD_CUES):
        dropped["field_of_study"], field = field, None
    if qualification is None:
        qualification = _single_cue(cleaned_text, _QUALIFICATION_CUES)
    if field is None:
        field = _single_cue(cleaned_text, _FIELD_CUES)
    update = {
        "qualification": qualification,
        "age": age,
        "field_of_study": field,
        "goal": _text(data.get("goal")),
    }
    profile = current.model_copy(
        update={
            **{key: value for key, value in update.items() if value is not None},
            "skills": _union(current.skills, data.get("skills")),
            "interests": _union(current.interests, data.get("interests")),
        }
    )
    return profile, dropped


def extract_profile(text: str, current: Profile, llm: LLMClient) -> Profile:
    """`current` plus what this message says. A new value replaces an old one, lists are unioned.

    The age comes from the message by regex when it holds one; the model's age is the fallback. A
    model value outside the fixed codes, a qualification or field the message does not say, or an
    LLM failure, leaves `current` as it was; a message whose words name exactly one level (or one
    field) gives it even when the model missed it."""
    return extract_profile_checked(text, current, llm)[0]


# --- which fields recommend() must know before it can rank


def required_fields(programs: Sequence[Program], today: date) -> list[str]:
    """The core fields that at least one open program asks about, in CORE_FIELDS order."""
    asked = {
        "qualification": lambda p: (
            p.min_qualification is not None or p.max_qualification is not None
        ),
        "age": lambda p: p.max_age is not None,
        "field_of_study": lambda p: bool(p.allowed_fields),
    }
    open_programs = [p for p in programs if is_open(p, today)]
    return [f for f in CORE_FIELDS if any(asked[f](p) for p in open_programs)]


def _is_missing(profile: Profile, field: str) -> bool:
    # The same test the rules engine applies: blank and unknown values are never guessed at.
    if field == "qualification":
        return profile.qualification not in QUALIFICATION_RANK
    if field == "age":
        return profile.age is None
    return not normalize(profile.field_of_study or "")


class Gaps(NamedTuple):
    """What a recommendation still lacks: the required fields and the optional ones."""

    required: list[str]
    optional: list[str]


def _optional_is_missing(profile: Profile, field: str) -> bool:
    if field == "goal":
        return not normalize(profile.goal or "")
    return not any(normalize(skill) for skill in profile.skills)


def missing_for_recommendation(profile: Profile, programs: Sequence[Program], today: date) -> Gaps:
    """What the bot asks before it recommends (R1).

    Required, always: the qualification and the field of study. The age only when an open program
    limits it (`required_fields`, as before). Optional: the goal and the skills. Each list holds
    what the visitor has not given yet, in the order the questions are asked."""
    required = ["qualification", "field_of_study"]
    if "age" in required_fields(programs, today):
        required.append("age")
    return Gaps(
        required=[field for field in required if _is_missing(profile, field)],
        optional=[field for field in ("goal", "skills") if _optional_is_missing(profile, field)],
    )
