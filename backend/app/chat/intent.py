"""Decide what a visitor message is asking for, from fixed keyword lists (no LLM)."""

import re
import unicodedata
from collections.abc import Sequence
from typing import Literal, NamedTuple

from app.chat.profile import states_background, states_goal
from app.contract import Choice, Location, Program, ProgramKind, Track
from app.retrieval.normalize import latin_digits, load_aliases, normalize

Intent = Literal[
    "question", "recommend", "prepare", "list_available", "list_tracks", "location", "complaint"
]


def _phrases(*raw: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(p for p in (normalize(r) for r in raw) if p))


_RECOMMEND = _phrases(
    # Arabic
    "رشحلي",
    "رشح لي",
    "ترشحلي",
    "يناسبني",
    "مناسب ليا",
    "انهي برنامج",
    "اي برنامج",
    "انسب برنامج",
    # English
    "recommend",
    "suits me",
    "suit me",
    "which program",
    "best program",
    "fit me",
    # what suits the visitor; with a track word it is the track recommendation (R1)
    "suitable for me",
    "مناسب لي",
)
# A question about the tracks of a program is answered from the tracks catalog, never by the model,
# so it is checked before `question` (see detect_intent). It is one of: a plural track word,
# "which track", or a singular track word together with a recommend phrase. A recommend phrase
# makes it the track recommendation (`recommend`), anything else the track list (`list_tracks`).
# A singular track word alone ("the prerequisites of the X track") is a question about one track.
_TRACKS_PLURAL = _phrases("tracks", "التراكات", "تراكات", "المسارات", "مسارات")
_WHICH_TRACK = _phrases("which track", "انهي تراك", "انهي مسار")
_TRACK_SINGULAR = _phrases("track", "تراك", "مسار")
# A request for the list itself, with a singular track word in it ("the track list of X").
_TRACK_LIST = _phrases("track list", "list of tracks", "قائمة التراكات", "قائمة المسارات")
# A course word next to a place that has Creativa tracks is a question about that place's tracks.
_COURSE = _phrases("course", "courses", "كورس", "كورسات", "دورة", "دورات")
_PREPARE = _phrases(
    "اقدم",
    "التقديم",
    "قدم في",
    "اسجل",
    "apply",
    "application",
    "register",
)
_LIST_AVAILABLE = _phrases(
    "متاح",
    "المتاحه",
    "المتاحة",
    "منح",
    "وظايف",
    "وظائف",
    "فعاليات",
    "مبادرات",
    "available",
    "open now",
    "scholarships",
    "jobs",
    "events",
    "initiatives",
)
# The kind of opportunity a list request is about; every phrase is a whole word as written.
_KINDS: dict[ProgramKind, tuple[str, ...]] = {
    "scholarship": _phrases("منح", "scholarships"),
    "job": _phrases("وظايف", "وظائف", "jobs"),
    "event": _phrases("فعاليات", "events"),
    "initiative": _phrases("مبادرات", "initiatives"),
    "training": _phrases("تدريبات", "دورات", "trainings", "courses"),
}


# What an Arabic word may carry before a keyword, as it is after normalize(): the definite article,
# "and the" / "with the" / "so the" / "like the", "for the" (ل + ال, where the alef drops: "للمنح")
# and "and". The empty prefix is the keyword as written.
_ARABIC_PREFIXES = ("", "ال", "وال", "بال", "فال", "كال", "لل", "و")


def _starts_with_arabic_letter(phrase: str) -> bool:
    return bool(phrase) and unicodedata.name(phrase[0], "").startswith("ARABIC LETTER")


def _find(haystack: str, phrase: str, arabic_prefixes: Sequence[str] = _ARABIC_PREFIXES) -> int:
    """Where `phrase` first occurs in the haystack as a whole phrase, or -1 (see `_contains`)."""
    prefixes = arabic_prefixes if _starts_with_arabic_letter(phrase) else ("",)
    hits = [haystack.find(f" {prefix}{phrase} ") for prefix in prefixes]
    return min((hit for hit in hits if hit >= 0), default=-1)


def _contains(haystack: str, phrases: Sequence[str]) -> bool:
    """Whole normalized phrases only (the `expand_aliases` word-boundary rule).

    An Arabic phrase also matches when the visitor's word carries one of the common prefixes, so
    "المنح", "والمنح", "بالمنح" and "للمنح" all find the keyword "منح". English phrases, and phrases
    that do not start with an Arabic letter, are matched as written."""
    return any(_find(haystack, phrase) >= 0 for phrase in phrases)


def phrases_in(text: str, phrases: Sequence[str]) -> bool:
    """True when `text` holds one of the (already normalized) `phrases` as whole words, the way the
    intent keywords are matched: an Arabic phrase may carry a prefix (بالذكاء, والتراكات)."""
    return _contains(f" {normalize(text)} ", phrases)


# What differs from one program to the next, so a question about it names no answer until the
# program is known: what it costs, how to apply, who may, how long it lasts and when it starts. The
# Egyptian words are here too (فلوس, بكام, اقدم), with the "ب" a visitor glues to them, which is not
# one of the prefixes the match allows (_ARABIC_PREFIXES). A cue is a reason to ask which program, not
# to answer: the sentence that holds it may be about anything.
_PROGRAM_ATTRIBUTE = _phrases(
    # fees
    "فلوس",
    "بفلوس",
    "بكام",
    "سعر",
    "اسعار",
    "تكلفه",
    "تكلفة",
    "تكاليف",
    "مصاريف",
    "مصروفات",
    "رسوم",
    "مجاني",
    "مجانا",
    "مجانيه",
    "ببلاش",
    "بلاش",
    "مدفوع",
    "مدفوعه",
    "fee",
    "fees",
    "cost",
    "costs",
    "price",
    "prices",
    "free",
    "paid",
    "tuition",
    "how much",
    # applying
    "اقدم",
    "تقديم",
    "قدم",
    "اسجل",
    "تسجيل",
    "التحاق",
    "اشترك",
    "اشتراك",
    "apply",
    "application",
    "applications",
    "register",
    "registration",
    "enroll",
    "enrol",
    "enrollment",
    "enrolment",
    # conditions
    "شروط",
    "شرط",
    "متطلبات",
    "مؤهلات",
    "requirements",
    "requirement",
    "conditions",
    "eligibility",
    "eligible",
    "prerequisites",
    # how long, and when
    "مده",
    "ميعاد",
    "مواعيد",
    "موعد",
    "امتي",
    "بدايه",
    "يبدا",
    "بيبدا",
    "هيبدا",
    "duration",
    "how long",
    "start date",
    "start dates",
    "when does it start",
    "when does it begin",
    "when does it open",
    "when do they start",
    "deadline",
    # attendance
    "حضور",
    "attendance",
)


# The words a question can hold besides its cue and still name no subject: the course words, the
# question words, the fillers and the stop words (normalized). "هل الكورسات بفلوس" and "عايزه اقدم ف
# ال nti" hold nothing else, so they ask about any program; "اكاديمية سيسكو" or "American University"
# holds a content word, so they ask about that and the question is answered, not asked back.
_GENERIC_WORDS = frozenset(
    _phrases(
        # the things NTI offers, and NTI
        "كورس",
        "كورسات",
        "دوره",
        "دورات",
        "برنامج",
        "برامج",
        "منحه",
        "منح",
        "تدريب",
        "تدريبات",
        "معهد",
        "nti",
        "course",
        "courses",
        "program",
        "programs",
        "programme",
        "programmes",
        "scholarship",
        "scholarships",
        "training",
        "trainings",
        "institute",
        "nti's",
        # question words
        "هل",
        "ايه",
        "ازاي",
        "كام",
        "كم",
        "ليه",
        "what",
        "how",
        "when",
        "which",
        "much",
        "many",
        "long",
        # fillers and stop words
        "عايز",
        "عايزه",
        "عايزين",
        "اعرف",
        "محتاج",
        "محتاجه",
        "ممكن",
        "لو",
        "سمحت",
        "انا",
        "احنا",
        "هو",
        "هي",
        "ده",
        "دي",
        "دا",
        "كده",
        "طيب",
        "يعني",
        "بس",
        "في",
        "ف",
        "من",
        "الي",
        "علي",
        "عن",
        "مع",
        "ال",
        "و",
        "ولا",
        "او",
        "لل",
        "ب",
        "ل",
        "نسبه",
        "مطلوب",
        "مطلوبه",
        "اجباري",
        "the",
        "a",
        "an",
        "is",
        "are",
        "am",
        "be",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "will",
        "i",
        "me",
        "my",
        "you",
        "we",
        "it",
        "they",
        "there",
        "this",
        "that",
        "to",
        "of",
        "for",
        "in",
        "on",
        "at",
        "and",
        "or",
        "about",
        "any",
        "want",
        "need",
        "tell",
        "know",
        "please",
        "get",
        "start",
        "starts",
        "begin",
        "open",
        "date",
        "dates",
        "required",
        "rate",
        "percentage",
    )
)
_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


def _is_allowed(word: str, allowed: frozenset[str] | set[str]) -> bool:
    """`word` is one of `allowed`, with or without an Arabic prefix glued to it."""
    return word in allowed or any(
        word.startswith(prefix) and word[len(prefix) :] in allowed
        for prefix in _ARABIC_PREFIXES
        if prefix
    )


def only_generic_besides_cue(text: str) -> bool:
    """True when `text` holds nothing but generic words and the words of the cues: no other
    content word (a name, a place, an institution) says what the question is about. A word that
    carries an Arabic prefix glued to it counts as the word."""
    cue_words = {w for phrase in _PROGRAM_ATTRIBUTE for w in phrase.split()}
    allowed = _GENERIC_WORDS | cue_words
    return all(_is_allowed(word, allowed) for word in _TOKEN.findall(normalize(text)))


def names_only_subject(text: str, names: Sequence[str]) -> bool:
    """True when `text` holds nothing but the given names of the subject (whole phrases, with or
    without an Arabic prefix on the first word) and generic words, or nothing at all: "هاير ريدي",
    "عايز اعرف عن هاير ريدي", "Creativa". The words of the cues are not generic here: a message that
    asks about conditions or attendance is a question about the subject, not a bare name."""
    words = _TOKEN.findall(normalize(text))
    phrases = sorted(
        {tuple(_TOKEN.findall(normalize(name))) for name in names} - {()}, key=len, reverse=True
    )
    left: list[str] = []
    i = 0
    while i < len(words):
        for phrase in phrases:
            end = i + len(phrase)
            if words[i + 1 : end] == list(phrase[1:]) and (_is_allowed(words[i], {phrase[0]})):
                i = end
                break
        else:
            left.append(words[i])
            i += 1
    return all(_is_allowed(word, _GENERIC_WORDS) for word in left)


def program_attribute_cue(text: str) -> str | None:
    """The first phrase of `text` that asks about something that differs from one program to the
    next (fees, applying, conditions, how long, when it starts), or None. It is the phrase as the
    list writes it (normalized), the one that comes first in the message."""
    haystack = f" {normalize(text)} "
    hits = [(_find(haystack, phrase), phrase) for phrase in _PROGRAM_ATTRIBUTE]
    found = [(at, phrase) for at, phrase in hits if at >= 0]
    return min(found, default=(0, None))[1]


def whole_word_in(text: str, phrase: str) -> bool:
    """True when `text` holds the (already normalized) `phrase` as whole words, with or without an
    Arabic prefix glued to it, whatever the script of the phrase: a visitor who writes Arabic
    writes a Latin name that way too ("الagentic", "بالagentic", "والagentic")."""
    haystack = f" {normalize(text)} "
    return any(f" {prefix}{phrase} " in haystack for prefix in _ARABIC_PREFIXES)


def _asks_for_tracks(haystack: str) -> bool:
    """A plural track word, "which track", a request for the list, or a singular track word with a
    recommend phrase."""
    if any(_contains(haystack, words) for words in (_TRACKS_PLURAL, _WHICH_TRACK, _TRACK_LIST)):
        return True
    return _contains(haystack, _TRACK_SINGULAR) and _contains(haystack, _RECOMMEND)


def mentions_track(text: str) -> bool:
    """True when the text asks for tracks: it names them (tracks, التراكات, مسارات), asks "which
    track", or asks what track suits the visitor. One singular track word alone does not."""
    return _asks_for_tracks(f" {normalize(text)} ")


def asks_for_recommendation(text: str) -> bool:
    """True when the text asks what suits the visitor (recommend, suit me, suitable for me, رشحلي...)."""
    return phrases_in(text, _RECOMMEND)


def _program_phrases(program: Program) -> set[str]:
    """Everything a visitor may call this program: both names and the aliases of its English name.

    The English name is the alias entry's key or one of its spellings (the catalog calls the
    HireReady program "Train To Hire"); either way the whole entry belongs to the program."""
    name_en = normalize(program.name_en)
    phrases = {name_en, normalize(program.name_ar)}
    for english, spellings in load_aliases():
        if name_en == english or name_en in spellings:
            phrases.add(english)
            phrases.update(spellings)
    return phrases


def find_program(text: str, programs: Sequence[Program]) -> Program | None:
    """The first program, in catalog order, whose name or alias appears in the text."""
    from app.catalog.program_resolver import resolve_program as shared_resolve_program

    res = shared_resolve_program(text)
    if res.status == "ambiguous":
        return None
    matched_ids = (
        {res.program_id}
        if res.status == "resolved" and res.program_id
        else ({m.program_id for m in res.matches} if res.status == "multiple" else set())
    )
    haystack = f" {normalize(text)} "
    for program in programs:
        if program.id in matched_ids:
            return program
        if _contains(haystack, tuple(_program_phrases(program))):
            return program
    return None


def program_topic(text: str) -> str | None:
    """The English name (as in aliases.yaml) of the first program the text names, or None.

    A program is named by its English name or by any Arabic spelling in aliases.yaml, matched like
    the intent keywords. It reads the alias file only, so it works while the catalog is empty."""
    haystack = f" {normalize(text)} "
    first: tuple[int, str] | None = None
    for english, spellings in load_aliases():
        hits = [_find(haystack, phrase) for phrase in (english, *spellings)]
        position = min((hit for hit in hits if hit >= 0), default=-1)
        if position >= 0 and (first is None or position < first[0]):
            first = (position, english)
    return first[1] if first else None


def detect_kind(text: str) -> ProgramKind | None:
    """The one kind of opportunity the text asks about, or None (none named, or more than one)."""
    haystack = f" {normalize(text)} "
    found = [kind for kind, phrases in _KINDS.items() if _contains(haystack, phrases)]
    return found[0] if len(found) == 1 else None


# --- where is it (quality-15): a question about a place of the locations catalog --------------------
#
# Answered from the approved entries of locations.yaml, never by the model. A where word or an
# address word next to the name of a place asks for that place's address. A where or address word
# alone asks for the place the chat last named, while the session is about a program. "موقع" and
# "location" also mean the website, so they only count next to a place name.
_WHERE = _phrases("فين", "اين", "أين", "where")
_ADDRESS = _phrases(
    "مكان",
    "مكانه",
    "مكانها",
    "عنوان",
    "عنوانه",
    "عنوانها",
    "فرع",
    "فروع",
    "مقر",
    "address",
    "branch",
    "branches",
    "nearest",
    "headquarters",
)
_SITE_OR_PLACE = _phrases("موقع", "موقعه", "location")
# Governorates NTI has no place in: a question about one is answered with the list of its places.
_OTHER_GOVERNORATES = _phrases(
    "Cairo",
    "القاهرة",
    "Luxor",
    "الأقصر",
    "Suez",
    "السويس",
    "Red Sea",
    "البحر الأحمر",
    "Hurghada",
    "الغردقة",
    "Matrouh",
    "مطروح",
    "South Sinai",
    "جنوب سيناء",
    "Kafr El Sheikh",
    "كفر الشيخ",
)
# "in Qena" is written onto the Arabic name: "بقنا", "لقنا", "وقنا".
_PLACE_PREFIXES = (*_ARABIC_PREFIXES, "ب", "ل", "ف", "وب", "ول")


# The words that may stand around a place in a follow-up to an address reply ("وفي بورسعيد؟",
# "and in Port Said?", "what about Qena"), and how long such a message may be. Nothing else: a
# message with any other word is a question of its own.
_FOLLOW_UP_WORDS = frozenset(
    token
    for phrase in _phrases(
        "و", "في", "وفي", "طب", "طيب", "يعني", "بقى", "and", "in", "what", "how", "about"
    )
    for token in phrase.split()
)
_FOLLOW_UP_MAX_TOKENS = 5


class LocationAsk(NamedTuple):
    """What a location question is about: a place of the catalog, or no place (`other`: the
    message names a governorate NTI has no place in; else it names none at all)."""

    place: Location | None
    other: bool = False


def _reviewed(places: Sequence[Location]) -> list[Location]:
    """Only the approved places: a place that is not reviewed does not exist for the visitor."""
    return [place for place in places if place.approved and not place.needs_review]


def find_place(text: str, places: Sequence[Location]) -> Location | None:
    """The approved place the text names (by any of its names), the first one in the text."""
    haystack = f" {normalize(text)} "
    first: tuple[int, Location] | None = None
    for place in _reviewed(places):
        phrases = dict.fromkeys(p for p in (normalize(name) for name in place.names) if p)
        hits = [_find(haystack, phrase, _PLACE_PREFIXES) for phrase in phrases]
        position = min((hit for hit in hits if hit >= 0), default=-1)
        if position >= 0 and (first is None or position < first[0]):
            first = (position, place)
    return first[1] if first else None


def _only_a_place(text: str, places: Sequence[Location]) -> LocationAsk | None:
    """The place a message is only about: a place of the catalog, or a governorate NTI has no place
    in, with at most `_FOLLOW_UP_MAX_TOKENS` words in all and no word around it but the follow-up
    words. None for anything else."""
    tokens = normalize(text).split()
    if not tokens or len(tokens) > _FOLLOW_UP_MAX_TOKENS:
        return None
    rest = " ".join(token for token in tokens if token not in _FOLLOW_UP_WORDS)
    if not rest:
        return None

    def is_name(name: str) -> bool:
        return any(rest == f"{prefix}{name}" for prefix in _PLACE_PREFIXES)

    for place in places:
        if any(is_name(normalize(name)) for name in place.names if normalize(name)):
            return LocationAsk(place)
    if any(is_name(name) for name in _OTHER_GOVERNORATES):
        return LocationAsk(None, True)
    return None


def locate(
    text: str,
    places: Sequence[Location],
    *,
    topic: str | None,
    last_place: str | None,
    after_location: bool = False,
) -> LocationAsk | None:
    """What a where/address question is about, or None when the text is not one.

    A where or address word with a place of the catalog is about that place; with the name of a
    governorate NTI has no place in, about none (`other`). Without a place in the message: a where
    or address word is about `last_place` while the session has a program `topic`; an address word
    alone (not "موقع" or "location", which mean the website) asks which governorate. A message
    with an apply word is never answered by the last two rules ("where do I apply?").

    `after_location` is True when the bot's last reply was a location reply: a message that is only
    a place ("وفي بورسعيد؟") is then a location question for that place (R3-G)."""
    reviewed = _reviewed(places)
    if not reviewed:
        return None
    haystack = f" {normalize(text)} "
    named = find_place(text, reviewed)
    if _contains(haystack, (*_WHERE, *_ADDRESS, *_SITE_OR_PLACE)):
        if named is not None:
            return LocationAsk(named)
        if _contains(haystack, _OTHER_GOVERNORATES):
            return LocationAsk(None, True)
    if after_location and (follow_up := _only_a_place(text, reviewed)) is not None:
        return follow_up
    if named is not None or _contains(haystack, _PREPARE):
        return None
    if topic is not None and last_place is not None and _contains(haystack, (*_WHERE, *_ADDRESS)):
        remembered = next((place for place in reviewed if place.id == last_place), None)
        if remembered is not None:
            return LocationAsk(remembered)
    if _contains(haystack, _ADDRESS):
        return LocationAsk(None)
    return None


def _tracks_of_a_place(haystack: str, text: str, places: Sequence[Location]) -> bool:
    """A course or track word next to a place that has Creativa tracks."""
    place = find_place(text, places)
    return (
        place is not None
        and bool(place.creativa_tracks)
        and (_contains(haystack, _COURSE) or _contains(haystack, _TRACK_SINGULAR))
    )


# --- complaint (C2): the visitor wants to complain about a program ---------------------------------
#
# Checked after courtesy and before every other intent ("اقدم شكوى" holds a prepare keyword). "مشكلة"
# alone is not here: a help question stays a question. While a complaint is being collected, the
# visitor's next message belongs to it, whatever words it holds.
_COMPLAINT = _phrases(
    "شكوى",
    "شكوي",
    "اشتكي",
    "أشتكي",
    "اشتكى",
    "تظلم",
    "اقدم شكوى",
    "عايز اشتكي",
    "complaint",
    "complain",
    "file a complaint",
)
_CANCEL = _phrases("خلاص", "إلغاء", "الغاء", "cancel")
MAX_CANCEL_WORDS = 3  # a longer message that holds "خلاص" is the visitor's problem, not a cancel
# What a visitor says right before the trigger ("I want to", "عايز", "عندي"): not part of the problem.
_LEAD_INS = sorted(
    (
        tuple(phrase.split())
        for phrase in _phrases(
            "عايز",
            "عاوز",
            "عايزة",
            "عاوزة",
            "نفسي",
            "عندي",
            "انا",
            "اريد",
            "محتاج",
            "i want to",
            "i would like to",
            "i need to",
            "i wish to",
            "i have a",
            "i have",
            # the verb that goes with "complaint" ("submit a complaint"), so it is not left as the problem
            "submit a",
            "make a",
            "file a",
            "lodge a",
            "raise a",
            "send a",
            "register a",
        )
    ),
    key=len,
    reverse=True,
)


def _holds_complaint(haystack: str) -> bool:
    """A complaint phrase as a whole word; an Arabic one may carry the prefixes of a place name too
    ("بشكوى", "لشكوى")."""
    return any(_find(haystack, phrase, _PLACE_PREFIXES) >= 0 for phrase in _COMPLAINT)


def asks_to_complain(text: str) -> bool:
    """True when the text holds a complaint phrase (شكوى، اشتكي، تظلم، complaint, complain...)."""
    return _holds_complaint(f" {normalize(text)} ")


def asks_to_cancel(text: str) -> bool:
    """True when the text is only a few words and one of them cancels (خلاص، إلغاء، cancel)."""
    normalized = normalize(text)
    if not normalized or len(normalized.split()) > MAX_CANCEL_WORDS:
        return False
    return _contains(f" {normalized} ", _CANCEL)


# After a documented solution was shown for a complaint: "thanks, that solved it" ends the complaint;
# any sign the visitor is still unhappy (or asks for the email) keeps it going.
_SOLVED = _phrases("شكرا", "متشكر", "تسلم", "تمام", "اتحلت", "اتحل", "حلت", "اشتغل", "اشتغلت",
                   "thanks", "thank you", "solved", "worked")
_STILL = _phrases("لا", "لسه", "لسة", "مش", "ابعت", "اكتب", "جهز", "اجهز", "شكوى", "اشتكي", "الشكوى",
                  "still", "not", "no", "send", "draft", "but", "بس", "لكن")
MAX_SOLVED_WORDS = 4


def solved_my_problem(text: str) -> bool:
    """True when the text is a few words that say the shown answer settled it ("شكرا", "اتحلت")."""
    normalized = normalize(text)
    if not normalized or len(normalized.split()) > MAX_SOLVED_WORDS:
        return False
    padded = f" {normalized} "
    return _contains(padded, _SOLVED) and not _contains(padded, _STILL)


def _is_phrase_at(words: Sequence[str | None], phrase: Sequence[str]) -> bool:
    """The (normalized) words are the phrase; its first word may carry an Arabic prefix."""
    if len(words) != len(phrase) or any(word is None for word in words):
        return False
    prefixes = _PLACE_PREFIXES if _starts_with_arabic_letter(phrase[0]) else ("",)
    return words[0] in {f"{prefix}{phrase[0]}" for prefix in prefixes} and list(words[1:]) == list(
        phrase[1:]
    )


def complaint_problem(text: str) -> str:
    """What the visitor wrote without the complaint phrase and the words that lead into it ("I want
    to", "عندي", "عايز"): the rest as they wrote it. A message with no complaint phrase is all of it."""
    tokens = text.split()
    words: list[str | None] = []
    for token in tokens:
        normalized = normalize(token)
        words.append(normalized if normalized and " " not in normalized else None)
    found: tuple[int, int] | None = None
    for phrase in (p.split() for p in _COMPLAINT):
        for start in range(len(words) - len(phrase) + 1):
            if _is_phrase_at(words[start : start + len(phrase)], phrase):
                end = start + len(phrase)
                if found is None or start < found[0] or (start == found[0] and end > found[1]):
                    found = (start, end)
                break
    if found is None:
        return " ".join(tokens)
    start, end = found
    while True:
        lead = next(
            (
                size
                for phrase in _LEAD_INS
                if start >= (size := len(phrase)) and tuple(words[start - size : start]) == phrase
            ),
            0,
        )
        if not lead:
            break
        start -= lead
    return " ".join([*tokens[:start], *tokens[end:]])


# Messages that are only small talk: a greeting, "how are you", "what is your name", thanks, a goodbye,
# or a question about the bot itself ("who are you", "what can you do"). Matched on the normalized
# text (case, punctuation, emoji and diacritics do not count), so the lists below are plain
# spellings. Each kind gets a short fixed reply (see `copy.chat_reply`): no model, no retrieval.
Courtesy = Literal["greeting", "how_are_you", "name", "about", "thanks", "bye"]
# What a reply to a chat message is: a courtesy kind, or "other" for the polite fallback text.
ChatKind = Literal["greeting", "how_are_you", "name", "about", "thanks", "bye", "other"]
MAX_COURTESY_TOKENS = 4  # greeting and thanks
MAX_ABOUT_TOKENS = 6  # a phrase, and a greeting or filler word may surround it
MAX_AROUND_TOKENS = (
    2  # a message of 7-8 words is small talk only when the phrase has this few around it
)
MAX_CHAT_TOKENS = 8  # no small talk is longer than this
_GREETING = frozenset(
    _phrases(
        "السلام عليكم",
        "سلام",
        "اهلا",
        "اهلا وسهلا",
        "مرحبا",
        "هاي",
        "صباح الخير",
        "مساء الخير",
        "hi",
        "hello",
        "hey",
        "good morning",
        "good evening",
    )
)
_THANKS = frozenset(_phrases("شكرا", "متشكر", "تسلم", "thanks", "thank you"))
_HOW_ARE_YOU = frozenset(
    _phrases(
        "ازيك",
        "ايه الاخبار",
        "اخبارك",
        "اخبارك ايه",
        "عامل ايه",
        "عامل اي",
        "how are you",
        "how are u",
        "how are you doing",
        "how r u",
        "what's up",
        "whats up",
        "how is it going",
        "how's it going",
    )
)
_NAME = frozenset(
    _phrases(
        "اسمك ايه",
        "اسمك اي",
        "ايه اسمك",
        "اسمك",
        "what's your name",
        "what is your name",
        "whats your name",
        "your name",
        "what are you called",
        "what should i call you",
    )
)
# A goodbye. "سلام" alone is a greeting; "سلام يا عم" ends the chat. Thanks may come with it.
_BYE = frozenset(
    _phrases(
        "سلام يا عم",
        "سلام يا باشا",
        "مع السلامه",
        "يلا سلام",
        "باي",
        "باي باي",
        "تصبح على خير",
        "تصبحوا على خير",
        "الى اللقاء",
        "bye",
        "bye bye",
        "goodbye",
        "good bye",
        "see you",
        "see you later",
        "take care",
    )
)
_ABOUT = frozenset(
    _phrases(
        "انت مين",
        "مين انت",
        "انت ايه",
        "انت اي",
        "بتعمل ايه",
        "بتعمل اي",
        "بتعمل ايه بالظبط",
        "تقدر تعمل ايه",
        "تقدر تساعدني في ايه",
        "ممكن تساعدني في ايه",
        "بتساعد في ايه",
        "ايه اللي تقدر تعمله",
        "عرفني بنفسك",
        "انت بوت",
        "مين انت وبتعمل ايه",
        "مين انت وبتعمل اي",
        "انت مين وبتعمل ايه",
        "انت مين وبتعمل اي",
        "مين اللي عملك",
        "مين عملك",
        "ممكن تساعدني",
        "تقدر تساعدني",
        "عايز مساعدة",
        "محتاج مساعدة",
        # who made it, which topics it covers, which institute it belongs to (demo of 2026-12-08)
        "مين صممك",
        "مين اللي صممك",
        "مين اللي صممك وكتب الكود بتاعك",
        "مين كتب الكود بتاعك",
        "ايه المواضيع اللي اقدر اسالك فيها",
        "اقدر اسالك في ايه",
        "انت في معهد ايه",
        "انت تابع لمعهد ايه",
        "who are you",
        "what are you",
        "what can you do",
        "what do you do",
        "how can you help",
        "what can you help with",
        "are you a bot",
        "who made you",
        "who built you",
        "who created you",
        "who designed you",
        "who developed you",
        "who wrote your code",
        "what can i ask you",
        "what topics can i ask you about",
        "can you help me",
    )
)
_ABOUT_ALONE = frozenset(_phrases("help"))  # a bare "help" is about only when it is the message
_ABOUT_FILLER = _phrases(
    "طيب",
    "طب",
    "قولي",
    "يعني",
    "هو",
    "انت",
    "بقى",
    "لو سمحت",
    "من فضلك",
    "يا عم",
    "يا باشا",
    "please",
    "so",
    "ok",
)
# The words that may come before and after a phrase: greeting, thanks, polite and filler words.
# "ازيك" is one of them, so "ازيك انت مين" is still a question about the bot.
_AROUND = frozenset((*_GREETING, "ازيك", *_THANKS, *_ABOUT_FILLER))
# The kinds a phrase may make, in the order they are tried. "bye" comes first: "سلام يا عم" holds
# the greeting word "سلام"; "how_are_you" and "name" come before "about" only because none of
# their phrases is part of an about phrase.
_PHRASE_KINDS: tuple[tuple[Courtesy, frozenset[str]], ...] = (
    ("bye", _BYE),
    ("how_are_you", _HOW_ARE_YOU),
    ("name", _NAME),
    ("about", _ABOUT),
)


def _made_of(tokens: list[str], phrases: frozenset[str]) -> bool:
    """True when the tokens are, from start to end, nothing but phrases of one or two words."""
    if not tokens:
        return True
    return any(
        " ".join(tokens[:size]) in phrases and _made_of(tokens[size:], phrases) for size in (1, 2)
    )


def _is_phrase_with_around(tokens: list[str], phrases: frozenset[str]) -> bool:
    """One phrase of `phrases`, with only greeting, polite and filler words before and after it.

    The phrase is searched for at every place, not taken from the left: in "انت انت مين" the first
    "انت" is a filler word and the phrase is the last two. A message of up to 6 words may be
    anything of this shape; a longer one (7-8 words, the long demo questions) only when at most
    2 of its words are around the phrase."""
    for start in range(len(tokens)):
        if not _made_of(tokens[:start], _AROUND):
            continue  # "لو" alone is no filler word but "لو سمحت" is: look at the next start
        for end in range(start + 1, len(tokens) + 1):
            if " ".join(tokens[start:end]) not in phrases or not _made_of(tokens[end:], _AROUND):
                continue
            if len(tokens) <= MAX_ABOUT_TOKENS or start + len(tokens) - end <= MAX_AROUND_TOKENS:
                return True
    return False


def detect_courtesy(text: str) -> Courtesy | None:
    """The kind of small talk the message is ("greeting", "how_are_you", "name", "about", "thanks",
    "bye"), or None when it is anything else.

    A greeting or thanks is at most 4 words; the other kinds are one phrase with greeting, polite
    and filler words around it, at most 6 words (up to 8 when the phrase has 2 words or fewer
    around it). A greeting with a real question after it ("السلام عليكم ايه شروط الدبلومة") is not
    caught, nor a real question that holds one of the phrases ("تقدر تساعدني في التقديم على هاير
    ريدي")."""
    tokens = normalize(text).split()
    if not tokens or len(tokens) > MAX_CHAT_TOKENS:
        return None
    if " ".join(tokens) in _ABOUT_ALONE:
        return "about"
    if len(tokens) <= MAX_COURTESY_TOKENS and not _is_phrase_with_around(tokens, _BYE):
        for kind, phrases in (("greeting", _GREETING), ("thanks", _THANKS)):
            if _made_of(tokens, phrases):
                return kind
    for kind, phrases in _PHRASE_KINDS:
        if _is_phrase_with_around(tokens, phrases):
            return kind
    return None


def mentions_nti(text: str, programs: Sequence[Program]) -> bool:
    """True when the text is about the institute: it names a program, asks for tracks, or has a
    course word, "nti", "المعهد" or a scholarship word.

    The refusal gate's scores cannot tell an off-topic question from an NTI question the pages do
    not answer, so the words decide: this keeps "طريقة عمل المكرونة" off the "not on NTI's pages"
    reply and a missing HireReady detail on it."""
    if find_program(text, programs) or program_topic(text) or mentions_track(text):
        return True
    return phrases_in(text, _NTI_WORDS) or phrases_in(text, _COURSE)


_NTI_WORDS = _phrases("nti", "المعهد", "منحه", "منح")


def detect_intent(
    text: str,
    programs: Sequence[Program],
    pending: Intent | None,
    *,
    places: Sequence[Location] = (),
    topic: str | None = None,
    last_place: str | None = None,
    after_location: bool = False,
) -> Intent:
    """Precedence: complaint (a complaint phrase, or a complaint already being collected), a track
    question (`recommend` when it holds a recommend phrase, else `list_tracks`), location,
    recommend, prepare, list_available, then `pending`, then question.

    `prepare` needs a prepare keyword AND a catalog program named in the text. A track question
    needs a track word (or a course word next to a place that has Creativa tracks) and goes first,
    so "which track will be suitable for me" is a recommendation of tracks (R1) and never a model
    answer; only a prepare request (a prepare keyword and a program named) keeps its old place over
    a track word.
    `location` is a where/address question about a place of the catalog (`places`, with the
    session's `topic`, `last_place` and `after_location`: see `locate`). A keyword match always wins; without one, an
    intent the visitor is already in the middle of (`pending`) is kept so a plain answer such as
    "I am 23" continues the conversation."""
    haystack = f" {normalize(text)} "
    if pending == "complaint" or _holds_complaint(haystack):
        return "complaint"
    prepare = _contains(haystack, _PREPARE) and find_program(text, programs) is not None
    if (_asks_for_tracks(haystack) or _tracks_of_a_place(haystack, text, places)) and not prepare:
        return "recommend" if _contains(haystack, _RECOMMEND) else "list_tracks"
    if (
        locate(text, places, topic=topic, last_place=last_place, after_location=after_location)
        is not None
    ):
        return "location"
    if _contains(haystack, _RECOMMEND):
        return "recommend"
    if prepare:
        return "prepare"
    if _contains(haystack, _LIST_AVAILABLE):
        return "list_available"
    if pending != "prepare" and _states_background_and_goal(text, programs, haystack):
        return "recommend"
    return pending or "question"


def _states_background_and_goal(text: str, programs: Sequence[Program], haystack: str) -> bool:
    """The visitor says who they are (a student, a graduate) and what they want to be, and names no
    program and asks nothing about applying: that is a request for a recommendation (R3), e.g. "I
    graduated from the AI department and want to be an Agentic AI engineer". A named program is a
    question about it, an apply word is a question about applying, and a goal alone ("عايز ابقى AI
    engineer") or a background alone keeps its old routing."""
    return (
        states_background(text)
        and states_goal(text)
        and find_program(text, programs) is None
        and program_topic(text) is None
        and not _contains(haystack, _PREPARE)
    )


def came_from_pending(
    text: str,
    programs: Sequence[Program],
    pending: Intent | None,
    *,
    places: Sequence[Location] = (),
    topic: str | None = None,
    last_place: str | None = None,
    after_location: bool = False,
) -> bool:
    """True when `detect_intent` returned `pending` only because it was pending.

    The text itself carries no keyword for it. Such a message may be an answer to the bot's last
    question, or an unrelated question that merely arrived while the intent was still open."""
    if pending is None or pending == "question":
        return False
    return (
        detect_intent(
            text,
            programs,
            None,
            places=places,
            topic=topic,
            last_place=last_place,
            after_location=after_location,
        )
        == "question"
    )


# --- the answer to a clarifying question (CV3) ------------------------------------------------

MAX_CHOICE_CHARS = 80  # a longer message is a question of its own, never a pick from the buttons
# Words that may come before the name of an option and are not part of it: "اقصد كرياتيفا", "I mean
# Creativa". Normalized; a message that has any other word besides the name is a new question.
_CHOICE_LEAD_INS = frozenset(
    normalize(word)
    for word in ("اقصد", "قصدي", "تقصد", "يعني", "عن", "i", "mean", "meant", "the", "about")
)


def names_of(topic: str | None, program: Program | None) -> set[str]:
    """Every normalized name a visitor may call the program: its alias entry and its catalog names."""
    names: set[str] = set()
    if program is not None:
        names |= {normalize(program.name_ar), normalize(program.name_en)}
    for key, spellings in load_aliases():
        if key == topic:
            names |= {key, *spellings}
    return names


def _program_key(text: str, programs: Sequence[Program]) -> tuple[str, str | None, set[str]] | None:
    """What `text` says about a program: (the key of the program, the topic, its names), or None.
    The key is the program's id when the catalog (or the topic table) knows it, else the topic."""
    from app.chat.track_list import PROGRAM_BY_TOPIC  # track_list imports this module

    topic = program_topic(text)
    program = find_program(text, programs)
    if topic is None and program is None:
        return None
    key = PROGRAM_BY_TOPIC.get(topic or "") or (program.id if program else topic)
    return key, topic, names_of(topic, program)


def resolve_choice(
    message: str,
    options: Sequence[Choice],
    tracks: Sequence[Track] = (),
    programs: Sequence[Program] = (),
) -> Choice | None:
    """The option the visitor picked with `message`, or None when the message picks none.

    A pick is a 1-based number ("2"), the value or the label of an option (any case, with Arabic
    prefixes), or another name of the same program or track: the other language ("هاير ريدي" for
    HireReady), an alias of the alias file, a track's distinctive word. It is a pick only when the
    message is that name and nothing more (after a word such as "اقصد"): "ايه شروط هاير ريدي" is a new
    question about the same program, not an answer. When two options are the same program the pick is
    not guessed. Used only while the session has a clarifying question open."""
    text = normalize(message)
    if not text or not options or len(message) > MAX_CHOICE_CHARS:
        return None
    if latin_digits(message.strip()).isdigit():  # "٢" too, but not "-1" or "2 مواد"
        number = int(latin_digits(message.strip()))
        return options[number - 1] if 1 <= number <= len(options) else None
    words = text.split()
    while words and words[0] in _CHOICE_LEAD_INS:
        words.pop(0)
    rest = " ".join(words)
    if not rest:
        return None
    exact = [o for o in options if rest in (normalize(o.value), normalize(o.label))]
    if len({(o.label, o.value) for o in exact}) == 1:
        return exact[0]

    typed = _program_key(rest, programs)
    if typed is not None:
        key, _, names = typed
        if any(f"{prefix}{name}" == rest for name in names for prefix in _ARABIC_PREFIXES):
            return _only([o for o in options if _option_is_program(o, key, programs)])
    if tracks:
        from app.chat.track_list import find_track  # track_list imports this module

        track = find_track(rest, tracks)
        if track is not None and (rest == normalize(track.name) or len(rest.split()) == 1):
            return _only(
                [
                    o
                    for o in options
                    if any(
                        (named := find_track(text_of, tracks)) is not None and named.id == track.id
                        for text_of in (o.value, o.label)
                    )
                ]
            )
    return None


def _option_is_program(option: Choice, key: str, programs: Sequence[Program]) -> bool:
    for text in (option.value, option.label):
        found = _program_key(text, programs)
        if found is not None and found[0] == key:
            return True
    return False


def _only(options: Sequence[Choice]) -> Choice | None:
    """The one option, or None when there is none or two that differ."""
    distinct = {(o.label, o.value): o for o in options}
    return next(iter(distinct.values())) if len(distinct) == 1 else None
