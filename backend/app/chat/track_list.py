"""Which tracks a visitor asked about, decided by fixed rules (no LLM).

A question about tracks is answered from the tracks catalog (`tracks.yaml`, approved entries only):
the program comes from what the message names (else what the session is about), the keyword from a
fixed map, and the order and the cut from the rules below. The model never sees these questions.
"""

from collections import Counter
from collections.abc import Sequence
from datetime import date

from app.catalog.rules import evaluate_eligibility, is_open
from app.chat.intent import find_program, phrases_in, program_topic, whole_word_in
from app.contract import Location, Profile, Program, RetrievedChunk, Track
from app.retrieval.normalize import ENGLISH_STOPWORDS, normalize, tokens
from app.urls import host_allowed

MAX_TRACK_LINES = 15  # track lines in one reply; the rest are counted and the program page linked
MAX_CANDIDATES = 20  # tracks the model may pick from (quality-14)
MIN_PICK_CANDIDATES = 2  # fewer than this is not a choice: no pick call, the fixed list

# What the session remembers as its topic is an English name of aliases.yaml; this is the program of
# programs.yaml (and of tracks.yaml) it stands for. A test checks both sides of every pair. Programs
# with no tracks, and the two that share one alias entry, are left out: a message that names one of
# those is resolved by `find_program`, and finds no track.
PROGRAM_BY_TOPIC = {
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
TOPIC_BY_PROGRAM = {program: topic for topic, program in PROGRAM_BY_TOPIC.items()}


def _terms(*raw: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(normalize(term) for term in raw))


# keyword -> the words that mean it. The same words are looked for in the visitor's message and in
# a track's name and categories; whole words only. A message with none of them has no keyword.
TRACK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ai": _terms(
        *("AI", "Artificial Intelligence", "Machine Learning", "Deep Learning", "LLM"),
        *("Agentic", "Computer Vision", "NLP", "Data Science", "AIOps", "AI Engineer"),
        *("ذكاء اصطناعي", "ذكاء الاصطناعي"),  # "الذكاء الاصطناعي" and "بالذكاء الاصطناعي" too
    ),
}


def track_keyword(text: str) -> str | None:
    """The keyword (a key of TRACK_KEYWORDS) the message is about, or None."""
    for keyword, terms in TRACK_KEYWORDS.items():
        if phrases_in(text, terms):
            return keyword
    return None


def track_matches(track: Track, keyword: str) -> bool:
    """True when the keyword's words are in the track's name or one of its categories."""
    haystack = f" {normalize(' '.join([track.name, *track.categories]))} "
    return any(f" {term} " in haystack for term in TRACK_KEYWORDS[keyword])


def track_program(text: str, programs: Sequence[Program]) -> str | None:
    """The id of the program the message names, or None."""
    topic = program_topic(text)
    if topic in PROGRAM_BY_TOPIC:
        return PROGRAM_BY_TOPIC[topic]
    named = find_program(text, programs)
    return named.id if named is not None else None


def select_tracks(
    tracks: Sequence[Track],
    programs: Sequence[Program],
    *,
    program_id: str | None,
    keyword: str | None,
    first_program_id: str | None,
    allowed_domain: str,
) -> list[Track]:
    """The tracks to list: approved, of a catalog program, on the allowed domain, of `program_id`
    when one was named, matching `keyword` when there is one.

    Grouped by program in the catalog's order, except that `first_program_id` (what the session is
    about) comes first when no program was named. Inside a program the file's order is kept."""
    rank = {program.id: index for index, program in enumerate(programs)}
    if program_id is None and first_program_id in rank:
        rank[first_program_id] = -1
    chosen = [
        track
        for track in tracks
        if track.approved
        and not track.needs_review
        and track.program in rank
        and (program_id is None or track.program == program_id)
        and host_allowed(track.url, allowed_domain)
        and (keyword is None or track_matches(track, keyword))
    ]
    return sorted(chosen, key=lambda track: rank[track.program])  # stable


CREATIVA = PROGRAM_BY_TOPIC["creativa innovation hubs"]  # the program of the hubs' tracks


def place_tracks(
    place: Location,
    tracks: Sequence[Track],
    programs: Sequence[Program],
    *,
    keyword: str | None,
    allowed_domain: str,
) -> tuple[list[Track], list[str]]:
    """The Creativa tracks of one hub (quality-15): each name on the hub's page list that the tracks
    catalog has, as its approved track, in the order of the hub's list; and the names it does not
    have. `keyword` keeps the tracks that match it, and the names whose own words match it."""

    def creativa(keyword: str | None) -> list[Track]:
        return select_tracks(
            tracks,
            programs,
            program_id=CREATIVA,
            keyword=keyword,
            first_program_id=None,
            allowed_domain=allowed_domain,
        )

    chosen = {normalize(track.name): track for track in creativa(keyword)}
    known = {normalize(track.name) for track in creativa(None)}
    listed: list[Track] = []
    unlisted: list[str] = []
    for name in place.creativa_tracks:
        key = normalize(name)
        if key in chosen:
            listed.append(chosen[key])
        elif key not in known and (keyword is None or phrases_in(name, TRACK_KEYWORDS[keyword])):
            unlisted.append(name)
    return listed, unlisted


def profile_keyword(profile: Profile) -> str | None:
    """The keyword of what the visitor said they are interested in and what they want to achieve."""
    return track_keyword(" ".join([*profile.interests, profile.goal or ""]))


# The words a field of study stands for when it is matched against a track's name and categories.
# A field with no words here (science, commerce, arts, other) matches nothing and filters nothing.
FIELD_WORDS: dict[str, tuple[str, ...]] = {
    "engineering": ("engineering", "engineer"),
    "computer_science": ("software", "computer", "programming", "developer", "development"),
}


def profile_words(profile: Profile) -> list[str]:
    """The words of what the visitor said about themself that a track can be matched with: the
    words of the field of study (`FIELD_WORDS`), the interests, the goal and the skills, without
    stop words, each once."""
    said = " ".join([*profile.interests, profile.goal or "", *profile.skills])
    words = [*FIELD_WORDS.get(profile.field_of_study or "", ()), *tokens(said)]
    return list(dict.fromkeys(words))


def _track_words(track: Track) -> set[str]:
    return set(normalize(" ".join([track.name, *track.categories])).split())


def match_count(track: Track, profile: Profile, keyword: str | None = None) -> int:
    """How many of the profile's words are whole words of the track's name or categories, plus one
    when the keyword's words are there too."""
    have = _track_words(track)
    found = sum(1 for word in profile_words(profile) if word in have)
    return found + (1 if keyword is not None and track_matches(track, keyword) else 0)


def matched_words(track: Track, profile: Profile, keyword: str | None = None) -> list[str]:
    """The words of the profile that are whole words of the track's name or categories, and the
    keyword when its words are there too: what the code says a track matches."""
    have = _track_words(track)
    words = [word for word in profile_words(profile) if word in have]
    if keyword is not None and track_matches(track, keyword) and keyword not in words:
        words.append(keyword)
    return words


def track_candidates(
    tracks: Sequence[Track],
    programs: Sequence[Program],
    *,
    profile: Profile,
    message: str,
    program_id: str | None,
    today: date,
    allowed_domain: str,
    match_profile: bool = False,
) -> list[Track]:
    """The tracks the model may pick from, decided by fixed rules (quality-14, R1).

    The approved tracks (`select_tracks`) whose registration is not closed, of a program that is
    open today and that the visitor is not known to be ineligible for. A missing profile field
    never excludes a program: only a field the visitor gave and the program refuses does.

    By default the tracks are those of the keyword of the message, else of the profile's interests
    and goal (quality-14). With `match_profile` (R1) a track also matches by any word of the
    profile (`profile_words`), and a visitor whose words and keyword match nothing gets none; a
    profile with no words and no keyword filters nothing. At most MAX_CANDIDATES, by program
    (catalog order) and then by name; with `match_profile` the tracks with more matching words
    (`match_count`) come first and keep that order among themselves, so the cut keeps the best."""
    keyword = track_keyword(message) or profile_keyword(profile)
    by_id = {program.id: program for program in programs}
    chosen = [
        track
        for track in select_tracks(
            tracks,
            programs,
            program_id=program_id,
            keyword=None if match_profile else keyword,
            first_program_id=None,
            allowed_domain=allowed_domain,
        )
        if track.registration != "closed"
        and is_open(by_id[track.program], today)
        and evaluate_eligibility(profile, by_id[track.program], today).status != "not_eligible"
    ]
    rank = {program.id: index for index, program in enumerate(programs)}
    chosen.sort(key=lambda track: (rank[track.program], track.name.casefold(), track.name))
    if match_profile and (keyword is not None or profile_words(profile)):
        counts = {track.id: match_count(track, profile, keyword) for track in chosen}
        chosen = [track for track in chosen if counts[track.id] > 0]
        # the best matches first (R3): the cut below must not drop them because of catalog order;
        # the sort is stable, so tracks with as many words stay in the order above
        chosen.sort(key=lambda track: -counts[track.id])
    return chosen[:MAX_CANDIDATES]


# --- the track a message or an answer is about (CV2) -------------------------------------------------

# Words of a track name that do not point at one track, besides the words of more than one name.
GENERIC_TRACK_WORDS = frozenset(
    {"ai", "data", "developer", "engineer", "engineering", "track", "program"}
    | {"advanced", "professional"}
)
# Ordinary words that are in only one track's name. A visitor writes them without meaning that
# track ("how many hours", "which software tracks are open"), so they never name one alone.
COMMON_TRACK_WORDS = frozenset(
    {"hours", "management", "system", "systems", "software", "service", "services", "team"}
    | {"skills", "open", "closed", "public", "module", "next", "production", "response", "use"}
    | {"telecom", "telecommunication", "television", "testing", "building", "cases", "center"}
    | {"creative", "essential", "generation", "install", "installation", "manage", "master"}
    | {"mastery", "operation", "optimization", "procedures", "processes", "specialist"}
    | {"studio", "emerging", "functional", "integrated", "intelligence", "artificial"}
    | {"certified", "practitioner", "powered", "oriented", "freelance", "computing", "editing"}
    | {"analyst", "administrator", "administrations", "server", "virtualization"}
    | {"collaboration", "windows", "cyber", "configure", "ethical", "app", "from"}
)
MIN_TRACK_WORD_LENGTH = 3


def _distinctive(word: str, counts: Counter[str]) -> bool:
    """A word of a track name that points at that track: in no other name of the catalog, not a
    generic or common word, not a stop word, and not a number or a one-letter token."""
    return (
        counts[word] == 1
        and len(word) >= MIN_TRACK_WORD_LENGTH
        and not word.isdigit()
        and word not in GENERIC_TRACK_WORDS
        and word not in COMMON_TRACK_WORDS
        and word not in ENGLISH_STOPWORDS
    )


def find_track(text: str, tracks: Sequence[Track]) -> Track | None:
    """The track the text names, or None.

    A track is named by its whole name or by a distinctive word of it (`_distinctive`), in either
    script, with or without an Arabic prefix ("الagentic"). It is found only when exactly one track
    of `tracks` matches: two matches, or none, give None."""
    names = {track.id: normalize(track.name) for track in tracks}
    counts = Counter(word for name in names.values() for word in set(name.split()))
    found = [
        track
        for track in tracks
        if names[track.id]
        and (
            whole_word_in(text, names[track.id])
            or any(
                _distinctive(word, counts) and whole_word_in(text, word)
                for word in names[track.id].split()
            )
        )
    ]
    return found[0] if len(found) == 1 else None


def track_from_chunk(chunk: RetrievedChunk, tracks: Sequence[Track]) -> Track | None:
    """The track a chunk is from, or None: the last " > " heading of the chunk's first line (the
    chunker writes "<program> > <category> > <track>") is the name of exactly one track of the
    program the chunk's title names."""
    program = PROGRAM_BY_TOPIC.get(program_topic(chunk.title) or "")
    if program is None:
        return None
    heading = normalize(chunk.text.split("\n", 1)[0].split(" > ")[-1])
    found = [t for t in tracks if t.program == program and normalize(t.name) == heading]
    return found[0] if len(found) == 1 and heading else None
