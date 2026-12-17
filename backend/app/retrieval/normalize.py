"""Arabic text normalization, program aliases and tokenization for retrieval.

The same ``normalize`` is applied to queries and to chunk text so that spelling variants meet.
Everything here is a pure function of its input, except ``load_aliases``, ``load_terms`` and
``load_synonyms`` which read ``aliases.yaml``, ``terms.yaml`` and ``synonyms.yaml`` once and cache
the result.

The character tables below use code points on purpose: the characters they name are diacritics
and look-alike letters that are invisible or easy to confuse in source code.
"""

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

ALIASES_PATH = Path(__file__).with_name("aliases.yaml")
TERMS_PATH = Path(__file__).with_name("terms.yaml")
SYNONYMS_PATH = Path(__file__).with_name("synonyms.yaml")
MAX_SYNONYM_WORDS = 8  # the most words expand_synonyms adds to one query

# Step 2: delete Arabic diacritics (fathatan .. sukun, U+064B..U+0652), superscript alef (U+0670)
# and tatweel (U+0640).
_REMOVE = dict.fromkeys([*range(0x064B, 0x0653), 0x0670, 0x0640])
# Step 3: alef with hamza above (U+0623), alef with hamza below (U+0625), alef with madda (U+0622)
# and alef wasla (U+0671) -> plain alef (U+0627).
_ALEF = dict.fromkeys([0x0623, 0x0625, 0x0622, 0x0671], 0x0627)
# Steps 4-7: alef maqsura (U+0649) -> ya (U+064A); ta marbuta (U+0629) -> ha (U+0647);
# waw with hamza (U+0624) -> waw (U+0648); ya with hamza (U+0626) -> ya (U+064A).
_LETTERS = {0x0649: 0x064A, 0x0629: 0x0647, 0x0624: 0x0648, 0x0626: 0x064A}
# Step 8: Arabic-Indic digits (U+0660..U+0669) and Persian digits (U+06F0..U+06F9) -> 0..9.
_DIGITS = {0x0660 + i: 0x30 + i for i in range(10)} | {0x06F0 + i: 0x30 + i for i in range(10)}
# Step 10: anything that is not a letter, digit or whitespace (this includes the Arabic question
# mark, comma and semicolon), and the underscore, is punctuation.
_PUNCTUATION = re.compile(r"[\W_]+")


def normalize(text: str) -> str:
    """Normalize text for matching. Steps run in this order:

    NFKC; remove diacritics and tatweel; alef forms -> alef; alef maqsura -> ya;
    ta marbuta -> ha; waw/ya with hamza -> waw/ya; Arabic-Indic and Persian digits -> Latin;
    lowercase; punctuation -> space; collapse whitespace.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_REMOVE)
    text = text.translate(_ALEF)
    text = text.translate(_LETTERS)
    text = text.translate(_DIGITS)
    text = text.lower()
    text = _PUNCTUATION.sub(" ", text)
    return " ".join(text.split())


def latin_digits(text: str) -> str:
    """`text` as NFKC with Arabic-Indic and Persian digits written as 0..9, and nothing else
    changed: unlike `normalize` it keeps punctuation, so 65.000 and 2.5 stay readable as numbers."""
    return unicodedata.normalize("NFKC", text).translate(_DIGITS)


# --- aliases ---------------------------------------------------------------


@lru_cache(maxsize=1)
def load_aliases() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return ``((english_name, (arabic_spelling, ...)), ...)``, all normalized.

    Read once and cached; the result is immutable so callers cannot corrupt the cache.
    """
    raw = yaml.safe_load(ALIASES_PATH.read_text(encoding="utf-8")) or {}
    entries = []
    for english, spellings in raw.items():
        name = normalize(str(english))
        phrases = tuple(dict.fromkeys(p for p in (normalize(s) for s in spellings) if p))
        if name and phrases:
            entries.append((name, phrases))
    return tuple(entries)


def expand_aliases(text: str) -> str:
    """Append the English name of every program whose Arabic spelling occurs in ``text``.

    Matching is on whole normalized phrases (word boundaries), so an alias never matches inside
    a longer word. Each English name is appended once, separated by a space. ``text`` is returned
    unchanged when nothing matches.
    """
    haystack = f" {normalize(text)} "
    found = [
        english
        for english, phrases in load_aliases()
        if any(f" {phrase} " in haystack for phrase in phrases)
    ]
    if not found:
        return text
    return f"{text.rstrip()} {' '.join(found)}"


# --- vendor and technology names (terms.yaml) ---------------------------------


@lru_cache(maxsize=1)
def load_terms() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return ``((english_name, (arabic_spelling, ...)), ...)`` from terms.yaml, all normalized.

    Same shape as ``load_aliases``, but these are not program names: only retrieval reads them."""
    raw = yaml.safe_load(TERMS_PATH.read_text(encoding="utf-8")) or {}
    entries = []
    for english, spellings in raw.items():
        name = normalize(str(english))
        phrases = tuple(dict.fromkeys(p for p in (normalize(s) for s in spellings) if p))
        if name and phrases:
            entries.append((name, phrases))
    return tuple(entries)


def expand_terms(text: str) -> str:
    """Append the English name of every vendor or technology whose Arabic spelling occurs in
    ``text``. The same whole-phrase rule as ``expand_aliases``; each name once; ``text`` unchanged
    when nothing matches."""
    haystack = f" {normalize(text)} "
    found = [
        english
        for english, phrases in load_terms()
        if any(f" {phrase} " in haystack for phrase in phrases)
    ]
    if not found:
        return text
    return f"{text.rstrip()} {' '.join(found)}"


# --- the glossary: visitor words -> site words (synonyms.yaml) ---------------------------------

# What an Arabic word may carry before a phrase, as it is after normalize(): the definite article,
# "and the", "with the", "so the", "like the", "for the" (ل + ال) and "and". The same prefixes as
# the intent keywords allow (chat/intent.py); the empty prefix is the phrase as written.
_ARABIC_PREFIXES = ("", "ال", "وال", "بال", "فال", "كال", "لل", "و")


def _starts_with_arabic_letter(phrase: str) -> bool:
    return bool(phrase) and unicodedata.name(phrase[0], "").startswith("ARABIC LETTER")


def _holds(haystack: str, phrase: str) -> bool:
    """Whether the padded, normalized `haystack` holds `phrase` as whole words; an Arabic phrase
    also after one of the common prefixes. English phrases match as written."""
    prefixes = _ARABIC_PREFIXES if _starts_with_arabic_letter(phrase) else ("",)
    return any(f" {prefix}{phrase} " in haystack for prefix in prefixes)


@lru_cache(maxsize=1)
def load_synonyms() -> tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...]:
    """Return ``((site, asked, written), ...)`` per group of synonyms.yaml, in file order.

    ``site`` and ``asked`` are the normalized phrases; ``written`` is each site phrase as the file
    spells it (what gets appended to a query, so an English word keeps its capitals). Read once and
    cached; the result is immutable."""
    raw = yaml.safe_load(SYNONYMS_PATH.read_text(encoding="utf-8")) or []
    groups = []
    for group in raw:
        written = tuple(dict.fromkeys(str(p).strip() for p in group["site"] if normalize(str(p))))
        site = tuple(normalize(p) for p in written)
        asked = tuple(dict.fromkeys(p for p in (normalize(str(a)) for a in group["asked"]) if p))
        if site and asked:
            groups.append((site, asked, written))
    return tuple(groups)


def expand_synonyms(text: str) -> str:
    """Append the site's words for what the visitor said.

    When the normalized ``text`` holds a phrase of a group (an ``asked`` or a ``site`` phrase, as
    whole words; an Arabic phrase also after the prefixes ال و بال فال كال لل), the group's ``site``
    phrases that are not in the text yet are appended, each once. Groups are served in file order
    and at most ``MAX_SYNONYM_WORDS`` words are added in all: a phrase that would go past the cap is
    left out. ``text`` is returned unchanged when nothing is added."""
    haystack = f" {normalize(text)} "
    added: list[str] = []
    words = 0
    for site, asked, written in load_synonyms():
        if not any(_holds(haystack, phrase) for phrase in (*asked, *site)):
            continue
        for phrase, spelled in zip(site, written, strict=True):
            count = len(spelled.split())
            if f" {phrase} " in haystack or words + count > MAX_SYNONYM_WORDS:
                continue
            added.append(spelled)
            words += count
            haystack += f"{phrase} "  # so a later group does not add it again
    if not added:
        return text
    return f"{text.rstrip()} {' '.join(added)}"


def program_phrases(english: str) -> tuple[str, ...]:
    """The normalized English name of a program followed by every alias listed for it."""
    name = normalize(english)
    for key, spellings in load_aliases():
        if key == name:
            return (key, *spellings)
    return (name,)


def mentions_any(text: str, phrases: tuple[str, ...]) -> bool:
    """True when `text` holds one of the normalized `phrases` as a whole phrase (word boundaries,
    the same rule as `expand_aliases`)."""
    haystack = f" {normalize(text)} "
    return any(f" {phrase} " in haystack for phrase in phrases)


# --- tokens ----------------------------------------------------------------

# Small fixed sets. Written in natural spelling and normalized once, so they match normalize().
_ARABIC_STOPWORDS_RAW = (
    # standard Arabic
    "ما ماذا هي هو هل في من إلى على عن مع أو أن هذا هذه التي الذي "
    # Egyptian
    "ايه عايز عايزة عاوز عاوزة اعرف ازاي فين امتى ليه مين كام دي ده يعني"
)
_ENGLISH_STOPWORDS_RAW = (
    "an the is are was were be to of in on at for and or what which how when where who "
    "do does can me my want about with please"
)

ARABIC_STOPWORDS: frozenset[str] = frozenset(normalize(w) for w in _ARABIC_STOPWORDS_RAW.split())
ENGLISH_STOPWORDS: frozenset[str] = frozenset(normalize(w) for w in _ENGLISH_STOPWORDS_RAW.split())
_STOPWORDS = ARABIC_STOPWORDS | ENGLISH_STOPWORDS


def tokens(text: str) -> list[str]:
    """Normalize, split on whitespace, drop stopwords and one-character tokens."""
    return [t for t in normalize(text).split() if len(t) > 1 and t not in _STOPWORDS]
