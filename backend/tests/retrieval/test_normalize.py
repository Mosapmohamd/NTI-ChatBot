import pytest

from app.retrieval.normalize import (
    ARABIC_STOPWORDS,
    ENGLISH_STOPWORDS,
    expand_aliases,
    load_aliases,
    normalize,
    tokens,
)

# --- normalize -------------------------------------------------------------

RLM = chr(0x200F)  # right-to-left mark: invisible, so built from its code point


def test_variants_normalize_equal():
    assert normalize("التَّدْرِيـــب") == normalize("التدريب")
    assert normalize("أحمد") == normalize("إحمد") == normalize("آحمد") == "احمد"
    assert normalize("مستوى") == "مستوي"
    assert normalize("منحة") == "منحه"
    assert normalize("٢٠٢٦") == "2026"
    assert normalize("Train To Hire") == "train to hire"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ٱلكتاب", "الكتاب"),  # alef wasla
        ("هٰذا", "هذا"),  # dagger alef removed
        ("مؤتمر", "موتمر"),  # waw with hamza -> waw
        ("رئيس", "رييس"),  # ya with hamza -> ya
        ("۲۰۲۶", "2026"),  # Persian digits
        ("ما هي؟ لماذا، ولكن؛ نعم", "ما هي لماذا ولكن نعم"),  # Arabic punctuation
        ("a_b", "a b"),  # underscore is punctuation too
        (f"  {RLM}NTI \n\t Egypt  ", "nti egypt"),  # RLM mark, whitespace collapsed
    ],
)
def test_normalize_single_steps(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "\n\t", "؟!،"])
def test_normalize_empty_when_nothing_is_left(raw):
    assert normalize(raw) == ""


def test_normalize_is_idempotent():
    sample = f"  أَحْمَد يـــدرس في {RLM}NTI سنة ٢٠٢٦، ويقول: Train-To-Hire (منحة)؟! مستوى ۲۰۲۶ "
    once = normalize(sample)
    assert once == normalize(once)
    assert once  # not collapsed to nothing


def test_normalize_keeps_latin_and_digits_tokens():
    assert normalize("Train-To-Hire 2026") == "train to hire 2026"


# --- aliases ---------------------------------------------------------------


def test_aliases_expand_arabic_program_names():
    expanded = expand_aliases(normalize("عايز اقدم في ترين تو هاير"))
    assert "hireready" in expanded


def test_expand_aliases_accepts_spelling_variants_and_unnormalized_text():
    original = "عايز اقدم في تَرين تو هير؟"
    expanded = expand_aliases(original)
    assert expanded.startswith(original.rstrip())
    assert "hireready" in expanded


def test_expand_aliases_leaves_text_without_alias_unchanged():
    text = normalize("ايه هي مواعيد العمل")
    assert expand_aliases(text) == text
    assert expand_aliases("") == ""


def test_alias_matches_whole_phrases_only():
    # a longer word that merely starts with the alias must not match
    assert "hireready" not in expand_aliases("ترين تو هايرز")
    assert "hireready" not in expand_aliases("xترين تو هاير")
    # the alias inside a sentence does match
    assert "hireready" in expand_aliases("في ترين تو هاير النهارده")


def test_alias_name_is_appended_once_even_when_two_spellings_match():
    expanded = expand_aliases(normalize("ترين تو هاير او ترين تو هير"))
    assert expanded.count("hireready") == 1


def test_expand_aliases_appends_several_different_programs():
    expanded = expand_aliases(normalize("الفرق بين ترين تو هاير و بروجيج"))
    assert "hireready" in expanded
    assert "progig" in expanded


def test_aliases_are_loaded_once_and_normalized():
    first = load_aliases()
    assert load_aliases() is first
    assert first, "aliases.yaml must not be empty"
    for english, spellings in first:
        assert normalize(english) == english
        assert spellings
        for spelling in spellings:
            assert normalize(spelling) == spelling


def test_aliases_yaml_is_well_formed():
    import yaml

    from app.retrieval import normalize as module

    raw = yaml.safe_load(module.ALIASES_PATH.read_text(encoding="utf-8"))
    seen: dict[str, str] = {}
    for english, spellings in raw.items():
        assert english == english.lower(), f"key must be lowercase: {english!r}"
        assert isinstance(spellings, list) and 1 <= len(spellings) <= 8, english
        for spelling in spellings:
            # Arabic as visitors write it, or an English phrase from a page title (aliases of
            # an entry whose page names the program differently, e.g. "hire ready")
            arabic = any(0x0600 <= ord(ch) <= 0x06FF for ch in spelling)
            english_phrase = spelling.isascii() and spelling == spelling.lower()
            assert arabic or english_phrase, (english, spelling)
            key = normalize(spelling)
            assert key not in seen, f"{spelling!r} listed under {english!r} and {seen[key]!r}"
            seen[key] = english


# --- tokens ----------------------------------------------------------------


def test_tokens_drop_stopwords():
    assert tokens("ما هي شروط التقديم في المنحة؟") == ["شروط", "التقديم", "المنحه"]


def test_egyptian_question_tokens():
    result = tokens("عايز اعرف ازاي اقدم في ProGIG")
    assert "progig" in result
    assert "اقدم" in result
    assert not set(result) & (ARABIC_STOPWORDS | ENGLISH_STOPWORDS)


def test_tokens_drop_english_stopwords():
    result = tokens("What are the requirements for the Train To Hire program")
    assert result == ["requirements", "train", "hire", "program"]


def test_tokens_drop_one_character_tokens():
    assert tokens("x 5 و كتاب") == ["كتاب"]


def test_tokens_of_nothing_is_empty():
    assert tokens("") == []
    assert tokens("ما هي؟") == []


def test_stopword_sets_are_small_fixed_and_normalized():
    for words in (ARABIC_STOPWORDS, ENGLISH_STOPWORDS):
        assert isinstance(words, frozenset)
        assert 25 <= len(words) <= 40
        assert all(normalize(word) == word and len(word) > 1 for word in words)
    for egyptian in ("ايه", "عايز", "ازاي", "فين", "امتي"):
        assert egyptian in ARABIC_STOPWORDS
    # words that carry meaning in questions must stay
    for content in ("شروط", "التقديم", "المنحه", "اقدم", "progig", "train", "hire"):
        assert content not in ARABIC_STOPWORDS | ENGLISH_STOPWORDS
