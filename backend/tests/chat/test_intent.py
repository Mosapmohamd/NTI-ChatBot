import pytest

from app.chat.intent import (
    asks_for_recommendation,
    came_from_pending,
    detect_intent,
    detect_kind,
    find_program,
    names_only_subject,
)
from app.contract import Program

TRAIN = Program(
    id="train-to-hire",
    name_ar="برنامج التدريب من أجل التوظيف",  # no Arabic spelling of the English name
    name_en="Train To Hire",
    kind="training",
    track="software",
    apply_url="https://www.nti.sci.eg/apply",
    source_url="https://www.nti.sci.eg/dey/train_to_hire.html",
)
UPSKILL = Program(
    id="upskilling",
    name_ar="برامج رفع المهارات",
    name_en="Upskilling Programs",
    kind="program",
    track="general",
    apply_url="https://www.nti.sci.eg/apply2",
    source_url="https://www.nti.sci.eg/dey/specialized_programs.html",
)
PROGRAMS = [TRAIN, UPSKILL]


def intent(text, programs=PROGRAMS, pending=None):
    return detect_intent(text, programs, pending)


def test_intent_keywords():
    assert intent("رشحلي برنامج") == "recommend"
    assert intent("which program suits me") == "recommend"
    assert intent("ايه المنح المتاحة") == "list_available"
    assert intent("what scholarships are available") == "list_available"
    assert intent("عايز اقدم في ترين تو هاير") == "prepare"
    assert intent("I want to apply to Train To Hire") == "prepare"
    assert intent("ايه شروط Train To Hire") == "question"
    assert intent("What is the Train To Hire program?") == "question"
    assert intent("") == "question"


@pytest.mark.parametrize(
    "text",
    [
        "رشح لي",
        "ترشحلي حاجه",
        "يناسبني ايه",
        "مناسب ليا ايه",
        "انهي برنامج",
        "اي برنامج",
        "انسب برنامج",
    ]
    + ["recommend something", "does it suit me", "best program", "what would fit me"],
)
def test_recommend_keywords(text):
    assert intent(text) == "recommend"


@pytest.mark.parametrize(
    "text",
    ["متاح دلوقتي", "البرامج المتاحه", "منح", "وظايف", "وظائف", "فعاليات", "مبادرات"]
    + ["what is available", "what is open now", "jobs", "events", "initiatives"],
)
def test_list_available_keywords(text):
    assert intent(text) == "list_available"


def test_intent_precedence():
    # recommend beats prepare and list_available
    assert intent("رشحلي برنامج اقدم عليه في ترين تو هاير") == "recommend"
    assert intent("which program should I apply to in Train To Hire") == "recommend"
    assert intent("رشحلي منح متاحة") == "recommend"
    # prepare beats list_available
    assert intent("اقدم في ترين تو هاير المتاحة") == "prepare"
    assert intent("apply to Train To Hire scholarships") == "prepare"
    # list_available beats question
    assert intent("ايه شروط منح") == "list_available"
    # prepare without a program is not prepare: the next rule decides
    assert intent("apply for scholarships") == "list_available"
    assert intent("apply now") == "question"


def test_prepare_needs_a_catalog_program_name():
    assert intent("عايز اقدم في ترين تو هاير", programs=[]) == "question"
    assert intent("I want to apply to Train To Hire", programs=[]) == "question"
    assert intent("I want to apply to Train To Hire", programs=[UPSKILL]) == "question"
    assert intent("I want to apply to Train To Hire", programs=[TRAIN]) == "prepare"
    # a program name without a prepare keyword is a plain question
    assert intent("Train To Hire", programs=[TRAIN]) == "question"


def test_prepare_matches_program_name_or_alias():
    # name_en, in any case and spelling of the separators
    assert intent("apply for TRAIN to-hire", programs=[TRAIN]) == "prepare"
    # name_ar
    assert intent("اقدم في برنامج التدريب من أجل التوظيف", programs=[TRAIN]) == "prepare"
    # an alias from aliases.yaml of that program's English name (spelling variants included)
    assert intent("عايز اقدم في ترين تو هاير", programs=[TRAIN]) == "prepare"
    assert intent("عايز اقدم في ترين تو هير", programs=[TRAIN]) == "prepare"
    assert intent("عايز أُقَدِّم في ترين تو هاير", programs=[TRAIN]) == "prepare"
    # the HireReady spellings are aliases of the same program (the catalog names it "Train To Hire")
    assert intent("اقدم في هاير ريدي", programs=[TRAIN]) == "prepare"
    assert intent("apply to hire ready", programs=[TRAIN]) == "prepare"
    # an alias of another program does not count for this one
    assert intent("اقدم في بروجيج", programs=[TRAIN]) == "question"
    # whole phrases only
    assert intent("apply to Train To Hirex", programs=[TRAIN]) == "question"
    assert intent("اقدم في ترين تو هايرر", programs=[TRAIN]) == "question"


def test_pending_intent_kept_without_keyword():
    assert intent("عندي ٢٣ سنة وخريج هندسة", pending="recommend") == "recommend"
    assert intent("ايه شروط Train To Hire", pending="prepare") == "prepare"
    assert intent("23 years old, computer science", pending="recommend") == "recommend"
    assert intent("23 years old, computer science", pending=None) == "question"
    # another keyword wins over the pending intent
    assert intent("what scholarships are available", pending="recommend") == "list_available"
    assert intent("ايه منح", pending="prepare") == "list_available"
    assert intent("رشحلي برنامج", pending="list_available") == "recommend"
    assert intent("I want to apply to Train To Hire", pending="recommend") == "prepare"
    # a prepare keyword with no program is not "another keyword"
    assert intent("اقدم", pending="recommend") == "recommend"


@pytest.mark.parametrize(
    "text",
    [
        # prepare keywords inside longer words; the program name is present so only the keyword
        # decides
        "reapply Train To Hire",
        "applying Train To Hire",
        "applications Train To Hire",
        "registered Train To Hire",
        "pineapple Train To Hire",
        # list_available and recommend keywords inside longer words
        "jobsite",
        "unavailable",
        "الوظايفه",
        "مستشفي منحدر",
        "ممنوح",
        "يرشحلي",
        "المتاحين",
        "which programmer suits",
        "bestprogram",
    ],
)
def test_keywords_match_whole_phrases_only(text):
    assert intent(text, programs=[TRAIN]) == "question"


def test_keywords_are_normalized():
    # diacritics, tatweel, hamza forms, ta marbuta, case and punctuation do not matter
    assert intent("رَشِّحْلي برنامج") == "recommend"
    assert intent("رشـــحلي!") == "recommend"
    assert intent("ايه المنح المتاحة؟") == "list_available"
    assert intent("ايه المنح المتاحه") == "list_available"
    assert intent("البرامج المتاحه") == "list_available"
    assert intent("Which PROGRAM suits me?!") == "recommend"
    assert intent("عايز أقدم في ترين تو هاير") == "prepare"
    assert intent("إقدم في ترين تو هاير") == "prepare"
    assert intent("عايز اقدم في Train To Hire!") == "prepare"


@pytest.mark.parametrize(
    "text",
    [
        "اقدم في ترين تو هاير",
        "ازاي التقديم في ترين تو هاير",
        "قدم في ترين تو هاير",
        "عايز اسجل في ترين تو هاير",
        "apply for Train To Hire",
        "Train To Hire application",
        "register for Train To Hire",
    ],
)
def test_prepare_keywords(text):
    assert intent(text, programs=[TRAIN]) == "prepare"
    assert intent(text, programs=[]) == "question"  # the program name is what makes it prepare


def test_suits_me_is_its_own_keyword():
    assert intent("what suits me") == "recommend"
    assert intent("this suits me") == "recommend"


def test_keyword_lists_are_normalized_at_import():
    from app.chat import intent as module
    from app.retrieval.normalize import normalize

    for phrases in (module._RECOMMEND, module._PREPARE, module._LIST_AVAILABLE):
        assert phrases and len(set(phrases)) == len(phrases)
        for phrase in phrases:
            assert phrase and phrase == normalize(phrase), phrase


@pytest.mark.parametrize(
    "text",
    [
        "ايه المنح",  # منح with the definite article
        "ايه المنح المتاحه",
        "عايز اعرف الوظايف",
        "عايز اعرف الوظائف",
        "الفعاليات",
        "ايه الفعاليات",
        "المبادرات",
        "ايه شروط المنح",
        "الفعاليّات والمبادرات",
        "ايه المتاح",  # متاح with the article
    ],
)
def test_arabic_keyword_with_definite_article_matches(text):
    assert intent(text) == "list_available"


def test_arabic_keyword_with_definite_article_matches_for_every_intent():
    # recommend: a phrase that starts with an Arabic letter takes the article on its first word
    assert intent("الانسب برنامج") == "recommend"
    # prepare: the program name is found with the article too
    assert intent("اقدم في الترين تو هاير", programs=[TRAIN]) == "prepare"
    # the plain forms are unchanged
    assert intent("ايه منح") == "list_available"
    assert intent("اقدم في ترين تو هاير", programs=[TRAIN]) == "prepare"
    # the article does not outrank the precedence or pending rules
    assert intent("رشحلي المنح") == "recommend"
    assert intent("ايه المنح", pending="recommend") == "list_available"


@pytest.mark.parametrize(
    "text",
    [
        "المنحدر",  # contains منح, but is another word
        "المنحنى",
        "الممنوح",
        "المتاحين",
        "الوظايفه",
        "الفعالياتي",
        "المبادراتي",
        "اللمنح",
        "المنحه",
    ],
)
def test_definite_article_does_not_create_false_matches(text):
    assert intent(text) == "question"


def test_the_article_applies_to_arabic_phrases_only():
    from app.chat.intent import _contains

    # English phrases never take "ال"
    assert intent("الjobs") == "question"
    assert intent("الavailable") == "question"
    assert not _contains(" aljobs ", ("jobs",))
    assert not _contains(" الjobs ", ("jobs",))
    # a phrase that does not start with an Arabic letter takes no article
    assert not _contains(" ال1 ", ("1",))
    assert not _contains(" ال-x ", ("-x",))
    assert not _contains(" ال٣ ", ("٣",))  # an Arabic digit is not an Arabic letter
    assert not _contains(" ال\x01 ", ("\x01",))  # a character with no Unicode name
    # the first character decides, not the last
    assert _contains(" المنح1 ", ("منح1",))
    assert not _contains(" المنح ", ("x منح",)) and not _contains(" الx منح ", ("x منح",))
    # Arabic phrases do
    assert _contains(" ايه المنح ", ("منح",))
    assert _contains(" ايه منح ", ("منح",))
    assert not _contains(" ايه المنحه ", ("منح",))
    # the common prefixes are handled too (see test_arabic_prefixes_before_the_article_match)
    assert _contains(" بالمنح ", ("منح",))
    assert not _contains(" المنح", ("منح",))  # still whole words: no space after, no match


def test_empty_program_name_does_not_crash():
    blank = TRAIN.model_copy(update={"name_ar": "", "name_en": ""})

    assert intent("اقدم", programs=[blank]) == "question"
    assert intent("I want to apply", programs=[blank]) == "question"


@pytest.mark.parametrize(
    "text",
    [
        "والمنح",
        "بالمنح",
        "للمنح",
        "فالوظايف",
        "ومنح",
        "كالمنح",
        "ووظايف",
        "والفعاليات",
        "ايه والمبادرات",
    ],
)
def test_arabic_prefixes_before_the_article_match(text):
    assert intent(text) == "list_available"


def test_every_listed_prefix_matches_each_kind_of_keyword():
    from app.chat.intent import _contains

    for prefix in ("ال", "وال", "بال", "فال", "كال", "لل", "و"):
        assert _contains(f" {prefix}منح ", ("منح",)), prefix
        assert _contains(f" {prefix}وظايف ", ("وظايف",)), prefix
    assert intent("ورشحلي برنامج") == "recommend"
    assert intent("واقدم في ترين تو هاير", programs=[TRAIN]) == "prepare"
    assert intent("ايه والمتاحه") == "list_available"  # و + a keyword that has its own article


@pytest.mark.parametrize(
    "text",
    [
        "والمنحدر",
        "للمنحنى",
        "ومنحه",
        "بالممنوح",
        "فالمتاحين",
        "كالوظايفه",
        "للفعالياتي",
        "وjobs",  # English phrases take no prefix
        "بالavailable",
        "بمنح",  # only the listed prefixes
        "لمنح",
        "فمنح",
        "كمنح",
        "وبمنح",
        "منحو",  # a suffix is not a prefix
    ],
)
def test_prefixes_do_not_create_false_matches(text):
    assert intent(text) == "question"


def test_prefixes_apply_to_arabic_phrases_only():
    from app.chat.intent import _contains

    assert not _contains(" و1 ", ("1",))
    assert not _contains(" وال1 ", ("1",))
    assert not _contains(" وx منح ", ("x منح",))
    assert not _contains(" منح ", ("x منح",))


# --- which catalog program a message names


def test_find_program_returns_the_named_program():
    assert find_program("I want to apply to Train To Hire", PROGRAMS) is TRAIN
    assert find_program("عايز اقدم في ترين تو هاير", PROGRAMS) is TRAIN  # an alias
    assert find_program("اقدم في برنامج التدريب من أجل التوظيف", PROGRAMS) is TRAIN  # name_ar
    assert find_program("اقدم في Upskilling Programs", PROGRAMS) is UPSKILL


def test_find_program_is_none_without_a_match():
    assert find_program("ايه شروط القبول", PROGRAMS) is None
    assert find_program("apply to Train To Hirex", PROGRAMS) is None  # whole phrases only
    assert find_program("apply to Train To Hire", []) is None
    assert find_program("apply to Train To Hire", [UPSKILL]) is None
    assert find_program("", PROGRAMS) is None


def test_find_program_takes_the_first_in_catalog_order():
    both = "Upskilling Programs and Train To Hire"

    assert find_program(both, [TRAIN, UPSKILL]) is TRAIN
    assert find_program(both, [UPSKILL, TRAIN]) is UPSKILL


def test_find_program_agrees_with_the_prepare_intent():
    for text in ("apply to Train To Hirex", "apply to Train To Hire", "اقدم في ترين تو هاير"):
        named = find_program(text, [TRAIN]) is not None
        assert (intent(text, programs=[TRAIN]) == "prepare") == named


# --- which kind of opportunity a list request is about


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("ايه المنح المتاحة", "scholarship"),
        ("منح", "scholarship"),
        ("والمنح", "scholarship"),
        ("للمنح", "scholarship"),
        ("what scholarships are available", "scholarship"),
        ("الوظايف", "job"),
        ("وظائف", "job"),
        ("بالوظايف المتاحه", "job"),
        ("any jobs open now", "job"),
        ("الفعاليات", "event"),
        ("فعاليات", "event"),
        ("Which events are available?", "event"),
        ("المبادرات المتاحة", "initiative"),
        ("ومبادرات", "initiative"),
        ("initiatives", "initiative"),
        ("التدريبات المتاحة", "training"),
        ("تدريبات", "training"),
        ("الدورات", "training"),
        ("دورات", "training"),
        ("trainings available", "training"),
        ("which courses are available", "training"),
    ],
)
def test_list_kind_detection(text, kind):
    assert detect_kind(text) == kind


@pytest.mark.parametrize(
    "text",
    [
        "ايه المتاح",
        "what is available",
        "",
        "منحدر",  # a different word
        "scholarshipsx",
        "منح ووظايف",  # two kinds: no single kind is meant
        "jobs and events",
        "المنح والفعاليات والتدريبات",
    ],
)
def test_list_kind_is_none_without_exactly_one_kind(text):
    assert detect_kind(text) is None


# --- an intent that only `pending` supplied


def test_pending_alone_supplies_the_intent():
    text = "ايه شروط التقديم في الدبلومة؟"  # a prepare keyword, but no catalog program

    assert intent(text) == "question"
    assert intent(text, pending="recommend") == "recommend"
    assert came_from_pending(text, PROGRAMS, "recommend") is True
    assert came_from_pending("خريج هندسة وعندي 23 سنة", PROGRAMS, "prepare") is True


@pytest.mark.parametrize(
    ("text", "pending"),
    [
        ("رشحلي برنامج", "recommend"),  # the keyword asks for it by itself
        ("which program suits me", "prepare"),
        ("عايز اقدم في ترين تو هاير", "recommend"),
        ("ايه المنح المتاحة", "recommend"),
    ],
)
def test_a_keyword_in_the_message_is_not_the_pending_intent(text, pending):
    assert intent(text, pending=pending) != "question"
    assert came_from_pending(text, PROGRAMS, pending) is False


def test_there_is_nothing_pending_without_a_pending_intent():
    assert came_from_pending("ايه شروط القبول", PROGRAMS, None) is False
    assert came_from_pending("ايه شروط القبول", PROGRAMS, "question") is False
    assert came_from_pending("", PROGRAMS, None) is False


def test_came_from_pending_agrees_with_detect_intent():
    for text in ("رشحلي برنامج", "ايه شروط القبول", "ايه المنح المتاحة", "اقدم في Train To Hire"):
        for pending in (None, "recommend", "prepare"):
            returned = intent(text, pending=pending)
            assert came_from_pending(text, PROGRAMS, pending) == (
                pending is not None and returned == pending and intent(text) == "question"
            )


# --- list_tracks (quality-13b) ---------------------------------------------------------------

PLURAL_TRACK_WORDS = ["tracks", "التراكات", "تراكات", "المسارات", "مسارات"]
WHICH_TRACK_PHRASES = ["which track", "انهي تراك", "انهي مسار"]
SINGULAR_TRACK_WORDS = ["track", "تراك", "مسار"]


@pytest.mark.parametrize("phrase", [*PLURAL_TRACK_WORDS, *WHICH_TRACK_PHRASES])
def test_plural_track_words_and_which_track_are_list_tracks(phrase):
    assert intent(phrase) == "list_tracks"


@pytest.mark.parametrize("word", SINGULAR_TRACK_WORDS)
def test_a_singular_track_word_alone_is_a_question(word):
    assert intent(word) == "question"
    assert intent(f"tell me about the {word} of the cloud devops") == "question"


@pytest.mark.parametrize(
    "text",
    [
        "What are the prerequisites of the Agentic AI Developer track?",
        "مدة تراك الـ DevOps كام؟",
        "how long is the Cloud DevOps Accelerator track",
        "ايه شروط مسار الامن السيبراني",
    ],
)
def test_a_question_about_one_track_stays_a_question(text):
    assert intent(text) == "question"


@pytest.mark.parametrize("phrase", ["suitable for me", "suit me", "مناسب لي", "يناسبني"])
@pytest.mark.parametrize("word", SINGULAR_TRACK_WORDS)
def test_a_singular_track_word_with_a_recommend_phrase_is_recommend(word, phrase):
    # R1: asked about first, then up to 3 tracks (it was the fixed track list)
    assert intent(f"{word} {phrase}") == "recommend"
    assert intent(f"{phrase} {word}") == "recommend"


@pytest.mark.parametrize(
    "text",
    [
        "which tracks are related to AI",
        "ايه التراكات اللي في هاير ريدي",
        "إيه التراكات اللي في هاير ريدي",
    ],
)
def test_the_spec_track_list_questions_are_list_tracks(text):
    assert intent(text) == "list_tracks"


def test_a_track_question_keeps_a_pending_intent_when_it_asks_about_one_track():
    assert intent("what are the prerequisites of the AIOps Engineer track", pending="prepare") == (
        "prepare"
    )


@pytest.mark.parametrize(
    "text",
    [
        "which tracks are related for ai",
        "What TRACKS does HireReady have?",
        "ايه التراكات اللي في هاير ريدي",
        "إيه التراكات اللي ليها علاقة بالذكاء الاصطناعي في هاير ريدي؟",
        "والتراكات دي فيها ايه",
        "ايه المسارات المتاحه",  # a list_available word too: the track word decides
        "للتراكات",
    ],
)
def test_track_words_are_found_inside_a_sentence_and_with_arabic_prefixes(text):
    assert intent(text) == "list_tracks"


@pytest.mark.parametrize(
    "text", ["suitable for me", "which one is suitable for me", "مناسب لي", "ايه المناسب لي"]
)
def test_suitable_for_me_alone_is_recommend(text):
    assert intent(text) == "recommend"


@pytest.mark.parametrize(
    "text",
    [
        "i'm junior ai engineer, which track will be suitable for me",
        "which track suits me",
        "انهي تراك مناسب لي",
        "رشحلي تراك",
        "recommend a track",
        "which tracks suit me",
        "رشحلي تراكات في الذكاء الاصطناعي",
    ],
)
def test_a_track_question_that_asks_what_suits_me_is_recommend(text):
    # R1: asked about first, then up to 3 tracks; never the fixed track list, never a model answer
    assert intent(text) == "recommend"
    assert asks_for_recommendation(text)


@pytest.mark.parametrize(
    "text",
    ["which tracks are related for ai", "ايه التراكات", "قائمة التراكات", "show me the track list"],
)
def test_a_track_list_request_stays_list_tracks(text):
    assert intent(text) == "list_tracks"
    assert not asks_for_recommendation(text)


def test_asks_for_recommendation_is_about_the_recommend_phrases_only():
    assert asks_for_recommendation("which track will be suitable for me")
    assert asks_for_recommendation("مناسب لي")
    assert not asks_for_recommendation("which tracks are related for ai")
    assert not asks_for_recommendation("ايه التراكات")


def test_list_tracks_comes_before_question_and_pending():
    assert intent("ايه شروط Train To Hire") == "question"  # nothing about tracks: as before
    assert intent("what are the tracks of Train To Hire") == "list_tracks"
    assert intent("which tracks", pending="recommend") == "list_tracks"
    assert intent("which tracks", pending="prepare") == "list_tracks"


def test_a_prepare_request_that_names_a_program_stays_prepare():
    # "apply" and a catalog program decide, as before: a track word does not take that over
    assert intent("I want to apply to the Train To Hire tracks") == "prepare"
    assert intent("عايز اقدم في ترين تو هاير تراك") == "prepare"
    assert intent("I want to apply to a track") == "question"  # no program, one track: a question
    assert intent("اقدم في تراك Cloud DevOps في هاير ريدي") == "prepare"


def test_a_track_question_is_not_a_continuation_of_a_pending_intent():
    assert not came_from_pending("which tracks", PROGRAMS, "recommend")


# --- a request for the list (quality-14a) -------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "what is the track list of HireReady",
        "track list",
        "show me the list of tracks",
        "قائمة التراكات",
        "قائمة المسارات",
        "ممكن قائمة التراكات في هاير ريدي",
        "وقائمة المسارات",
    ],
)
def test_a_list_request_is_list_tracks_even_with_a_singular_track_word(text):
    assert intent(text) == "list_tracks"


def test_a_list_request_does_not_take_over_a_prepare_request_or_a_one_track_question():
    assert intent("اقدم في هاير ريدي وعايز قائمة التراكات") == "prepare"
    assert intent("what is the list of prerequisites of the AIOps Engineer track") == "question"


# --- R3-E: a background and a goal together are a request for a recommendation ------------------------
# Real message of the online test: "ilm graduated from ai and want to be Agentic AI engineer" was
# answered from the sources about a track; the recommendation flow is what the visitor needs.


@pytest.mark.parametrize(
    "text",
    [
        "ilm graduated from ai and want to be Agentic AI engineer",
        "I graduated from the AI department and want to be an Agentic AI engineer",
        "I'm a student and hoping to become a data scientist",
        "i am a graduate and wanna be a developer",
        "I am a student, I want to work as a software tester",
        "I graduated and want to become an AI engineer",
        "انا خريج حاسبات وعايز اشتغل في الذكاء الاصطناعي",
        "انا طالب في كلية هندسة ونفسي ابقى مهندس ذكاء اصطناعي",
        "اتخرجت السنه دي وعايز ابقى مطور",
        "خريجة علوم وعاوزه ابقى data scientist",
        "انا طالبة ونفسي اشتغل في مجال الداتا",
    ],
)
def test_a_background_and_a_goal_are_a_recommendation(text):
    assert intent(text) == "recommend"
    assert detect_intent(text, PROGRAMS, "list_available") == "recommend"  # a change of subject
    assert detect_intent(text, PROGRAMS, "recommend") == "recommend"


@pytest.mark.parametrize(
    ("text", "today"),
    [
        # a named program: the visitor asks about it
        (
            "I graduated and want to be an AI engineer, what are the conditions of Train To Hire?",
            "question",
        ),
        ("انا خريج وعايز ابقى مهندس، ايه شروط ترين تو هاير", "question"),
        (
            "I am a student and want to work as a developer, I want to apply to Train To Hire",
            "prepare",
        ),
        ("هل ينفع اقدم في هاير ريدي؟", "prepare"),
        # a goal with no background
        ("عايز ابقى AI engineer", "question"),
        ("I want to be an AI engineer", "question"),
        ("wanna be a data scientist", "question"),
        # a background with no goal
        ("انا خريج حاسبات", "question"),
        ("I graduated from AI", "question"),
        ("I am a student", "question"),
        # an apply word without a program is not answered by the recommendation either
        ("انا خريج وعايز ابقى مهندس، ازاي اقدم؟", "question"),
        # a list of opportunities was asked for
        ("I am a graduate and want to work as a developer, are there any jobs?", "list_available"),
    ],
)
def test_without_both_or_with_a_program_the_routing_is_what_it_was(text, today):
    assert intent(text) == today


def test_a_visitor_in_the_middle_of_preparing_an_application_is_not_moved():
    text = "I graduated and want to be an AI engineer"

    assert detect_intent(text, PROGRAMS, "prepare") == "prepare"
    # with no application in progress the same words are a recommendation request, and that request
    # carries its own words: they are not "only the pending intent"
    assert came_from_pending(text, PROGRAMS, "recommend") is False


def test_a_complaint_and_a_track_question_keep_their_place_over_the_background_and_goal():
    assert (
        detect_intent(
            "I am a graduate and want to be an engineer, I want to complain", PROGRAMS, None
        )
        == "complaint"
    )
    assert (
        detect_intent(
            "I am a graduate and want to be an engineer, which tracks are there", PROGRAMS, None
        )
        == "list_tracks"
    )


# --- CV3 follow-up 3: a message that names only the subject -------------------------------------------

HIREREADY = ("هاير ريدي", "HireReady", "hireready")


@pytest.mark.parametrize(
    ("text", "names", "expected"),
    [
        ("هاير ريدي", HIREREADY, True),
        ("عايز اعرف عن هاير ريدي", HIREREADY, True),
        ("عايزه اعرف عن هاير ريدي؟", HIREREADY, True),
        ("عن بالهاير ريدي", HIREREADY, True),  # a glued Arabic prefix
        ("الهاير ريدي", HIREREADY, True),
        ("HireReady", HIREREADY, True),
        ("tell me about HireReady please", HIREREADY, True),
        ("I want to know about hireready", HIREREADY, True),
        ("Creativa", ("Creativa Innovation Hubs", "creativa"), True),
        ("Creativa Innovation Hubs", ("Creativa Innovation Hubs", "creativa"), True),
        ("", HIREREADY, True),  # nothing at all: nothing besides the name
        ("مين الشركات الشريكة في هاير ريدي؟", HIREREADY, False),
        ("هاير ريدي بيدوم قد ايه", HIREREADY, False),
        ("How many people applied to the Creativa hubs last year?", ("creativa",), False),
        ("is HireReady free", HIREREADY, False),
        ("HireReady graduates", HIREREADY, False),
        ("عايز اعرف عن سيسكو", HIREREADY, False),  # another name, not the one in focus
    ],
)
def test_names_only_subject(text, names, expected):
    assert names_only_subject(text, names) is expected


def test_with_no_names_only_the_generic_words_are_left():
    assert names_only_subject("عايز اعرف", ()) is True
    assert names_only_subject("", ()) is True
    assert names_only_subject("هاير ريدي", ()) is False


def test_a_name_is_removed_as_a_whole_phrase():
    # "hubs" is not the name "creativa hubs" unless the whole phrase is given
    assert names_only_subject("creativa hubs", ("creativa",)) is False
    assert names_only_subject("creativa hubs", ("creativa hubs",)) is True
    # half of a two-word name is not the name
    assert names_only_subject("هاير", ("هاير ريدي",)) is False


def test_the_cue_words_are_not_generic_for_a_name_only_message():
    # "attendance" is a cue, not a generic word: it is a question about the program
    assert names_only_subject("HireReady attendance", HIREREADY) is False
