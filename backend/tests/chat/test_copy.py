import re
from datetime import date

import pytest

from app.catalog.rules import CORE_FIELDS, prepare_application
from app.chat import copy
from app.contract import (
    ApplicationPrep,
    Citation,
    Eligibility,
    Location,
    Profile,
    Program,
    Recommendation,
    Track,
)

URL = "https://www.nti.sci.eg/contact_us.html"
APPLY = "https://www.nti.sci.eg/apply/train-to-hire.html"
TRAIN = Program(
    id="train-to-hire",
    name_ar="ترين تو هاير",
    name_en="Train To Hire",
    kind="training",
    track="software",
    apply_url=APPLY,
    source_url="https://www.nti.sci.eg/dey/train_to_hire.html",
)
OTHER = TRAIN.model_copy(
    update={"id": "other", "name_ar": "برنامج تاني", "name_en": "Other", "apply_url": APPLY + "2"}
)


def rec(status="eligible", program_id="train-to-hire") -> Recommendation:
    return Recommendation(
        program_id=program_id, score=2.0, reasons=[], eligibility=Eligibility(status=status)
    )


def test_no_match_copy():
    assert copy.no_match("ar", URL) == (
        f"مش لاقي برامج متاحة دلوقتي تناسب بياناتك في المصادر الرسمية. تقدر تتواصل مع المعهد: {URL}"
    )
    assert copy.no_match("en", URL) == (
        "I couldn't find open programs that match your details in NTI's official sources. "
        f"You can contact NTI: {URL}"
    )


def test_nothing_open_copy():
    assert copy.nothing_open("ar", URL) == (
        f"مفيش فرص متاحة من النوع ده دلوقتي في المصادر الرسمية. للتواصل مع المعهد: {URL}"
    )
    assert copy.nothing_open("en", URL) == (
        f"Nothing of this kind is open right now in NTI's official sources. Contact NTI: {URL}"
    )


def test_program_name_follows_the_request_language():
    assert copy.program_name("ar", TRAIN) == "ترين تو هاير"
    assert copy.program_name("en", TRAIN) == "Train To Hire"


def test_list_template_lines():
    assert copy.list_lines("ar", [TRAIN, OTHER]) == (
        f"ترين تو هاير — {APPLY}\nبرنامج تاني — {APPLY}2"
    )
    assert copy.list_lines("en", [TRAIN, OTHER]) == (f"Train To Hire — {APPLY}\nOther — {APPLY}2")


def prep(checklist=(), missing=()) -> ApplicationPrep:
    return ApplicationPrep(checklist=list(checklist), missing_info=list(missing), apply_url=APPLY)


def test_prepare_template_layout_in_arabic():
    text = copy.prepare_text(
        "ar",
        TRAIN,
        prep(
            checklist=["Egyptian nationality", "skill: python"],
            missing=["age", "field_of_study", copy.CLOSED_MARKER],
        ),
    )

    assert text.split("\n") == [
        "قبل ما تقدّم في ترين تو هاير:",
        "- Egyptian nationality",
        "- skill: python",
        "محتاجين نعرف: السن، مجال الدراسة",
        "التقديم مقفول دلوقتي.",
        f"التقديم بتعمله إنت من الصفحة الرسمية: [رابط التقديم الرسمي]({APPLY})",
    ]


def test_prepare_template_layout_in_english():
    text = copy.prepare_text(
        "en", TRAIN, prep(checklist=["Egyptian nationality"], missing=["qualification"])
    )

    assert text.split("\n") == [
        "Before you apply to Train To Hire:",
        "- Egyptian nationality",
        "We still need: qualification",
        f"You submit the application yourself on the official page: [Official application page]({APPLY})",
    ]


def test_prepare_template_leaves_out_what_there_is_none_of():
    assert copy.prepare_text("en", TRAIN, prep()).split("\n") == [
        "Before you apply to Train To Hire:",
        f"You submit the application yourself on the official page: [Official application page]({APPLY})",
    ]
    closed_only = copy.prepare_text("en", TRAIN, prep(missing=[copy.CLOSED_MARKER]))
    assert "We still need" not in closed_only
    assert "Applications are closed right now." in closed_only.split("\n")


def test_prepare_template_never_claims_a_submission():
    for lang in ("ar", "en"):
        text = copy.prepare_text(lang, TRAIN, prep(checklist=["x"], missing=["age"])).lower()
        assert "submitted" not in text and "تم التقديم" not in text


def test_closed_marker_matches_the_rules_engine():
    closed = TRAIN.model_copy(update={"closes_on": date(2026, 1, 1)})

    made = prepare_application(Profile(), closed, date(2026, 11, 25))

    assert made.missing_info == [copy.CLOSED_MARKER]


@pytest.mark.parametrize("lang", ["ar", "en"])
def test_every_core_field_has_a_label(lang):
    for field in CORE_FIELDS:
        assert copy.field_labels(lang, [field])  # a missing label would raise KeyError


# --- R1: the asks and the track recommendation, all of it written by code -------------------------

NO_CONDITIONS = TRAIN
ELIGIBLE = Eligibility(status="eligible", met=["qualification"])
UNKNOWN = Eligibility(status="unknown", missing=["age", "field_of_study"])


def a_track(name: str, n: int, program: str = "train-to-hire") -> Track:
    return Track(
        id=f"{program}-{n}",
        program=program,
        name=name,
        categories=["AI and Data"],
        url=f"https://www.nti.sci.eg/dey/pages/modules/{n}.html",
        registration="open",
        seen_on=date(2026, 12, 1),
        approved=True,
        needs_review=False,
    )


def test_the_first_ask_is_bullets_in_arabic_and_english():
    assert copy.ask_first("ar", ["qualification", "field_of_study", "age"], ["goal", "skills"]) == (
        "عشان أرشّحلك صح، محتاج أعرف:\n"
        "- إنت طالب ولا خريج؟ ولو طالب، في سنة كام؟\n"
        "- بتدرس إيه أو اتخرجت من إيه؟\n"
        "- عندك كام سنة؟\n"
        "- عايز توصل لإيه؟ (اختياري)\n"
        "- إيه المهارات اللي عندك؟ (اختياري)"
    )
    assert copy.ask_first("en", ["qualification", "field_of_study", "age"], ["goal", "skills"]) == (
        "To recommend the right tracks, I need to know:\n"
        "- Are you a student or a graduate? If a student, which year?\n"
        "- What do you study, or what did you graduate in?\n"
        "- How old are you?\n"
        "- What do you want to achieve? (optional)\n"
        "- What skills do you have? (optional)"
    )
    assert copy.ask_first("ar", [], ["skills"]).splitlines()[1:] == [
        "- إيه المهارات اللي عندك؟ (اختياري)"
    ]


def test_the_second_ask_lists_only_the_required_fields():
    assert copy.ask_again("ar", ["field_of_study"]) == (
        "لسه محتاج أعرف عشان الترشيح يبقى مظبوط:\n- بتدرس إيه أو اتخرجت من إيه؟"
    )
    assert copy.ask_again("en", ["qualification", "age"]) == (
        "I still need to know this for a good suggestion:\n"
        "- Are you a student or a graduate? If a student, which year?\n"
        "- How old are you?"
    )


def test_the_track_recommendation_is_bullets():
    first, second = a_track("Agentic AI Developer", 101), a_track("Cloud DevOps", 102, "other")
    rows = [(first, TRAIN, "Agents fit your goal."), (second, OTHER, "  Cloud\nfor you ")]
    statuses = [(TRAIN, ELIGIBLE), (OTHER, UNKNOWN)]

    assert copy.track_recommendation("ar", rows, statuses, incomplete=False) == (
        "على حسب كلامك، دي تراكات ممكن تهمك:\n"
        "- [Agentic AI Developer](https://www.nti.sci.eg/dey/pages/modules/101.html)"
        " — ترين تو هاير — Agents fit your goal.\n"
        "- [Cloud DevOps](https://www.nti.sci.eg/dey/pages/modules/102.html)"
        " — برنامج تاني — Cloud for you\n"
        "\n"
        "الشروط:\n"
        "- ترين تو هاير: حسب بياناتك، الشروط المنشورة بتنطبق عليك، والقبول النهائي بيقرره المعهد\n"
        "- برنامج تاني: محتاج تتأكد من: السن، مجال الدراسة\n"
        "\n"
        "التقديم بتعمله إنت من الصفحة الرسمية:\n"
        f"- ترين تو هاير: {APPLY}\n"
        f"- برنامج تاني: {APPLY}2"
    )
    english = copy.track_recommendation("en", rows, statuses, incomplete=False)
    assert english.splitlines()[:4] == [
        "Based on what you wrote, these tracks look relevant:",
        (
            "- [Agentic AI Developer](https://www.nti.sci.eg/dey/pages/modules/101.html)"
            " — Train To Hire — Agents fit your goal."
        ),
        "- [Cloud DevOps](https://www.nti.sci.eg/dey/pages/modules/102.html) — Other — Cloud for you",
        "",
    ]
    assert (
        "- Train To Hire: Based on your details, the published conditions apply to you, "
        "and NTI makes the final admission decision" in english
    )
    assert "- Other: You need to check: age, field of study" in english
    assert english.endswith(f"- Train To Hire: {APPLY}\n- Other: {APPLY}2")


def test_a_program_of_two_tracks_has_one_conditions_line_and_one_apply_link():
    rows = [(a_track("One", 1), TRAIN, "r1"), (a_track("Two", 2), TRAIN, "r2")]

    text = copy.track_recommendation(
        "ar", rows, [(TRAIN, ELIGIBLE), (TRAIN, ELIGIBLE)], incomplete=False
    )

    assert text.count(f"- ترين تو هاير: {APPLY}") == 1
    assert text.count("- ترين تو هاير: حسب بياناتك") == 1


def test_the_incomplete_note_comes_after_the_tracks():
    rows = [(a_track("One", 1), TRAIN, "r1")]

    ar = copy.track_recommendation("ar", rows, [(TRAIN, ELIGIBLE)], incomplete=True).splitlines()
    en = copy.track_recommendation("en", rows, [(TRAIN, ELIGIBLE)], incomplete=True).splitlines()

    assert ar[2:4] == [
        "",
        "ملحوظة: الترشيح ده مبني على بيانات ناقصة، فراجع الشروط في صفحة كل تراك.",
    ]
    assert en[2:4] == [
        "",
        (
            "Note: this suggestion rests on incomplete details, so check the conditions on each "
            "track's page."
        ),
    ]
    plain = copy.track_recommendation("ar", rows, [(TRAIN, ELIGIBLE)], incomplete=False)
    assert "ناقصة" not in plain


def test_the_conditions_line_lists_what_to_check():
    assert copy.conditions_line("ar", TRAIN, ELIGIBLE).startswith("ترين تو هاير: حسب بياناتك")
    unknown = Eligibility(status="unknown", missing=["qualification", "age", "field_of_study"])
    assert copy.conditions_line("ar", TRAIN, unknown) == (
        "ترين تو هاير: محتاج تتأكد من: حالتك الدراسية (طالب أو خريج)، السن، مجال الدراسة"
    )
    assert copy.conditions_line("en", TRAIN, unknown) == (
        "Train To Hire: You need to check: qualification, age, field of study"
    )


def test_the_conditions_never_say_the_banned_words():
    unknown = Eligibility(status="unknown", missing=["qualification"])

    for lang in ("ar", "en"):
        text = copy.track_recommendation(
            lang, [(a_track("One", 1), TRAIN, "r")], [(TRAIN, unknown)], incomplete=True
        )
        for word in ("مؤهل", "تحليلنا", "eligible", "qualify", "accepted"):
            assert word not in text


def test_the_fixed_reason_names_the_matching_words_or_the_program():
    assert copy.fallback_reason("ar", []) == "من التراكات المنشورة للبرنامج ده"
    assert copy.fallback_reason("en", []) == "One of the tracks published for this program"
    # with no track to read the spelling from, the words are written as they are
    assert copy.fallback_reason("en", ["python"]) == "Fits your interest in python"


def test_no_track_candidates_is_one_line():
    assert copy.no_track_candidates("ar") == (
        "مفيش تراكات مفتوحة تناسب بياناتك دلوقتي في المصادر الرسمية، دي البرامج المتاحة:"
    )
    assert copy.no_track_candidates("en") == (
        "No open track matches your details right now in NTI's official sources; "
        "these are the open programs:"
    )


# --- R3-C: the reason names the matched words as the track writes them ---------------------------


def test_the_reason_writes_the_matched_words_as_the_track_names_them():
    track = a_track("Agentic AI Developer with Python", 1)  # categories: ["AI and Data"]

    assert copy.fallback_reason("en", ["ai", "python"], track) == (
        "Fits your interest in AI and Python"
    )
    assert copy.fallback_reason("ar", ["ai", "python"], track) == (
        "بيتماشى مع اهتمامك بـ AI و Python"
    )
    # the casing comes from the track's name, not from the visitor's words or the lowercase match
    assert copy.fallback_reason("en", ["agentic"], track) == "Fits your interest in Agentic"


def test_the_reason_joins_three_words_with_the_languages_and():
    track = a_track("AI and Python for Cloud", 1)

    assert copy.fallback_reason("en", ["ai", "python", "cloud"], track) == (
        "Fits your interest in AI, Python and Cloud"
    )
    assert copy.fallback_reason("ar", ["ai", "python", "cloud"], track) == (
        "بيتماشى مع اهتمامك بـ AI، Python و Cloud"
    )


def test_the_reason_reads_the_spelling_from_the_categories_too():
    track = a_track("Cloud DevOps", 1)  # the category "AI and Data" holds the matched words

    assert copy.fallback_reason("en", ["ai", "data"], track) == "Fits your interest in AI and Data"


def test_the_ai_keyword_that_the_track_writes_in_other_words_has_a_fixed_label():
    track = a_track("Machine Learning Basics", 1)
    track = track.model_copy(update={"categories": ["Data"]})

    assert copy.fallback_reason("en", ["ai"], track) == "Fits your interest in AI"
    assert copy.fallback_reason("ar", ["ai"], track) == "بيتماشى مع اهتمامك بـ الذكاء الاصطناعي"


def test_the_reason_without_matched_words_is_unchanged():
    track = a_track("Cloud DevOps", 1)

    assert copy.fallback_reason("en", [], track) == "One of the tracks published for this program"


# --- R3-A: the code replies use the Markdown the widget renders -----------------------------------

CLOSED_TEXT = "(Registration closed for this track)"


def test_the_track_list_has_a_link_per_track_and_bold_program_headers_in_both_languages():
    first, second = a_track("Agentic AI Developer", 101), a_track("Cloud DevOps", 102, "other")
    groups = [(TRAIN, [first]), (OTHER, [second])]

    ar = copy.track_list("ar", groups, keyword=None, total=2, more_pages=[])
    en = copy.track_list("en", groups, keyword="ai", total=2, more_pages=[])

    assert ar.splitlines() == [
        "التراكات المنشورة في صفحات المعهد الرسمية:",
        "",
        "**ترين تو هاير**:",
        "- [Agentic AI Developer](https://www.nti.sci.eg/dey/pages/modules/101.html) — AI and Data",
        "",
        "**برنامج تاني**:",
        "- [Cloud DevOps](https://www.nti.sci.eg/dey/pages/modules/102.html) — AI and Data",
    ]
    assert en.splitlines() == [
        "Tracks related to AI on NTI's official pages:",
        "",
        "**Train To Hire**:",
        "- [Agentic AI Developer](https://www.nti.sci.eg/dey/pages/modules/101.html) — AI and Data",
        "",
        "**Other**:",
        "- [Cloud DevOps](https://www.nti.sci.eg/dey/pages/modules/102.html) — AI and Data",
    ]
    for track in (first, second):  # every address is still in the text, inside its link
        assert f"]({track.url})" in ar and f"]({track.url})" in en


def test_a_closed_track_keeps_the_pages_words_and_the_day_after_its_link():
    closed = a_track("Closed One", 5).model_copy(
        update={"registration": "closed", "registration_text": CLOSED_TEXT}
    )

    line = copy.track_list("en", [(TRAIN, [closed])], keyword=None, total=1, more_pages=[])

    assert line.splitlines()[-1] == (
        "- [Closed One](https://www.nti.sci.eg/dey/pages/modules/5.html) — AI and Data"
        " — Registration closed for this track, as seen on 2026-12-01"
    )


def test_the_more_line_links_each_program_page_by_its_name():
    pages = [
        ("Train To Hire", "https://www.nti.sci.eg/dey/train.html"),
        ("Other", "https://www.nti.sci.eg/o.html"),
    ]

    en = copy.track_list(
        "en", [(TRAIN, [a_track("One", 1)])], keyword=None, total=9, more_pages=pages
    )
    ar = copy.track_list(
        "ar",
        [(TRAIN, [a_track("One", 1)])],
        keyword=None,
        total=9,
        more_pages=[("ترين تو هاير", pages[0][1]), ("برنامج تاني", pages[1][1])],
    )

    assert en.splitlines()[-1] == (
        "9 tracks match and the first 1 are listed. The full list is on: "
        "[Train To Hire](https://www.nti.sci.eg/dey/train.html), "
        "[Other](https://www.nti.sci.eg/o.html)"
    )
    assert ar.splitlines()[-1] == (
        "في 9 تراك مطابقين وعرضت أول 1. القايمة الكاملة في: "
        "[ترين تو هاير](https://www.nti.sci.eg/dey/train.html)، "
        "[برنامج تاني](https://www.nti.sci.eg/o.html)"
    )


def test_a_track_name_with_square_brackets_still_makes_a_link_the_widget_can_read():
    # the widget reads a label up to the first "]": the brackets of the name become parentheses
    track = a_track("VMware vSphere 8: Install, Configure, Manage [ICM]", 2441)

    line = copy.track_list("en", [(TRAIN, [track])], keyword=None, total=1, more_pages=[])

    assert line.splitlines()[-1].startswith(
        "- [VMware vSphere 8: Install, Configure, Manage (ICM)]"
        "(https://www.nti.sci.eg/dey/pages/modules/2441.html)"
    )


def test_the_hubs_tracks_without_an_address_are_links_too():
    hub = Location(
        id="assiut",
        kind="creativa_hub",
        names=["Assiut", "أسيوط"],
        source_urls=[URL],
        approved=True,
        needs_review=False,
    )
    text = copy.place_without_address("en", hub, [a_track("One", 1)], ["Unlisted Name"], URL)

    assert "- [One](https://www.nti.sci.eg/dey/pages/modules/1.html) — AI and Data" in text
    assert "- Unlisted Name" in text


def test_the_place_reply_ends_with_a_linked_source_line_in_both_languages():
    hq = Location(
        id="smart-village",
        kind="headquarters",
        names=["Smart Village", "القرية الذكية"],
        address="Km 28 Cairo-Alex Desert Road",
        phones=["0235351111"],
        source_urls=[URL],
        approved=True,
        needs_review=False,
    )

    ar = copy.place_address("ar", hq, URL).splitlines()
    en = copy.place_address("en", hq, URL).splitlines()

    assert ar[-1] == f"المصدر: [صفحة تواصل معنا]({URL})"
    assert en[-1] == f"Source: [NTI Contact Us]({URL})"
    assert ar[-2] == "" and en[-2] == ""


# --- CV1: friendly chat replies, an off-topic reply, and a refusal that guides ------------------------

HR_URL = "https://www.nti.sci.eg/dey/hireready.html"
CHAT_KINDS = ("greeting", "how_are_you", "name", "about", "thanks", "bye", "other")
EXAMPLE_QUOTES = ("«", "“", "“")


def has_example(text: str) -> bool:
    return any(quote in text for quote in EXAMPLE_QUOTES)


def test_chat_reply_has_an_example_question_except_thanks_and_bye():
    for lang in ("ar", "en"):
        for kind in ("greeting", "how_are_you", "name", "about", "other"):
            for variant in (0, 1):
                assert has_example(copy.chat_reply(kind, lang, variant)), (kind, lang, variant)
        for kind in ("thanks", "bye"):
            for variant in (0, 1):
                assert not has_example(copy.chat_reply(kind, lang, variant)), (kind, lang, variant)


def test_greeting_thanks_and_about_keep_the_agreed_texts():
    for lang in ("ar", "en"):
        for variant in (0, 1, 7):
            assert copy.chat_reply("greeting", lang, variant) == copy.welcome(lang)
            assert copy.chat_reply("about", lang, variant) == copy.about(lang)
            assert copy.chat_reply("thanks", lang, variant) == copy.thanks(lang)


def test_the_new_kinds_have_two_different_variants_in_both_languages():
    for lang in ("ar", "en"):
        for kind in ("how_are_you", "name", "bye", "other"):
            first, second = copy.chat_reply(kind, lang, 0), copy.chat_reply(kind, lang, 1)
            assert first != second and first.strip() and second.strip()
            assert copy.chat_reply(kind, lang, 2) == first  # the variant is taken modulo 2
            assert copy.chat_reply(kind, lang, 3) == second


def test_chat_replies_are_in_the_language_asked_and_never_a_refusal():
    arabic = re.compile("[؀-ۿ]")
    for kind in CHAT_KINDS:
        for variant in (0, 1):
            ar, en = copy.chat_reply(kind, "ar", variant), copy.chat_reply(kind, "en", variant)
            assert arabic.search(ar) and not arabic.search(en.replace("NTI", ""))
            for text in (ar, en):
                assert "http" not in text  # a chat reply links nothing and cites nothing


def test_the_name_reply_says_who_the_bot_is_without_inventing_a_person():
    for lang in ("ar", "en"):
        for variant in (0, 1):
            text = copy.chat_reply("name", lang, variant)
            assert ("NTI" in text) or ("المعهد" in text)


def test_the_example_in_a_chat_reply_is_a_question_the_bot_can_answer():
    # every example is one of the questions the welcome and about texts already suggest
    allowed = (
        "هاير ريدي",
        "HireReady",
        "رشحلي تراك",
        "recommend a track",
        "بتعمل إيه",
        "what can you do",
    )
    for kind in ("how_are_you", "name", "other"):
        for lang in ("ar", "en"):
            for variant in (0, 1):
                text = copy.chat_reply(kind, lang, variant)
                assert any(phrase in text for phrase in allowed), text


def test_off_topic_says_what_the_bot_covers_and_gives_an_example_but_no_contact_link():
    for lang in ("ar", "en"):
        text = copy.off_topic(lang)
        assert has_example(text) and "http" not in text and "contact_us" not in text
    assert "NTI" in copy.off_topic("en") and "المعهد" in copy.off_topic("ar")


def test_off_topic_declines_and_says_what_the_bot_does_cover():
    assert "outside" in copy.off_topic("en").lower()
    assert "برامج" in copy.off_topic("ar")


def test_not_found_links_nearest_and_contact():
    text = copy.not_found("ar", URL, Citation(title="HireReady", url=HR_URL))
    assert HR_URL in text and URL in text


def test_not_found_names_the_nearest_page_as_a_markdown_link_in_both_languages():
    for lang in ("ar", "en"):
        text = copy.not_found(lang, URL, Citation(title="HireReady [DEY]", url=HR_URL))
        assert f"({HR_URL})" in text and "[HireReady (DEY)](" in text  # brackets cannot break it
        assert f"({URL})" in text or URL in text


def test_not_found_without_nearest_has_contact_only():
    for lang in ("ar", "en"):
        text = copy.not_found(lang, URL, None)
        assert URL in text and "nti.sci.eg/dey" not in text


def test_not_found_says_it_is_not_on_the_pages_and_is_not_the_old_refusal():
    old_ar = "لم أجد إجابة لهذا السؤال في المصادر الرسمية للمعهد"
    old_en = "I couldn't find this in NTI's official sources."
    assert old_ar not in copy.not_found("ar", URL, None)
    assert old_en not in copy.not_found("en", URL, None)
    assert "NTI's pages" in copy.not_found("en", URL, None)
    assert "صفحات المعهد" in copy.not_found("ar", URL, None)


def test_partial_line_names_what_the_page_does_not_say_and_links_contact():
    ar = copy.partial_line("ar", "موقف التجنيد", URL)
    en = copy.partial_line("en", "military service", URL)
    assert "موقف التجنيد" in ar and URL in ar
    assert "military service" in en and URL in en
    assert "the page" in en.lower() and "الصفحة" in ar


def test_what_about_asks_what_the_visitor_wants_to_know_of_the_program_in_both_languages():
    ar = copy.what_about("ar", "هاير ريدي")
    en = copy.what_about("en", "HireReady")

    assert ar == "عايز تعرف إيه عن هاير ريدي؟ مثلًا الشروط أو المواعيد أو طريقة التقديم."
    assert en == (
        "What would you like to know about HireReady? For example the conditions, the dates or how to apply."
    )
    for text in (ar, en):
        assert "http" not in text and not any(ch.isdigit() for ch in text)
