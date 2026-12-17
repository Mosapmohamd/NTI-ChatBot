"""scrub(): email addresses become [email], phone numbers become [phone], other numbers stay.

The comment is the visitor's own text: this runs before anything is stored."""

import pytest

from app.privacy.scrub import scrub, scrub_trace, scrub_value

# --- email addresses ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("write to ahmed.ali@gmail.com please", "write to [email] please"),
        ("ابعتلي على ahmed_99@yahoo.com شكرا", "ابعتلي على [email] شكرا"),
        ("mail: A.B+nti@Example.CO.UK.", "mail: [email]."),
        ("first@a.com and second@b.org", "[email] and [email]"),
        ("(me@nti.sci.eg)", "([email])"),
        ("ايميلي:mosap@gmail.com", "ايميلي:[email]"),
    ],
)
def test_email_addresses_become_email(text, expected):
    assert scrub(text) == expected


@pytest.mark.parametrize("text", ["see @mosap on the page", "a@b", "user @ example", "5 @ 3 pm"])
def test_things_that_are_not_email_addresses_stay(text):
    assert scrub(text) == text


# --- Egyptian mobile numbers --------------------------------------------------------------------


@pytest.mark.parametrize(
    "number",
    [
        "01001234567",
        "01112345678",
        "01234567890",
        "01512345678",
        "+201001234567",
        "00201001234567",
        "+20 100 123 4567",
        "0020 100 123 4567",
        "+20 0100 123 4567",
        "0100 123 4567",
        "010-0123-4567",
        "010.0123.4567",
        "010 0123 4567",
        "+20-100-123-4567",
    ],
)
def test_egyptian_mobile_numbers_become_phone_in_english(number):
    assert scrub(f"call me on {number} tomorrow") == "call me on [phone] tomorrow"


@pytest.mark.parametrize(
    "number",
    [
        "٠١٠٠١٢٣٤٥٦٧",
        "٠١١١٢٣٤٥٦٧٨",
        "+٢٠١٠٠١٢٣٤٥٦٧",
        "+٢٠ ١٠٠ ١٢٣ ٤٥٦٧",
        "٠٠٢٠ ١٠٠ ١٢٣ ٤٥٦٧",
        "٠١٠٠ ١٢٣ ٤٥٦٧",
        "٠١٠-٠١٢٣-٤٥٦٧",
        "۰۱۰۰۱۲۳۴۵۶۷",
        "01001234567",
        "٠١٠٠123٤٥٦٧",
    ],
)
def test_egyptian_mobile_numbers_become_phone_in_arabic(number):
    assert scrub(f"رقمي {number} واتساب") == "رقمي [phone] واتساب"


def test_a_number_written_right_after_arabic_letters_is_found():
    assert scrub("واتس01001234567") == "واتس[phone]"


def test_a_number_at_the_start_and_the_end_of_the_text():
    assert scrub("01001234567") == "[phone]"
    assert scrub("01001234567 ثم 01112345678") == "[phone] ثم [phone]"


# --- landlines with an area code ----------------------------------------------------------------


@pytest.mark.parametrize(
    "number",
    [
        "02 2345 6789",
        "(02) 2345 6789",
        "(02) 23456789",
        "0223456789",
        "02-23456789",
        "03-4567890",
        "034567890",
        "040 3123456",
        "+20 2 2345 6789",
        "+20 3 456 7890",
        "+20 (2) 2345 6789",
        "0020 2 2345 6789",
    ],
)
def test_landlines_with_an_area_code_become_phone_in_english(number):
    assert scrub(f"office: {number}.") == "office: [phone]."


@pytest.mark.parametrize(
    "number",
    ["٠٢ ٢٣٤٥ ٦٧٨٩", "(٠٢) ٢٣٤٥٦٧٨٩", "٠٢٢٣٤٥٦٧٨٩", "٠٣-٤٥٦٧٨٩٠", "+٢٠ ٢ ٢٣٤٥ ٦٧٨٩"],
)
def test_landlines_with_an_area_code_become_phone_in_arabic(number):
    assert scrub(f"التليفون الارضي {number} للتواصل") == "التليفون الارضي [phone] للتواصل"


# --- international numbers ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "number",
    [
        "+44 20 7946 0958",
        "+44-20-7946-0958",
        "+44.20.7946.0958",
        "+1 (415) 555-2671",
        "1-800-555-0199",
        "555.123.4567",
        "555 123 4567",
        "+971 50 123 4567",
        "0044 20 7946 0958",
        "00971501234567",
        "+966 5 1234 5678",
        "123 4567",
        "123-4567",
    ],
)
def test_international_numbers_become_phone(number):
    assert scrub(f"my number is {number}, thanks") == "my number is [phone], thanks"


def test_international_numbers_in_arabic_digits_become_phone():
    assert scrub("رقمي +٩٧١ ٥٠ ١٢٣ ٤٥٦٧ شكرا") == "رقمي [phone] شكرا"
    assert scrub("رقمي ٥٥٥-١٢٣-٤٥٦٧ شكرا") == "رقمي [phone] شكرا"


def test_several_numbers_and_an_email_in_one_comment():
    text = "كلموني على 01001234567 او 02 2345 6789 او ahmed@gmail.com, or +44 20 7946 0958"

    assert scrub(text) == "كلموني على [phone] او [phone] او [email], or [phone]"


# --- numbers that stay --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "I applied in 2025",
        "the course takes 4 months",
        "it was 75% useful",
        "75 % useful",
        "track S015 was great",
        "tracks S015 and S016",
        "ID S015-2 and S017.1",
        "from 2024-2025",
        "from 2024 - 2025",
        "on 12/05/2026",
        "on 2026-12-05",
        "on 05-12-2026",
        "on 12.05.2026",
        "pi is 3.14159265",
        "it costs 1,000,000 pounds",
        "I am 23 and have 3 years of experience",
        "I scored 85% in 12 weeks",
        "rated 5 stars out of 5",
        "at 10:30",
        "room 12345",
        "order 1234567",
        "version 2.1.0",
        "ال 4 شهور كانوا حلوين",
        "كل ٤ شهور",
        "نسبة ٧٥٪ كويسة",
        "في سنة ٢٠٢٥",
        "من ٢٠٢٤-٢٠٢٥",
        "في ٠٥-١٢-٢٠٢٦",
        "كود المسار S015",
        "عمري ٢٣ سنة",
        "",
        "no digits at all",
    ],
)
def test_other_numbers_and_text_stay_exactly_as_they_are(text):
    assert scrub(text) == text


def test_a_number_written_next_to_a_date_or_a_year_keeps_the_date_and_the_year():
    assert scrub("2026-12-05 01001234567") == "2026-12-05 [phone]"
    assert scrub("01001234567 2026-12-05") == "[phone] 2026-12-05"
    assert scrub("+44 20 7946 0958 2025") == "[phone] 2025"
    assert scrub("2025 +44 20 7946 0958") == "2025 [phone]"
    assert scrub("2025 01001234567 4 months") == "2025 [phone] 4 months"


def test_scrubbing_twice_changes_nothing():
    text = "ahmed@gmail.com 01001234567 +44 20 7946 0958 2025 S015"

    once = scrub(text)

    assert once == "[email] [phone] [phone] 2025 S015"
    assert scrub(once) == once


def test_the_text_around_a_number_is_not_changed():
    text = "  line one\n01001234567\tline two، ثم نقطة.  "

    assert scrub(text) == "  line one\n[phone]\tline two، ثم نقطة.  "


# --- Egyptian national IDs (C0) -------------------------------------------------------------------

NATIONAL_ID = "29001010123456"  # 14 digits, the first is the century digit (2 = born 1900-1999)
NATIONAL_ID_3 = "30001010123456"  # 3 = born 2000-2099


@pytest.mark.parametrize("national_id", [NATIONAL_ID, NATIONAL_ID_3])
def test_a_national_id_becomes_national_id_in_english(national_id):
    assert scrub(f"my national id is {national_id}.") == "my national id is [national_id]."
    assert scrub(national_id) == "[national_id]"
    assert scrub(f"ID:{national_id}, thanks") == "ID:[national_id], thanks"


def test_a_national_id_becomes_national_id_in_arabic():
    assert scrub(f"رقمي القومي {NATIONAL_ID} يا فندم") == "رقمي القومي [national_id] يا فندم"
    assert scrub(f"الرقم القومي:{NATIONAL_ID_3}") == "الرقم القومي:[national_id]"
    assert scrub(f"رقمي{NATIONAL_ID}") == "رقمي[national_id]"  # glued to an Arabic word


@pytest.mark.parametrize(
    "written",
    [
        "٢٩٠٠١٠١٠١٢٣٤٥٦",  # Arabic-Indic digits
        "٣٠٠٠١٠١٠١٢٣٤٥٦",
        "۲۹۰۰۱۰۱۰۱۲۳۴۵۶",  # Persian digits
    ],
)
def test_a_national_id_in_arabic_indic_digits_becomes_national_id(written):
    assert scrub(f"رقمي القومي {written}") == "رقمي القومي [national_id]"
    assert scrub(f"my id {written}") == "my id [national_id]"


@pytest.mark.parametrize(
    "written",
    [
        "2 90 01 01 01234 56",
        "2-90-01-01-01234-56",
        "29001 01012 3456",
        "29001-01012-3456",
        "290 010 101 23456",
        "٢ ٩٠ ٠١ ٠١ ٠١٢٣٤ ٥٦",
        "٢٩٠٠١-٠١٠١٢-٣٤٥٦",
    ],
)
def test_a_national_id_written_in_groups_becomes_national_id(written):
    assert scrub(f"id {written} please") == "id [national_id] please"
    assert scrub(f"الرقم القومي {written}") == "الرقم القومي [national_id]"


@pytest.mark.parametrize(
    "written",
    [NATIONAL_ID, NATIONAL_ID_3, "2 90 01 01 01234 56", "29001-01012-3456", "٢٩٠٠١٠١٠١٢٣٤٥٦"],
)
def test_a_national_id_is_never_a_phone(written):
    out = scrub(f"the number is {written}")

    assert "[phone]" not in out and out == "the number is [national_id]"


def test_a_national_id_and_a_phone_and_an_email_in_one_message():
    text = f"I am {NATIONAL_ID}, call 01001234567 or write ali@gmail.com"

    assert scrub(text) == "I am [national_id], call [phone] or write [email]"
    arabic = "رقمي القومي ٢٩٠٠١٠١٠١٢٣٤٥٦ وتليفوني ٠١٠٠١٢٣٤٥٦٧"
    assert scrub(arabic) == "رقمي القومي [national_id] وتليفوني [phone]"


def test_a_national_id_next_to_a_date_keeps_the_date():
    assert scrub(f"2026-12-05 {NATIONAL_ID}") == "2026-12-05 [national_id]"
    assert scrub(f"{NATIONAL_ID} 2026-12-05") == "[national_id] 2026-12-05"


@pytest.mark.parametrize(
    "text",
    [
        "19001010123456",  # 14 digits, does not start with 2 or 3
        "49001010123456",
        "09001010123456",
        "رقم ١٩٠٠١٠١٠١٢٣٤٥٦",
        "2900101012345",  # 13 digits
        "290010101234567",  # 15 digits
        "in 2026 I applied",
        "2026",
        "75%",
        "75 % useful",
        "650 جنيه",
        "٦٥٠ جنيه",
        "الرسوم 650 جنيه شهريا",
        "track S015 and S016",
        "كود المسار S015",
        "from 2024-2025",
        "on 2026-12-05",
    ],
)
def test_numbers_that_are_not_national_ids_stay(text):
    assert scrub(text) == text


def test_scrubbing_a_national_id_twice_changes_nothing():
    once = scrub(f"id {NATIONAL_ID}")

    assert once == "id [national_id]" and scrub(once) == once


# --- scrub_value and scrub_trace -------------------------------------------------------------------


def test_scrub_value_scrubs_strings_inside_dicts_and_lists():
    value = {
        "question": f"id {NATIONAL_ID}",
        "chunks": [{"text": "mail ali@gmail.com"}, "call 01001234567", ["deep 01112345678"]],
        "pair": (f"{NATIONAL_ID}", "plain"),
    }

    assert scrub_value(value) == {
        "question": "id [national_id]",
        "chunks": [{"text": "mail [email]"}, "call [phone]", ["deep [phone]"]],
        "pair": ("[national_id]", "plain"),
    }


def test_scrub_value_leaves_keys_ids_numbers_and_booleans_alone():
    value = {
        "01001234567": "a key that looks like a phone number stays",
        "count": 29001010123456,  # an int is not text: left alone
        "ratio": 0.75,
        "refused": False,
        "missing": None,
        "list": [1, 2.5, True, None],
    }

    assert scrub_value(value) == value


def test_scrub_value_does_not_change_its_argument():
    value = {"a": [f"id {NATIONAL_ID}"]}

    scrub_value(value)

    assert value == {"a": [f"id {NATIONAL_ID}"]}


def test_scrub_trace_scrubs_the_message_and_the_text_of_every_span_only():
    trace = {
        "trace_id": "01001234567",  # ids are not text the visitor wrote
        "created_at": "2026-12-05T10:00:00+00:00",
        "kind": "chat",
        "session_hash": "h" * 64,
        "lang": "ar",
        "message": f"رقمي {NATIONAL_ID}",
        "refused": False,
        "total_ms": 12,
        "spans": [
            {
                "span_id": "01001234567",
                "parent_span_id": None,
                "name": "chat.request",
                "start_ms": 0.0,
                "end_ms": 3.5,
                "input": {"message": f"id {NATIONAL_ID}", "nested": {"phones": ["01001234567"]}},
                "output": {"answer": "write to ali@gmail.com", "n": 3},
                "status": "ok",
                "error": "failed for 01112345678",
            }
        ],
    }

    out = scrub_trace(trace)

    assert out["message"] == "رقمي [national_id]"
    (span,) = out["spans"]
    assert span["input"] == {"message": "id [national_id]", "nested": {"phones": ["[phone]"]}}
    assert span["output"] == {"answer": "write to [email]", "n": 3}
    assert span["error"] == "failed for [phone]"
    for key in ("trace_id", "created_at", "kind", "session_hash", "lang", "refused", "total_ms"):
        assert out[key] == trace[key]
    for key in ("span_id", "parent_span_id", "name", "start_ms", "end_ms", "status"):
        assert span[key] == trace["spans"][0][key]
    assert trace["message"] == f"رقمي {NATIONAL_ID}"  # the argument is not changed


def test_scrub_trace_keeps_a_span_without_output_or_error():
    trace = {
        "message": "hello",
        "spans": [{"name": "x", "input": {}, "output": None, "error": None}],
    }

    assert scrub_trace(trace) == trace

