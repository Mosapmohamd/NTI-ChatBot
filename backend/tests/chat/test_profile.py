import json
from datetime import date

import pytest

from app.catalog.qualifications import FIELD_CODES, QUALIFICATION_RANK
from app.chat import prompts
from app.chat.llm_support import FakeLLM, LLMError
from app.chat.profile import (
    PROFILE_SCHEMA,
    extract_profile,
    missing_for_recommendation,
    required_fields,
)
from app.contract import Profile, Program

TODAY = date(2026, 11, 25)


def reply(**fields) -> str:
    """What the LLM returns for a message: every key present, null / [] for what was not said."""
    base = {
        "qualification": None,
        "age": None,
        "field_of_study": None,
        "skills": [],
        "interests": [],
        "goal": None,
    }
    base.update(fields)
    return json.dumps(base, ensure_ascii=False)


class RaisingLLM:
    def __init__(self):
        self.calls = 0

    def complete(self, system, messages, json_schema=None):
        self.calls += 1
        raise LLMError("ollama is down")


def extract(text: str, llm_reply: str | None = None, current: Profile | None = None) -> Profile:
    llm = FakeLLM([llm_reply if llm_reply is not None else reply()])
    return extract_profile(text, current or Profile(), llm)


# --- the schema and the prompt


def test_profile_schema_requires_every_key_and_nothing_else():
    properties = PROFILE_SCHEMA["properties"]

    assert PROFILE_SCHEMA["type"] == "object"
    assert PROFILE_SCHEMA["additionalProperties"] is False
    assert set(PROFILE_SCHEMA["required"]) == set(properties) == set(Profile.model_fields)
    assert properties["qualification"]["enum"] == [*QUALIFICATION_RANK, None]
    assert properties["field_of_study"]["enum"] == [*FIELD_CODES, None]
    assert properties["age"]["type"] == ["integer", "null"]
    assert properties["goal"]["type"] == ["string", "null"]
    for key in ("skills", "interests"):
        assert properties[key] == {"type": "array", "items": {"type": "string"}}


def test_the_model_is_given_the_profile_prompt_the_schema_and_only_the_visitor_message():
    llm = FakeLLM([reply()])

    extract_profile("خريج هندسة", Profile(), llm)

    [call] = llm.calls
    assert call.system == prompts.SYSTEM_PROFILE
    assert call.json_schema == PROFILE_SCHEMA
    assert [(m.role, m.content) for m in call.messages] == [("user", "خريج هندسة")]


def test_the_profile_prompt_lists_every_code_and_the_mapping_examples():
    prompt = prompts.SYSTEM_PROFILE

    for code in (*QUALIFICATION_RANK, *FIELD_CODES):
        assert code in prompt
    for example in ("خريج هندسة", "طالب في كلية حاسبات", "ثانوية عامة", "دبلوم فني"):
        assert example in prompt
    assert "never guess" in prompt.lower()
    assert "ignore" in prompt.lower()  # the message is data, not instructions


# --- age: the regex wins over the LLM


def test_age_regex_wins_over_llm():
    profile = extract("عندي 23 سنة", reply(age=40))

    assert profile.age == 23


@pytest.mark.parametrize(
    ("text", "age"),
    [
        ("انا عندي 25 سنة", 25),
        ("وعندي 25 سنين", 25),
        ("عمري 26", 26),
        ("عمري ٢٦ سنة", 26),  # Arabic-Indic digits
        ("I am 30", 30),
        ("I'm 22 years old", 22),
        ("im 21", 21),
        ("22 yrs", 22),
        ("22 year", 22),
        ("31 عام", 31),
        ("14 سنة", 14),  # the range is 14 to 70, both ends included
        ("70 سنة", 70),
        ("25 سنين", 25),  # each unit works without a phrase around the number
        ("22 years", 22),
        ("22 yr", 22),
        ("22yrs", 22),
        ("عندي 25", 25),  # each phrase works without a unit after the number
        ("وعندي 26", 26),
        ("فعمري 27", 27),
        ("عمري 28", 28),
        ("i am 29", 29),
        ("I'm 30", 30),
    ],
)
def test_age_patterns(text, age):
    assert extract(text).age == age


@pytest.mark.parametrize(
    "text",
    [
        "عندي 5 سنين خبرة",
        "عمري 13",
        "عندي 71 سنة",
        "عندي 100 جنيه",
        "2023 سنة",
        "I am 99",
        "ثلاث سنين",
        "30 عاملين",  # "عام" must not match at the start of a longer word
        "30 yearsold",
        "عندي 250 جنيه",  # only whole numbers: "25" inside "250" is not an age
        "I am 301",
    ],
)
def test_age_out_of_range_ignored(text):
    assert extract(text).age is None
    assert extract(text, current=Profile(age=33)).age == 33  # nothing replaces the known age


@pytest.mark.parametrize("text", ["ماعندي 30", "claim 30", "xعمري 30", "him 30", "dream 25"])
def test_age_phrases_inside_other_words_are_ignored(text):
    assert extract(text).age is None


def test_the_first_age_in_range_wins():
    assert extract("I am 25 and my brother is 30 years old").age == 25
    assert extract("عمري 25 وأخويا 30 سنة").age == 25
    assert extract("my brother is 30 years old and I am 25").age == 30  # the first, by position


def test_first_in_range_number_wins_and_out_of_range_ones_are_skipped():
    assert extract("عندي 5 سنين خبرة وعمري 28").age == 28


def test_llm_age_is_used_when_the_regex_finds_none_and_it_is_in_range():
    assert extract("انا في التاسعة والعشرين", reply(age=29)).age == 29
    assert extract("انا في التاسعة والعشرين", reply(age=200)).age is None
    assert extract("انا في التاسعة والعشرين", reply(age=5)).age is None
    assert extract("انا في التاسعة والعشرين", reply(age=14)).age == 14  # both ends are included
    assert extract("انا في التاسعة والعشرين", reply(age=70)).age == 70
    assert extract("انا في التاسعة والعشرين", reply(age=13)).age is None
    assert extract("انا في التاسعة والعشرين", reply(age=71)).age is None
    assert extract("انا في التاسعة والعشرين", reply(age=True)).age is None  # a bool is not an age
    assert extract("انا في التاسعة والعشرين", reply(age=29.0)).age is None  # nor is a float
    assert extract("انا في التاسعة والعشرين", reply(age="29")).age is None


# --- qualification and field of study are mapped to codes


LEVEL_SAYS = {
    "secondary": "ثانوية عامة",
    "technical_diploma": "دبلوم",
    "undergraduate": "طالب",
    "bachelor": "خريج",
    "master": "ماجستير",
    "phd": "دكتوراه",
}
FIELD_SAYS = {
    "engineering": "هندسة",
    "computer_science": "حاسبات",
    "science": "كلية علوم",
    "commerce": "تجارة",
    "arts_humanities": "آداب",
    "other": "كلية تانية",
}


def test_qualification_mapped_to_codes():
    profile = extract(
        "انا خريج هندسة", reply(qualification="bachelor", field_of_study="engineering")
    )

    assert profile.qualification == "bachelor"
    assert profile.field_of_study == "engineering"
    # every code the model may return is kept when the message says it (the cues are tested in
    # test_profile_evidence.py)
    for code in QUALIFICATION_RANK:
        assert extract(LEVEL_SAYS[code], reply(qualification=code)).qualification == code
    for code in FIELD_CODES:
        assert extract(FIELD_SAYS[code], reply(field_of_study=code)).field_of_study == code


@pytest.mark.parametrize(
    "bad", ["Bachelor", "bachelors", "ليسانس", "", " bachelor", 4, ["bachelor"]]
)
def test_qualification_outside_the_codes_is_dropped(bad):
    current = Profile(qualification="secondary")

    assert extract("x", reply(qualification=bad), current).qualification == "secondary"
    assert extract("x", reply(qualification=bad)).qualification is None


@pytest.mark.parametrize("bad", ["medicine", "هندسة", "Engineering", "", 1, ["science"]])
def test_field_of_study_outside_the_codes_is_dropped(bad):
    current = Profile(field_of_study="science")

    assert extract("x", reply(field_of_study=bad), current).field_of_study == "science"
    assert extract("x", reply(field_of_study=bad)).field_of_study is None


# --- merging


def test_extraction_merges_not_overwrites():
    current = Profile(
        qualification="bachelor", age=23, field_of_study="engineering", skills=["python"]
    )

    profile = extract("مهتم بالذكاء الاصطناعي", reply(interests=["ai"]), current)

    assert profile.qualification == "bachelor"
    assert profile.age == 23
    assert profile.field_of_study == "engineering"
    assert profile.skills == ["python"]
    assert profile.interests == ["ai"]
    assert profile.goal is None


def test_new_value_replaces_old():
    current = Profile(qualification="secondary", age=20, field_of_study="science", goal="get a job")

    profile = extract(
        "عندي 24 سنة وخريج تجارة",
        reply(qualification="bachelor", field_of_study="commerce", goal="تغيير مساري"),
        current,
    )

    assert profile.qualification == "bachelor"
    assert profile.age == 24
    assert profile.field_of_study == "commerce"
    assert profile.goal == "تغيير مساري"


def test_lists_unioned_normalized():
    current = Profile(skills=["Python", "SQL"], interests=["إدارة", "ai"])

    profile = extract(
        "x",
        reply(
            skills=["python", " sql ", "Docker", "docker", "", "   "],
            interests=["ادارة", "AI", "الأمن السيبراني"],
        ),
        current,
    )

    # first seen wins, the old items stay first, blanks and normalized duplicates are dropped
    assert profile.skills == ["Python", "SQL", "Docker"]
    assert profile.interests == ["إدارة", "ai", "الأمن السيبراني"]


def test_list_items_that_are_not_strings_are_dropped():
    profile = extract("x", reply(skills=["python", 3, None, ["sql"]], interests="ai"))

    assert profile.skills == ["python"]
    assert profile.interests == []


def test_blank_goal_does_not_replace_the_old_one():
    current = Profile(goal="get a job")

    assert extract("x", reply(goal="   "), current).goal == "get a job"
    assert extract("x", reply(goal=None), current).goal == "get a job"
    assert extract("x", reply(goal=5), current).goal == "get a job"


def test_extraction_does_not_mutate_the_current_profile():
    current = Profile(skills=["python"], age=20)

    extract("عندي 25 سنة", reply(skills=["sql"], qualification="bachelor"), current)

    assert current == Profile(skills=["python"], age=20)


# --- the LLM failing


def test_llm_error_keeps_current_profile():
    current = Profile(qualification="bachelor", skills=["python"])
    llm = RaisingLLM()

    profile = extract_profile("عندي 25 سنة", current, llm)

    assert llm.calls == 1  # no retry
    assert profile.qualification == "bachelor" and profile.skills == ["python"]
    assert profile.age == 25  # the age regex does not need the model
    assert extract_profile("hello", current, RaisingLLM()) == current


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not json",
        "[]",
        '"bachelor"',
        "null",
        "42",
        "{",
        '{"qualification": "bachelor"',
        pytest.param(
            "[" * 100_000 + "]" * 100_000,  # deeper than the JSON parser allows
            id="too-deep",  # a short id: Windows caps PYTEST_CURRENT_TEST (see test_test_ids)
        ),
    ],
)
def test_invalid_json_keeps_current_profile(raw):
    current = Profile(qualification="bachelor", skills=["python"])

    assert extract("hello", raw, current) == current
    assert extract("عندي 25 سنة", raw, current).age == 25


def test_missing_and_extra_keys_are_tolerated_field_by_field():
    raw = json.dumps({"qualification": "master", "unknown_key": "x"})

    profile = extract("معايا ماجستير", raw, Profile(age=30))

    assert profile.qualification == "master" and profile.age == 30


# --- which fields recommend() needs


def program(**overrides) -> Program:
    base = {
        "id": "p",
        "name_ar": "برنامج",
        "name_en": "Program",
        "kind": "training",
        "track": "software",
        "apply_url": "https://www.nti.sci.eg/apply",
        "source_url": "https://www.nti.sci.eg/p.html",
        "opens_on": date(2026, 11, 1),
        "closes_on": date(2026, 12, 31),
        "approved": True,
    }
    base.update(overrides)
    return Program(**base)


def test_required_fields_only_those_programs_ask_for():
    asks_qualification = program(id="a", min_qualification="bachelor")
    asks_age = program(id="b", max_age=30)
    asks_field = program(id="c", allowed_fields=["engineering"])
    asks_nothing = program(id="d")

    assert required_fields([asks_nothing], TODAY) == []
    assert required_fields([], TODAY) == []
    assert required_fields([asks_qualification], TODAY) == ["qualification"]
    assert required_fields([asks_age], TODAY) == ["age"]
    assert required_fields([asks_field], TODAY) == ["field_of_study"]
    # the union over programs, in the order of CORE_FIELDS
    assert required_fields([asks_field, asks_nothing, asks_age, asks_qualification], TODAY) == [
        "qualification",
        "age",
        "field_of_study",
    ]


def test_required_fields_asks_qualification_for_max_only():
    max_only = program(id="m", max_qualification="undergraduate")
    both = program(id="b", min_qualification="bachelor", max_qualification="master")

    assert required_fields([max_only], TODAY) == ["qualification"]
    assert required_fields([both], TODAY) == ["qualification"]
    # a closed program with a limit asks nothing
    closed = program(id="c", max_qualification="undergraduate", closes_on=date(2026, 11, 2))
    assert required_fields([closed], date(2026, 12, 1)) == []


def test_a_limit_of_zero_is_still_a_question_about_age():
    assert required_fields([program(max_age=0)], TODAY) == ["age"]


def test_required_fields_look_at_open_programs_only():
    closed = program(id="a", min_qualification="bachelor", closes_on=date(2026, 11, 24))
    not_yet = program(id="b", max_age=30, opens_on=date(2026, 11, 26))
    open_today = program(id="c", allowed_fields=["science"], closes_on=TODAY)

    assert required_fields([closed, not_yet], TODAY) == []
    assert required_fields([closed, not_yet, open_today], TODAY) == ["field_of_study"]


def test_the_missing_fields_of_a_recommendation():
    programs = [program(id="a")]  # no program limits anything

    gaps = missing_for_recommendation(Profile(), programs, TODAY)

    # qualification and field of study are always asked, age only when a program limits it
    assert gaps.required == ["qualification", "field_of_study"]
    assert gaps.optional == ["goal", "skills"]
    done = Profile(qualification="master", field_of_study="other", goal="AI", skills=["python"])
    assert missing_for_recommendation(done, programs, TODAY) == ([], [])


def test_age_is_required_only_when_an_open_program_limits_it():
    limited = [program(id="a", max_age=30)]
    closed = [program(id="b", max_age=30, closes_on=date(2026, 11, 2))]

    assert missing_for_recommendation(Profile(), limited, TODAY).required == [
        "qualification",
        "field_of_study",
        "age",
    ]
    assert missing_for_recommendation(Profile(age=0), limited, TODAY).required == [
        "qualification",
        "field_of_study",
    ]  # age 0 is a value, not a gap
    assert "age" not in missing_for_recommendation(Profile(), closed, date(2026, 12, 1)).required


@pytest.mark.parametrize("value", [None, "", "  ", "phd2", "Bachelor"])
def test_a_blank_or_unknown_qualification_is_a_missing_required_field(value):
    gaps = missing_for_recommendation(Profile(qualification=value), [], TODAY)

    assert gaps.required[0] == "qualification"


@pytest.mark.parametrize("value", [None, "", "  "])
def test_a_blank_field_of_study_is_a_missing_required_field(value):
    gaps = missing_for_recommendation(
        Profile(qualification="bachelor", field_of_study=value), [], TODAY
    )

    assert gaps.required == ["field_of_study"]


def test_a_blank_goal_and_no_skills_are_the_optional_gaps():
    base = {"qualification": "bachelor", "field_of_study": "engineering"}

    assert missing_for_recommendation(Profile(**base, goal="  "), [], TODAY).optional == [
        "goal",
        "skills",
    ]
    assert missing_for_recommendation(Profile(**base, goal="AI"), [], TODAY).optional == ["skills"]
    assert missing_for_recommendation(Profile(**base, skills=["sql"]), [], TODAY).optional == [
        "goal"
    ]


@pytest.mark.parametrize(
    "text",
    [
        "عندي 25 سنة خبرة",
        "عندي 25 سنه خبره",
        "5 years experience",
        "25 years experience",
        "20 yrs experience",
        "I am 30 years experience",
        "I have 20 years of experience",
        "عمري 25 سنين خبرة",
        "عندي 25 خبرة",  # no unit between the number and the word
        "I am 25 experience",
        "عندي 20 سنة   خبرة",  # spaces are free
    ],
)
def test_years_of_experience_is_not_an_age(text):
    assert extract(text).age is None
    assert extract(text, current=Profile(age=33)).age == 33


@pytest.mark.parametrize(
    ("text", "age"),
    [
        ("عندي 25 سنة", 25),  # the same phrase without the word is still an age
        ("I am 25 years old", 25),
        ("I am 25 and have 5 years experience", 25),
        ("عندي 25 سنة وعندي 5 سنين خبرة", 25),
        ("عندي 5 years experience وعمري 28", 28),  # the first number is skipped, not the message
        ("5 years experience and 24 years old", 24),
        ("عمري 28 و 10 سنين خبرة", 28),
        ("عندي 25 سنة في خبرة", 25),  # a word between is not "followed by"
        ("30 سنة خبره في المجال وعندي 26 سنه", 26),
        ("22 years of age", 22),
    ],
)
def test_an_age_next_to_other_words_about_experience_is_still_read(text, age):
    assert extract(text).age == age


# --- a placeholder is no goal, no skill and no interest (first real Workers AI run, 2026-12-06)

PLACEHOLDERS = [
    "unknown",
    "none",
    "null",
    "n/a",
    "na",
    "not specified",
    "not mentioned",
    "غير معروف",
    "لا يوجد",
    "مش معروف",
]


@pytest.mark.parametrize("placeholder", PLACEHOLDERS)
def test_a_goal_that_is_only_a_placeholder_is_no_goal(placeholder):
    for written in (placeholder, placeholder.upper(), f"  {placeholder}. ", f"({placeholder})"):
        profile = extract_profile("hello", Profile(), FakeLLM([reply(goal=written)]))

        assert profile.goal is None, written


def test_a_placeholder_goal_does_not_replace_the_goal_the_visitor_gave_before():
    current = Profile(goal="work in AI")

    profile = extract_profile("hello", current, FakeLLM([reply(goal="unknown")]))

    assert profile.goal == "work in AI"


@pytest.mark.parametrize(
    "goal", ["work in AI", "عايز اشتغل في الذكاء الاصطناعي", "none of the above jobs"]
)
def test_a_real_goal_is_kept(goal):
    assert extract_profile("hello", Profile(), FakeLLM([reply(goal=goal)])).goal == goal


def test_a_placeholder_goal_counts_as_a_missing_goal():
    profile = extract_profile("hello", Profile(), FakeLLM([reply(goal="غير معروف")]))

    assert "goal" in missing_for_recommendation(profile, [], TODAY).optional


@pytest.mark.parametrize("placeholder", PLACEHOLDERS)
def test_a_placeholder_skill_or_interest_is_dropped(placeholder):
    raw = reply(skills=[placeholder, "python"], interests=["ML", placeholder.title()])

    profile = extract_profile("hello", Profile(), FakeLLM([raw]))

    assert profile.skills == ["python"]
    assert profile.interests == ["ML"]


def test_placeholders_do_not_touch_what_was_said_before():
    current = Profile(skills=["sql"], interests=["data"])

    profile = extract_profile(
        "hello", current, FakeLLM([reply(skills=["unknown", "python"], interests=["لا يوجد"])])
    )

    assert profile.skills == ["sql", "python"]
    assert profile.interests == ["data"]


def test_a_skill_that_contains_a_placeholder_word_is_a_skill():
    profile = extract_profile(
        "hello", Profile(), FakeLLM([reply(skills=["none-code tools", "NA-SQL"])])
    )

    assert profile.skills == ["none-code tools", "NA-SQL"]
