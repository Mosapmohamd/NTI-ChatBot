import ast
import inspect
import itertools
from datetime import date, timedelta

import pytest

from app.catalog import rules
from app.catalog.rules import (
    CORE_FIELDS,
    evaluate_eligibility,
    is_open,
    list_available,
    prepare_application,
    recommend,
)
from app.contract import Profile, Program

TODAY = date(2026, 12, 1)
YESTERDAY = TODAY - timedelta(days=1)
TOMORROW = TODAY + timedelta(days=1)


def prog(id="p", **kwargs) -> Program:
    values = {
        "name_en": "Alpha Beta",
        "name_ar": "الفا بيتا",
        "kind": "program",
        "track": "general",
        "apply_url": f"https://www.nti.sci.eg/apply/{id}",
        "source_url": f"https://www.nti.sci.eg/{id}.html",
    }
    return Program(id=id, **{**values, **kwargs})


# A program that asks for all three core fields, and a profile that meets all of them.
STRICT = {"min_qualification": "bachelor", "max_age": 30, "allowed_fields": ["computer science"]}
GOOD = Profile(qualification="bachelor", age=25, field_of_study="Computer Science")


# --- eligibility ----------------------------------------------------------------------------


def test_core_fields():
    assert CORE_FIELDS == ["qualification", "age", "field_of_study"]


def test_eligible_when_all_met():
    result = evaluate_eligibility(GOOD, prog(**STRICT), TODAY)

    assert result.status == "eligible"
    assert result.met == ["qualification", "age", "field_of_study"]
    assert result.unmet == [] and result.missing == []


def test_low_qualification_not_eligible():
    profile = GOOD.model_copy(update={"qualification": "secondary"})

    result = evaluate_eligibility(profile, prog(**STRICT), TODAY)

    assert result.status == "not_eligible"
    assert result.unmet == ["qualification"]
    assert result.met == ["age", "field_of_study"] and result.missing == []


def test_over_age_not_eligible():
    profile = GOOD.model_copy(update={"age": 31})

    result = evaluate_eligibility(profile, prog(**STRICT), TODAY)

    assert result.status == "not_eligible" and result.unmet == ["age"]
    assert result.met == ["qualification", "field_of_study"]


def test_missing_age_gives_unknown():
    profile = GOOD.model_copy(update={"age": None})

    result = evaluate_eligibility(profile, prog(**STRICT), TODAY)

    assert result.status == "unknown"
    assert result.missing == ["age"] and result.unmet == []
    assert result.met == ["qualification", "field_of_study"]


def test_wrong_field_not_eligible():
    profile = GOOD.model_copy(update={"field_of_study": "law"})

    result = evaluate_eligibility(profile, prog(**STRICT), TODAY)

    assert result.status == "not_eligible" and result.unmet == ["field_of_study"]


def test_any_field_when_allowed_fields_empty():
    program = prog(min_qualification="bachelor", allowed_fields=[])

    for field in (None, "law", "anything at all"):
        result = evaluate_eligibility(
            Profile(qualification="bachelor", field_of_study=field), program, TODAY
        )
        assert result.status == "eligible"
        assert "field_of_study" not in result.met + result.unmet + result.missing


def test_missing_qualification_and_field_give_unknown():
    result = evaluate_eligibility(Profile(), prog(**STRICT), TODAY)

    assert result.status == "unknown"
    assert result.missing == ["qualification", "age", "field_of_study"]
    assert result.met == [] and result.unmet == []


def test_unmet_wins_over_missing():
    profile = Profile(qualification="secondary", age=None, field_of_study="computer science")

    result = evaluate_eligibility(profile, prog(**STRICT), TODAY)

    assert result.status == "not_eligible"
    assert (result.unmet, result.missing) == (["qualification"], ["age"])


def test_no_requirements_is_eligible_with_empty_lists():
    result = evaluate_eligibility(Profile(), prog(), TODAY)

    assert result.status == "eligible"
    assert (result.met, result.unmet, result.missing) == ([], [], [])


STATES = ("met", "unmet", "missing")
PROFILE_VALUE = {
    "qualification": {"met": "bachelor", "unmet": "secondary", "missing": None},
    "age": {"met": 25, "unmet": 40, "missing": None},
    "field_of_study": {"met": "computer science", "unmet": "law", "missing": None},
}


@pytest.mark.parametrize("states", list(itertools.product(STATES, repeat=3)))
def test_met_unmet_missing_order_and_unique(states):
    profile = Profile(**{f: PROFILE_VALUE[f][s] for f, s in zip(CORE_FIELDS, states, strict=True)})

    result = evaluate_eligibility(profile, prog(**STRICT), TODAY)

    for state, listed in (
        ("met", result.met),
        ("unmet", result.unmet),
        ("missing", result.missing),
    ):
        assert listed == [f for f, s in zip(CORE_FIELDS, states, strict=True) if s == state]
        assert len(listed) == len(set(listed))
    expected = (
        "not_eligible" if "unmet" in states else "unknown" if "missing" in states else "eligible"
    )
    assert result.status == expected


def test_qualification_equal_rank_is_met():
    program = prog(min_qualification="bachelor")

    assert evaluate_eligibility(Profile(qualification="bachelor"), program, TODAY).met == [
        "qualification"
    ]
    assert evaluate_eligibility(Profile(qualification="master"), program, TODAY).met == [
        "qualification"
    ]
    assert evaluate_eligibility(Profile(qualification="undergraduate"), program, TODAY).unmet == [
        "qualification"
    ]


def test_over_max_qualification_is_unmet():
    program = prog(max_qualification="undergraduate")

    for have in ("bachelor", "master", "phd"):
        result = evaluate_eligibility(Profile(qualification=have), program, TODAY)

        assert result.status == "not_eligible" and result.unmet == ["qualification"], have
        assert result.met == [] and result.missing == []


def test_at_max_qualification_is_met():
    program = prog(max_qualification="undergraduate")

    # the limit itself and everything below it, when the program has no minimum
    for have in ("undergraduate", "technical_diploma", "secondary"):
        assert evaluate_eligibility(Profile(qualification=have), program, TODAY).met == [
            "qualification"
        ], have


@pytest.mark.parametrize("value", [None, "", "  ", "wizard", "Bachelor"])
def test_max_only_unknown_qualification_is_missing(value):
    result = evaluate_eligibility(
        Profile(qualification=value), prog(max_qualification="undergraduate"), TODAY
    )

    # a program with only an upper limit still needs the answer; it is never guessed at
    assert result.status == "unknown" and result.missing == ["qualification"]
    assert result.met == [] and result.unmet == []


def test_min_and_max_both_apply():
    program = prog(min_qualification="bachelor", max_qualification="master")

    def state(have):
        result = evaluate_eligibility(Profile(qualification=have), program, TODAY)
        return "met" if result.met else "unmet" if result.unmet else "missing"

    assert state("undergraduate") == "unmet"  # under the minimum
    assert state("bachelor") == "met"  # the minimum
    assert state("master") == "met"  # the maximum
    assert state("phd") == "unmet"  # over the maximum
    assert state(None) == "missing"


def test_no_limit_at_all_asks_nothing_about_qualification():
    result = evaluate_eligibility(Profile(qualification="phd"), prog(), TODAY)

    assert result.status == "eligible"
    assert "qualification" not in result.met + result.unmet + result.missing


def test_age_equal_to_max_is_met():
    program = prog(max_age=30)

    assert evaluate_eligibility(Profile(age=30), program, TODAY).met == ["age"]
    assert evaluate_eligibility(Profile(age=29), program, TODAY).met == ["age"]
    assert evaluate_eligibility(Profile(age=31), program, TODAY).unmet == ["age"]


@pytest.mark.parametrize("value", ["wizard", "Bachelor", "", "  "])
def test_unknown_qualification_value_is_missing(value):
    result = evaluate_eligibility(
        Profile(qualification=value), prog(min_qualification="bachelor"), TODAY
    )

    # a value that is not a QUALIFICATION_RANK key is never guessed at
    assert result.status == "unknown" and result.missing == ["qualification"]
    assert result.met == [] and result.unmet == []


def test_field_comparison_is_normalized():
    program = prog(allowed_fields=["Computer Science", "هندسة"])

    def status(field):
        return evaluate_eligibility(Profile(field_of_study=field), program, TODAY)

    assert status("  computer   SCIENCE ").met == ["field_of_study"]
    assert status("COMPUTER-SCIENCE").met == ["field_of_study"]
    assert status("هندسه").met == ["field_of_study"]  # ta marbuta / ha spelling
    assert status("computer").unmet == ["field_of_study"]  # whole value, not a part of it
    assert status("computer science and law").unmet == ["field_of_study"]
    assert status("").missing == ["field_of_study"]  # blank is no answer
    assert status("   ").missing == ["field_of_study"]


def test_skills_and_conditions_never_change_status():
    program = prog(
        required_skills=["python", "sql"], conditions=["Live in Cairo", "Bring a laptop"]
    )

    result = evaluate_eligibility(Profile(skills=[]), program, TODAY)

    assert result.status == "eligible" and (result.met, result.unmet, result.missing) == (
        [],
        [],
        [],
    )


# --- is_open --------------------------------------------------------------------------------


def test_is_open_without_dates():
    assert is_open(prog(), TODAY) is True


def test_opens_today_is_open():
    assert is_open(prog(opens_on=TODAY), TODAY) is True
    assert is_open(prog(opens_on=TODAY, closes_on=TOMORROW), TODAY) is True


def test_closes_today_is_open():
    assert is_open(prog(closes_on=TODAY), TODAY) is True
    assert is_open(prog(opens_on=YESTERDAY, closes_on=TODAY), TODAY) is True


def test_not_yet_open_is_closed():
    assert is_open(prog(opens_on=TOMORROW), TODAY) is False
    assert is_open(prog(opens_on=TOMORROW, closes_on=TOMORROW + timedelta(days=9)), TODAY) is False


def test_past_closing_date_is_closed():
    assert is_open(prog(closes_on=YESTERDAY), TODAY) is False
    assert (
        is_open(prog(opens_on=YESTERDAY - timedelta(days=9), closes_on=YESTERDAY), TODAY) is False
    )


def test_registration_open_false_is_closed():
    # the page says "Registration closed": closed whatever the dates say, with or without dates
    assert is_open(prog(registration_open=False), TODAY) is False
    assert (
        is_open(prog(registration_open=False, opens_on=YESTERDAY, closes_on=TOMORROW), TODAY)
        is False
    )
    assert is_open(prog(registration_open=False, opens_on=TODAY, closes_on=TODAY), TODAY) is False
    # and so it is neither recommended nor listed
    programs = [prog("shut", registration_open=False), prog("open")]
    assert [r.program_id for r in recommend(GOOD, programs, TODAY)] == ["open"]
    assert [p.id for p in list_available(programs, None, TODAY)] == ["open"]


def test_registration_open_none_uses_dates():
    # None (the page says nothing) and True change nothing: the dates decide, as before the field
    for flag in (None, True):
        assert is_open(prog(registration_open=flag), TODAY) is True
        assert is_open(prog(registration_open=flag, opens_on=TODAY, closes_on=TODAY), TODAY) is True
        assert is_open(prog(registration_open=flag, closes_on=YESTERDAY), TODAY) is False
        assert is_open(prog(registration_open=flag, opens_on=TOMORROW), TODAY) is False
    assert prog().registration_open is None


# --- recommend ------------------------------------------------------------------------------


def test_closed_program_not_recommended():
    programs = [prog("closed", closes_on=YESTERDAY), prog("open")]

    assert [r.program_id for r in recommend(GOOD, programs, TODAY)] == ["open"]


def test_not_yet_open_program_not_recommended():
    programs = [prog("future", opens_on=TOMORROW), prog("open")]

    assert [r.program_id for r in recommend(GOOD, programs, TODAY)] == ["open"]


def test_not_eligible_never_recommended():
    programs = [
        prog("too-old", max_age=20),
        prog("too-junior", min_qualification="master"),
        prog("wrong-field", allowed_fields=["law"]),
        prog("fine"),
    ]

    assert [r.program_id for r in recommend(GOOD, programs, TODAY, limit=10)] == ["fine"]


def test_interest_match_ranks_higher():
    programs = [prog("a"), prog("b", name_en="Robotics Lab")]
    profile = GOOD.model_copy(update={"interests": ["robotics"]})

    result = recommend(profile, programs, TODAY)

    assert [r.program_id for r in result] == ["b", "a"]  # id order alone would give a first
    assert [r.score for r in result] == [3.0, 2.0]


def test_recommend_limit_and_stable_order():
    programs = [prog(i) for i in ("e", "c", "a", "d", "b")]

    default = recommend(GOOD, programs, TODAY)

    assert [r.program_id for r in default] == ["a", "b", "c"]  # limit defaults to 3
    assert [r.program_id for r in recommend(GOOD, programs, TODAY, limit=2)] == ["a", "b"]
    assert [r.program_id for r in recommend(GOOD, programs, TODAY, limit=10)] == list("abcde")
    assert recommend(GOOD, list(reversed(programs)), TODAY) == default  # input order is irrelevant


@pytest.mark.parametrize("limit", [0, -1, -5])
def test_recommend_nonpositive_limit_returns_empty(limit):
    assert recommend(GOOD, [prog("a"), prog("b")], TODAY, limit=limit) == []


def test_reasons_order_is_deterministic():
    program = prog(
        "ds",
        name_en="Data Robotics",
        track="data",
        required_skills=["python", "sql"],
        **STRICT,
    )
    profile = GOOD.model_copy(
        update={
            "interests": ["robotics", "data", "Data"],
            "skills": ["SQL", "Python"],
            "goal": "data",
        }
    )

    (result,) = recommend(profile, [program], TODAY)

    assert result.reasons == [
        "eligible",
        "interest: data",  # tokens sorted, each once
        "interest: robotics",
        "skill: python",  # program order, not profile order
        "skill: sql",
    ]
    assert result.score == 2.0 + 2 * 1.0 + 2 * 0.5
    assert result.program_id == "ds" and result.eligibility.status == "eligible"


def test_score_eligible_vs_unknown():
    program = prog(**STRICT)
    unknown = GOOD.model_copy(update={"age": None})

    assert recommend(GOOD, [program], TODAY)[0].score == 2.0
    assert recommend(unknown, [program], TODAY)[0].score == 1.0


def test_unknown_status_gets_needs_reasons():
    program = prog(**STRICT, name_en="Robotics")
    profile = Profile(interests=["robotics"])

    (result,) = recommend(profile, [program], TODAY)

    assert result.eligibility.status == "unknown"
    assert result.reasons == [
        "needs: qualification",
        "needs: age",
        "needs: field_of_study",
        "interest: robotics",
    ]
    assert "eligible" not in result.reasons


def test_goal_tokens_count_like_interests():
    program = prog(name_en="Robotics Lab")
    profile = Profile(goal="Become a robotics engineer", interests=[])

    (result,) = recommend(profile, [program], TODAY)

    assert result.reasons == ["eligible", "interest: robotics"]
    assert result.score == 3.0


def test_skill_match_adds_half_a_point():
    program = prog(required_skills=["python"])

    with_skill = recommend(Profile(skills=["Python"]), [program], TODAY)[0]
    other_skill = recommend(Profile(skills=["java"]), [program], TODAY)[0]

    assert (with_skill.score, with_skill.reasons) == (2.5, ["eligible", "skill: python"])
    assert (other_skill.score, other_skill.reasons) == (2.0, ["eligible"])


def test_matching_is_on_normalized_text():
    program = prog(name_en="AI Lab", name_ar="هندسة الروبوتات", required_skills=["Python"])
    profile = Profile(interests=["هندسه  الروبوتات", "AI"], skills=["PYTHON"])

    (result,) = recommend(profile, [program], TODAY)

    assert result.reasons == [
        "eligible",
        "interest: ai",
        "interest: الروبوتات",
        "interest: هندسه",
        "skill: Python",  # the program's own spelling
    ]
    assert result.score == 2.0 + 3 * 1.0 + 0.5


def test_program_tokens_include_track_and_required_skills():
    by_track = prog("t", track="healthcare")
    by_skill = prog("s", required_skills=["python"])

    track_hit = recommend(Profile(interests=["healthcare"]), [by_track], TODAY)[0]
    skill_hit = recommend(Profile(interests=["python"]), [by_skill], TODAY)[0]

    assert (track_hit.score, track_hit.reasons) == (3.0, ["eligible", "interest: healthcare"])
    # an interest in a required skill matches its token; the profile has no skill listed
    assert (skill_hit.score, skill_hit.reasons) == (3.0, ["eligible", "interest: python"])


def test_a_duplicated_required_skill_counts_once():
    program = prog(required_skills=["python", "Python", "SQL"])

    (result,) = recommend(Profile(skills=["python", "PYTHON"]), [program], TODAY)

    assert result.reasons == ["eligible", "skill: python"] and result.score == 2.5


def test_blank_skills_never_match():
    program = prog(required_skills=["", "  "])

    (result,) = recommend(Profile(skills=["", " "]), [program], TODAY)

    assert result.reasons == ["eligible"] and result.score == 2.0


# --- prepare_application -----------------------------------------------------------------------


def test_prepare_lists_conditions_and_missing():
    program = prog(
        conditions=["Bring your ID", "Be a resident of Egypt"],
        required_skills=["python", "sql"],
        **STRICT,
    )
    profile = GOOD.model_copy(update={"age": None})

    prep = prepare_application(profile, program, TODAY)

    assert prep.checklist == [
        "Bring your ID",
        "Be a resident of Egypt",
        "skill: python",
        "skill: sql",
    ]
    assert prep.missing_info == ["age"]
    assert prep.apply_url == program.apply_url


def test_prepare_flags_closed_program():
    closed = prog(closes_on=YESTERDAY, **STRICT)

    assert prepare_application(GOOD, closed, TODAY).missing_info == ["program is closed"]
    no_age = GOOD.model_copy(update={"age": None})
    assert prepare_application(no_age, closed, TODAY).missing_info == ["age", "program is closed"]


def test_not_yet_open_flagged_in_prepare():
    future = prog(opens_on=TOMORROW)

    prep = prepare_application(GOOD, future, TODAY)

    assert prep.missing_info == ["program is closed"]
    assert prep.apply_url == future.apply_url


def test_prepare_complete_and_open_has_no_missing_info():
    prep = prepare_application(GOOD, prog(opens_on=TODAY, closes_on=TODAY, **STRICT), TODAY)

    assert prep.missing_info == [] and prep.checklist == []


# --- list_available ----------------------------------------------------------------------------


def test_list_available_excludes_closed_and_future():
    programs = [
        prog("past", closes_on=YESTERDAY),
        prog("future", opens_on=TOMORROW),
        prog("always"),
        prog("last-day", closes_on=TODAY),
        prog("first-day", opens_on=TODAY),
    ]

    assert [p.id for p in list_available(programs, None, TODAY)] == [
        "always",
        "last-day",
        "first-day",
    ]


def test_list_available_filters_kind():
    programs = [
        prog("s1", kind="scholarship"),
        prog("j1", kind="job"),
        prog("s2", kind="scholarship"),
        prog("s3", kind="scholarship", closes_on=YESTERDAY),
    ]

    assert [p.id for p in list_available(programs, "scholarship", TODAY)] == ["s1", "s2"]
    assert [p.id for p in list_available(programs, "job", TODAY)] == ["j1"]
    assert [p.id for p in list_available(programs, None, TODAY)] == ["s1", "j1", "s2"]


def test_list_available_keeps_input_order():
    programs = [prog(i) for i in ("c", "a", "b")]

    assert [p.id for p in list_available(programs, None, TODAY)] == ["c", "a", "b"]


@pytest.mark.parametrize("kind", ["scholarships", "Job", "", "nonsense"])
def test_unknown_kind_returns_empty(kind):
    assert list_available([prog("a", kind="job"), prog("b")], kind, TODAY) == []


# --- purity ------------------------------------------------------------------------------------


def test_rules_do_not_read_the_clock(monkeypatch):
    # 1. the source never calls a clock
    tree = ast.parse(inspect.getsource(rules))
    clock_names = {"today", "now", "utcnow", "time", "monotonic", "perf_counter", "time_ns"}
    called = {
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert not called & clock_names
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not imported & {"time", "random", "requests", "httpx", "sqlalchemy"}

    # 2. and a clock that raises is never touched
    class NoClock(date):
        @classmethod
        def today(cls):
            raise AssertionError("the rules must not read the clock")

    monkeypatch.setattr(rules, "date", NoClock, raising=False)
    programs = [prog("a", **STRICT), prog("b", closes_on=YESTERDAY)]
    assert is_open(programs[0], TODAY)
    evaluate_eligibility(GOOD, programs[0], TODAY)
    recommend(GOOD, programs, TODAY)
    prepare_application(GOOD, programs[1], TODAY)
    list_available(programs, None, TODAY)
