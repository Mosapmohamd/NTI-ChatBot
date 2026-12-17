from datetime import date, datetime
from pathlib import Path

import pytest
import yaml

from app.catalog.loader import DEFAULT_PATH, CatalogError, load_programs
from app.catalog.qualifications import QUALIFICATION_RANK
from app.contract import Program

FIXTURES = Path(__file__).parent / "fixtures"


def entry(**overrides) -> dict:
    """A valid approved entry; a value of `...` removes that key."""
    base = {
        "id": "train-to-hire",
        "name_ar": "ترين تو هاير",
        "name_en": "Train To Hire",
        "kind": "training",
        "track": "software",
        "min_qualification": "bachelor",
        "max_age": 30,
        "required_skills": ["python"],
        "conditions": ["Egyptian nationality"],
        "opens_on": date(2026, 10, 1),
        "closes_on": date(2026, 12, 31),
        "apply_url": "https://www.nti.sci.eg/apply/train-to-hire.html",
        "source_url": "https://www.nti.sci.eg/dey/train_to_hire.html",
        "approved": True,
        "checked_on": date(2026, 11, 26),
    }
    base.update(overrides)
    return {key: value for key, value in base.items() if value is not ...}


def write(tmp_path: Path, *entries: dict) -> Path:
    path = tmp_path / "programs.yaml"
    path.write_text(
        yaml.safe_dump({"programs": list(entries)}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def load_error(path: Path, **kwargs) -> str:
    with pytest.raises(CatalogError) as raised:
        load_programs(path, **kwargs)
    return str(raised.value)


# --- the plan's tests, on fixture files


def test_only_approved_loaded():
    loaded = load_programs(FIXTURES / "programs_mixed.yaml")

    # approved: false, needs_review: true and a missing flag are skipped, never validated
    assert [p.id for p in loaded] == ["approved-one"]
    assert isinstance(loaded[0], Program) and loaded[0].approved is True
    assert loaded[0].min_qualification == "bachelor" and loaded[0].closes_on == date(2026, 12, 31)


def test_approved_without_checked_on_raises():
    message = load_error(FIXTURES / "programs_no_checked_on.yaml")

    assert "no-check" in message and "checked_on" in message


def test_source_url_outside_domain_raises():
    message = load_error(FIXTURES / "programs_bad_domain.yaml")

    assert "outside-source" in message and "source_url" in message


def test_duplicate_id_raises():
    message = load_error(FIXTURES / "programs_duplicate.yaml")

    assert "same-id" in message and "duplicate" in message.lower()


def test_unknown_min_qualification_raises():
    message = load_error(FIXTURES / "programs_bad_qualification.yaml")

    assert "odd-qualification" in message and "wizard" in message
    assert "min_qualification" in message


def test_checked_on_not_in_program_model():
    (program,) = load_programs(FIXTURES / "programs_mixed.yaml")

    assert not hasattr(program, "checked_on")
    assert "checked_on" not in Program.model_fields and "checked_on" not in program.model_dump()
    assert not hasattr(program, "apply_url_external")


# --- checked_on


@pytest.mark.parametrize(
    "bad", ["not a date", "2026-02-30", "26/11/2026", "2026-11-26T10:00", 20261126, None, ""]
)
def test_invalid_checked_on_raises(tmp_path, bad):
    message = load_error(write(tmp_path, entry(checked_on=bad)))

    assert "train-to-hire" in message and "checked_on" in message


def test_datetime_checked_on_raises(tmp_path):
    message = load_error(write(tmp_path, entry(checked_on=datetime(2026, 11, 26, 10, 30))))

    assert "train-to-hire" in message and "checked_on" in message


def test_checked_on_as_quoted_iso_string_is_accepted(tmp_path):
    (program,) = load_programs(write(tmp_path, entry(checked_on="2026-11-26")))

    assert program.id == "train-to-hire"


# --- registration_open and registration_seen_on


@pytest.mark.parametrize("flag", [True, False])
def test_registration_seen_on_required_when_set(tmp_path, flag):
    message = load_error(write(tmp_path, entry(registration_open=flag)))

    assert "train-to-hire" in message and "registration_seen_on" in message


@pytest.mark.parametrize(
    "bad", ["not a date", "2026-02-30", "27/11/2026", "2026-11-27T10:00", 20261127, "", None]
)
def test_invalid_registration_seen_on_raises(tmp_path, bad):
    path = write(tmp_path, entry(registration_open=False, registration_seen_on=bad))

    message = load_error(path)

    assert "train-to-hire" in message and "registration_seen_on" in message


def test_registration_seen_on_not_needed_when_registration_open_is_none(tmp_path):
    (program,) = load_programs(write(tmp_path, entry()))

    assert program.registration_open is None


@pytest.mark.parametrize("seen_on", [date(2026, 11, 27), "2026-11-27"])
def test_registration_seen_on_not_passed_to_program(tmp_path, seen_on):
    path = write(tmp_path, entry(registration_open=False, registration_seen_on=seen_on))

    (program,) = load_programs(path)

    assert program.registration_open is False
    assert not hasattr(program, "registration_seen_on")
    assert "registration_seen_on" not in Program.model_fields
    assert "registration_seen_on" not in program.model_dump()


# --- hosts


def test_apply_url_outside_domain_raises(tmp_path):
    message = load_error(write(tmp_path, entry(apply_url="https://forms.example.com/apply")))

    assert "train-to-hire" in message and "apply_url" in message


def test_apply_url_external_flag_allows_it(tmp_path):
    path = write(
        tmp_path,
        entry(apply_url="https://apply.nti-programs.example/form", apply_url_external=True),
    )

    (program,) = load_programs(path)

    assert program.apply_url == "https://apply.nti-programs.example/form"
    assert not hasattr(program, "apply_url_external")


def test_external_flag_does_not_cover_source_url(tmp_path):
    path = write(tmp_path, entry(source_url="https://elsewhere.example/p", apply_url_external=True))

    message = load_error(path)

    assert "source_url" in message


@pytest.mark.parametrize("flag", ["yes", "true", 1, None])
def test_external_flag_must_be_a_boolean(tmp_path, flag):
    message = load_error(write(tmp_path, entry(apply_url_external=flag)))

    assert "train-to-hire" in message and "apply_url_external" in message


def test_external_flag_false_keeps_the_check(tmp_path):
    path = write(tmp_path, entry(apply_url="https://forms.example.com/a", apply_url_external=False))

    assert "apply_url" in load_error(path)


@pytest.mark.parametrize(
    "url",
    [
        "https://nti.sci.eg.evil.example/x",
        "https://evilnti.sci.eg/x",
        "https://sub.nti.sci.eg/x",
        "https://nti.sci.eg@evil.example/x",
        "https://evil.example/nti.sci.eg",
        "ftp://nti.sci.eg/x",
        "javascript:alert(1)",
        "www.nti.sci.eg/dey/x.html",
        "/dey/train_to_hire.html",
    ],
)
def test_lookalike_hosts_are_rejected(tmp_path, url):
    assert "source_url" in load_error(write(tmp_path, entry(source_url=url)))
    assert "apply_url" in load_error(write(tmp_path, entry(apply_url=url)))


@pytest.mark.parametrize(
    "url",
    [
        "https://nti.sci.eg/dey/x.html",
        "https://www.nti.sci.eg/dey/x.html",
        "HTTPS://WWW.NTI.SCI.EG/dey/x.html",
        "http://nti.sci.eg:8080/dey/x.html",
    ],
)
def test_plain_and_www_hosts_are_allowed(tmp_path, url):
    (program,) = load_programs(write(tmp_path, entry(source_url=url, apply_url=url)))

    assert program.source_url == url


def test_allowed_domain_is_a_parameter(tmp_path):
    path = write(tmp_path, entry())

    assert "source_url" in load_error(path, allowed_domain="example.org")
    other = write(
        tmp_path,
        entry(source_url="https://www.example.org/p", apply_url="https://example.org/apply"),
    )
    assert [p.id for p in load_programs(other, allowed_domain="example.org")] == ["train-to-hire"]


# --- ids


def test_duplicate_id_between_skipped_and_approved_entries_raises(tmp_path):
    skipped = entry(approved=False, checked_on=...)
    for entries in ((skipped, entry()), (entry(), skipped), (entry(needs_review=True), entry())):
        message = load_error(write(tmp_path, *entries))
        assert "train-to-hire" in message and "duplicate" in message.lower()


def test_error_names_entry_index_when_id_missing(tmp_path):
    path = write(tmp_path, entry(id="fine"), entry(id=..., checked_on=...))

    message = load_error(path)

    assert "programs[1]" in message and "checked_on" in message

    broken = write(tmp_path, entry(id="fine"), entry(id=...))  # has checked_on: Program rejects it
    assert "programs[1]" in load_error(broken)


def test_entry_that_is_not_a_mapping_raises(tmp_path):
    path = tmp_path / "programs.yaml"
    path.write_text("programs:\n  - just a string\n", encoding="utf-8")

    assert "programs[0]" in load_error(path)


# --- qualifications, dates, Program validation


@pytest.mark.parametrize("qualification", [*QUALIFICATION_RANK, None])
def test_known_min_qualification_and_none_load(tmp_path, qualification):
    (program,) = load_programs(write(tmp_path, entry(min_qualification=qualification)))

    assert program.min_qualification == qualification


def test_loader_rejects_unknown_max_qualification(tmp_path):
    message = load_error(write(tmp_path, entry(max_qualification="wizard")))

    assert "train-to-hire" in message and "max_qualification" in message and "wizard" in message


def test_loader_rejects_min_above_max(tmp_path):
    message = load_error(
        write(tmp_path, entry(min_qualification="master", max_qualification="bachelor"))
    )

    assert "train-to-hire" in message
    assert "min_qualification" in message and "max_qualification" in message
    assert "master" in message and "bachelor" in message


@pytest.mark.parametrize(
    ("low", "high"),
    [(None, "undergraduate"), ("bachelor", "bachelor"), ("undergraduate", "phd"), ("phd", None)],
)
def test_max_qualification_not_below_min_loads(tmp_path, low, high):
    (program,) = load_programs(
        write(tmp_path, entry(min_qualification=low, max_qualification=high))
    )

    assert (program.min_qualification, program.max_qualification) == (low, high)


def test_a_skipped_entry_is_not_checked_for_max_qualification(tmp_path):
    draft = entry(id="draft-one", approved=False, max_qualification="wizard")

    loaded = load_programs(write(tmp_path, draft, entry()))

    assert [program.id for program in loaded] == ["train-to-hire"]


def test_opens_after_closes_raises(tmp_path):
    path = write(tmp_path, entry(opens_on=date(2026, 12, 2), closes_on=date(2026, 12, 1)))

    message = load_error(path)

    assert "train-to-hire" in message and "opens_on" in message and "closes_on" in message


def test_opens_on_equal_to_closes_on_is_allowed(tmp_path):
    day = date(2026, 12, 1)

    (program,) = load_programs(write(tmp_path, entry(opens_on=day, closes_on=day)))

    assert program.opens_on == program.closes_on == day


def test_open_ended_dates_are_allowed(tmp_path):
    (program,) = load_programs(write(tmp_path, entry(opens_on=None, closes_on=None)))

    assert program.opens_on is None and program.closes_on is None


def test_validation_error_names_the_entry(tmp_path):
    path = write(tmp_path, entry(), entry(id="broken-one", kind="banana", name_en=...))

    message = load_error(path)

    assert "broken-one" in message and "train-to-hire" not in message
    assert "kind" in message and "name_en" in message


def test_unknown_field_raises(tmp_path):
    # a typo such as `close_on` would silently leave a closed program open
    message = load_error(write(tmp_path, entry(close_on=date(2026, 11, 1))))

    assert "train-to-hire" in message and "close_on" in message


@pytest.mark.parametrize("key", ["approved", "needs_review"])
@pytest.mark.parametrize("value", ["true", "yes", 1, None])
def test_flags_must_be_booleans(tmp_path, key, value):
    message = load_error(write(tmp_path, entry(**{key: value})))

    assert "train-to-hire" in message and key in message


# --- file shape


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("program: []\n", "program"),  # the typo that would load an empty catalog
        ("Programs: []\n", "Programs"),
        ("programs: []\nextra: 1\n", "extra"),
        ("other: 1\n", "other"),
        ("programs:\n  - id: x\nprogam: []\n", "progam"),
    ],
)
def test_unknown_top_level_key_raises(tmp_path, text, key):
    path = tmp_path / "programs.yaml"
    path.write_text(text, encoding="utf-8")

    message = load_error(path)

    assert key in message and "top-level" in message


@pytest.mark.parametrize(
    "text",
    ["", "# only a comment\n", "programs:\n", "programs: []\n", "programs: null\n"],
)
def test_missing_or_empty_programs_returns_empty(tmp_path, text):
    path = tmp_path / "programs.yaml"
    path.write_text(text, encoding="utf-8")

    assert load_programs(path) == []


@pytest.mark.parametrize(
    "text", ["- a\n- b\n", "programs: nope\n", "programs: {a: 1}\n", "programs: [\n"]
)
def test_malformed_file_raises_catalog_error(tmp_path, text):
    path = tmp_path / "programs.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(CatalogError):
        load_programs(path)


def test_programs_are_returned_in_file_order(tmp_path):
    ids = ["zeta", "alpha", "mid"]

    loaded = load_programs(write(tmp_path, *(entry(id=i) for i in ids)))

    assert [p.id for p in loaded] == ids


# --- the real file


def test_programs_yaml_loads_every_reviewed_entry():
    assert DEFAULT_PATH.name == "programs.yaml" and DEFAULT_PATH.parent.name == "catalog"
    entries = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))["programs"]
    # every entry is approved after the review (tests/catalog/test_catalog_draft.py checks each)
    assert all(entry["approved"] is True for entry in entries)
    assert [program.id for program in load_programs()] == [entry["id"] for entry in entries]
    assert load_programs(DEFAULT_PATH) == load_programs()


def test_programs_yaml_example_covers_every_field_and_loads(tmp_path):
    text = DEFAULT_PATH.read_text(encoding="utf-8")
    # example lines start with "#" plus two spaces; removing the "#" uncomments them
    example = [line[1:] for line in text.splitlines() if line.startswith("#  ")]
    assert example, "programs.yaml has no commented example entry"

    (parsed,) = yaml.safe_load("programs:\n" + "\n".join(example))["programs"]

    yaml_only = {"checked_on", "apply_url_external", "registration_seen_on"}
    assert set(parsed) == set(Program.model_fields) | yaml_only
    parsed.update(approved=True, needs_review=False)
    (program,) = load_programs(write(tmp_path, parsed))
    assert program.id == parsed["id"]
    assert "max_qualification" in parsed and program.max_qualification == "master"


# --- allowed_fields must use the field-of-study codes the profile extraction produces


def test_unknown_allowed_field_raises(tmp_path):
    message = load_error(write(tmp_path, entry(allowed_fields=["engineering", "medicine"])))

    assert "train-to-hire" in message
    assert "medicine" in message
    assert "allowed_fields" in message


def test_known_allowed_fields_load(tmp_path):
    from app.catalog.qualifications import FIELD_CODES

    loaded = load_programs(write(tmp_path, entry(allowed_fields=list(FIELD_CODES))))

    assert loaded[0].allowed_fields == list(FIELD_CODES)


def test_unknown_allowed_field_in_a_skipped_entry_is_not_validated(tmp_path):
    skipped = entry(id="draft-one", approved=False, allowed_fields=["medicine"])

    assert load_programs(write(tmp_path, skipped, entry())) != []


def test_arabic_allowed_field_label_is_rejected_with_the_codes_listed(tmp_path):
    message = load_error(write(tmp_path, entry(allowed_fields=["هندسة"])))

    assert "هندسة" in message
    assert "computer_science" in message  # the message lists what is allowed
