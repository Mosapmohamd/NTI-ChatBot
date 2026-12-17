"""contact_email (C1): the address a complaint about a program is sent to, copied exactly from the
program's own page in data/pages; null when the page has none."""

import re
from pathlib import Path

import pytest
import yaml

from app.catalog.loader import DEFAULT_PATH, CatalogError, load_programs
from app.contract import Program

REPO = Path(__file__).resolve().parents[3]
PAGES = REPO / "data" / "pages"
FRONT_MATTER_URL = re.compile(r"^source_url: (\S+)$", re.MULTILINE)
QUOTED = re.compile(r'"([^"]+)"')
ADDRESS = re.compile(r"[\w.+-]+@nti\.sci\.eg")

EXPECTED = {
    "hireready": "D4m@nti.sci.eg",
    "career-launch": "D6m@nti.sci.eg",
    "creativa": "DEY_Creativa@nti.sci.eg",
    "eta": "ETA@nti.sci.eg",
    "erp": "Erp.courses@nti.sci.eg",
    # the page gives two: this one is on its "you can contact" line, the other (training.department@)
    # is where corrections, withdrawals and deferrals go (see the comment in programs.yaml)
    "upskilling": "deyevening@nti.sci.eg",
}


def squash(text: str) -> str:
    return " ".join(text.split())


def entries() -> list[dict]:
    return yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))["programs"]


def page_of(entry: dict) -> str | None:
    """The text of the data/pages file its source_url was scraped into, None when there is none."""
    for path in sorted(PAGES.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        found = FRONT_MATTER_URL.search(text)
        if found and found.group(1) == entry["source_url"]:
            return text
    return None


def comment_above_contact_email() -> dict[str, str]:
    """The line right above `contact_email:` of each entry of the raw file, by program id."""
    lines = DEFAULT_PATH.read_text(encoding="utf-8").splitlines()
    found, current = {}, None
    for index, line in enumerate(lines):
        if line.startswith("  - id: "):
            current = line.split(": ", 1)[1].strip()
        elif current and line.startswith("    contact_email:"):
            found[current] = lines[index - 1].strip()
    return found


def test_contact_email_defaults_to_none():
    program = Program(
        id="p",
        name_ar="ب",
        name_en="P",
        kind="training",
        track="t",
        apply_url="https://www.nti.sci.eg/a",
        source_url="https://www.nti.sci.eg/a",
    )

    assert program.contact_email is None


def test_the_expected_contact_emails():
    found = {e["id"]: e["contact_email"] for e in entries() if e.get("contact_email")}

    assert found == EXPECTED


def test_every_entry_has_the_field():
    assert all("contact_email" in e for e in entries())  # null is written, never left out


def test_every_contact_email_is_copied_verbatim_from_the_programs_page():
    for entry in entries():
        email = entry["contact_email"]
        if email is None:
            continue
        page = page_of(entry)
        assert page is not None, f"{entry['id']}: its source_url is in no page of data/pages"
        assert email in page, f"{entry['id']}: {email} is not in its page"  # same letters and case


def test_a_program_without_an_address_on_its_page_has_null():
    for entry in entries():
        if entry["contact_email"] is not None:
            continue
        page = page_of(entry)
        if page is not None:  # the diploma pages are not in data/pages as their own files
            assert not ADDRESS.search(page), f"{entry['id']}: its page holds an address"


def test_the_pages_that_hold_an_address_belong_to_a_program_that_has_it():
    by_url = {e["source_url"]: e for e in entries()}
    for path in sorted(PAGES.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        url = FRONT_MATTER_URL.search(text).group(1)
        if url in by_url and ADDRESS.search(text):
            assert by_url[url]["contact_email"], f"{by_url[url]['id']} has an address on its page"


def test_the_research_departments_belong_to_no_program():
    given = {e["contact_email"] for e in entries() if e["contact_email"]}

    assert not given & {
        "NetworkDept@nti.sci.eg",
        "computer_dept@nti.sci.eg",
        "Electronics.Dept@nti.sci.eg",
        "Transmission.Dept@nti.sci.eg",
        "SwitchingDepartment@nti.sci.eg",
        "PCB@nti.sci.eg",
    }


def test_the_comment_above_each_contact_email_quotes_the_page_line():
    comments = comment_above_contact_email()
    assert set(comments) == {e["id"] for e in entries()}

    for entry in entries():
        comment = comments[entry["id"]]
        assert comment.startswith(f"# page {entry['source_url']}: "), entry["id"]
        if entry["contact_email"] is None:
            assert comment.endswith("not stated"), entry["id"]
            continue
        quotes = QUOTED.findall(comment)
        assert quotes, f"{entry['id']}: the comment quotes no page line"
        page = squash(page_of(entry))
        assert all(squash(quote) in page for quote in quotes), entry["id"]
        assert entry["contact_email"] in quotes[0], entry["id"]


def test_the_upskilling_comment_quotes_both_lines_of_its_page():
    comment = comment_above_contact_email()["upskilling"]

    quotes = QUOTED.findall(comment)

    assert len(quotes) == 2
    assert "deyevening@nti.sci.eg" in quotes[0] and "you can contact" in quotes[0]
    assert "training.department@nti.sci.eg" in quotes[1]


# --- the loader check ------------------------------------------------------------------------------


def program_entry(**overrides) -> dict:
    base = {
        "id": "train-to-hire",
        "name_ar": "ترين تو هاير",
        "name_en": "Train To Hire",
        "kind": "training",
        "track": "software",
        "apply_url": "https://www.nti.sci.eg/apply/train-to-hire.html",
        "source_url": "https://www.nti.sci.eg/dey/train_to_hire.html",
        "approved": True,
        "checked_on": "2026-12-05",
    }
    base.update(overrides)
    return base


def write(tmp_path: Path, entry: dict) -> Path:
    path = tmp_path / "programs.yaml"
    path.write_text(yaml.safe_dump({"programs": [entry]}, allow_unicode=True), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "address",
    ["D4m@nti.sci.eg", "DEY_Creativa@nti.sci.eg", "Erp.courses@nti.sci.eg", "a-b+c@NTI.sci.eg"],
)
def test_the_loader_accepts_an_address_on_the_domain(tmp_path, address):
    (program,) = load_programs(write(tmp_path, program_entry(contact_email=address)))

    assert program.contact_email == address  # kept exactly as written


def test_the_loader_accepts_null_and_no_field(tmp_path):
    (with_null,) = load_programs(write(tmp_path, program_entry(contact_email=None)))
    (without,) = load_programs(write(tmp_path, program_entry()))

    assert with_null.contact_email is None and without.contact_email is None


@pytest.mark.parametrize(
    "address",
    [
        "not-an-address",
        "d4m@",
        "@nti.sci.eg",
        "d4m@nti",
        "d4m nti@nti.sci.eg",
        "d4m@nti.sci.eg.",
        "mailto:d4m@nti.sci.eg",
        "a@nti.sci.eg, b@nti.sci.eg",
        "<d4m@nti.sci.eg>",
        "",
        "  ",
    ],
)
def test_the_loader_rejects_a_bad_address(tmp_path, address):
    with pytest.raises(CatalogError, match=r"train-to-hire: contact_email"):
        load_programs(write(tmp_path, program_entry(contact_email=address)))


@pytest.mark.parametrize(
    "address",
    ["someone@gmail.com", "d4m@nti.sci.eg.evil.com", "d4m@sub.nti.sci.eg", "d4m@xnti.sci.eg"],
)
def test_the_loader_rejects_another_domain(tmp_path, address):
    with pytest.raises(CatalogError, match=r"train-to-hire: contact_email .* nti\.sci\.eg"):
        load_programs(write(tmp_path, program_entry(contact_email=address)))


def test_the_loader_uses_the_allowed_domain_it_is_given(tmp_path):
    path = write(
        tmp_path,
        program_entry(
            contact_email="d4m@example.org",
            apply_url="https://www.example.org/a",
            source_url="https://www.example.org/s",
        ),
    )

    (program,) = load_programs(path, allowed_domain="example.org")

    assert program.contact_email == "d4m@example.org"


def test_the_loader_rejects_a_number_as_an_address(tmp_path):
    with pytest.raises(CatalogError, match=r"train-to-hire"):
        load_programs(write(tmp_path, program_entry(contact_email=12345)))


def test_a_draft_entry_is_not_checked(tmp_path):
    path = write(tmp_path, program_entry(contact_email="nonsense", approved=False))

    assert load_programs(path) == []  # like every other value: only approved entries are built


def test_the_packaged_catalog_loads_and_carries_the_addresses():
    loaded = {p.id: p.contact_email for p in load_programs() if p.contact_email}

    assert loaded == EXPECTED
