"""The ERP entry is closed: its page says so (data-5).

Verified on 2026-12-02: https://www.nti.sci.eg/erp/courses.php?catID=701 shows
"Odoo ERP Functional (Registration closed for this course)". `registration_open: false` closes the
program whatever its dates say, so the bot no longer recommends it.
"""

import re
from datetime import date
from pathlib import Path

import yaml

from app.catalog.loader import load_programs
from app.catalog.rules import is_open

PROGRAMS_YAML = Path(__file__).resolve().parents[2] / "app" / "catalog" / "programs.yaml"
PAGE_URL = "https://www.nti.sci.eg/erp/courses.php?catID=701"
PAGE_LINE = "Odoo ERP Functional (Registration closed for this course)"


def _erp_block() -> str:
    """The text of the `erp` entry in programs.yaml, comments included."""
    text = PROGRAMS_YAML.read_text(encoding="utf-8")
    match = re.search(
        r"^  - id: erp\n(.*?)(?=^  - id: |^# Example entry)", text, re.DOTALL | re.MULTILINE
    )
    assert match, "no erp entry in programs.yaml"
    return match.group(1)


def _erp_entry() -> dict:
    entries = yaml.safe_load(PROGRAMS_YAML.read_text(encoding="utf-8"))["programs"]
    return next(entry for entry in entries if entry["id"] == "erp")


def test_erp_registration_is_closed_in_the_catalog():
    entry = _erp_entry()

    assert entry["registration_open"] is False
    assert entry["registration_seen_on"] == date(2026, 12, 2)
    # the review state is untouched: only the registration snapshot changed
    assert entry["approved"] is True
    assert entry["needs_review"] is False
    assert entry["checked_on"] == date(2026, 12, 2)

    # the comment right above `registration_open` quotes the page line and its URL
    lines = _erp_block().splitlines()
    index = next(i for i, line in enumerate(lines) if line.strip().startswith("registration_open:"))
    comment = lines[index - 1].strip()
    assert comment.startswith("# page ")
    assert PAGE_URL in comment
    assert f'"{PAGE_LINE}"' in comment


def test_erp_is_not_open_on_demo_day():
    erp = next(program for program in load_programs() if program.id == "erp")

    assert is_open(erp, date(2026, 12, 7)) is False
