"""load_tracks() and the Track model (data-5): the tracks catalog is checked as it is loaded."""

from datetime import date
from pathlib import Path

import pytest
import yaml

from app.catalog.loader import CatalogError
from app.catalog.tracks import DEFAULT_PATH, load_tracks
from app.contract import Track


def entry(**overrides) -> dict:
    base = {
        "id": "hireready-agentic-ai-developer",
        "program": "hireready",
        "name": "Agentic AI Developer",
        "code": "E101",
        "categories": ["AI and Data"],
        "url": "https://www.nti.sci.eg/dey/pages/modules/1.html",
        "registration": "closed",
        "registration_text": "(Registration closed for this course)",
        "seen_on": date(2026, 12, 1),
        "approved": True,
        "needs_review": False,
    }
    base.update(overrides)
    return base


def write_tracks(tmp_path: Path, entries: list[dict]) -> Path:
    path = tmp_path / "tracks.yaml"
    path.write_text(yaml.safe_dump({"tracks": entries}, sort_keys=False), encoding="utf-8")
    return path


def test_track_model_has_the_fields_of_the_catalog():
    track = Track.model_validate(entry())

    assert track.id == "hireready-agentic-ai-developer"
    assert track.program == "hireready"
    assert track.categories == ["AI and Data"]
    assert track.seen_on == date(2026, 12, 1)
    assert track.registration == "closed"
    # a fresh entry is unreviewed until Mosap says otherwise
    minimal = Track(
        id="a-b",
        program="a",
        name="B",
        url="https://www.nti.sci.eg/",
        registration="unknown",
        seen_on=date(2026, 12, 1),
    )
    assert minimal.approved is False and minimal.needs_review is True
    assert minimal.code is None and minimal.registration_text is None and minimal.categories == []


def test_load_tracks_returns_only_approved_and_reviewed_entries(tmp_path):
    path = write_tracks(
        tmp_path,
        [
            entry(id="hireready-one", name="One"),
            entry(id="hireready-two", name="Two", approved=False, needs_review=True),
            entry(id="hireready-three", name="Three", approved=True, needs_review=True),
            entry(id="hireready-four", name="Four", approved=False, needs_review=False),
        ],
    )

    assert [t.id for t in load_tracks(path)] == ["hireready-one"]
    assert [t.id for t in load_tracks(path, approved_only=True)] == ["hireready-one"]
    assert [t.id for t in load_tracks(path, approved_only=False)] == [
        "hireready-one",
        "hireready-two",
        "hireready-three",
        "hireready-four",
    ]


def test_load_tracks_rejects_duplicate_ids(tmp_path):
    path = write_tracks(tmp_path, [entry(), entry(name="Other")])

    with pytest.raises(CatalogError, match="hireready-agentic-ai-developer.*duplicate"):
        load_tracks(path)


def test_load_tracks_rejects_a_program_that_is_not_in_programs_yaml(tmp_path):
    path = write_tracks(tmp_path, [entry(program="not-a-program")])

    with pytest.raises(CatalogError, match="hireready-agentic-ai-developer.*not-a-program"):
        load_tracks(path)


@pytest.mark.parametrize(
    "url",
    [
        "http://www.nti.sci.eg/dey/pages/modules/1.html",  # not https
        "https://evil.example/dey/pages/modules/1.html",  # not the allowed domain
        "https://nti.sci.eg.evil.example/x",
        "https://nti.sci.eg@evil.example/x",
        "ftp://www.nti.sci.eg/x",
        "/dey/pages/modules/1.html",
        "",
    ],
)
def test_load_tracks_rejects_a_url_that_is_not_https_on_the_allowed_domain(tmp_path, url):
    path = write_tracks(tmp_path, [entry(url=url)])

    with pytest.raises(CatalogError, match="hireready-agentic-ai-developer.*url"):
        load_tracks(path)


def test_load_tracks_accepts_the_domain_with_and_without_www(tmp_path):
    path = write_tracks(
        tmp_path,
        [
            entry(url="https://nti.sci.eg/a"),
            entry(id="hireready-b", url="https://www.nti.sci.eg/b"),
        ],
    )

    assert len(load_tracks(path)) == 2


@pytest.mark.parametrize("value", ["opened", "Closed", "", None, True])
def test_load_tracks_rejects_a_registration_outside_open_closed_unknown(tmp_path, value):
    path = write_tracks(tmp_path, [entry(registration=value)])

    with pytest.raises(CatalogError, match="hireready-agentic-ai-developer.*registration"):
        load_tracks(path)


@pytest.mark.parametrize("value", ["open", "closed", "unknown"])
def test_load_tracks_accepts_each_registration_value(tmp_path, value):
    path = write_tracks(tmp_path, [entry(registration=value)])

    assert load_tracks(path)[0].registration == value


def test_load_tracks_rejects_an_unknown_field_and_a_malformed_file(tmp_path):
    with pytest.raises(CatalogError, match="hireready-agentic-ai-developer.*surprise"):
        load_tracks(write_tracks(tmp_path, [entry(surprise=1)]))
    bad = tmp_path / "bad.yaml"
    bad.write_text("tracks: [\n", encoding="utf-8")
    with pytest.raises(CatalogError):
        load_tracks(bad)
    other = tmp_path / "other.yaml"
    other.write_text("track: []\n", encoding="utf-8")
    with pytest.raises(CatalogError, match="track"):
        load_tracks(other)


def test_the_validation_applies_to_unapproved_entries_too(tmp_path):
    path = write_tracks(tmp_path, [entry(approved=False, needs_review=True, program="nope")])

    with pytest.raises(CatalogError, match="nope"):
        load_tracks(path)


def test_the_committed_tracks_yaml_loads():
    everything = load_tracks(DEFAULT_PATH, approved_only=False)

    assert len(everything) == 137
    assert DEFAULT_PATH.name == "tracks.yaml"
    assert DEFAULT_PATH.parent.name == "catalog"
    # the generator's output is unreviewed: nothing is loaded by default yet
    assert load_tracks() == [t for t in everything if t.approved and not t.needs_review]
