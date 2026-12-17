"""load_locations() and the Location model (quality-15 A): the catalog is checked as it is loaded."""

from pathlib import Path

import pytest
import yaml

from app.catalog.loader import CatalogError
from app.catalog.locations import DEFAULT_PATH, load_locations
from app.contract import Location

CONTACT_URL = "https://www.nti.sci.eg/contact_us.html"
CREATIVA_URL = "https://www.nti.sci.eg/dey/creativa.html"


def entry(**overrides) -> dict:
    base = {
        "id": "qena",
        "kind": "creativa_hub",
        "names": ["Qena", "قنا"],
        "address": "مركز إبداع مصر الرقمية - جامعة جنوب الوادي - قنا",
        "phones": [],
        "fax": [],
        "creativa_tracks": ["Mobile App Development"],
        "source_urls": [CONTACT_URL, CREATIVA_URL],
        "approved": True,
        "needs_review": False,
    }
    base.update(overrides)
    return base


def write_locations(tmp_path: Path, entries: list[dict]) -> Path:
    path = tmp_path / "locations.yaml"
    path.write_text(
        yaml.safe_dump({"locations": entries}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_the_location_model_has_the_fields_of_the_catalog():
    place = Location.model_validate(entry())

    assert place.id == "qena" and place.kind == "creativa_hub"
    assert place.names == ["Qena", "قنا"]
    assert place.creativa_tracks == ["Mobile App Development"]
    assert place.source_urls == [CONTACT_URL, CREATIVA_URL]
    # a fresh entry is unreviewed until Mosap says otherwise; a missing address is None
    minimal = Location(id="x", kind="headquarters", names=["X"], source_urls=[CONTACT_URL])
    assert minimal.approved is False and minimal.needs_review is True
    assert minimal.address is None and minimal.phones == [] and minimal.fax == []
    assert minimal.creativa_tracks == []


def test_load_locations_returns_only_approved_entries_by_default(tmp_path):
    path = write_locations(
        tmp_path,
        [
            entry(),
            entry(id="sohag", names=["Sohag"], approved=False, needs_review=True),
            entry(id="aswan", names=["Aswan"], approved=True, needs_review=True),
            entry(id="minya", names=["Minya"], approved=False, needs_review=False),
        ],
    )

    assert [p.id for p in load_locations(path)] == ["qena"]
    assert [p.id for p in load_locations(path, approved_only=True)] == ["qena"]


def test_load_locations_can_return_every_entry(tmp_path):
    path = write_locations(
        tmp_path, [entry(), entry(id="sohag", names=["Sohag"], approved=False, needs_review=True)]
    )

    assert [p.id for p in load_locations(path, approved_only=False)] == ["qena", "sohag"]


def test_load_locations_rejects_a_duplicate_id(tmp_path):
    path = write_locations(tmp_path, [entry(), entry(names=["Other"])])

    with pytest.raises(CatalogError, match="qena.*duplicate id"):
        load_locations(path)


def test_load_locations_rejects_a_name_two_places_share(tmp_path):
    # the names are compared the way a message is: Arabic spellings and case do not tell them apart
    path = write_locations(
        tmp_path,
        [
            entry(names=["Qena", "أسيوط"]),
            entry(id="asyut", names=["Asyut", "اسيوط"], approved=False, needs_review=True),
        ],
    )

    with pytest.raises(CatalogError, match="asyut.*name.*qena"):
        load_locations(path, approved_only=False)


@pytest.mark.parametrize(
    "url",
    [
        "http://www.nti.sci.eg/contact_us.html",  # not https
        "https://example.com/contact_us.html",  # not the allowed domain
        "https://nti.sci.eg.evil.com/contact_us.html",
        "ftp://www.nti.sci.eg/x",
    ],
)
def test_load_locations_rejects_a_url_that_is_not_https_on_the_allowed_domain(tmp_path, url):
    path = write_locations(tmp_path, [entry(source_urls=[CONTACT_URL, url])])

    with pytest.raises(CatalogError, match="qena.*https"):
        load_locations(path, approved_only=False)


def test_load_locations_rejects_an_unknown_field_and_an_unknown_kind(tmp_path):
    with pytest.raises(CatalogError, match="qena.*unknown field.*cuisine"):
        load_locations(write_locations(tmp_path, [entry(cuisine="x")]), approved_only=False)
    with pytest.raises(CatalogError, match="qena.*invalid entry.*kind"):
        load_locations(write_locations(tmp_path, [entry(kind="branch")]), approved_only=False)
    with pytest.raises(CatalogError, match="qena.*invalid entry.*source_urls"):
        load_locations(write_locations(tmp_path, [entry(source_urls=[])]), approved_only=False)
    with pytest.raises(CatalogError, match="qena.*invalid entry.*names"):
        load_locations(write_locations(tmp_path, [entry(names=[])]), approved_only=False)


def test_load_locations_rejects_a_malformed_file(tmp_path):
    bad_yaml = tmp_path / "a.yaml"
    bad_yaml.write_text("locations: [unclosed", encoding="utf-8")
    not_a_mapping = tmp_path / "b.yaml"
    not_a_mapping.write_text("- just\n- a list\n", encoding="utf-8")
    other_key = tmp_path / "c.yaml"
    other_key.write_text("places: []\n", encoding="utf-8")
    not_a_list = tmp_path / "d.yaml"
    not_a_list.write_text("locations: 5\n", encoding="utf-8")
    not_a_mapping_entry = tmp_path / "e.yaml"
    not_a_mapping_entry.write_text("locations:\n  - qena\n", encoding="utf-8")

    for path in (bad_yaml, not_a_mapping, other_key, not_a_list, not_a_mapping_entry):
        with pytest.raises(CatalogError):
            load_locations(path, approved_only=False)
    empty = tmp_path / "f.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_locations(empty) == []


def test_the_packaged_locations_yaml_loads():
    places = load_locations(DEFAULT_PATH, approved_only=False)

    assert len(places) == 23
    assert {p.kind for p in places} == {"headquarters", "creativa_hub"}
