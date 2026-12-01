"""JSON validity tests for everything the data pipeline writes or commits."""
import json
from pathlib import Path

import pytest

from pipelines.data.cleaner import CleaningStats, _write_reports

REPO = Path(__file__).resolve().parents[2]


def _report(tmp_path, stats, dry_run=True):
    _write_reports(stats, tmp_path, dry_run=dry_run)
    files = list(tmp_path.glob("report_*.json"))
    assert len(files) == 1
    return files[0]


def test_report_is_valid_utf8_json(tmp_path):
    path = _report(tmp_path, [CleaningStats(file="hireready.md")])
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["files_processed"] == 1
    assert data["files"][0]["file"] == "hireready.md"


def test_report_with_no_files_is_valid(tmp_path):
    data = json.loads(_report(tmp_path, []).read_text(encoding="utf-8"))
    assert data["files"] == [] and data["files_processed"] == 0


def test_report_keeps_arabic_unescaped(tmp_path):
    s = CleaningStats(file="x.md", warnings=["عنوان مكرر"])
    path = _report(tmp_path, [s])
    raw = path.read_text(encoding="utf-8")
    assert "عنوان مكرر" in raw  # ensure_ascii=False
    assert json.loads(raw)["files"][0]["warnings"] == ["عنوان مكرر"]


def test_report_filename_marks_mode(tmp_path):
    assert "dry_run" in _report(tmp_path, [], dry_run=True).name
    live = tmp_path / "live"
    assert "_run_" in _report(live, [], dry_run=False).name


def test_every_stats_field_is_serialized():
    # a field added to CleaningStats but forgotten in to_dict() would be
    # silently missing from the report
    s = CleaningStats()
    assert set(vars(s)) <= set(s.to_dict())


@pytest.mark.parametrize("path", sorted(
    p for p in REPO.rglob("*.json")
    if not {".git", "node_modules", ".venv", "cleaning_logs"} & set(p.parts)
), ids=lambda p: str(p.relative_to(REPO)))
def test_committed_json_files_parse(path):
    json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", sorted(
    p for p in REPO.rglob("*.jsonl")
    if not {".git", "node_modules", ".venv"} & set(p.parts)
), ids=lambda p: str(p.relative_to(REPO)))
def test_committed_jsonl_every_line_parses(path):
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if line.strip():
            try:
                json.loads(line)
            except json.JSONDecodeError as e:
                pytest.fail(f"{path.name}:{n}: {e}")
