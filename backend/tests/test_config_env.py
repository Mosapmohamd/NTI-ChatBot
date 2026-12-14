import os

from app.config import load_env_file


def test_loads_values_ignoring_comments_blank_lines_and_quotes(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# comment\n\nA_KEY=abc\nB_KEY="quoted value"\nC_KEY=\n  D_KEY = spaced  \nexport E_KEY=1\n',
                 encoding="utf-8")
    for k in "ABCDE":
        monkeypatch.delenv(f"{k}_KEY", raising=False)
    load_env_file(f)
    assert os.environ["A_KEY"] == "abc" and os.environ["B_KEY"] == "quoted value"
    assert os.environ["C_KEY"] == "" and os.environ["D_KEY"] == "spaced" and os.environ["E_KEY"] == "1"
    for k in "ABCDE":
        monkeypatch.delenv(f"{k}_KEY")


def test_real_environment_variables_win_over_the_file(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("WIN_KEY=from_file\n", encoding="utf-8")
    monkeypatch.setenv("WIN_KEY", "from_env")
    load_env_file(f)
    assert os.environ["WIN_KEY"] == "from_env"


def test_missing_file_is_fine(tmp_path):
    load_env_file(tmp_path / "nope.env")
