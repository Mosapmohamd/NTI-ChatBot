"""Feedback: a visitor's star rating (or skip) of a chat, stored once per chat, comment scrubbed."""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.contract import ChatResponse
from app.feedback.prompt import is_thanks
from app.feedback.report import summarize
from app.feedback.store import (
    DuplicateFeedback,
    FeedbackEntry,
    MemoryFeedbackStore,
    SqliteFeedbackStore,
    hash_session,
)
from app.main import create_app


def _entry(session_hash="h1", outcome="rated", stars=4, comment=None, trigger="thanks"):
    return FeedbackEntry(
        session_hash=session_hash,
        outcome=outcome,
        stars=stars,
        comment=comment,
        trigger=trigger,
        app_version="test",
    )


def _client(store):
    assistant = MagicMock()
    assistant.handle.return_value = ChatResponse(message_id="m1", answer="ok", refused=False)
    app = create_app(get_assistant=lambda: assistant, feedback_store=store)
    return TestClient(app)


def _chat(client, message, session_id="s-1"):
    res = client.post("/chat", json={"session_id": session_id, "message": message, "lang": "ar"})
    assert res.status_code == 200, res.text
    return res.json()


# --- store ---------------------------------------------------------------------------------


def test_sqlite_store_keeps_one_row_per_chat_across_restarts(tmp_path):
    path = tmp_path / "feedback.sqlite"
    SqliteFeedbackStore(path).add(_entry("h1"))
    reopened = SqliteFeedbackStore(path)
    assert reopened.has("h1")
    with pytest.raises(DuplicateFeedback):
        reopened.add(_entry("h1", stars=1))
    assert [row["stars"] for row in reopened.rows()] == [4]


def test_sqlite_store_creates_its_file_only_when_first_used(tmp_path):
    path = tmp_path / "nested" / "feedback.sqlite"
    store = SqliteFeedbackStore(path)
    assert not path.exists()
    assert store.has("nobody") is False
    store.add(_entry("h1"))
    assert path.exists()


def test_hash_session_is_stable_keyed_and_hides_the_id():
    first = hash_session("session-abc", "secret-1")
    assert first == hash_session("session-abc", "secret-1")
    assert first != hash_session("session-abc", "secret-2")
    assert first != hash_session("session-xyz", "secret-1")
    assert "session-abc" not in first


# --- POST /feedback ------------------------------------------------------------------------


def test_rating_is_stored_with_a_scrubbed_comment_and_a_hashed_session():
    store = MemoryFeedbackStore()
    client = _client(store)
    res = client.post(
        "/feedback",
        json={
            "session_id": "s-1",
            "outcome": "rated",
            "stars": 5,
            "comment": "ممتاز، كلموني على 01012345678 أو a@b.com",
            "trigger": "thanks",
        },
    )
    assert res.status_code == 200 and res.json() == {"ok": True}
    (row,) = store.rows()
    assert row["stars"] == 5 and row["outcome"] == "rated" and row["trigger"] == "thanks"
    assert "01012345678" not in row["comment"] and "a@b.com" not in row["comment"]
    assert "[phone]" in row["comment"] and "[email]" in row["comment"]
    assert "s-1" not in row["session_hash"]


def test_a_skip_is_stored_without_stars_or_comment():
    store = MemoryFeedbackStore()
    res = _client(store).post(
        "/feedback", json={"session_id": "s-1", "outcome": "skipped", "trigger": "close"}
    )
    assert res.status_code == 200
    (row,) = store.rows()
    assert row["outcome"] == "skipped" and row["stars"] is None and row["comment"] is None


def test_every_trigger_the_widget_sends_is_accepted_and_stored():
    for trigger in ("thanks", "close", "new_chat", "idle"):
        store = MemoryFeedbackStore()
        res = _client(store).post(
            "/feedback", json={"session_id": "s-" + trigger, "outcome": "skipped", "trigger": trigger}
        )
        assert res.status_code == 200, trigger
        assert store.rows()[0]["trigger"] == trigger


def test_an_unknown_trigger_is_rejected():
    res = _client(MemoryFeedbackStore()).post(
        "/feedback", json={"session_id": "s-1", "outcome": "skipped", "trigger": "whenever"}
    )
    assert res.status_code == 422


def test_a_second_rating_for_the_same_chat_is_409_and_keeps_the_first():
    store = MemoryFeedbackStore()
    client = _client(store)
    body = {"session_id": "s-1", "outcome": "rated", "stars": 3, "trigger": "thanks"}
    assert client.post("/feedback", json=body).status_code == 200
    assert client.post("/feedback", json={**body, "stars": 1}).status_code == 409
    assert [row["stars"] for row in store.rows()] == [3]


@pytest.mark.parametrize(
    "body",
    [
        {"session_id": "s-1", "outcome": "rated", "trigger": "thanks"},  # rated without stars
        {"session_id": "s-1", "outcome": "rated", "stars": 6, "trigger": "thanks"},
        {"session_id": "s-1", "outcome": "skipped", "stars": 2, "trigger": "close"},
        {"session_id": "", "outcome": "skipped", "trigger": "close"},
    ],
)
def test_a_bad_body_is_422_and_stores_nothing(body):
    store = MemoryFeedbackStore()
    assert _client(store).post("/feedback", json=body).status_code == 422
    assert store.rows() == []


def test_a_store_failure_is_503_without_a_stack_trace():
    store = MagicMock()
    store.add.side_effect = RuntimeError("disk full: secret path")
    res = _client(store).post(
        "/feedback", json={"session_id": "s-1", "outcome": "skipped", "trigger": "close"}
    )
    assert res.status_code == 503
    assert "secret path" not in res.text


# --- asking for feedback after a thanks ----------------------------------------------------


@pytest.mark.parametrize(
    "message",
    ["شكرا", "شكراً جدا", "متشكر", "ميرسي", "thanks", "Thank you!", "thx", "شكرا ليك على المساعدة"],
)
def test_short_thanks_messages_are_recognised(message):
    assert is_thanks(message)


@pytest.mark.parametrize(
    "message",
    [
        "ازاي اقدم؟",
        "how do I apply?",
        "شكرا بس لسه مش فاهم شروط القبول في البرنامج ممكن توضحلي اكتر",
        "",
    ],
)
def test_questions_and_long_messages_are_not_thanks(message):
    assert not is_thanks(message)


def test_a_thanks_asks_for_feedback_until_the_chat_has_given_it():
    store = MemoryFeedbackStore()
    client = _client(store)
    assert _chat(client, "ازاي اقدم؟")["ask_feedback"] is False
    assert _chat(client, "شكرا")["ask_feedback"] is True
    client.post("/feedback", json={"session_id": "s-1", "outcome": "skipped", "trigger": "thanks"})
    assert _chat(client, "شكرا تاني")["ask_feedback"] is False


def test_other_chats_are_still_asked_after_one_has_answered():
    store = MemoryFeedbackStore()
    client = _client(store)
    client.post("/feedback", json={"session_id": "s-1", "outcome": "skipped", "trigger": "thanks"})
    assert _chat(client, "شكرا", session_id="s-2")["ask_feedback"] is True


def test_a_broken_store_never_breaks_the_chat():
    store = MagicMock()
    store.has.side_effect = RuntimeError("db locked")
    assert _chat(_client(store), "شكرا")["ask_feedback"] is False


def test_importing_the_app_does_not_create_the_default_database(tmp_path, monkeypatch):
    path = tmp_path / "feedback.sqlite"
    monkeypatch.setattr("app.config.FEEDBACK_DB_PATH", str(path))
    create_app(get_assistant=lambda: MagicMock())
    assert not path.exists()


# --- report --------------------------------------------------------------------------------


def test_report_counts_averages_and_lists_the_lowest_rated_first():
    store = MemoryFeedbackStore()
    store.add(_entry("a", stars=5))
    store.add(_entry("b", stars=1, comment="مش فاهم الرد"))
    store.add(_entry("c", stars=3))
    store.add(_entry("d", outcome="skipped", stars=None))
    summary = summarize(store.rows())
    assert summary["rated"] == 3 and summary["skipped"] == 1
    assert summary["average_stars"] == 3.0
    assert [row["stars"] for row in summary["lowest"]] == [1, 3, 5]
    assert summary["lowest"][0]["comment"] == "مش فاهم الرد"


def test_report_with_no_rows_is_empty_not_an_error():
    summary = summarize([])
    assert summary["rated"] == 0 and summary["average_stars"] is None and summary["lowest"] == []
