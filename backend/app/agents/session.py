"""In-memory per-visitor state, keyed by a hash of the session id."""

import hashlib
import hmac
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from app.chat.intent import Intent
from app.chat.prompts import EXCHANGE_CHARS
from app.contract import Profile

MAX_SESSIONS = 1000
MAX_EARLIER = 2  # earlier visitor messages the model is shown
EARLIER_CHARS = 300  # each one cut to this many characters
MAX_EXCHANGES = 2  # (visitor, bot) pairs the model is shown as the conversation so far


@dataclass
class SessionState:
    profile: Profile = field(default_factory=Profile)
    pending: Intent | None = None
    # The questions the bot has asked for the current recommendation request (R1): 0 before the
    # first ask, then 1 and 2. It is reset when the recommendation is given or the topic changes.
    asks: int = 0
    program_id: str | None = None
    topic: str | None = None  # the program the visitor last named in a question (English name)
    topic_age: int = 0  # follow-up questions that used the topic since it was last named
    # The track in focus (CV2): the id of a track of tracks.yaml, of the program that `topic` names.
    # The visitor named it, or the answer cited only its pages. It shares `topic_age`: it is
    # borrowed for the same follow-ups as the topic, and goes with it.
    track: str | None = None
    last_place: str | None = None  # the id of the place (locations.yaml) the visitor last named
    # The bot's last reply was a location reply (R3-G): a message that is only a place is then a
    # location question. Set by the location node, cleared by any other reply but a courtesy one.
    after_location: bool = False
    # The complaint being collected: None, or {program_id, problem, asks}. The problem is kept
    # scrubbed (app.privacy.scrub); `asks` counts the questions the bot has asked for it.
    complaint: dict | None = None
    # What the visitor said in the last messages of this conversation, for the model only: at most
    # MAX_EARLIER, each flat and cut to EARLIER_CHARS. In memory with the topic, cleared with it.
    earlier: list[str] = field(default_factory=list)
    # The last MAX_EXCHANGES (visitor, bot) pairs, each side flat and cut to EXCHANGE_CHARS: the model
    # reads them only to understand what a question refers to, never as a source. Cleared by forget().
    exchanges: list[tuple[str, str]] = field(default_factory=list)
    # The clarifying question the bot asked and has not had an answer to (CV3):
    # {"question": the visitor's message, "options": [{"label", "value"}, ...]}, else None. The next
    # message either picks one of the options (see intent.resolve_choice) or drops it.
    clarify: dict | None = None
    # What the chat went through, for the feedback row: bookkeeping, not conversation, so it is left
    # out of what a session equals. `branches` holds each branch once, in first-seen order.
    messages: int = field(default=0, compare=False)
    refusals: int = field(default=0, compare=False)
    branches: list[str] = field(default_factory=list, compare=False)
    feedback_given: bool = field(default=False, compare=False)  # the chat has its feedback row

    def note_message(self, branch: str | None, refused: bool) -> None:
        """Count a message. `branch` is the branch that answered it, None for a courtesy message."""
        self.messages += 1
        if refused:
            self.refusals += 1
        if branch is not None and branch not in self.branches:
            self.branches.append(branch)

    def remember(self, message: str) -> None:
        """Keep `message` as an earlier message: one line, cut, and only the last MAX_EARLIER."""
        flat = " ".join(message.split())[:EARLIER_CHARS].strip()
        if flat:
            self.earlier = [*self.earlier, flat][-MAX_EARLIER:]

    def remember_exchange(self, visitor: str, bot: str) -> None:
        """Keep one (visitor, bot) pair: each side one line, cut, and only the last MAX_EXCHANGES."""
        pair = (_flat(visitor), _flat(bot))
        self.exchanges = [*self.exchanges, pair][-MAX_EXCHANGES:]

    def forget(self) -> None:
        """The earlier messages, the exchanges and the track go with the subject they were about."""
        self.earlier = []
        self.exchanges = []
        self.track = None


def hash_session(session_id: str, secret: bytes) -> str:
    """HMAC-SHA256 of the session id, as hex: the raw id is never kept as a key."""
    return hmac.new(secret, session_id.encode(), hashlib.sha256).hexdigest()


def _flat(text: str) -> str:
    return " ".join(text.split())[:EXCHANGE_CHARS].strip()


class SessionStore:
    """At most `max_sessions` states; the least recently used one is dropped first.

    Keys are HMAC hashes made with a random per-process key, so the raw session id is never held
    as a key and the hashes cannot be guessed or compared across restarts."""

    def __init__(self, max_sessions: int = MAX_SESSIONS, secret: bytes | None = None):
        self.max_sessions = max_sessions
        self._secret = secret if secret is not None else os.urandom(32)
        self._states: OrderedDict[str, SessionState] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str) -> SessionState:
        key = hash_session(session_id, self._secret)
        with self._lock:
            state = self._states.get(key)
            if state is None:
                state = SessionState()
                self._states[key] = state
            self._states.move_to_end(key)
            while len(self._states) > self.max_sessions:
                self._states.popitem(last=False)
            return state

    def peek(self, session_id: str) -> SessionState | None:
        """The session of this id if there is one: none is created and none becomes more recent."""
        key = hash_session(session_id, self._secret)
        with self._lock:
            return self._states.get(key)

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._states)
