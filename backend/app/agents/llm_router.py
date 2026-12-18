"""The model as a second router: asked only when the rules found no intent (they said `question`)
and nothing is pending. It may move the message to another agent; anything it says that is not
one of the labels below, or any failure, keeps the message on the RAG."""

import json
import re

from app.contract import LLMClient, Message

# The intents the model may move a message to. `question` and `recommend` keep it on the RAG.
LABELS = {
    "complaint": "the visitor is unhappy, reports a problem or wants to complain",
    "location": "where NTI or one of its branches / Creativa hubs is, or how to get there",
    "list_tracks": "which tracks or courses a program has",
    "list_available": "which programs are open for applying now",
    "prepare": "the visitor wants to apply to a named program and asks what to prepare",
    "question": "any other question about NTI, its programs, fees, dates or conditions",
}
REROUTE = set(LABELS) - {"question"}

SYSTEM = (
    "You route messages sent to the chatbot of NTI (National Telecommunication Institute, Egypt).\n"
    "Pick the one label that fits the visitor's message best:\n"
    + "\n".join(f"- {label}: {meaning}" for label, meaning in LABELS.items())
    + '\nReply with JSON only, like {"intent": "question"}. When unsure, reply question.'
)
SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": sorted(LABELS)}},
    "required": ["intent"],
}

_THINK = re.compile(r"<think>.*?</think>", re.S)
_OBJECT = re.compile(r"\{.*?\}", re.S)


def classify(llm: LLMClient, message: str, lang: str) -> str | None:
    """The intent the model moves the message to, or None to keep it on the RAG."""
    try:
        raw = llm.complete(SYSTEM, [Message(role="user", content=message)], json_schema=SCHEMA)
    except Exception:  # timeout, network, an empty reply: the RAG answers as before
        return None
    label = _label(_THINK.sub("", raw or "")).strip().lower()
    return label if label in REROUTE else None


def _label(text: str) -> str:
    found = _OBJECT.search(text)
    if found:
        try:
            value = json.loads(found.group(0)).get("intent")
            return value if isinstance(value, str) else ""
        except (json.JSONDecodeError, AttributeError):
            return ""
    return text.strip().strip("`\"'")
