from contextlib import contextmanager
import sys
from types import SimpleNamespace

from app.assistant import observability


class RecordingSpan:
    def __init__(self):
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)


class RecordingClient:
    def __init__(self):
        self.span = RecordingSpan()
        self.observations = []

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        self.observations.append(kwargs)
        yield self.span


def test_semantic_cache_trace_creates_a_span_and_records_its_result(monkeypatch):
    client = RecordingClient()
    monkeypatch.setattr(observability, "is_langfuse_enabled", lambda: True)
    monkeypatch.setattr(observability, "_sync_langfuse_env", lambda: None)
    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(get_client=lambda: client))
    result = {"cache_enabled": True, "cache_status": "hit_exact", "served_from_cache": True}

    with observability.trace_semantic_cache() as record:
        record(result)

    assert client.observations == [{
        "name": "semantic-cache",
        "as_type": "span",
        "input": {"component": "knowledge-answer-cache"},
    }]
    assert client.span.updates == [{"output": result, "metadata": result}]
