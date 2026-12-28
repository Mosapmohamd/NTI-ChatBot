"""The semantic cache of the knowledge tool: lookup tiers, the entity guard, versions, TTL,
fail-open behaviour, shadow mode, the Redis command shapes, and the evaluation harness."""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app import config
from app.assistant import tools as assistant_tools
from app.assistant.tools import make_knowledge_tool
from app.cache import semantic_cache as sc
from app.cache.semantic_cache import (
    InMemoryBackend,
    IndexVersion,
    RedisBackend,
    SemanticCache,
    build_semantic_cache,
    entity_signature,
    is_cacheable,
)
from app.contract import ChatRequest, ChatResponse, Citation
from eval_semantic_cache import Item, load_items, percentile, run_eval, summarize

BASE = "كام قيمة البدل الشهري في هاير ريدي؟"
CLOSE = "البدل الشهري بتاع هاير ريدي بكام؟"
OTHER_PROGRAM = "كام قيمة البدل الشهري في Upskilling؟"


def _unit(angle: float) -> list[float]:
    return [math.cos(angle), math.sin(angle), 0.0]


class Table:
    """An embedder with chosen similarities: text -> vector, and a count of the calls."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors, self.calls = vectors, 0

    def __call__(self, text: str) -> list[float]:
        self.calls += 1
        return self.vectors[text]


def _response(*urls: str, **kw) -> ChatResponse:
    return ChatResponse(message_id="m1", answer=kw.pop("answer", "the answer"),
                        refused=kw.pop("refused", False),
                        citations=[Citation(title="p", url=u) for u in (urls or ("https://www.nti.sci.eg/a",))], **kw)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _cache(embed=None, backend=None, version="v1", **kw) -> tuple[SemanticCache, Table]:
    table = embed or Table({BASE: _unit(0), CLOSE: _unit(0.2), OTHER_PROGRAM: _unit(0.1),
                            "unrelated question": _unit(1.3)})
    current = {"v": version}
    cache = SemanticCache(backend if backend is not None else InMemoryBackend(), table, version=lambda: current["v"],
                          threshold=kw.pop("threshold", 0.95), **kw)
    cache.current = current  # type: ignore[attr-defined]
    return cache, table


# ---- the two tiers ----

def test_an_exact_repeat_is_served_without_computing_an_embedding():
    cache, table = _cache()
    cache.store(BASE, "ar", _response(), table(BASE))
    table.calls = 0
    for text in (BASE, "  " + BASE.rstrip("؟") + "  ؟ "):  # same question, other spacing / punctuation
        lookup = cache.lookup(text, "ar")
        assert lookup.status == "hit_exact" and lookup.similarity == 1.0
    assert table.calls == 0


def test_a_close_paraphrase_is_a_semantic_hit_with_a_fresh_message_id():
    cache, table = _cache()
    stored = _response()
    cache.store(BASE, "ar", stored, table(BASE))
    lookup = cache.lookup(CLOSE, "ar")  # cos(0.2) = 0.98
    assert lookup.status == "hit_semantic" and lookup.similarity == pytest.approx(math.cos(0.2), abs=1e-4)
    assert lookup.response.answer == stored.answer and lookup.response.message_id != stored.message_id
    assert lookup.matched_question == BASE


def test_below_the_threshold_it_is_a_miss_that_still_reports_the_nearest_similarity():
    cache, table = _cache(threshold=0.99)
    cache.store(BASE, "ar", _response(), table(BASE))
    lookup = cache.lookup(CLOSE, "ar")
    assert lookup.status == "miss" and lookup.response is None
    assert lookup.similarity == pytest.approx(math.cos(0.2), abs=1e-4)


def test_the_entity_guard_rejects_a_close_question_about_another_program():
    cache, table = _cache(threshold=0.9)
    cache.store(BASE, "ar", _response(), table(BASE))
    lookup = cache.lookup(OTHER_PROGRAM, "ar")  # similarity 0.995, but Upskilling is not HireReady
    assert lookup.similarity > 0.99 and lookup.status == "guard_reject" and lookup.guard_ok is False


def test_the_entity_guard_also_compares_numbers():
    assert entity_signature("HireReady in 2 years") != entity_signature("HireReady in 3 years")
    assert entity_signature("هاير ريدي ٣ شهور") == entity_signature("hireready 3 months")
    assert entity_signature("what is the weather") == frozenset()


def test_language_and_version_separate_entries_and_a_new_version_invalidates_the_old_ones():
    cache, table = _cache()
    cache.store(BASE, "ar", _response(), table(BASE))
    assert cache.lookup(BASE, "en").status == "miss"
    cache.current["v"] = "v2"  # the index was rebuilt
    assert cache.lookup(BASE, "ar").status == "miss"
    cache.current["v"] = "v1"
    assert cache.lookup(BASE, "ar").hit


def test_entries_expire():
    clock = Clock()
    cache, table = _cache(backend=InMemoryBackend(clock=clock), ttl_seconds=60)
    cache.store(BASE, "ar", _response(), table(BASE))
    assert cache.lookup(BASE, "ar").hit
    clock.now += 61
    assert cache.lookup(BASE, "ar").status == "miss"


# ---- what is stored ----

@pytest.mark.parametrize("response", [
    _response(refused=True), _response(unavailable=True), _response(reply_kind="partial"),
    _response(reply_kind="clarify"), _response(ask_feedback=True),
    ChatResponse(message_id="m", answer="a", refused=False),  # no sources cited
])
def test_only_a_plain_sourced_answer_is_cached(response):
    assert not is_cacheable(response)
    cache, table = _cache()
    assert cache.store(BASE, "ar", response, table(BASE)) is False
    assert cache.lookup(BASE, "ar").status == "miss" and cache.stats()["not_cacheable"] == 1


def test_a_plain_answer_is_cacheable():
    assert is_cacheable(_response()) and is_cacheable(_response(reply_kind="answer"))


# ---- get_or_compute, shadow mode ----

def test_get_or_compute_computes_once_then_serves_from_the_cache():
    cache, _ = _cache()
    calls = []

    def compute() -> ChatResponse:
        calls.append(1)
        return _response()

    first, lk1 = cache.get_or_compute(BASE, "ar", compute)
    second, lk2 = cache.get_or_compute(CLOSE, "ar", compute)
    assert len(calls) == 1 and lk1.status == "miss" and lk2.status == "hit_semantic"
    assert first.message_id != second.message_id


def test_shadow_mode_always_answers_fresh_and_counts_agreement():
    cache, table = _cache(shadow=True)
    cache.store(BASE, "ar", _response("https://www.nti.sci.eg/a"), table(BASE))
    fresh = _response("https://www.nti.sci.eg/a")
    served, lookup = cache.get_or_compute(CLOSE, "ar", lambda: fresh)
    assert served is fresh and lookup.hit  # a hit was found, a fresh answer was served
    assert lookup.shadow_answer_match is True
    assert lookup.shadow_citations_match is True and lookup.shadow_agree is True
    stats = cache.stats()
    assert stats["shadow_agree"] == 1 and stats.get("shadow_disagree", 0) == 0


@pytest.mark.parametrize(
    ("cached", "fresh", "answer_match", "citations_match"),
    [
        (_response(answer="cached"), _response(answer="fresh"), False, True),
        (_response("https://www.nti.sci.eg/cached"), _response("https://www.nti.sci.eg/fresh"),
         True, False),
    ],
)
def test_shadow_mode_counts_answer_or_citation_differences_as_disagreements(
    cached, fresh, answer_match, citations_match
):
    cache, table = _cache(shadow=True)
    cache.store(BASE, "ar", cached, table(BASE))

    served, lookup = cache.get_or_compute(CLOSE, "ar", lambda: fresh)

    assert served is fresh
    assert lookup.shadow_answer_match is answer_match
    assert lookup.shadow_citations_match is citations_match
    assert lookup.shadow_agree is False
    assert cache.stats()["shadow_disagree"] == 1


# ---- it never breaks the chat ----

class BrokenBackend(InMemoryBackend):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def get_exact(self, key):
        self.calls += 1
        raise ConnectionError("redis is down")


def test_a_failing_backend_is_bypassed_and_after_three_failures_the_cache_steps_aside():
    clock, backend = Clock(), BrokenBackend()
    cache, _ = _cache(backend=backend, clock=clock, cooldown_seconds=30)
    answers = []
    for _ in range(5):
        response, lookup = cache.get_or_compute(BASE, "ar", lambda: answers.append(1) or _response())
        assert lookup.status == "bypass" and response.answer == "the answer"
    assert len(answers) == 5  # every question was answered normally
    assert backend.calls == 3  # then the breaker opened: no more calls to the broken Redis
    clock.now += 31
    cache.lookup(BASE, "ar")
    assert backend.calls == 4  # and it tries again after the cooldown


def test_an_embedder_failure_is_a_bypass_not_an_error():
    def boom(_text: str) -> list[float]:
        raise RuntimeError("model not loaded")

    cache = SemanticCache(InMemoryBackend(), boom, version=lambda: "v", threshold=0.9)
    response, lookup = cache.get_or_compute(BASE, "ar", lambda: _response())
    assert lookup.status == "bypass" and response.answer == "the answer"


def test_without_a_version_the_cache_stays_out_of_the_way():
    cache = SemanticCache(InMemoryBackend(), Table({}), version=lambda: None)
    assert cache.lookup(BASE, "ar").status == "bypass"


# ---- the version and the production wiring ----

def test_the_index_version_follows_the_alias_but_reads_it_only_every_few_seconds():
    clock, store = Clock(), MagicMock()
    store._target.return_value = "nti_chunks_v1"
    version = IndexVersion(lambda: store, model="m", refresh_seconds=10, clock=clock)
    first = version()
    store._target.return_value = "nti_chunks_v2"
    assert version() == first and store._target.call_count == 1  # not re-read yet
    clock.now += 11
    assert version() != first  # the alias moved: a new version, so the old answers are not served


def test_the_cache_is_off_unless_enabled_and_needs_a_live_retriever(monkeypatch):
    pipeline = MagicMock()
    monkeypatch.setattr(config, "SEMANTIC_CACHE_ENABLED", False)
    assert build_semantic_cache(pipeline) is None
    monkeypatch.setattr(config, "SEMANTIC_CACHE_ENABLED", True)
    assert build_semantic_cache(object()) is None  # an offline pipeline: no embedder, no index version
    made = {}
    monkeypatch.setattr(sc, "RedisBackend", lambda url, dim, timeout: made.update(url=url, dim=dim, timeout=timeout) or InMemoryBackend())
    cache = build_semantic_cache(pipeline)
    assert isinstance(cache, SemanticCache) and made["dim"] == config.EMBEDDING_DIM
    assert cache.threshold == config.SEMANTIC_CACHE_THRESHOLD


# ---- Redis command shapes (a fake client: the real server is not needed to check what is sent) ----

class FakeFT:
    def __init__(self, parent) -> None:
        self.p = parent

    def info(self):
        if not self.p.index_exists:
            raise RuntimeError("Unknown index name")

    def create_index(self, schema, definition=None):
        self.p.created = (schema, definition)
        self.p.index_exists = True

    def search(self, query, query_params=None):
        self.p.searched = (query.query_string(), query_params)
        return MagicMock(docs=self.p.docs)


class FakeRedis:
    def __init__(self) -> None:
        self.index_exists, self.created, self.searched, self.docs = False, None, None, []
        self.hashes, self.expiries, self.strings = {}, {}, {}

    def ft(self, _name):
        return FakeFT(self)

    def hset(self, key, mapping):
        self.hashes[key] = mapping

    def pexpire(self, key, ms):
        self.expiries[key] = ms

    def set(self, key, value, px=None):
        self.strings[key] = (value, px)

    def get(self, key):
        item = self.strings.get(key)
        return item[0].encode() if item else None


def test_redis_backend_creates_the_vector_index_once_and_stores_hashes_with_a_ttl():
    client = FakeRedis()
    backend = RedisBackend("redis://x", dim=3, client=client, prefix="t")
    backend.put("q", [1.0, 0.0, 0.0], "ar", "abc123", '{"a":1}', ttl=60)
    backend.put("q2", [0.0, 1.0, 0.0], "ar", "abc123", '{"a":2}', ttl=60)
    schema, definition = client.created
    assert [f.name for f in schema] == ["lang", "ver", "question", "vec"]
    (key, row), _ = list(client.hashes.items())[0], None
    assert key.startswith("t:s:") and row["lang"] == "ar" and row["ver"] == "abc123" and len(row["vec"]) == 12
    assert set(client.expiries.values()) == {60000}
    backend.set_exact("k", "payload", ttl=5)
    assert client.strings["t:e:k"] == ("payload", 5000) and backend.get_exact("k") == "payload"


def test_redis_backend_knn_query_filters_language_and_version_and_returns_a_similarity():
    client = FakeRedis()
    client.index_exists = True
    backend = RedisBackend("redis://x", dim=3, client=client, prefix="t")
    assert backend.nearest([1.0, 0.0, 0.0], "ar", "abc123") is None
    client.docs = [MagicMock(question="the q", payload="{}", dist="0.02")]
    question, payload, similarity = backend.nearest([1.0, 0.0, 0.0], "ar", "abc123")
    text, params = client.searched
    assert "@lang:{ar}" in text and "@ver:{abc123}" in text and "KNN 1 @vec $v AS dist" in text
    assert len(params["v"]) == 12 and similarity == pytest.approx(0.98)


# ---- the knowledge tool ----

class CountingPipeline:
    def __init__(self) -> None:
        self.calls = 0

    def answer(self, question: str, lang: str) -> ChatResponse:
        self.calls += 1
        return _response()


def test_the_knowledge_tool_answers_a_repeated_question_without_running_the_pipeline():
    pipeline, (cache, _) = CountingPipeline(), _cache()
    tool = make_knowledge_tool(pipeline, cache)
    ask = lambda text: tool.handler(ChatRequest(session_id="s", message=text, lang="ar"))  # noqa: E731
    first, second, paraphrase = ask(BASE), ask(BASE), ask(CLOSE)
    assert pipeline.calls == 1 and first.answer == second.answer == paraphrase.answer


def test_without_a_cache_the_knowledge_tool_is_unchanged():
    pipeline = CountingPipeline()
    tool = make_knowledge_tool(pipeline)
    for _ in range(2):
        tool.handler(ChatRequest(session_id="s", message=BASE, lang="ar"))
    assert pipeline.calls == 2


def test_knowledge_tool_records_cache_status_and_shadow_serving(monkeypatch):
    pipeline, (cache, _) = CountingPipeline(), _cache(shadow=True)
    records = []

    @contextmanager
    def capture_trace():
        yield records.append

    monkeypatch.setattr(assistant_tools, "trace_semantic_cache", capture_trace)
    tool = make_knowledge_tool(pipeline, cache)
    ask = lambda: tool.handler(ChatRequest(session_id="s", message=BASE, lang="ar"))

    ask()
    ask()

    assert records[0]["cache_enabled"] is True
    assert records[0]["cache_status"] == "miss"
    assert records[0]["store_attempted"] is True and records[0]["stored"] is True
    assert records[1]["cache_status"] == "hit_exact"
    assert records[1]["cache_hit"] is True
    assert records[1]["served_from_cache"] is False and records[1]["shadow"] is True
    assert records[1]["shadow_answer_match"] is True
    assert records[1]["shadow_citations_match"] is True and records[1]["shadow_agree"] is True
    assert pipeline.calls == 2


def test_knowledge_tool_records_when_cache_is_disabled(monkeypatch):
    pipeline, records = CountingPipeline(), []

    @contextmanager
    def capture_trace():
        yield records.append

    monkeypatch.setattr(assistant_tools, "trace_semantic_cache", capture_trace)
    make_knowledge_tool(pipeline).handler(ChatRequest(session_id="s", message=BASE, lang="ar"))

    assert records == [{
        "cache_enabled": False,
        "cache_status": "disabled",
        "cache_hit": False,
        "served_from_cache": False,
    }]
    assert pipeline.calls == 1


# ---- the evaluation harness ----

def _items() -> list[Item]:
    return [Item("g1", "base", BASE, "ar"), Item("g1", "repeat", BASE, "ar"),
            Item("g1", "paraphrase", CLOSE, "ar"), Item("g1", "negative", OTHER_PROGRAM, "ar")]


def test_the_harness_reports_the_speedup_the_false_hits_and_the_threshold_sweep():
    table = Table({BASE: _unit(0), CLOSE: _unit(0.2), OTHER_PROGRAM: _unit(0.1)})

    def answer(question: str, lang: str) -> ChatResponse:
        import time

        time.sleep(0.02)
        page = "https://www.nti.sci.eg/up" if "Upskilling" in question else "https://www.nti.sci.eg/hr"
        return _response(page)

    rows = run_eval(_items(), answer,
                    lambda version: SemanticCache(InMemoryBackend(), table, version=lambda: version, threshold=0.95))
    summary = summarize(rows)
    by_kind = {r["kind"]: r for r in rows}
    assert by_kind["repeat"]["status"] == "hit_exact" and by_kind["paraphrase"]["status"] == "hit_semantic"
    assert by_kind["negative"]["status"] == "guard_reject"  # close in meaning, another program
    assert summary["false_hit_rate"] == 0 and summary["wrong_hits"] == 0
    assert summary["hit_rate_should_hit"] == 1.0 and summary["speedup_mean"] > 1
    assert summary["hit_mean_ms"]["after"] < summary["hit_mean_ms"]["before"]
    sweep = {s["threshold"]: s for s in summary["sweep"]}
    assert sweep[0.8]["hit_rate_should_hit"] == 1.0 and sweep[0.99]["hit_rate_should_hit"] == 0.5


def test_a_cached_answer_that_cites_other_pages_than_a_fresh_one_is_counted_as_a_wrong_hit():
    table = Table({BASE: _unit(0), CLOSE: _unit(0.1)})
    pages = {BASE: "https://www.nti.sci.eg/one", CLOSE: "https://www.nti.sci.eg/two"}  # same meaning, different pages
    rows = run_eval([Item("g", "base", BASE, "ar"), Item("g", "paraphrase", CLOSE, "ar")],
                    lambda q, lang: _response(pages[q]),
                    lambda v: SemanticCache(InMemoryBackend(), table, version=lambda: v, threshold=0.9))
    assert summarize(rows)["wrong_hits"] == 1


def test_evaluation_flags_a_different_answer_even_when_citations_match():
    table = Table({BASE: _unit(0), CLOSE: _unit(0.1)})
    rows = run_eval(
        [Item("g", "base", BASE, "ar"), Item("g", "paraphrase", CLOSE, "ar")],
        lambda q, lang: _response(answer="fresh answer" if q == CLOSE else "base answer"),
        lambda v: SemanticCache(InMemoryBackend(), table, version=lambda: v, threshold=0.9),
    )

    summary = summarize(rows)
    paraphrase = next(row for row in rows if row["kind"] == "paraphrase")
    assert paraphrase["answer_match"] is False and paraphrase["citations_match"] is True
    assert summary["wrong_hits"] == 1
    assert next(row for row in summary["sweep"] if row["threshold"] == 0.9)["wrong_output_hits"] == 1


def test_load_items_builds_repeats_and_variants_and_percentile_is_nearest_rank(tmp_path: Path):
    path = tmp_path / "set.jsonl"
    path.write_text('{"group":"g","lang":"en","base":"What is HireReady?","paraphrases":["Explain HireReady"],"negatives":["What is Upskilling?"]}\n',
                    encoding="utf-8")
    kinds = [i.kind for i in load_items(path)]
    assert kinds == ["base", "repeat", "repeat_variant", "paraphrase", "negative"]
    assert normalize_equal(load_items(path)[1].text, load_items(path)[2].text)
    assert percentile([1, 2, 3, 4, 100], 0.5) == 3 and percentile([1, 2, 3, 4, 100], 0.95) == 100


def normalize_equal(a: str, b: str) -> bool:
    return sc.normalize_query(a) == sc.normalize_query(b)