import hashlib
import json
from collections import Counter, defaultdict

import pytest

from backend.app.ingestion import chunking as c
from evals.chunking_benchmark import SNAPSHOT, evidence_mask, min_cover


@pytest.fixture(scope="module")
def canonical():
    return c.read_records(c.DEFAULT_INPUT)


def test_authoritative_snapshot_and_deterministic_structured_chunks(canonical):
    assert hashlib.sha256(c.DEFAULT_INPUT.read_bytes()).hexdigest() == SNAPSHOT
    cfg = c.ChunkConfig("hybrid", 384, 48)
    tokenizer = c.UnicodeTokenizer()
    chunks = c.build_structured_chunks(canonical, cfg, tokenizer, "source.jsonl", SNAPSHOT)
    assert chunks == c.build_structured_chunks(canonical, cfg, tokenizer, "source.jsonl", SNAPSHOT)
    assert len(chunks) == len({chunk["chunk_id"] for chunk in chunks})
    records = {r["id"]: r for r in canonical}
    assert len(records) == 372
    assert Counter(r["record_type"] for r in canonical) == {
        "track": 140, "category": 75, "initiative": 27, "initiative_section": 31,
        "faq_pair": 93, "faq": 5, "shared_module": 1,
    }
    assert len({r["initiative_id"] for r in canonical}) == 25
    assert len({r["source_page_url"] for r in canonical}) == 248
    assert len({r["website_target_id"] for r in canonical if r["record_type"] == "track"}) == 140
    assert sum(len(r["category_memberships"]) for r in canonical if r["record_type"] == "track") == 413

    by_record = defaultdict(list)
    for chunk in chunks:
        record = records[chunk["record_id"]]
        by_record[record["id"]].append(chunk)
        lo, hi = chunk["source_span"]
        assert chunk["text"] == record["text"][lo:hi]
        for name in (
            "record_type", "initiative_id", "parent_id", "recommendation_url", "source_url",
            "source_page_url", "apply_url", "category_memberships", "website_target_id",
            "registration_status", "metadata", "links",
        ):
            assert chunk.get(name) == record.get(name)
        if chunk["indexable"]:
            assert tokenizer.count("passage: " + chunk["embedding_text"]) == chunk["embedding_token_count"]
            assert chunk["embedding_token_count"] <= cfg.budget
        for entry in chunk["shared_modules"]:
            assert records[entry["id"]]["record_type"] == "shared_module"
        if chunk["parent_id"]:
            assert records[chunk["parent_id"]]["initiative_id"] == chunk["initiative_id"]
    assert set(by_record) == set(records)
    for record_id, group in by_record.items():
        record = records[record_id]
        assert all(any(lo <= i < hi for lo, hi in (ch["source_span"] for ch in group))
                   for i, char in enumerate(record["text"]) if not char.isspace())
        if record["record_type"] == "faq_pair":
            chunk, = group
            assert chunk["text"] == record["text"]
            assert chunk["indexable"]
            assert record["initiative"] in chunk["embedding_text"]
        if record["record_type"] == "faq":
            parent, = group
            assert parent["indexing_policy"] == "parent_only"
            assert parent["embedding_text"] is None
        for idx, chunk in enumerate(group):
            assert chunk["previous_chunk_id"] == (group[idx-1]["id"] if idx else None)
            assert chunk["next_chunk_id"] == (group[idx+1]["id"] if idx+1 < len(group) else None)


def test_large_arabic_table_repeats_header_without_changing_source():
    table_rows = [f"| برنامج {i} | دورة تدريبية مدتها خمسة أسابيع |" for i in range(16)]
    header = "| المبادرة | الشروط |\n| --- | --- |\n"
    text = "## بيانات التدريب\n\n" + header + "\n".join(table_rows)
    record = {"id":"table", "text":text, "record_type":"initiative_section",
              "initiative":"تدريب", "metadata":{"source_format":"pdf"}, "title":"التدريب"}
    chunks = c.build_structured_chunks([record], c.ChunkConfig("hybrid",100,0),
                                      c.UnicodeTokenizer(), "fixture", SNAPSHOT)
    assert len(chunks) > 1
    assert any(chunk["table_header_repeated"] and header in chunk["embedding_text"] for chunk in chunks)
    for chunk in chunks:
        start, end = chunk["source_span"]
        assert chunk["text"] == text[start:end]
        assert chunk["embedding_token_count"] <= 100
    assert all(any(row in ch["text"] for ch in chunks) for row in table_rows)


def test_oversized_atomic_faq_is_retained_and_excluded():
    record = {"id":"faq", "record_type":"faq_pair", "text":"What is the answer?\n" * 70}
    chunk, = c.build_structured_chunks([record], c.ChunkConfig("hybrid",40,0),
                                      c.UnicodeTokenizer(), "fixture", SNAPSHOT)
    assert chunk["text"] == record["text"]
    assert chunk["indexing_policy"] == "oversized_atomic"
    assert not chunk["indexable"]


def test_budget_exceeding_model_limit_rejected():
    tokenizer = c.UnicodeTokenizer()
    tokenizer.limit = 512
    with pytest.raises(ValueError, match="exceeds model limit"):
        c.build_structured_chunks([], c.ChunkConfig("hybrid", 768, 96), tokenizer, "fixture", SNAPSHOT)


def test_frozen_annotations_reference_exact_source_evidence(canonical):
    queries = c.read_records(c.ROOT / "evals/chunking_eval_queries.jsonl")
    records = {r["id"]: r for r in canonical}
    groups = defaultdict(set)
    assert len(queries) == 124
    for query in queries:
        assert query["source_sha256"] == SNAPSHOT
        groups[query["intent_group"]].add(query["split"])
        for evidence_set in query["evidence_sets"]:
            for unit in evidence_set:
                record = records[unit["record_id"]]
                assert record["section_hash"] == unit["section_hash"]
                if "span" in unit:
                    start, end = unit["span"]
                    assert record["text"][start:end] == unit["quote"]
                else:
                    node = record
                    for key in unit["path"]:
                        node = node[key]
                    assert node == unit["value"]
    assert all(len(splits) == 1 for splits in groups.values())


def test_oracle_uses_provenance_and_exact_cover():
    units = [{"record_id":"r", "span":[1,4]},
             {"record_id":"r", "path":["metadata","total_hours"],"value":90}]
    chunk = {"record_id":"r","source_span":[0,5],"metadata":{"total_hours":90}}
    assert evidence_mask(chunk, units, False) == 1
    assert evidence_mask(chunk, units, True) == 3
    assert evidence_mask({**chunk,"record_id":"other"}, units, True) == 0
    assert min_cover([1,2,6],7) == 2
    assert min_cover([1,2],7) is None
