import hashlib
import json
from collections import Counter, defaultdict

import pytest

from backend.app.ingestion import chunking as c
from evals.chunking_benchmark import SNAPSHOT, evidence_mask, min_cover


@pytest.fixture(scope="module")
def canonical():
    return c.read_records(c.DEFAULT_INPUT)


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


def test_oracle_uses_provenance_and_exact_cover():
    units = [{"record_id":"r", "span":[1,4]},
             {"record_id":"r", "path":["metadata","total_hours"],"value":90}]
    chunk = {"record_id":"r","source_span":[0,5],"metadata":{"total_hours":90}}
    assert evidence_mask(chunk, units, False) == 1
    assert evidence_mask(chunk, units, True) == 3
    assert evidence_mask({**chunk,"record_id":"other"}, units, True) == 0
    assert min_cover([1,2,6],7) == 2
    assert min_cover([1,2],7) is None
