import json

from app.chat.stub_retriever import KeywordRetriever


def write(tmp_path, rows):
    p = tmp_path / "chunks.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


def row(i, text, indexable=True):
    return {"id": i, "text": text, "embedding_text": text, "title": f"T{i}",
            "source_url": f"https://www.nti.sci.eg/{i}.html", "indexable": indexable}


def test_ranks_chunk_containing_query_terms_first(tmp_path):
    p = write(tmp_path, [row("a", "cybersecurity track for graduates"),
                         row("b", "cybersecurity summer training")])
    out = KeywordRetriever(p).retrieve("cybersecurity graduates", top_k=2)
    assert [c.title for c in out] == ["Ta", "Tb"] and out[0].score > out[1].score


def test_scores_are_between_zero_and_one(tmp_path):
    p = write(tmp_path, [row("a", "alpha beta gamma")])
    out = KeywordRetriever(p).retrieve("alpha beta", top_k=1)
    assert 0 < out[0].score <= 1


def test_skips_non_indexable_chunks(tmp_path):
    p = write(tmp_path, [row("a", "alpha", indexable=False)])
    assert KeywordRetriever(p).retrieve("alpha") == []


def test_no_overlap_returns_empty(tmp_path):
    p = write(tmp_path, [row("a", "alpha")])
    assert KeywordRetriever(p).retrieve("zzz") == []
