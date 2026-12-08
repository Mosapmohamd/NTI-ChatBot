import json

import csv

from app.chat.evaluation import (MANUAL_QUESTIONS, build_dataset, control_pass_rate, evaluate,
                                 normalize_url, score_item, summarize, write_review_csv)
from app.contract import ChatResponse, Citation, RetrievedChunk

URL = "https://www.nti.sci.eg/dey/HireReady.html"
OTHER = "https://www.nti.sci.eg/dey/CareerLaunch.html"


def qrow(**kw):
    base = {"query_id": "q1", "query": "مين ينفع يقدم؟", "language": "ar-EG", "split": "development",
            "answerability": "answerable", "expected_answer_conditions": [],
            "expected_apply_urls": [], "expected_recommendation_urls": [URL], "evidence_sets": []}
    return {**base, **kw}


def write(tmp_path, rows):
    p = tmp_path / "q.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return p


# ---------- dataset ----------
def test_answerable_row_becomes_answer_item_with_urls_and_arabic_lang(tmp_path):
    ds = build_dataset(write(tmp_path, [qrow()]))
    it = next(i for i in ds if i["id"] == "q1")
    assert it["expect"] == "answer" and it["lang"] == "ar" and it["expected_urls"] == [URL]
    assert it["split"] == "development"


def test_absent_is_refuse_and_other_unanswerable_kinds_are_diagnostic(tmp_path):
    rows = [qrow(query_id="a", answerability="absent"),
            qrow(query_id="b", answerability="snapshot-only"),
            qrow(query_id="c", answerability="requires live verification")]
    ds = {i["id"]: i for i in build_dataset(write(tmp_path, rows))}
    assert (ds["a"]["expect"], ds["b"]["expect"], ds["c"]["expect"]) == ("refuse", "diagnostic", "diagnostic")


def test_conditions_become_typed_facts(tmp_path):
    row = qrow(expected_answer_conditions=[294.0, URL, "Some sentence."])
    it = next(i for i in build_dataset(write(tmp_path, [row])) if i["id"] == "q1")
    assert it["facts"] == [{"type": "number", "value": "294"}, {"type": "url", "value": URL},
                           {"type": "text", "value": "Some sentence."}]


def test_expected_urls_include_evidence_pages_without_duplicates(tmp_path):
    row = qrow(expected_apply_urls=[OTHER],
               evidence_sets=[[{"source_page_url": URL}, {"source_page_url": "https://www.nti.sci.eg/x.html"}]])
    it = next(i for i in build_dataset(write(tmp_path, [row])) if i["id"] == "q1")
    assert it["expected_urls"] == [URL, OTHER, "https://www.nti.sci.eg/x.html"]


def test_manual_refusal_questions_are_added_in_both_languages_and_splits(tmp_path):
    ds = build_dataset(write(tmp_path, []))
    manual = [i for i in ds if i["source"] == "manual"]
    assert len(manual) == len(MANUAL_QUESTIONS) >= 16
    assert all(i["expect"] == "refuse" for i in manual)
    assert {i["lang"] for i in manual} == {"ar", "en"} and {i["split"] for i in manual} == {"development", "held_out"}


def test_ids_are_unique(tmp_path):
    ids = [i["id"] for i in build_dataset(write(tmp_path, [qrow()]))]
    assert len(ids) == len(set(ids))


# ---------- scoring ----------
def resp(answer="ok [1]", refused=False, urls=(URL,)):
    return ChatResponse(message_id="m", answer=answer, refused=refused,
                        citations=[Citation(title="t", url=u) for u in urls])


def chunk(url=URL):
    return RetrievedChunk(text="x", url=url, title="t", score=0.9)


def item(**kw):
    return {"id": "i", "question": "q", "lang": "en", "expect": "answer", "split": "development",
            "source": "chunking_eval", "expected_urls": [URL], "facts": [], **kw}


def test_normalize_url_ignores_case_trailing_slash_and_fragment():
    assert normalize_url("HTTPS://www.NTI.sci.eg/a/#x") == normalize_url("https://www.nti.sci.eg/a")


def test_answer_passes_when_not_refused_and_expected_url_cited():
    s = score_item(item(), resp(), [chunk()], 1.0)
    assert s["passed"] and s["retrieved_expected"] and s["cited_expected"]


def test_answer_fails_when_refused_and_marks_false_refusal():
    s = score_item(item(), resp(refused=True, urls=()), [chunk()], 1.0)
    assert not s["passed"] and s["false_refusal"] and s["retrieved_expected"]


def test_answer_fails_when_cited_url_is_not_expected():
    s = score_item(item(), resp(urls=(OTHER,)), [chunk(OTHER)], 1.0)
    assert not s["passed"] and not s["cited_expected"] and not s["retrieved_expected"]


def test_number_fact_must_appear_even_in_arabic_indic_digits():
    it = item(facts=[{"type": "number", "value": "294"}])
    assert score_item(it, resp("المدة ٢٩٤ ساعة [1]"), [chunk()], 1)["passed"]
    assert not score_item(it, resp("المدة 2940 ساعة [1]"), [chunk()], 1)["passed"]


def test_url_fact_may_appear_in_answer_or_citations():
    it = item(facts=[{"type": "url", "value": OTHER}])
    assert score_item(it, resp(urls=(URL, OTHER)), [chunk()], 1)["passed"]
    assert not score_item(it, resp(), [chunk()], 1)["passed"]


def test_text_facts_are_not_auto_scored_but_reported_for_review():
    it = item(facts=[{"type": "text", "value": "Some sentence."}])
    s = score_item(it, resp(), [chunk()], 1)
    assert s["passed"] and s["needs_review"] == ["Some sentence."]


def test_refuse_item_passes_only_when_refused():
    it = item(expect="refuse", expected_urls=[], facts=[])
    assert score_item(it, resp(refused=True, urls=()), [], 1)["passed"]
    assert not score_item(it, resp(), [chunk()], 1)["passed"]


def test_diagnostic_item_has_no_pass_fail():
    s = score_item(item(expect="diagnostic"), resp(), [chunk()], 1)
    assert s["passed"] is None


# ---------- run + summary ----------
class FakePipeline:
    def __init__(self, response, chunks):
        self.response, self.chunks = response, chunks

    def answer_with_trace(self, question, lang):
        return self.response, self.chunks


def test_evaluate_filters_by_split_and_records_latency():
    items = [item(id="a", split="development"), item(id="b", split="held_out")]
    out = evaluate(FakePipeline(resp(), [chunk()]), items, split="development")
    assert [s["id"] for s in out] == ["a"] and out[0]["latency_s"] >= 0


def test_summary_reports_rates_gate_and_false_refusals():
    scores = [
        {"expect": "answer", "passed": True, "false_refusal": False, "retrieved_expected": True, "lang": "ar", "latency_s": 1.0},
        {"expect": "answer", "passed": False, "false_refusal": True, "retrieved_expected": False, "lang": "ar", "latency_s": 3.0},
        {"expect": "refuse", "passed": True, "false_refusal": False, "retrieved_expected": False, "lang": "en", "latency_s": 2.0},
        {"expect": "diagnostic", "passed": None, "false_refusal": False, "retrieved_expected": False, "lang": "en", "latency_s": 2.0},
    ]
    s = summarize(scores)
    assert s["answer"]["pass_rate"] == 0.5 and s["answer"]["false_refusal_rate"] == 0.5
    assert s["answer"]["retrieval_hit_rate"] == 0.5
    assert s["refuse"]["pass_rate"] == 1.0 and s["diagnostic"]["count"] == 1
    assert "gate_70_percent_met" not in s  # page-level pass_rate cannot prove correctness
    assert "does not prove" in s["note"]
    assert s["by_lang"]["ar"]["answer_pass_rate"] == 0.5 and s["latency_p50_s"] == 2.0


def test_auto_checked_only_when_item_has_number_or_url_facts():
    assert score_item(item(facts=[{"type": "number", "value": "1"}]), resp("1 [1]"), [chunk()], 1)["auto_checked"]
    assert not score_item(item(facts=[{"type": "text", "value": "x"}]), resp(), [chunk()], 1)["auto_checked"]
    assert not score_item(item(), resp(), [chunk()], 1)["auto_checked"]


def test_strict_pass_rate_counts_only_auto_checked_answer_items():
    base = {"expect": "answer", "false_refusal": False, "retrieved_expected": True, "lang": "en", "latency_s": 1.0}
    s = summarize([{**base, "passed": True, "auto_checked": True},
                   {**base, "passed": False, "auto_checked": True},
                   {**base, "passed": True, "auto_checked": False}])
    assert s["answer"]["strict_count"] == 2 and s["answer"]["strict_pass_rate"] == 0.5


def test_review_csv_has_only_answered_items_with_text_facts_and_is_deterministic(tmp_path):
    items = [item(id=f"t{i}", facts=[{"type": "text", "value": f"fact {i}"}]) for i in range(6)]
    items.append(item(id="plain", facts=[]))
    scores = [score_item(it, resp(f"ans {it['id']} [1]"), [chunk()], 1) for it in items]
    scores.append({**score_item(items[0], resp(refused=True, urls=()), [chunk()], 1), "id": "t0r"})
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    write_review_csv(scores, items, a, n=4, seed=1)
    write_review_csv(scores, items, b, n=4, seed=1)
    rows = list(csv.DictReader(a.open(encoding="utf-8-sig")))
    assert a.read_bytes() == b.read_bytes()
    assert len(rows) == 4 and all(r["id"].startswith("t") and r["id"] != "t0r" for r in rows)
    assert {"question", "expected_facts", "answer", "grade"} <= set(rows[0])
    assert all(r["grade"] == "" for r in rows)


class OneChunkRetriever:
    def __init__(self, url):
        self.url = url

    def retrieve(self, q, top_k=5):
        return [RetrievedChunk(text="x", url=self.url, title="t", score=0.9)]


def test_control_baseline_answers_blindly_so_a_real_model_must_beat_it():
    items = [item(id="a"), item(id="b", expected_urls=[OTHER]), item(id="c", expect="refuse", expected_urls=[])]
    c = control_pass_rate(OneChunkRetriever(URL), items)
    assert c["answer_pass_rate"] == 0.5 and c["refuse_pass_rate"] == 0.0


def test_build_can_use_another_query_file_and_dataset_path(tmp_path, capsys):
    """Lets us score the exact queries the retrieval team used (docs/retrieval_eval_queries_expanded.jsonl)."""
    import json
    from app.chat import evaluation as ev
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({
        "query_id": "x1", "query": "What is DEY?", "language": "en", "split": "development",
        "answerability": "answerable", "expected_answer_conditions": ["A program."],
        "expected_recommendation_urls": ["https://www.nti.sci.eg/dey.html"], "expected_apply_urls": [],
        "evidence_sets": []}) + "\n", encoding="utf-8")
    out = tmp_path / "gen.jsonl"
    ev.main(["--build", "--queries", str(q), "--dataset", str(out)])
    ids = [json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()]
    assert ids[0] == "x1" and len(ids) == 1 + len(ev.MANUAL_QUESTIONS)
    assert ev.DATASET.read_text(encoding="utf-8").count("\n") != len(ids)  # default file untouched


def test_control_only_run_needs_no_llm_and_reports_gate_behaviour(tmp_path, monkeypatch, capsys):
    """Qwen-free check of retriever + adapter + MIN_SCORE gate on a whole dataset."""
    import json
    from app.chat import demo, evaluation as ev
    from app.contract import RetrievedChunk

    class R:
        def retrieve(self, q, top_k=5):
            return [RetrievedChunk(text="t", url="https://www.nti.sci.eg/a.html", title="T", score=0.9, kind="page")]

    monkeypatch.setattr(demo, "make_retriever", lambda kind="stub": R())
    monkeypatch.setattr(ev, "OllamaLLM", None, raising=False)  # must not be touched
    ds = tmp_path / "d.jsonl"
    ds.write_text(json.dumps({"id": "a1", "question": "q", "lang": "en", "expect": "answer", "split": "development",
                              "source": "t", "expected_urls": ["https://www.nti.sci.eg/a.html"], "facts": []}) + "\n",
                  encoding="utf-8")
    ev.main(["--run", "--control-only", "--dataset", str(ds), "--retriever", "hybrid"])
    out = json.loads(capsys.readouterr().out)
    assert out["summary"]["answer"]["count"] == 1 and "false_refusal_rate" in out["summary"]["answer"]


def test_top_score_is_recorded_and_summarised_per_group():
    """To choose MIN_SCORE from data: how high do answerable vs out-of-scope questions score?"""
    from app.chat import evaluation as ev
    from app.contract import ChatResponse, RetrievedChunk

    def sc(expect, top):
        item = {"id": "i", "expect": expect, "lang": "en", "split": "development", "source": "t",
                "expected_urls": [], "facts": []}
        chunks = [RetrievedChunk(text="t", url="https://www.nti.sci.eg/a.html", title="T", score=s, kind="page")
                  for s in (top, top / 2)]
        resp = ChatResponse(answer="x", citations=[], refused=True, language="en", message_id="m")
        return ev.score_item(item, resp, chunks, 0.1)

    rows = [sc("answer", 0.8), sc("answer", 0.6), sc("refuse", 0.5), sc("refuse", 0.3)]
    assert rows[0]["top_score"] == 0.8
    s = ev.summarize(rows)["top_score"]
    assert s["answer"]["min"] == 0.6 and s["refuse"]["max"] == 0.5 and s["refuse"]["median"] == 0.4
