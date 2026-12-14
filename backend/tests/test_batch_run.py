import json

from app.chat.batch_run import load_questions, main, run_batch
from app.contract import ChatResponse, Citation, RetrievedChunk


class FakeLLM:
    last_reply = None


class FakePipeline:
    def __init__(self, fail_on=None):
        self.llm = FakeLLM()
        self.fail_on = fail_on
        self.calls = []

    def answer_with_trace(self, question, lang):
        self.calls.append((question, lang))
        if question == self.fail_on:
            raise RuntimeError("ollama down")
        self.llm.last_reply = "ans [1]"
        chunk = RetrievedChunk(text="t", url="https://nti.sci.eg/a", title="A", score=0.6)
        resp = ChatResponse(message_id="m", answer="ans [1]", refused=False,
                            citations=[Citation(title="A", url="https://nti.sci.eg/a")])
        return resp, [chunk]


def test_load_questions_skips_blank_lines_and_strips(tmp_path):
    f = tmp_path / "q.txt"
    f.write_text("  a \n\nb\n   \n", encoding="utf-8")
    assert load_questions(f) == ["a", "b"]


def test_duplicates_run_once_and_are_counted():
    p = FakePipeline()
    rows = run_batch(p, ["hi", "ايه؟", "hi", "hi"])
    assert [r["question"] for r in rows] == ["hi", "ايه؟"]
    assert [r["count"] for r in rows] == [3, 1]
    assert p.calls == [("hi", "en"), ("ايه؟", "ar")]


def test_no_dedupe_runs_every_line():
    rows = run_batch(FakePipeline(), ["hi", "hi"], dedupe=False)
    assert len(rows) == 2


def test_row_has_answer_citations_chunks_raw_reply_and_latency():
    row = run_batch(FakePipeline(), ["hi"])[0]
    assert row["answer"] == "ans [1]" and row["refused"] is False
    assert row["citations"] == [{"title": "A", "url": "https://nti.sci.eg/a"}]
    assert row["chunks"][0]["score"] == 0.6
    assert row["raw_reply"] == "ans [1]" and row["latency_ms"] >= 0 and row["error"] is None


def test_one_failure_is_recorded_and_the_batch_continues():
    rows = run_batch(FakePipeline(fail_on="bad"), ["bad", "ok"])
    assert "ollama down" in rows[0]["error"] and rows[0]["answer"] is None
    assert rows[1]["error"] is None


def test_main_writes_utf8_json_file(tmp_path):
    q = tmp_path / "q.txt"
    q.write_text("ايه الشروط؟\nhi\n", encoding="utf-8")
    out = tmp_path / "out.json"
    main([str(q), "--out", str(out)], pipeline=FakePipeline())
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["total_lines"] == 2 and data["unique_questions"] == 2
    assert data["results"][0]["question"] == "ايه الشروط؟"
    assert "ايه الشروط" in out.read_text(encoding="utf-8")  # not \u-escaped


def test_http_pipeline_runs_questions_through_a_running_server():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.chat.batch_run import HttpPipeline
    from app.debug_ui import create_router
    from tests.test_debug_ui import RecordingFake

    app = FastAPI()
    app.include_router(create_router(lambda: RecordingFake(
        "65000 [1]", chunks=[RetrievedChunk(text="t", url="https://nti.sci.eg/a", title="A", score=0.7)])))
    rows = run_batch(HttpPipeline(TestClient(app)), ["hi"])
    assert rows[0]["error"] is None and rows[0]["answer"] == "ok [1]"
    assert rows[0]["raw_reply"] == "65000 [1]" and rows[0]["chunks"][0]["score"] == 0.7


def test_http_pipeline_reports_server_errors():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.chat.batch_run import HttpPipeline
    from app.debug_ui import create_router
    from tests.test_debug_ui import FakePipeline

    app = FastAPI()
    app.include_router(create_router(lambda: FakePipeline(exc=RuntimeError("ollama down"))))
    rows = run_batch(HttpPipeline(TestClient(app)), ["hi"])
    assert "502" in rows[0]["error"] and "ollama down" in rows[0]["error"]
