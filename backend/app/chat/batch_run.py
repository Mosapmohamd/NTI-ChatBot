"""Run a text file of questions (one per line) through the pipeline and save the results as JSON.

    cd backend
    python -m app.chat.batch_run ../evals/questions_500.txt --out ../evals/reports/batch_results.json

Needs Qdrant (indexed) and Ollama running. With --url it uses the running test UI instead, so the
models are not loaded a second time (use this when the machine is short on RAM). Identical questions are run once (temperature is 0, so
the answer would be the same) and counted in `count`; use --no-dedupe to run every line.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from app.chat.demo import detect_lang
from app.contract import ChatResponse, RetrievedChunk


def load_questions(path) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


class HttpPipeline:
    """Talks to an already running test UI (/debug/chat) instead of loading the models again."""

    def __init__(self, client):
        self.client = client
        self.llm = SimpleNamespace(last_reply=None)

    def answer_with_trace(self, question: str, lang: str):
        r = self.client.post("/debug/chat", json={"message": question, "lang": lang})
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        d = r.json()
        self.llm.last_reply = d.get("raw_reply")
        chunks = [RetrievedChunk(text=c["text"], url=c["url"], title=c["title"], score=c["score"])
                  for c in d["chunks"]]
        return ChatResponse(**d["response"]), chunks


def _run_one(pipeline, question: str) -> dict:
    lang = detect_lang(question)
    llm = getattr(pipeline, "llm", None)
    if hasattr(llm, "last_reply"):
        llm.last_reply = None
    row = {"question": question, "lang": lang, "answer": None, "refused": None, "citations": [],
           "chunks": [], "raw_reply": None, "latency_ms": None, "error": None}
    start = time.perf_counter()
    try:
        response, chunks = pipeline.answer_with_trace(question, lang)
        row.update(answer=response.answer, refused=response.refused,
                   citations=[c.model_dump() for c in response.citations],
                   chunks=[{"title": c.title, "url": c.url, "score": c.score} for c in chunks],
                   raw_reply=getattr(llm, "last_reply", None))
    except Exception as exc:  # keep going: one bad question must not lose the other results
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return row


def run_batch(pipeline, questions: list[str], dedupe: bool = True, progress=None) -> list[dict]:
    if dedupe:
        counts: dict[str, int] = {}
        for q in questions:
            counts[q] = counts.get(q, 0) + 1
        todo = list(counts.items())
    else:
        todo = [(q, 1) for q in questions]
    rows = []
    for i, (q, n) in enumerate(todo, 1):
        row = _run_one(pipeline, q)
        row["count"] = n
        rows.append(row)
        if progress:
            progress(i, len(todo), row)
    return rows


def main(argv=None, pipeline=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", help="text file, one question per line")
    ap.add_argument("--out", default="batch_results.json")
    ap.add_argument("--url", help="use a running test UI, e.g. http://localhost:8000 (loads no models here)")
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N questions (after dedupe)")
    args = ap.parse_args(argv)

    questions = load_questions(args.questions)
    if pipeline is None and args.url:
        import httpx
        pipeline = HttpPipeline(httpx.Client(base_url=args.url, timeout=300))
    elif pipeline is None:
        from app.debug_ui import build_pipeline
        pipeline = build_pipeline()

    def show(i, n, row):
        status = "ERROR" if row["error"] else ("refused" if row["refused"] else "answered")
        print(f"[{i}/{n}] {status} {row['latency_ms']:.0f} ms  {row['question'][:60]}",
              file=sys.stderr, flush=True)

    if args.limit:
        seen = list(dict.fromkeys(questions)) if not args.no_dedupe else questions
        keep = set(seen[:args.limit])
        questions = [q for q in questions if q in keep]
    rows = run_batch(pipeline, questions, dedupe=not args.no_dedupe, progress=show)
    out = {"total_lines": len(questions), "unique_questions": len(set(questions)),
           "answered": sum(1 for r in rows if r["refused"] is False),
           "refused": sum(1 for r in rows if r["refused"]),
           "errors": sum(1 for r in rows if r["error"]), "results": rows}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} results to {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
