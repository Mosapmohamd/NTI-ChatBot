"""Run a text file of questions (one per line) through the chatbot and save a CSV.

    cd backend
    python run_questions.py questions.txt                  # full run (needs Ollama + Qdrant)
    python run_questions.py questions.txt --retrieval-only # fast: no LLM, shows what was retrieved
    python run_questions.py questions.txt --limit 10       # first 10 unique questions
    python run_questions.py questions.txt --retriever stub # offline keyword retriever

Duplicate lines are run once. Results are written after every question, so a
Ctrl+C or a crash keeps what was already done. Open the CSV in Excel.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

from app.chat.demo import detect_lang, make_retriever
from app.chat.rag_pipeline import RagPipeline
from app.config import MIN_SCORE


def read_questions(path: Path) -> list[str]:
    seen, out = set(), []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        # tolerate "12\tquestion" or "12  question" line-numbered input
        parts = line.split("\t", 1)
        q = (parts[1] if len(parts) == 2 and parts[0].strip().isdigit() else line).strip()
        if q and q not in seen:
            seen.add(q)
            out.append(q)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="CSV path (default: results_<time>.csv)")
    ap.add_argument("--retriever", choices=["stub", "hybrid"], default="hybrid")
    ap.add_argument("--retrieval-only", action="store_true", help="skip the LLM; only show retrieved chunks")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)

    questions = read_questions(args.file)[: args.limit]
    out = args.out or Path(f"results_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    retriever = make_retriever(args.retriever)
    pipeline = None
    if not args.retrieval_only:
        from app.chat.llm import OllamaLLM
        pipeline = RagPipeline(retriever, OllamaLLM(timeout=600))

    print(f"{len(questions)} unique questions -> {out}")
    refused_n = 0
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["#", "question", "refused", "answer", "citations", "top_score",
                    "passed_gate", "top_chunks", "latency_s", "error"])
        for i, q in enumerate(questions, 1):
            lang, t0 = detect_lang(q), time.perf_counter()
            refused = answer = cites = error = ""
            try:
                if pipeline:
                    resp, chunks = pipeline.answer_with_trace(q, lang)
                    refused, answer = resp.refused, resp.answer
                    cites = " ; ".join(c.url for c in resp.citations)
                    refused_n += bool(resp.refused)
                else:
                    chunks = retriever.retrieve(q, 8)
            except Exception as exc:  # keep going; record the failure
                chunks, error = [], f"{type(exc).__name__}: {exc}"
            top = max((c.score for c in chunks), default=0.0)
            top_chunks = " | ".join(f"{c.title} ({c.score:.2f})" for c in chunks[:4])
            lat = round(time.perf_counter() - t0, 1)
            w.writerow([i, q, refused, answer, cites, round(top, 3), top >= MIN_SCORE,
                        top_chunks, lat, error])
            f.flush()
            status = "ERROR" if error else ("refused" if refused is True else "ok")
            print(f"[{i}/{len(questions)}] {status:7} {lat:>5}s  {q[:60]}")
    if pipeline:
        print(f"\nDone. refused {refused_n}/{len(questions)}. Saved: {out}")
    else:
        print(f"\nDone. Saved: {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()