"""Try the pipeline end to end from a terminal (needs Ollama running).

    cd backend
    python -m app.chat.demo "Who can apply to the DEY Career Launch program?"
"""

import argparse
import re
import sys
from pathlib import Path

from app.chat.llm import OllamaLLM
from app.chat.rag_pipeline import RagPipeline
from app.chat.stub_retriever import KeywordRetriever

CHUNKS = Path(__file__).resolve().parents[3] / "data" / "chunked" / "chunks.jsonl"
_ARABIC = re.compile(r"[؀-ۿ]")


def detect_lang(text: str) -> str:
    return "ar" if _ARABIC.search(text) else "en"


def main(argv=None, pipeline=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--lang", choices=["ar", "en"])
    args = ap.parse_args(argv)
    pipeline = pipeline or RagPipeline(KeywordRetriever(CHUNKS), OllamaLLM())
    resp = pipeline.answer(args.question, args.lang or detect_lang(args.question))
    sys.stdout.reconfigure(encoding="utf-8")
    print(resp.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
