"""Development-only retriever over chunks.jsonl (keyword overlap, English only).
Replaced by the Qdrant hybrid retriever; same retrieve() signature."""

import json
import math
import re
from collections import Counter
from pathlib import Path

from app.contract import RetrievedChunk

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class KeywordRetriever:
    def __init__(self, chunks_path: Path):
        rows = [json.loads(l) for l in Path(chunks_path).read_text(encoding="utf-8").splitlines()
                if l.strip()]
        self.rows = [r for r in rows if r.get("indexable", True)]
        self.tokens = [set(_tokens(r.get("embedding_text") or r["text"])) for r in self.rows]
        df = Counter(t for toks in self.tokens for t in toks)
        n = max(len(self.rows), 1)
        self.idf = {t: math.log(1 + n / c) for t, c in df.items()}

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        q = set(_tokens(query))
        total = sum(self.idf.get(t, 0.0) for t in q) or 1.0
        scored = []
        for row, toks in zip(self.rows, self.tokens):
            s = sum(self.idf[t] for t in q & toks) / total
            if s > 0:
                scored.append((s, row))
        scored.sort(key=lambda x: -x[0])
        return [RetrievedChunk(text=r["text"], url=r["source_url"], title=r["title"],
                               score=round(s, 4), kind="faq" if r.get("record_type") == "faq" else "page")
                for s, r in scored[:top_k]]
