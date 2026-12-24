"""Did the semantic cache help, and did it stay correct?   (before / after, with the numbers)

    cd backend
    python eval_semantic_cache.py cache_eval_set.jsonl                  # real pipeline + Redis
    python eval_semantic_cache.py cache_eval_set.jsonl --backend memory # no Redis needed
    python eval_semantic_cache.py cache_eval_set.jsonl --simulate       # offline dry run of the harness

How it measures (the knowledge tool's path: retrieval + generation, the part the cache replaces):

1. BEFORE: every question goes through the real `RagPipeline.answer` with no cache. Its latency and
   the pages it cited are recorded.
2. The cache is filled with the answers to the *base* questions (a new, empty version namespace each
   run, so nothing is left over from an earlier run).
3. AFTER: every other question (paraphrases, repeats, and look-alike questions that must NOT share
   an answer) is looked up. A hit costs the lookup; a miss costs the lookup plus the baseline
   answer time (the compute is unchanged by the cache, so it is not run twice).

Every lookup also records the nearest cached question and its similarity, hit or not, which gives
the THRESHOLD SWEEP: for each threshold, the hit rate on questions that should hit and the false-hit
rate on questions that should not. Pick the highest hit rate with 0 false hits.

A hit is *correct* when both its normalized answer text and citation URLs match a fresh answer to
that very question. A hit on a question that must not share an answer is a false hit. The
threshold sweep also rejects thresholds that produce any wrong answer or citation match.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.cache.semantic_cache import (
    InMemoryBackend,
    Lookup,
    RedisBackend,
    SemanticCache,
    normalize_query,
)
from app.contract import ChatResponse

THRESHOLDS = [round(0.80 + 0.01 * i, 2) for i in range(0, 20)]  # 0.80 .. 0.99


@dataclass(frozen=True)
class Item:
    group: str
    kind: str  # base | paraphrase | repeat | repeat_variant | negative
    text: str
    lang: str

    @property
    def should_hit(self) -> bool:
        return self.kind != "negative"


def load_items(path: Path) -> list[Item]:
    """Groups of one base question, its paraphrases and its look-alike negatives (JSON lines)."""
    items: list[Item] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        lang, base = g.get("lang", "ar"), g["base"]
        items.append(Item(g["group"], "base", base, lang))
        items.append(Item(g["group"], "repeat", base, lang))
        items.append(Item(g["group"], "repeat_variant", f"  {base.rstrip('?؟ ')}  ؟ " if lang == "ar" else f"{base.rstrip('? ').lower()} ?", lang))
        items += [Item(g["group"], "paraphrase", p, lang) for p in g.get("paraphrases", [])]
        items += [Item(g["group"], "negative", n, lang) for n in g.get("negatives", [])]
    return items


def urls(response: ChatResponse) -> frozenset[str]:
    return frozenset(c.url for c in response.citations)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


Baseline = dict[tuple[str, str], tuple[float, ChatResponse]]


def _rate_limit_wait(exc: Exception, attempt: int) -> float | None:
    """Seconds to wait if `exc` is an HTTP 429 (the LLM provider's rate limit), else None."""
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) != 429:
        return None
    try:
        return max(1.0, float(response.headers.get("retry-after", "")))
    except (TypeError, ValueError, AttributeError):
        return min(120.0, 5.0 * 2**attempt)


def timed_answer(
    answer: Callable[[str, str], ChatResponse],
    text: str,
    lang: str,
    *,
    max_retries: int = 8,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> tuple[float, ChatResponse] | None:
    """(milliseconds, response) of ONE successful call, or None if it never succeeded.

    A 429 is waited out and retried; the waiting is NOT part of the measured time (only the call
    that succeeded is timed), so the provider's rate limit does not pollute the latency."""
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            response = answer(text, lang)
        except Exception as exc:
            wait = _rate_limit_wait(exc, attempt)
            if wait is None or attempt == max_retries:
                log(f"  ! skipped ({type(exc).__name__}: {exc})")
                return None
            log(f"  rate limited (429), waiting {wait:.0f}s then retrying ({attempt + 1}/{max_retries})")
            sleep(wait)
            continue
        return (time.perf_counter() - t0) * 1000.0, response
    return None


def collect_baseline(
    items: list[Item],
    answer: Callable[[str, str], ChatResponse],
    *,
    repeats: int = 1,
    delay: float = 0.0,
    resume_file: Path | None = None,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> Baseline:
    """BEFORE: the pipeline alone, once per distinct question (median of `repeats` timings).

    Every finished question is appended to `resume_file` at once; a rerun reads it and only asks
    what is missing, so a rate limit or a crash does not cost the questions already answered."""
    done: Baseline = {}
    if resume_file is not None and resume_file.exists():
        for line in resume_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[(row["text"], row["lang"])] = (row["ms"], ChatResponse.model_validate(row["response"]))
    # A respelled repeat of a base question is the same question: it shares the base's answer and
    # timing instead of costing the provider (and the rate limit) another generation.
    variants = [i for i in items if i.kind == "repeat_variant"]
    distinct = list(dict.fromkeys((i.text, i.lang) for i in items if i.kind != "repeat_variant"))
    for number, (text, lang) in enumerate(distinct, 1):
        if (text, lang) in done:
            continue
        log(f"[{number}/{len(distinct)}] {text[:70]}")
        timings, first = [], None
        for _ in range(repeats):
            result = timed_answer(answer, text, lang, sleep=sleep, log=log)
            if result is None:
                break
            timings.append(result[0])
            first = first or result[1]
        if not timings or first is None:
            continue
        done[(text, lang)] = (statistics.median(timings), first)
        if resume_file is not None:
            with open(resume_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"text": text, "lang": lang, "ms": done[(text, lang)][0],
                                    "response": first.model_dump(mode="json")}, ensure_ascii=False) + "\n")
        if delay:
            sleep(delay)
    for variant in variants:
        base = next((i for i in items if i.group == variant.group and i.kind == "base"), None)
        if base is not None and (base.text, base.lang) in done:
            done[(variant.text, variant.lang)] = done[(base.text, base.lang)]
    return done


def run_eval(
    items: list[Item],
    answer: Callable[[str, str], ChatResponse] | None,
    make_cache: Callable[[str], SemanticCache],
    *,
    repeats: int = 1,
    seed: int = 7,
    baseline: Baseline | None = None,
) -> list[dict[str, Any]]:
    """One row per item with the before and after measurements.

    A question the pipeline never answered is left out, and so is every question of a group whose
    base question has no answer (the cache could not be filled for that group)."""
    if baseline is None:
        baseline = collect_baseline(items, answer, repeats=repeats)  # type: ignore[arg-type]
    answered = {g for g in {i.group for i in items}
                if any(i.kind == "base" and (i.text, i.lang) in baseline for i in items if i.group == g)}
    dropped = [i for i in items if (i.text, i.lang) not in baseline or i.group not in answered]
    if dropped:
        print(f"left out {len(dropped)} of {len(items)} questions with no baseline answer")
    items = [i for i in items if i not in dropped]

    # the cache: a fresh version namespace, filled with the base questions' answers
    cache = make_cache(uuid.uuid4().hex[:12])
    group_of = {normalize_query(i.text): i.group for i in items if i.kind == "base"}
    rows: list[dict[str, Any]] = []
    for item in (i for i in items if i.kind == "base"):
        ms, response = baseline[(item.text, item.lang)]
        lookup = cache.lookup(item.text, item.lang)
        stored = cache.store(item.text, item.lang, response, lookup.vector)
        rows.append(_row(item, lookup, ms, response, response, group_of, after_ms=lookup.lookup_ms + ms,
                         stored=stored))

    # AFTER: everything else, in a fixed random order
    rest = [i for i in items if i.kind != "base"]
    random.Random(seed).shuffle(rest)
    for item in rest:
        ms, fresh = baseline[(item.text, item.lang)]
        lookup = cache.lookup(item.text, item.lang)
        served = lookup.response if lookup.hit else fresh
        after_ms = lookup.lookup_ms + (0.0 if lookup.hit else ms)
        rows.append(_row(item, lookup, ms, fresh, served, group_of, after_ms=after_ms))
    return rows


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


def _row(item: Item, lookup: Lookup, before_ms: float, fresh: ChatResponse, served: ChatResponse | None,
         group_of: dict[str, str], *, after_ms: float, stored: bool | None = None) -> dict[str, Any]:
    matched_group = group_of.get(normalize_query(lookup.matched_question)) if lookup.matched_question else None
    served_urls = urls(served) if lookup.hit and served is not None else frozenset()
    candidate = lookup.response
    if candidate is None and lookup.candidate_payload is not None:
        candidate = ChatResponse.model_validate_json(lookup.candidate_payload)
    candidate_urls = urls(candidate) if candidate is not None else frozenset()
    candidate_answer_match = (
        normalize_query(candidate.answer) == normalize_query(fresh.answer) if candidate is not None else None
    )
    candidate_citations_match = candidate_urls == urls(fresh) if candidate is not None else None
    answer_match = candidate_answer_match if lookup.hit else None
    citations_match = candidate_citations_match if lookup.hit else None
    return {
        "group": item.group, "kind": item.kind, "lang": item.lang, "question": item.text,
        "status": lookup.status, "hit": lookup.hit, "similarity": lookup.similarity,
        "guard_ok": lookup.guard_ok, "matched_question": lookup.matched_question, "matched_group": matched_group,
        "lookup_ms": round(lookup.lookup_ms, 2), "before_ms": round(before_ms, 2), "after_ms": round(after_ms, 2),
        "should_hit": item.should_hit,
        "answer_match": answer_match, "citations_match": citations_match,
        "correct": answer_match and citations_match if lookup.hit else None,
        "candidate_answer_match": candidate_answer_match,
        "candidate_citations_match": candidate_citations_match,
        "candidate_correct": (
            candidate_answer_match and candidate_citations_match if candidate is not None else None
        ),
        "url_jaccard": round(_jaccard(served_urls, urls(fresh)), 2) if lookup.hit and served is not None else None,
        "stored": stored,  # base rows only: False = the answer was not cacheable (refusal, no sources, ...)
        "cached_urls": " | ".join(sorted(served_urls)),
        "fresh_urls": " | ".join(sorted(urls(fresh))),
        "cached_answer": (served.answer[:500] if lookup.hit and served is not None else ""),
        "candidate_urls": " | ".join(sorted(candidate_urls)),
        "candidate_answer": candidate.answer[:500] if candidate is not None else "",
        "fresh_answer": fresh.answer[:500],
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    queries = [r for r in rows if r["kind"] != "base"]
    before = [r["before_ms"] for r in queries]
    after = [r["after_ms"] for r in queries]
    should_hit = [r for r in queries if r["should_hit"]]
    should_miss = [r for r in queries if not r["should_hit"]]
    hits = [r for r in queries if r["hit"]]
    misses = [r for r in queries if not r["hit"]]

    def lat(values: list[float]) -> dict[str, float]:
        return {"mean": statistics.fmean(values) if values else float("nan"),
                "p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}

    by_kind = {}
    for kind in sorted({r["kind"] for r in queries}):
        group = [r for r in queries if r["kind"] == kind]
        by_kind[kind] = {"n": len(group), "hit_rate": sum(r["hit"] for r in group) / len(group),
                         "before_mean_ms": statistics.fmean(r["before_ms"] for r in group),
                         "after_mean_ms": statistics.fmean(r["after_ms"] for r in group)}
    sweep = []
    for t in THRESHOLDS:
        def decided(r: dict[str, Any], t: float = t) -> bool:
            return r["status"] == "hit_exact" or (
                r["similarity"] is not None and r["similarity"] >= t and bool(r["guard_ok"]))

        good = sum(decided(r) and r["matched_group"] == r["group"] for r in should_hit)
        wrong = sum(decided(r) and r["matched_group"] != r["group"] for r in should_hit)
        wrong_output = sum(decided(r) and r["candidate_correct"] is False for r in should_hit)
        false = sum(decided(r) for r in should_miss)
        sweep.append({"threshold": t,
                      "hit_rate_should_hit": good / len(should_hit) if should_hit else float("nan"),
                      "wrong_group_hits": wrong, "wrong_output_hits": wrong_output,
                      "false_hits_on_negatives": false,
                      "false_hit_rate": false / len(should_miss) if should_miss else float("nan")})
    uncacheable = [r["group"] for r in rows if r["kind"] == "base" and r["stored"] is False]
    wrong = [{"question": r["question"], "matched_question": r["matched_question"], "kind": r["kind"],
              "similarity": r["similarity"], "url_jaccard": r["url_jaccard"],
              "answer_match": r["answer_match"], "citations_match": r["citations_match"],
              "cached_urls": r["cached_urls"], "fresh_urls": r["fresh_urls"]}
             for r in hits if r["correct"] is False]
    return {
        "uncacheable_groups": uncacheable, "wrong_hit_details": wrong,
        "questions": len(queries), "before": lat(before), "after": lat(after),
        "speedup_mean": (statistics.fmean(before) / statistics.fmean(after)) if after and statistics.fmean(after) else float("nan"),
        "hit_rate_should_hit": sum(r["hit"] for r in should_hit) / len(should_hit) if should_hit else float("nan"),
        "false_hit_rate": sum(r["hit"] for r in should_miss) / len(should_miss) if should_miss else float("nan"),
        "guard_rejects": sum(r["status"] == "guard_reject" for r in queries),
        "hits": len(hits), "wrong_hits": sum(r["correct"] is False for r in hits),
        "hit_mean_ms": {"before": statistics.fmean(r["before_ms"] for r in hits) if hits else float("nan"),
                        "after": statistics.fmean(r["after_ms"] for r in hits) if hits else float("nan")},
        "miss_overhead_ms": statistics.fmean(r["lookup_ms"] for r in misses) if misses else float("nan"),
        "llm_generations_saved": len(hits),
        "by_kind": by_kind, "sweep": sweep,
    }


def render(summary: dict[str, Any], threshold: float) -> str:
    b, a = summary["before"], summary["after"]
    out = [f"threshold in use: {threshold}   questions: {summary['questions']}", "",
           "| | before (no cache) | after (cache) |", "|---|---|---|",
           f"| mean ms | {b['mean']:.0f} | {a['mean']:.0f} |",
           f"| p50 ms | {b['p50']:.0f} | {a['p50']:.0f} |",
           f"| p95 ms | {b['p95']:.0f} | {a['p95']:.0f} |",
           f"| speedup (mean) | | x{summary['speedup_mean']:.1f} |", "",
           f"hit rate on questions that should hit : {summary['hit_rate_should_hit']:.0%}",
           f"FALSE-HIT rate on look-alike negatives: {summary['false_hit_rate']:.0%}   (must be 0%)",
           f"wrong hits (answer text or citations differ from fresh): {summary['wrong_hits']} of {summary['hits']} hits   (must be 0)",
           f"base answers that were NOT cacheable (their repeats and paraphrases cannot hit): "
           f"{len(summary['uncacheable_groups'])} {summary['uncacheable_groups'] or ''}",
           f"entity-guard rejects: {summary['guard_rejects']}",
           f"hits: {summary['hit_mean_ms']['before']:.0f} ms -> {summary['hit_mean_ms']['after']:.0f} ms each",
           f"cost on a miss (the lookup): {summary['miss_overhead_ms']:.1f} ms",
           f"generations saved: {summary['llm_generations_saved']}", "",
           "| kind | n | hit rate | before ms | after ms |", "|---|---|---|---|---|"]
    out += [f"| {k} | {v['n']} | {v['hit_rate']:.0%} | {v['before_mean_ms']:.0f} | {v['after_mean_ms']:.0f} |"
            for k, v in summary["by_kind"].items()]
    out += ["", "threshold sweep:",
            "| threshold | hit rate (should hit) | wrong-group hits | wrong-output hits | false hits | false-hit rate |",
            "|---|---|---|---|---|---|"]
    out += [f"| {s['threshold']:.2f} | {s['hit_rate_should_hit']:.0%} | {s['wrong_group_hits']} | "
            f"{s['wrong_output_hits']} | {s['false_hits_on_negatives']} | {s['false_hit_rate']:.0%} |"
            for s in summary["sweep"]]
    if summary["wrong_hit_details"]:
        out += ["", "wrong hits (answer_match/citations_match; compare cached_answer and fresh_answer in rows.csv):"]
        out += [f"- [{w['kind']}] \"{w['question']}\" served the answer of \"{w['matched_question']}\" "
                f"(similarity {w['similarity']:.3f}, answer_match={w['answer_match']}, "
                f"citations_match={w['citations_match']}, pages in common {w['url_jaccard']:.0%})"
                for w in summary["wrong_hit_details"]]
    safe = [s for s in summary["sweep"] if s["false_hits_on_negatives"] == 0
            and s["wrong_group_hits"] == 0 and s["wrong_output_hits"] == 0]
    best = max(safe, key=lambda s: (s["hit_rate_should_hit"], -s["threshold"]), default=None)
    out += ["", f"suggested threshold (highest hit rate with 0 false and 0 wrong-output hits): "
                f"{best['threshold'] if best else 'none: no threshold is safe on this set'}"]
    return "\n".join(out)


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --- the command line ------------------------------------------------------------------------------


def _simulated() -> tuple[Callable[[str, str], ChatResponse], Callable[[str], list[float]]]:
    """A stand-in pipeline (sleeps, cites a page per program) and the offline hash embedder. It
    checks that this harness runs; it says nothing about the real cache."""
    from app.chat.intent import program_topic
    from app.contract import Citation
    from app.retrieval.embedding import HashEmbedder

    def answer(question: str, lang: str) -> ChatResponse:
        time.sleep(0.05)
        page = f"https://www.nti.sci.eg/{(program_topic(question) or 'general').replace(' ', '-')}.html"
        return ChatResponse(message_id=uuid.uuid4().hex, answer=f"answer: {question}", refused=False,
                            citations=[Citation(title="page", url=page)])

    return answer, HashEmbedder().embed_query


def check_redis(url: str, dim: int) -> int:
    """Write one entry, find it by vector search, and clean up: proves Redis Stack is reachable
    and has the search module, before any measurement depends on it."""
    backend = RedisBackend(url, dim=dim, prefix=f"nti:semcache-check-{uuid.uuid4().hex[:6]}", timeout=1.0)
    vector = [1.0] + [0.0] * (dim - 1)
    try:
        backend.put("check", vector, "ar", "chk", '{"ok": true}', ttl=60)
        found = backend.nearest(vector, "ar", "chk")
        backend.flush()
    except Exception as exc:
        hint = ("\nRedis Stack (the search module) is needed: docker run -d -p 6379:6379 redis/redis-stack-server"
                if isinstance(exc, ConnectionError) or "unknown command" in str(exc).lower() else "")
        print(f"Redis check FAILED: {type(exc).__name__}: {exc}{hint}")
        return 1
    ok = found is not None and found[2] > 0.99
    print(f"Redis check {'OK' if ok else 'FAILED'}: nearest={found}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--backend", choices=["redis", "memory"], default="redis")
    ap.add_argument("--threshold", type=float, default=None, help="default: SEMANTIC_CACHE_THRESHOLD")
    ap.add_argument("--repeats", type=int, default=1, help="timings per question, median taken")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds to pause between questions (rate limits)")
    ap.add_argument("--baseline-file", type=Path, default=Path("cache_eval_baseline.jsonl"),
                    help="answers already obtained; a rerun resumes from it (delete it to measure again)")
    ap.add_argument("--max-groups", type=int, default=0, help="only the first N groups (0 = all)")
    ap.add_argument("--simulate", action="store_true", help="stub pipeline + hash embedder (checks the harness)")
    ap.add_argument("--check-redis", action="store_true", help="only test the Redis connection and vector search")
    ap.add_argument("--out", type=Path, default=Path(f"cache_eval_{time.strftime('%Y%m%d_%H%M%S')}"))
    args = ap.parse_args(argv)

    from app import config

    if args.check_redis:
        return check_redis(config.REDIS_URL, config.EMBEDDING_DIM)

    threshold = config.SEMANTIC_CACHE_THRESHOLD if args.threshold is None else args.threshold
    items = load_items(args.file)
    if args.max_groups:
        keep = list(dict.fromkeys(i.group for i in items))[: args.max_groups]
        items = [i for i in items if i.group in keep]
    if args.simulate:
        answer, embed = _simulated()
    else:
        from app.chat.demo import make_retriever
        from app.chat.llm import make_llm
        from app.chat.rag_pipeline import RagPipeline

        retriever = make_retriever("hybrid")
        pipeline = RagPipeline(retriever, make_llm(timeout=600))
        embedder = retriever.retriever.get_embedder()
        embed = embedder.embed_query
        answer = pipeline.answer
        embed("warm up")  # load the model before anything is timed
        timed_answer(answer, items[0].text, items[0].lang)  # and the first call's one-off costs

    made: list[SemanticCache] = []

    def make_cache(version: str) -> SemanticCache:
        backend = (InMemoryBackend() if args.backend == "memory" or args.simulate
                   else RedisBackend(config.REDIS_URL, dim=config.EMBEDDING_DIM,
                                     timeout=config.SEMANTIC_CACHE_TIMEOUT_MS / 1000.0))
        cache = SemanticCache(backend, embed, version=lambda: version, threshold=threshold, ttl_seconds=3600)
        made.append(cache)
        return cache

    baseline = collect_baseline(items, answer, repeats=args.repeats, delay=0.0 if args.simulate else args.delay,
                                resume_file=None if args.simulate else args.baseline_file)
    rows = run_eval(items, None, make_cache, baseline=baseline)
    if not rows:
        print("no question got an answer: nothing to measure")
        return 1
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(rows, args.out / "rows.csv")
    report = render(summary, threshold)
    # Why an answer was not stored: not_cacheable = a refusal / no sources (the chatbot's own answer),
    # errors = Redis or the embedder failed (a problem of the setup).
    stats = made[0].stats() if made else {}
    report += f"\n\ncache counters: {stats}  (errors must be 0; not_cacheable = answers that were not stored on purpose)"
    (args.out / "summary.md").write_text(report, encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(report)
    print(f"\nrows: {args.out / 'rows.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())