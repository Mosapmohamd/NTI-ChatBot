"""Checkpoint and attach to the NTI research benchmark without restarting it."""

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "evals/chunking_checkpoint"
CACHE_PATH = ROOT / ".venv/nti-chunking-cache.npz"


def _atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")
    write(scratch)
    for delay in (0.05, 0.1, 0.2):
        try:
            scratch.replace(path)
            return
        except PermissionError:
            # Windows readers may hold the prior checkpoint open briefly.
            sleep(delay)
    scratch.replace(path)


def _json(path, payload):
    _atomic(path, lambda f: f.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8"))


def _jsonl(path, rows):
    from backend.app.ingestion.chunking import write_jsonl
    _atomic(path, lambda f: write_jsonl(f, rows))


def _csv(path, rows):
    def write(target):
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with target.open("w", encoding="utf8", newline="") as file:
            out = csv.DictWriter(file, fieldnames=fields)
            out.writeheader()
            out.writerows(rows)
    if rows:
        _atomic(path, write)


def save_cache(model):
    if not model or not model.cache:
        return
    keys = list(model.cache)
    def write(target):
        with target.open("wb") as output:
            model.np.savez(output, model_sha256=model.model_sha256,
                           roles=[key[1] for key in keys], hashes=[key[2].hex() for key in keys],
                           vectors=model.np.stack([model.cache[key] for key in keys]))
    _atomic(CACHE_PATH, write)


def load_cache(model):
    if not model or not CACHE_PATH.is_file():
        return
    with model.np.load(CACHE_PATH, allow_pickle=False) as cache:
        if cache["model_sha256"].item() != model.model_sha256:
            raise ValueError("Embedding cache belongs to another model revision")
        for role, digest, vector in zip(cache["roles"], cache["hashes"], cache["vectors"], strict=True):
            model.cache[model.model_sha256, str(role), bytes.fromhex(str(digest))] = vector


def _best(candidates):
    if not candidates:
        return None, None, None
    method = "dense" if any(r["dense_status"] == "completed" for _,r in candidates.values()) else "bm25"
    key, (chunks, row) = max(candidates.items(), key=lambda pair: (
        pair[1][1].get(f"{method}_development_evidence_recall@1536tokens",-1),
        pair[1][1].get(f"{method}_development_evidence_recall@5",-1),
        pair[1][1].get(f"{method}_development_mrr@10",-1),
        -pair[1][1]["total_embedding_tokens"],
    ))
    return key, chunks, method


def completed_rows(state):
    completed = []
    for row in state.get("result_rows", ()):
        identifier = row["experiment_id"]
        measured = state.get("breakdowns", {}).get(identifier, {})
        if row["status"] in {"invalid", "blocked"}:
            completed.append(row)
        elif "bm25" in measured and (
            ("dense" in measured and "dense_overall_questions" in row)
            or row["dense_status"] not in {"completed", "unavailable"}
        ):
            completed.append(row)
    return completed


def snapshot(state, progress, checkpoint=CHECKPOINT):
    rows = completed_rows(state)
    ids = {row["experiment_id"] for row in rows}
    breakdowns = {key:value for key,value in state.get("breakdowns", {}).items() if key in ids}
    _csv(checkpoint / "chunking_experiments.csv", rows)
    oracle = [row for row in state.get("oracle_file", ()) if row["experiment_id"] in ids]
    retrieval = [row for row in state.get("retrieval_file", ()) if row["experiment_id"] in ids]
    _jsonl(checkpoint / "chunking_question_results.jsonl", oracle)
    _jsonl(checkpoint / "retrieval_eval_results.jsonl", retrieval)
    candidates = dict(state.get("candidates", {}))
    active = state.get("row")
    if active and active["experiment_id"] in ids and state.get("config") and (
        active.get("source_content_coverage") == 1 and active.get("faq_integrity") == 93
        and active.get("parent_only_records") == 5 and not active.get("oversized_chunks")
        and not active.get("table_rows_split") and not active.get("metadata_field_mismatches")
    ):
        candidates[active["experiment_id"]] = state["chunks"], active
    identifier, chunks, method = _best(candidates)
    if active and active["experiment_id"] in ids and active.get("semantic_breakpoints"):
        path = checkpoint / "semantic_breakpoints.json"
        splits = json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}
        splits[active["experiment_id"]] = [
            {"record_id": item["record_id"], "chunk_id": item["id"],
             "source_offset": item["source_span"][0]}
            for item in state["chunks"] if item.get("semantic_break_before")
        ]
        _json(path, splits)
    if chunks:
        _jsonl(checkpoint / "provisional/chunks.jsonl", chunks)
        _json(checkpoint / "provisional/manifest.json", {
            "status":"provisional","configuration":identifier,"chunk_count":len(chunks),
            "validated_structurally":True, "selection_method":method,
            "source_sha256":state.get("dataset"), "scope":"Best eligible completed configuration",
        })
    save_cache(state.get("model"))
    _json(checkpoint / "completed.json", {
        "rows":rows,"breakdowns":breakdowns,"provisional_candidate":identifier,
        "eligible_candidates":sorted(candidates),
        "source_sha256":state.get("dataset"),
        "benchmark_sha256":hashlib.sha256((ROOT / "evals/chunking_eval_queries.jsonl").read_bytes()).hexdigest(),
        "model_sha256":getattr(state.get("model"),"model_sha256",None),
        "cache_path":str(CACHE_PATH),
    })
    _json(checkpoint / "progress.json", progress)


def attach():
    active = None
    call_stack = []
    for frame in sys._current_frames().values():
        stack = []
        while frame:
            stack.append(frame)
            if frame.f_code.co_name == "run" and frame.f_code.co_filename.endswith("chunking_benchmark.py"):
                active, call_stack = frame, stack
                break
            frame = frame.f_back
        if active:
            break
    if active is None:
        raise RuntimeError("No active chunking benchmark frame")
    checkpoint = CHECKPOINT
    state = active.f_locals
    model = state["model"]
    prior_trace = sys.gettrace()
    if prior_trace:
        raise RuntimeError("Live benchmark already has an active trace")
    tracking = Counter()
    accounted = set()
    last_completed = set()
    last_written = 0.0

    def progress(frame=None, initial=False):
        nonlocal last_completed, last_written
        state = active.f_locals
        completed = completed_rows(state)
        current = state.get("experiment")
        ids = {row["experiment_id"] for row in completed}
        all_ids = [name for name, _ in state["choices"]]
        now = perf_counter()
        info = {
            "elapsed_seconds":now-state["started"],
            "current_configuration":current,
            "completed":[row["experiment_id"] for row in completed if row["status"]=="completed"],
            "skipped":[{"id":row["experiment_id"],"reason":row["blocked_reason"]} for row in completed
                       if row["status"] in {"invalid","blocked"}],
            "remaining":[name for name in all_ids if name not in ids],
            "cached_vectors":dict(Counter(key[1] for key in model.cache)),
            "post_attach_counts":dict(tracking),
            "estimate_seconds_remaining":None,
            "historical_batch_count":"Original process did not log total batches before checkpoint attachment",
        }
        if frame and frame.f_code.co_name=="embed":
            values = frame.f_locals
            encoded = values.get("encoded", ())
            width = values.get("batch_size", 24)
            cursor = values.get("start")
            pending = values.get("pending", {})
            info["current_embedding"] = {
                "role":values.get("role"), "uncached_inputs_in_call":len(pending),
                "total_batches_in_call":math.ceil(len(encoded)/width),
                "completed_batches_in_call":sum(
                    all(key in model.cache for key,_ in encoded[i:i+width])
                    for i in range(0,len(encoded),width)
                ),
                "batch_offset":cursor,
            }
        if initial or ids != last_completed:
            snapshot(state, info, checkpoint)
            last_completed = ids
            last_written = now
        elif now-last_written >= 10:
            _json(checkpoint / "progress.json", info)
            last_written = now

    def trace(frame,event,arg):
        if frame is not active and (frame.f_code.co_name!="embed" or
                not frame.f_code.co_filename.endswith("chunking_model.py")):
            return None
        try:
            if frame is active:
                if event in {"line","return"}:
                    progress()
            elif event in {"line","return"}:
                values = frame.f_locals
                pending = values.get("pending")
                if pending is not None and frame not in accounted:
                    accounted.add(frame)
                    role = values.get("role")
                    caller = frame.f_back.f_code.co_name if frame.f_back else ""
                    kind = "sentence" if caller=="_semantic_boundaries" else role
                    tracking[kind+"_reused"] += len(values.get("texts",()))-len(pending)
                    tracking[kind+"_new"] += len(pending)
                if event=="return":
                    accounted.discard(frame)
                    tracking["embedding_batches_completed"] += math.ceil(
                        len(values.get("encoded",()))/values.get("batch_size",24)
                    )
                if perf_counter()-last_written>=10:
                    progress(frame)
        except Exception as error:
            _json(checkpoint / "checkpoint_error.json", {"error":repr(error)})
        return trace

    active.f_trace = trace
    for frame in call_stack:
        if frame.f_code.co_name=="embed" and frame.f_code.co_filename.endswith("chunking_model.py"):
            frame.f_trace = trace
    sys.settrace(trace)
    embedding = next((frame for frame in call_stack if frame.f_code.co_name=="embed"), None)
    progress(embedding, initial=True)
