"""Run offline lexical, oracle, and optional dense NTI chunk experiments."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
from time import perf_counter
from urllib.parse import urlparse

from backend.app.ingestion import chunking as c

HERE = Path(__file__).resolve().parent
SOURCE = "data/converted/nti_records.jsonl"
SNAPSHOT = "d3d83639d93742fd008f972894843319b4d78b92c82bc2da3601e6b0f63c7533"
KS = (1, 5, 10)
CONFIGS = {
    f"E{index:02}": c.ChunkConfig(*args)
    for index, args in enumerate([
        ("fixed", 256, 32), ("fixed", 512, 64),
        ("recursive", 256, 32), ("recursive", 384, 48), ("recursive", 512, 64),
        ("recursive", 768, 96), ("heading", 384, 48), ("heading", 512, 64),
        ("heading", 768, 96), ("hybrid", 256, 32), ("hybrid", 384, 48),
        ("hybrid", 512, 64), ("hybrid", 768, 96), ("hybrid", 512, 0),
        ("hybrid", 512, 32), ("hybrid", 512, 128), ("hybrid", 512, 64, False),
        ("semantic", 512, 0, True, 90), ("semantic", 512, 0, True, 75),
        ("hybrid-semantic", 512, 64, True, 90), ("semantic", 768, 0, True, 90),
    ], 2)
}
LEXICAL = re.compile(r"\w+", re.UNICODE)
FIXED_CONTEXT = 1536


def tokens(text):
    text = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", text.casefold())
    return LEXICAL.findall(text.translate(str.maketrans("\u0622\u0623\u0625\u0649", "\u0627\u0627\u0627\u064a")))


class BM25:
    def __init__(self, texts):
        term_counts = [Counter(tokens(text)) for text in texts]
        lengths = [sum(counts.values()) for counts in term_counts]
        mean = statistics.mean(lengths)
        self.postings = defaultdict(list)
        self.size = len(texts)
        for index, counts in enumerate(term_counts):
            norm = 1.2 * (.25 + .75 * lengths[index] / mean)
            for term, frequency in counts.items():
                self.postings[term].append((index, frequency * 2.2 / (frequency + norm)))

    def scores(self, query):
        scores = [0.] * self.size
        for term in set(tokens(query)):
            postings = self.postings.get(term, ())
            weight = math.log1p((self.size - len(postings) + .5) / (len(postings) + .5))
            for index, tf in postings:
                scores[index] += weight * tf
        return scores


def legacy(records, tokenizer):
    path = "backend/app/ingestion/chunking.py"
    original = subprocess.check_output(["git", "show", f"cf4e458:{path}"], cwd=c.ROOT)
    namespace = {"__file__": str(c.ROOT / path), "__name__": "legacy_experiment"}
    exec(compile(original, path, "exec"), namespace)
    by_id = {r["id"]: r for r in records}
    offsets = {}
    for record in records:
        original_text = record["text"]
        words = list(re.finditer(r"\S+", original_text))
        offsets[record["id"]] = [(words[a].start(), words[b-1].end()) for _, a, b in
                                 namespace["split_text"](original_text, 300, 40)]
    chunks = namespace["build_chunks"](records, 300, 40, SOURCE)
    for chunk in chunks:
        record_id = chunk["source_record_id"]
        count = tokenizer.count("passage: " + chunk["text"])
        chunk.update(record_id=record_id, record_type=by_id[record_id]["record_type"],
                     source_span=list(offsets[record_id][chunk["chunk_index"]-1]),
                     embedding_text=chunk["text"], token_count=len(tokenizer.offsets(chunk["text"])),
                     embedding_token_count=count, indexable=True,
                     indexing_policy="legacy")
    return chunks


def evidence_mask(chunk, units, metadata):
    mask = 0
    for index, unit in enumerate(units):
        if unit["record_id"] != chunk["record_id"]:
            continue
        if "span" in unit:
            lo, hi = unit["span"]
            start, end = chunk["source_span"]
            supported = start <= lo and hi <= end
        elif metadata:
            value = chunk
            for key in unit["path"]:
                value = value[key] if isinstance(value, dict) and key in value else None
            supported = value == unit["value"] and unit["path"][0] in chunk
        else:
            supported = False
        if supported:
            mask |= 1 << index
    return mask


def min_cover(masks, target):
    reachable = {0: 0}
    for mask in set(masks) - {0}:
        for seen, count in tuple(reachable.items()):
            union = mask | seen
            reachable[union] = min(reachable.get(union, math.inf), count + 1)
    return reachable.get(target)


def evaluate_oracle(query, by_record, records):
    units = next(iter(query["evidence_sets"]), [])
    if not units:
        return {"units": 0, "answerability": query["answerability"]}
    target = (1 << len(units)) - 1
    all_source_chunks = [chunk for rid in query["source_record_ids"] for chunk in by_record.get(rid, ())]
    direct = [chunk for chunk in all_source_chunks if chunk["indexable"]]
    direct_text = [evidence_mask(chunk, units, False) for chunk in direct]
    direct_meta = [evidence_mask(chunk, units, True) for chunk in direct]
    direct_id_set = set(query["source_record_ids"])
    linked_from = {}
    for rid in direct_id_set:
        record = records[rid]
        linked_from[rid] = {record.get("parent_id"), *(
            item["id"] for item in record.get("metadata", {}).get("shared_modules", [])
        )}
    expansions = []
    for chunk, mask in zip(direct, direct_meta):
        expanded_mask = mask
        for link in linked_from[chunk["record_id"]]:
            for linked_chunk in by_record.get(link, ()):
                expanded_mask |= evidence_mask(linked_chunk, units, True)
        expansions.append(expanded_mask)
    return {
        "units": len(units), "answerability": query["answerability"],
        "text_units_covered": union(direct_text).bit_count(),
        "embedding_text_units_covered": union(
            evidence_mask(chunk, units, False) for chunk in direct if chunk.get("embedding_text")
        ).bit_count(),
        "metadata_allowed_units_covered": union(direct_meta).bit_count(),
        "all_stored_units_covered": union(evidence_mask(chunk, units, True) for chunk in all_source_chunks).bit_count(),
        "expanded_units_covered": union(expansions).bit_count(),
        "direct_single_chunk": target in direct_meta, "expanded_single_chunk": target in expansions,
        "minimum_direct_chunks": min_cover(direct_meta, target),
        "minimum_text_chunks": min_cover(direct_text, target),
        "minimum_expanded_chunks": min_cover(expansions, target),
        "scope": "single_record" if len(direct_id_set)==1 else "multi_record",
        "evidence_by_chunk": [
            {"id": chunk["id"], "record_id": chunk["record_id"], "indexable": chunk["indexable"],
             "text_mask": evidence_mask(chunk, units, False), "metadata_allowed_mask": evidence_mask(chunk, units, True)}
            for chunk in all_source_chunks if evidence_mask(chunk, units, True)
        ],
    }


def union(masks):
    result = 0
    for mask in masks:
        result |= mask
    return result


def retrieve(query, chunks, ordered, scores):
    units = next(iter(query["evidence_sets"]), [])
    relevant = set(query["source_record_ids"])
    unique, found, paths = [], set(), []
    for index in ordered:
        chunk = chunks[index]
        record = chunk["record_id"]
        if len(paths) < max(KS):
            paths.append({
                "chunk_id": chunk["id"], "record_id": record, "score": float(scores[index]),
                "relevant_record": record in relevant, "evidence_mask": evidence_mask(chunk, units, True),
                "text_evidence_mask": evidence_mask(chunk, units, False),
                "input_tokens": chunk["embedding_token_count"],
            })
        if record not in found:
            unique.append(record)
            found.add(record)
        if len(unique) == max(KS) and len(paths) == max(KS):
            break
    metrics = {}
    if units:
        for k in KS:
            flags = [record in relevant for record in unique[:k]]
            count = sum(flags)
            metrics[f"hit@{k}"] = float(bool(count))
            metrics[f"record_recall@{k}"] = count / len(relevant)
            metrics[f"record_precision@{k}"] = count / k
            metrics[f"evidence_recall@{k}"] = union(p["evidence_mask"] for p in paths[:k]).bit_count() / len(units)
            metrics[f"text_evidence_recall@{k}"] = union(p["text_evidence_mask"] for p in paths[:k]).bit_count() / len(units)
            metrics[f"chunk_precision@{k}"] = sum(bool(p["evidence_mask"]) for p in paths[:k]) / k
            if k > 1:
                ideal = sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
                metrics[f"ndcg@{k}"] = sum(flag/math.log2(i+2) for i,flag in enumerate(flags)) / ideal
        metrics["mrr@10"] = next((1/i for i, record in enumerate(unique,1) if record in relevant), 0.)
        remaining = FIXED_CONTEXT
        covered = 0
        for hit in paths:
            if hit["input_tokens"] > remaining:
                break
            remaining -= hit["input_tokens"]
            covered |= hit["evidence_mask"]
        metrics["evidence_recall@1536tokens"] = covered.bit_count() / len(units)
    return {"ranked_chunks": paths, "unique_record_ranking": unique, "metrics": metrics}


def structural(records, chunks, tokenizer, budget):
    by_id = {record["id"]: record for record in records}
    by_record = defaultdict(list)
    seen = set()
    duplicates = 0
    row_splits = 0
    covered = Counter()
    overlap_tokens = 0
    overlap_characters = 0
    max_overlap_tokens = 0
    overlap_pairs = 0
    tolerance = {"heading_boundaries": 0, "headings_preserved": 0, "table_rows": 0}
    fields = ("record_type","parent_id","initiative_id","recommendation_url","source_page_url",
              "category_memberships","website_target_id","metadata","apply_url","registration_status")
    metadata_mismatches = 0
    for chunk in chunks:
        record = by_id[chunk["record_id"]]
        lo, hi = chunk["source_span"]
        assert chunk["text"] == record["text"][lo:hi]
        by_record[record["id"]].append(chunk)
        fingerprint = (record["id"], " ".join(chunk["text"].split()))
        duplicates += fingerprint in seen
        seen.add(fingerprint)
        metadata_mismatches += sum(chunk.get(key) != record.get(key) for key in fields)
    for record in records:
        text = record["text"]
        pieces = by_record[record["id"]]
        spans = [p["source_span"] for p in pieces]
        indexable_spans = [p["source_span"] for p in pieces if p["indexable"]]
        covered_chars = bytearray(len(text))
        for lo, hi in spans:
            covered_chars[lo:hi] = b"\x01" * (hi-lo)
        indexed_chars = bytearray(len(text))
        for lo, hi in indexable_spans:
            indexed_chars[lo:hi] = b"\x01" * (hi-lo)
        total = sum(not char.isspace() for char in text)
        bucket = "parent" if record["record_type"]=="faq" else "core"
        covered[bucket+"_total"] += total
        covered[bucket+"_covered"] += sum(flag and not char.isspace() for flag,char in zip(covered_chars,text))
        covered[bucket+"_indexed"] += sum(flag and not char.isspace() for flag,char in zip(indexed_chars,text))
        for (_, end), (start, _) in zip(spans,spans[1:]):
            if start < end:
                size = len(tokenizer.offsets(text[start:end]))
                overlap_pairs += 1
                overlap_tokens += size
                max_overlap_tokens = max(size, max_overlap_tokens)
                overlap_characters += end-start
        for heading in c.HEADINGS.finditer(text):
            tolerance["heading_boundaries"] += 1
            tolerance["headings_preserved"] += any(a <= heading.start() and heading.end() <= b for a,b in spans)
        for row in re.finditer(r"(?m)^ *\|[^\n]+",text):
            tolerance["table_rows"] += 1
            row_splits += not any(a <= row.start() and row.end() <= b for a,b in spans)
    indexed = [chunk for chunk in chunks if chunk["indexable"]]
    lengths = sorted(chunk["token_count"] for chunk in indexed)
    input_lengths = sorted(chunk["embedding_token_count"] for chunk in indexed)
    limit = tokenizer.limit
    return {
        "total_source_records": len(records), "indexable_source_records": len({x["record_id"] for x in indexed}),
        "parent_only_records": len({x["record_id"] for x in chunks if x["indexing_policy"]=="parent_only"}),
        "total_chunks": len(chunks), "indexable_chunks": len(indexed),
        "average_chunk_tokens": statistics.mean(lengths), "median_chunk_tokens": statistics.median(lengths),
        "p95_chunk_tokens": lengths[math.ceil(.95*len(lengths))-1],
        "minimum_chunk_tokens": min(lengths), "maximum_chunk_tokens": max(lengths),
        "total_embedding_tokens": sum(input_lengths), "max_embedding_tokens": max(input_lengths),
        "oversized_chunks": sum(chunk["indexing_policy"]=="oversized_atomic" for chunk in chunks)
                             + sum(count > limit for count in input_lengths) if limit else 0,
        "tiny_chunks": sum(length<32 for length in lengths),
        "duplicate_chunks": duplicates, "overlap_tokens": overlap_tokens,
        "max_overlap_tokens": max_overlap_tokens, "overlap_pairs": overlap_pairs,
        "overlap_characters": overlap_characters,
        "source_content_coverage": (covered["core_covered"]+covered["parent_covered"])/(covered["core_total"]+covered["parent_total"]),
        "core_indexable_coverage": covered["core_indexed"]/covered["core_total"],
        "parent_only_content_coverage": covered["parent_covered"]/covered["parent_total"],
        "core_nonwhitespace_source_characters": covered["core_total"],
        "parent_nonwhitespace_source_characters": covered["parent_total"],
        "indexable_core_characters": covered["core_indexed"],
        "faq_integrity": sum(
            len(by_record[r["id"]])==1 and by_record[r["id"]][0]["text"]==r["text"] and by_record[r["id"]][0]["indexable"]
            for r in records if r["record_type"]=="faq_pair"
        ),
        "table_rows_split": row_splits, **tolerance,
        "metadata_field_mismatches": metadata_mismatches,
        "missing_record_ids": len(set(by_id)-set(by_record)),
        "duplicate_chunk_ids": len(chunks)-len({x["id"] for x in chunks}),
        "invalid_recommendation_urls": sum(
            urlparse(x.get("recommendation_url") or "").scheme not in {"http","https"} for x in chunks
        ),
        "semantic_breakpoints": sum(x.get("semantic_break_before",False) for x in chunks),
    }, by_record


def aggregate(items, oracle=False):
    scored = [item for item in items if item["answerability"]=="answerable"
              and (item["units"] if oracle else item["metrics"])]
    if not scored:
        return {"questions": 0}
    if oracle:
        total_units = sum(item["units"] for item in scored)
        direct = [item for item in scored if item["scope"]=="single_record"]
        complete = [item for item in scored if item["minimum_direct_chunks"] is not None]
        return {
            "questions":len(scored),"units":total_units,"direct_questions":len(direct),
            "text_micro":sum(i["text_units_covered"] for i in scored)/total_units,
            "embedding_text_micro":sum(i["embedding_text_units_covered"] for i in scored)/total_units,
            "metadata_micro":sum(i["metadata_allowed_units_covered"] for i in scored)/total_units,
            "metadata_macro":statistics.mean(i["metadata_allowed_units_covered"]/i["units"] for i in scored),
            "expanded_micro":sum(i["expanded_units_covered"] for i in scored)/total_units,
            "complete_evidence_rate":len(complete)/len(scored),
            "single_chunk_rate":sum(i["direct_single_chunk"] for i in direct)/len(direct) if direct else None,
            "mean_minimum_chunks_complete_only":statistics.mean(i["minimum_direct_chunks"] for i in complete) if complete else None,
            "incomplete_queries":len(scored)-len(complete),
            "fractured_single_record_queries":sum(i["minimum_direct_chunks"] not in (None,1) for i in direct),
        }
    return {"questions":len(scored), **{
        key:statistics.mean(item["metrics"][key] for item in scored) for key in scored[0]["metrics"]
    }}


def grouped(items, oracle=False):
    breakdown = {"overall":aggregate(items,oracle)}
    for field in ("language","category","difficulty","split","intent_group","evidence_kind"):
        keys = sorted({item[field] for item in items if field in item})
        if keys:
            breakdown[field] = {key:aggregate([item for item in items if item.get(field)==key],oracle) for key in keys}
    for split in ("development", "held_out"):
        restricted = [item for item in items if item["split"]==split]
        breakdown[split+"_by_language"] = {
            key:aggregate([item for item in restricted if item["language"]==key],oracle)
            for key in sorted({item["language"] for item in restricted})
        }
    return breakdown


def evidence_kind(query):
    units = [unit for option in query["evidence_sets"] for unit in option]
    if not units:
        return "diagnostic"
    label_types = {"text" if "span" in unit else "metadata" for unit in units}
    return next(iter(label_types)) if len(label_types) == 1 else "mixed"


def query_tags(query):
    keys = ("query_id","language","category","difficulty","split","intent_group","answerability")
    return {**{key:query[key] for key in keys}, "evidence_kind":evidence_kind(query)}


def run(output, model, model_error=None, resume=None):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    dataset = hashlib.sha256(c.DEFAULT_INPUT.read_bytes()).hexdigest()
    if dataset != SNAPSHOT:
        raise ValueError(f"Unexpected authoritative snapshot {dataset}")
    records = c.read_records(c.DEFAULT_INPUT)
    by_id = {r["id"]:r for r in records}
    queries = c.read_records(HERE/"chunking_eval_queries.jsonl")
    assert all(q["source_sha256"]==dataset for q in queries)
    tokenizer = model or c.UnicodeTokenizer()
    model_limit = 512
    result_rows, candidates, breakdowns, oracle_file, retrieval_file = [], {}, {}, [], []
    from evals.chunking_checkpointing import CACHE_PATH, load_cache, snapshot

    choices = [("E01", None), *CONFIGS.items()]
    checkpoint = resume or output / "chunking_checkpoint"
    if not resume and (checkpoint / "completed.json").exists():
        raise FileExistsError(f"Checkpoint exists at {checkpoint}; supply --resume or another --output")
    earlier_candidates = set()
    if resume:
        saved = json.loads((resume / "completed.json").read_text(encoding="utf8"))
        query_hash = hashlib.sha256((HERE/"chunking_eval_queries.jsonl").read_bytes()).hexdigest()
        if (saved["source_sha256"] != dataset or saved["benchmark_sha256"] != query_hash
                or saved["model_sha256"] != getattr(model, "model_sha256", None)):
            raise ValueError("Checkpoint source, model, or query fingerprint differs")
        if model and not CACHE_PATH.is_file():
            raise FileNotFoundError("Resume requires the saved embedding cache")
        load_cache(model)
        result_rows = saved["rows"]
        breakdowns = saved["breakdowns"]
        completed = {row["experiment_id"]:row for row in result_rows}
        oracle_file = [row for row in c.read_records(resume / "chunking_question_results.jsonl")
                       if row["experiment_id"] in completed]
        retrieval_file = [row for row in c.read_records(resume / "retrieval_eval_results.jsonl")
                          if row["experiment_id"] in completed]
        earlier_candidates = set(saved.get("eligible_candidates", ()))
        for key, config in choices:
            row = completed.get(key)
            if config and row and (
                (row["strategy"], row["chunk_size_tokens"], row["chunk_overlap_tokens"], row["contextual_enrichment"])
                != (config.strategy, config.budget, config.overlap, config.enriched)
                or ("semantic" in config.strategy and row.get("semantic_threshold") not in (None, f"p{config.percentile}"))
            ):
                raise ValueError(f"Checkpoint configuration differs for {key}")
        if chosen := saved.get("provisional_candidate"):
            provisional = json.loads((resume / "provisional/manifest.json").read_text(encoding="utf8"))
            if provisional["configuration"] != chosen or provisional["source_sha256"] != dataset:
                raise ValueError("The provisional chunks do not match the saved checkpoint")
            candidates[chosen] = c.read_records(resume/"provisional/chunks.jsonl"), completed[chosen]
        print(f"Resumed {len(completed)} completed or skipped configurations",flush=True)
        choices = [(key,cfg) for key,cfg in choices if key not in completed]

    def save_progress():
        state = locals_for_checkpoint()
        completed = {row["experiment_id"] for row in result_rows}
        snapshot(state, {
            "elapsed_seconds":perf_counter()-started,
            "current_configuration":state.get("experiment"),
            "completed":[row["experiment_id"] for row in result_rows if row["status"]=="completed"],
            "skipped":[{"id":row["experiment_id"], "reason":row.get("blocked_reason")}
                       for row in result_rows if row["status"]!="completed"],
            "remaining":[key for key in ("E01", *CONFIGS) if key not in completed],
            "cached_vectors":dict(Counter(key[1] for key in model.cache)) if model else {},
            "estimate_seconds_remaining":None,
        }, checkpoint=checkpoint)

    def locals_for_checkpoint():
        return {"result_rows":result_rows,"breakdowns":breakdowns,"oracle_file":oracle_file,
                "retrieval_file":retrieval_file,"candidates":candidates,"model":model,
                "dataset":dataset,"experiment":experiment,"row":row,"config":config,"chunks":chunks}
    for experiment, config in choices:
        print(f"Running {experiment}: {config or 'committed baseline'}", flush=True)
        row = {
            "experiment_id":experiment,"dataset_version":f"v3-{dataset[:12]}","dataset_hash":dataset,
            "strategy":config.strategy if config else "legacy 300 words / 40 overlap",
            "tokenizer":tokenizer.name,
            "chunk_size_tokens":config.budget if config else None,
            "chunk_overlap_tokens":config.overlap if config else None,
            "contextual_enrichment":config.enriched if config else False,
            "status":"completed", "dense_status":"unavailable", "blocked_reason":None,
        }
        result_rows.append(row)
        chunks = []
        if config and config.budget>model_limit:
            row.update(status="invalid",blocked_reason=f"{config.budget} exceeds E5 512-token input limit")
            save_progress()
            continue
        semantic = config and "semantic" in config.strategy
        if semantic:
            row.update(semantic_splitter_model=model.name if model else None,semantic_threshold=f"p{config.percentile}")
            if not model:
                row.update(status="blocked",blocked_reason=model_error or "Model not supplied")
                save_progress()
                continue
        start = perf_counter()
        chunks = c.build_structured_chunks(records,config,tokenizer,SOURCE,dataset) if config else legacy(records,tokenizer)
        row["processing_seconds"] = perf_counter()-start
        if semantic:
            row["semantic_splitter_runtime_seconds"] = row["processing_seconds"]
        metrics, by_record = structural(records,chunks,tokenizer,model_limit)
        row.update(metrics)
        oracle = []
        for query in queries:
            tags = query_tags(query)
            oracle.append({"experiment_id":experiment, **tags, **evaluate_oracle(query,by_record,by_id)})
        oracle_file.extend(oracle)
        breakdown = {"oracle":grouped(oracle,True)}
        breakdowns[experiment] = breakdown
        row.update({"oracle_"+key:value for key,value in breakdown["oracle"]["overall"].items()})
        indexed = [x for x in chunks if x["indexable"]]
        passages = [x["embedding_text"] for x in indexed]
        # Build lexical and dense independently over exactly the same indexable chunks.
        for method in ("bm25","dense"):
            start = perf_counter()
            if method=="bm25":
                search = BM25(passages)
            elif not model or row["max_embedding_tokens"]>model_limit:
                row["dense_status"] = (
                    "invalid_input_budget" if model else model_error or "model_not_supplied"
                )
                continue
            else:
                documents = model.embed(passages)
                query_vectors = model.embed([q["query"] for q in queries],role="query")
                row["dense_status"] = "completed"
            row[method+"_index_seconds"] = perf_counter()-start
            latencies, results = [], []
            tie_break = [x["id"] for x in indexed]
            for index,query in enumerate(queries):
                start = perf_counter()
                scores = search.scores(query["query"]) if method=="bm25" else documents @ query_vectors[index]
                ordered = sorted(range(len(indexed)), key=lambda i:(-scores[i],tie_break[i]))
                latencies.append((perf_counter()-start)*1000)
                result = retrieve(query,indexed,ordered,scores)
                results.append({
                    "experiment_id":experiment,"method":method,**query_tags(query), **result,
                })
            row[method+"_query_ms_mean"] = statistics.mean(latencies)
            row[method+"_query_ms_p95"] = sorted(latencies)[math.ceil(.95*len(latencies))-1]
            retrieval_file.extend(results)
            breakdown[method] = grouped(results)
            for scope in ("overall","development","held_out"):
                values = breakdown[method]["split"].get(scope,{}) if scope!="overall" else breakdown[method]["overall"]
                row.update({f"{method}_{scope}_{k}":v for k,v in values.items()})
        if (config and row["source_content_coverage"]==1 and row["faq_integrity"]==93
                and row["parent_only_records"]==5 and not row["oversized_chunks"]
                and not row["table_rows_split"] and not row["metadata_field_mismatches"]):
            candidates[experiment] = (chunks,row)
        print(f"  {len(chunks)} chunks, oracle {row.get('oracle_complete_evidence_rate',0):.3f}, dense {row['dense_status']}",flush=True)
        save_progress()
    if not candidates:
        raise ValueError("No configuration passed structural selection gates")
    # Development results determine selection. Held-out metrics are never used as ranking keys.
    selection_method = "dense" if any(row["dense_status"]=="completed" for _,row in candidates.values()) else "bm25"
    selected, (final, winner) = max(candidates.items(), key=lambda pair: (
        pair[1][1].get(f"{selection_method}_development_evidence_recall@1536tokens",-1),
        pair[1][1].get(f"{selection_method}_development_evidence_recall@5",-1),
        pair[1][1].get(f"{selection_method}_development_mrr@10",-1),
        -pair[1][1]["total_embedding_tokens"],
    ))
    result_rows.sort(key=lambda row: row["experiment_id"])
    for row in result_rows:
        row["selected"] = row["experiment_id"]==selected
    fields = list(dict.fromkeys(key for row in result_rows for key in row))
    with (output/"chunking_experiments.csv").open("w",encoding="utf8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(result_rows)
    c.write_jsonl(output/"chunking_question_results.jsonl",oracle_file)
    c.write_jsonl(output/"retrieval_eval_results.jsonl",retrieval_file)
    accounting = defaultdict(list)
    for chunk in final:
        accounting[chunk["record_id"]].append({
            key:chunk[key] for key in ("chunk_id","source_span","indexing_policy","embedding_token_count")
        })
    manifest = {
        "source":SOURCE,"sha256":dataset,"configuration":selected,"offset_units":"Unicode code points, half-open",
        "record_count":len(records),"chunk_count":len(final),"records":{
            record["id"]:{"record_type":record["record_type"],"parent_id":record.get("parent_id"),
                          "section_hash":record["section_hash"],"chunks":accounting[record["id"]]}
            for record in records
        },
    }
    (output/"chunking_source_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    summary = {
        "source":SOURCE,"source_sha256":dataset,"selected":selected,"selection_method":selection_method,
        "selection_metric":"development evidence recall within 1536 tokens, then evidence recall@5, MRR@10 and token cost",
        "eligible_candidates":sorted(earlier_candidates | candidates.keys()),
        "queries":len(queries),"answerability":dict(Counter(q["answerability"] for q in queries)),
        "language_counts":dict(Counter(q["language"] for q in queries)),
        "split_counts":dict(Counter(q["split"] for q in queries)),
        "runtime_seconds":perf_counter()-started,
        "model":{"name":model.name,"sha256":model.model_sha256,"device":"CPU", "batch_size":model.batch_size,
                 "pooling":"mean of unmasked tokens; L2 normalization", "dimension":next(iter(model.cache.values())).size,
                 "max_input":model.limit} if model else {"blocker":model_error},
        "benchmark_sha256":hashlib.sha256((HERE/"chunking_eval_queries.jsonl").read_bytes()).hexdigest(),
        "breakdowns":breakdowns,"selected_result":winner,
    }
    (output/"chunking_evaluation_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return final, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",type=Path)
    parser.add_argument("--model-unavailable")
    parser.add_argument("--resume",type=Path,help="Resume completed checkpoints and existing vectors")
    parser.add_argument("--output",type=Path,default=HERE)
    parser.add_argument("--chunks",type=Path,default=c.DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.chunks.resolve()==c.DEFAULT_INPUT:
        parser.error("chunks output must differ from the authoritative source")
    if not args.model_dir and args.chunks.resolve() == c.DEFAULT_OUTPUT:
        parser.error("Use --model-dir for the canonical export or a separate --chunks path for a proxy run")
    model = None
    if args.model_dir:
        from evals.chunking_model import E5
        model = E5(args.model_dir)
    final, selected = run(args.output,model,args.model_unavailable,args.resume)
    c.write_jsonl(args.chunks,final)
    assert hashlib.sha256(c.DEFAULT_INPUT.read_bytes()).hexdigest()==SNAPSHOT
    print(f"Selected {selected}; wrote {len(final)} chunks",flush=True)


if __name__ == "__main__":
    main()
