"""Create embedding-ready chunks from the canonical NTI section JSONL.

The source JSONL is treated as authoritative because each record already
contains cleaned section text and section/document metadata. Chunk sizes and
overlaps are measured in whitespace-delimited words; this is a deterministic
approximation, not a model-specific tokenizer.
"""

import argparse
import hashlib
import bisect
from dataclasses import dataclass
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "data" / "converted" / "nti_records.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "chunked" / "chunks.jsonl"
DEFAULT_EXPERIMENTS = ROOT / "evals" / "chunking_experiments.csv"
EXPERIMENTS = ((200, 0), (200, 30), (300, 0), (300, 40), (400, 0), (400, 60))

MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
PLAIN_URL = re.compile(r"(?<!\()https?://[^\s)>\]]+")


def extract_links(text):
    """Return Markdown and bare HTTP(S) links in source order."""
    links = []
    masked = list(text)
    for match in MARKDOWN_LINK.finditer(text):
        links.append(
            {"text": match.group(1), "url": match.group(2), "type": "markdown"}
        )
        masked[match.start() : match.end()] = " " * (match.end() - match.start())
    masked_text = "".join(masked)
    for match in PLAIN_URL.finditer(masked_text):
        url = match.group(0).rstrip(".,;:")
        links.append({"text": url, "url": url, "type": "url"})
    links.sort(key=lambda link: text.find(link["url"]))
    return links


def _choose_end(text, tokens, start, size):
    """Choose a size-limited end, preferring paragraph then sentence boundaries."""
    limit = min(start + size, len(tokens))
    if limit == len(tokens):
        return limit

    floor = start + max(1, int(size * 0.6))
    target_start = tokens[floor - 1].end()
    target_end = tokens[limit - 1].end()
    paragraph_ends = [
        match.end()
        for match in re.finditer(r"\n[ \t]*\n", text[target_start:target_end])
    ]
    if paragraph_ends:
        boundary = target_start + paragraph_ends[-1]
        candidates = [
            index + 1
            for index in range(floor, limit)
            if tokens[index - 1].end() <= boundary
        ]
        if candidates:
            return candidates[-1]

    sentence_ends = [
        index + 1
        for index in range(floor, limit)
        if re.search(r"[.!?][\"')\]]?$", tokens[index - 1].group())
    ]
    return sentence_ends[-1] if sentence_ends else limit


def split_text(text, size, overlap):
    """Split text by approximate word count while preserving original slices."""
    if size < 1:
        raise ValueError("chunk size must be at least 1 word")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be non-negative and smaller than chunk size")

    tokens = list(re.finditer(r"\S+", text))
    if not tokens:
        return []

    chunks = []
    start = 0
    while start < len(tokens):
        end = _choose_end(text, tokens, start, size)
        chunk_text = text[tokens[start].start() : tokens[end - 1].end()]
        chunks.append((chunk_text, start, end))
        if end == len(tokens):
            break
        start = max(start + 1, end - overlap)
    return chunks


def build_chunks(records, size, overlap, source_path):
    chunks = []
    for record in records:
        content = record.get("text") or ""
        if not content.strip():
            continue
        link_inventory = extract_links(content)
        pieces = split_text(content, size, overlap)
        record_id = str(record.get("id") or record.get("doc_id") or "record")
        source_url = record.get("source_page_url") or record.get("source_url")
        recommendation_url = record.get("recommendation_url") or source_url
        apply_url = record.get("apply_url")
        category_memberships = record.get("category_memberships", [])
        if not isinstance(category_memberships, list):
            category_memberships = []
        for index, (text, start, end) in enumerate(pieces, 1):
            chunk = {
                "id": "{}-{:04d}".format(record_id, index),
                "doc_id": record.get("doc_id"),
                "source_record_id": record.get("id"),
                "source_file": source_path,
                "source_url": source_url,
                "page_url": source_url,
                "recommendation_url": recommendation_url,
                "apply_url": apply_url,
                "category_memberships": category_memberships,
                "title": record.get("title"),
                "initiative": record.get("initiative"),
                "initiative_id": record.get("initiative_id"),
                "language": record.get("language"),
                "section_type": record.get("section_type"),
                "heading_path": record.get("heading_path", []),
                "section_hash": record.get("section_hash"),
                "content_hash": record.get("content_hash"),
                "scraped_at": record.get("scraped_at"),
                "metadata": record.get("metadata", {}),
                "links": link_inventory,
                "text": text,
                "word_count": end - start,
                "chunk_index": index,
                "chunk_count": len(pieces),
            }
            chunks.append(chunk)
    return chunks


def experiment_metrics(records, size, overlap):
    chunk_count = 0
    word_counts = []
    split_records = 0
    for record in records:
        pieces = split_text(record.get("text") or "", size, overlap)
        chunk_count += len(pieces)
        word_counts.extend(end - start for _, start, end in pieces)
        split_records += len(pieces) > 1
    return {
        "chunk_size_words": size,
        "overlap_words": overlap,
        "source_records": len(records),
        "chunk_count": chunk_count,
        "split_records": split_records,
        "average_chunk_words": round(sum(word_counts) / len(word_counts), 2)
        if word_counts
        else 0,
        "min_chunk_words": min(word_counts) if word_counts else 0,
        "max_chunk_words": max(word_counts) if word_counts else 0,
    }


def read_records(path):
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    "Invalid JSON on line {} of {}".format(line_number, path)
                ) from error
            if not isinstance(record, dict):
                raise ValueError("Expected a JSON object on line {}".format(line_number))
            records.append(record)
    return records


def validate_source_links(records):
    """Return records whose source URL is missing or outside the NTI domain."""
    invalid = []
    for record in records:
        source_url = record.get("source_url")
        if (
            not isinstance(source_url, str)
            or not re.match(
                r"^https://(?:www\.)?nti\.sci\.eg(?:[/:?#]|$)",
                source_url.strip(),
            )
        ):
            invalid.append(record.get("id") or record.get("doc_id") or "unknown")
    return invalid


@dataclass(frozen=True)
class ChunkConfig:
    strategy: str = "hybrid"
    budget: int = 512
    overlap: int = 64
    enriched: bool = True
    percentile: int = 90


class UnicodeTokenizer:
    """Reproducible proxy for structural runs without model assets."""
    name = "unicode-word-punctuation-v1"
    limit = None
    pattern = re.compile(r"\w+|[^\w\s]")

    def offsets(self, text):
        return [match.span() for match in self.pattern.finditer(text)]

    def count(self, text):
        return len(self.offsets(text)) + 2


HEADINGS = re.compile(r"(?m)^ {0,3}#{1,6} +(.+?)\s*$")
PARAGRAPHS = re.compile(r"\n[ \t]*\n+")
SENTENCES = re.compile(r"(?<=[.!?\u061f])\s+")
BLOCK_LINES = re.compile(r"(?m)^(?=\s*(?:[-*+] |\d+\. |\|))")
TABLE_BLOCK = re.compile(r"(?m)(?:^ *\|[^\n]*(?:\n|$)){2,}")
LABELS = ("Initiative", "Category", "Track", "Track code", "Document", "Section")


def embedding_input(record, body, section, enriched, table_header=""):
    if not enriched:
        return table_header + body
    values = (
        record.get("initiative"), record.get("category"), record.get("track_name"),
        record.get("track_code"), record.get("title") if record.get("metadata", {}).get("source_format") == "pdf" else None,
        section,
    )
    prefix = "\n".join(f"{label}: {value}" for label, value in zip(LABELS, values) if value)
    return (prefix + "\n\n" if prefix else "") + table_header + body


def _semantic_boundaries(text, model, percentile):
    """Group adjacent sentences in source order, then score their cosine gaps."""
    points = sorted({0, len(text), *(m.end() for m in SENTENCES.finditer(text)),
                     *(m.end() for m in PARAGRAPHS.finditer(text))})
    groups = []
    start = points[0]
    for end in points[1:]:
        piece = text[start:end]
        if model.count("passage: " + piece) > 128:
            for low, high in _window_spans(piece, model, 120, 0, (), lambda body: body):
                if piece[low:high].strip():
                    groups.append((start + low, start + high))
            start = end
        elif model.count(piece) >= 40 or end == len(text):
            if piece.strip():
                groups.append((start, end))
            start = end
    if len(groups) < 3:
        return []
    vectors = model.embed([text[a:b] for a, b in groups])
    distances = 1 - (vectors[:-1] * vectors[1:]).sum(axis=1)
    threshold = float(model.np.percentile(distances, percentile))
    cuts = []
    last = 0
    for index, value in enumerate(distances):
        end = groups[index][1]
        if value >= threshold and model.count(text[last:end]) >= 64 and model.count(text[end:]) >= 40:
            cuts.append(end)
            last = end
    return cuts


def _window_spans(text, tokenizer, budget, overlap, break_groups, render, protected=()):
    tokens = [(a, b) for a, b in tokenizer.offsets(text) if b > a]
    if not tokens:
        return
    starts = [a for a, _ in tokens]
    groups = [sorted({bisect.bisect_left(starts, p) for p in group}) for group in break_groups]
    forbidden = {i for a, b in protected for i in range(
        bisect.bisect_right(starts, a), bisect.bisect_left(starts, b)
    )}
    start = 0
    while start < len(tokens):
        low = starts[start] if start else 0
        limit = min(len(tokens), start + budget)
        while limit > start:
            high = starts[limit] if limit < len(tokens) else len(text)
            if tokenizer.count("passage: " + render(text[low:high])) <= budget:
                break
            limit -= 1
        if limit == start:
            raise ValueError("Context prefix leaves no room for a source token")
        end = limit
        if end < len(tokens):
            floor = max(start + 1, start + int((limit - start) * .6))
            for group in groups:
                choices = [point for point in group if floor <= point <= limit and point not in forbidden]
                if choices:
                    end = choices[-1]
                    break
            if end in forbidden:
                legal = [point for point in range(start + 1, end) if point not in forbidden]
                if legal:
                    end = legal[-1]
        high = starts[end] if end < len(tokens) else len(text)
        yield low, high
        if end == len(tokens):
            break
        next_start = max(start + 1, end - overlap)
        if next_start in forbidden and end not in forbidden:
            next_start = end
        start = next_start


def build_structured_chunks(records, config, tokenizer, source_path, dataset_version):
    if config.strategy not in {"fixed", "recursive", "heading", "hybrid", "semantic", "hybrid-semantic"}:
        raise ValueError(f"Unknown chunk strategy: {config.strategy}")
    if not 0 <= config.overlap < config.budget:
        raise ValueError("require budget > overlap >= 0")
    if tokenizer.limit and config.budget > tokenizer.limit:
        raise ValueError(f"Budget {config.budget} exceeds model limit {tokenizer.limit}")
    semantic = config.strategy in {"semantic", "hybrid-semantic"}
    if semantic and not hasattr(tokenizer, "embed"):
        raise ValueError("Semantic splitting requires a local embedding model")
    chunks = []
    for record in records:
        text = record["text"]
        record_type = record.get("record_type")
        headings = list(HEADINGS.finditer(text))
        tables = list(TABLE_BLOCK.finditer(text))
        sections = [0, len(text)]
        if config.strategy in {"heading", "hybrid", "semantic", "hybrid-semantic"} and record_type not in {"faq", "faq_pair"}:
            # Keep short neighboring sections together, with their original headings.
            anchor = 0
            for heading in headings:
                if tokenizer.count(text[anchor:heading.start()]) >= config.budget * .45:
                    sections.append(heading.start())
                    anchor = heading.start()
        pieces = []
        for start, stop in zip(sorted(set(sections)), sorted(set(sections))[1:]):
            prior = next((h.group(1).strip() for h in reversed(headings) if h.start() <= start), None)
            first = next((h.group(1).strip() for h in headings if start <= h.start() < stop), None)
            heading = prior or first
            parent_only = record_type == "faq"
            atomic = record_type == "faq_pair"
            if parent_only or atomic:
                pieces.append((start, stop, heading, parent_only, None, False))
                continue
            block = text[start:stop]
            semantic_points = (
                _semantic_boundaries(block, tokenizer, config.percentile)
                if semantic and (config.strategy == "semantic" or tokenizer.count(block) > config.budget)
                else []
            )
            edges = [0, *semantic_points, len(block)]
            edges = [point for point in edges if not any(t.start() < start + point < t.end() for t in tables)]
            for left, right in zip(edges, edges[1:]):
                segment = block[left:right]
                origin = start + left
                breaks = () if config.strategy == "fixed" else (
                    [m.end() for m in PARAGRAPHS.finditer(segment)],
                    [m.start() for m in BLOCK_LINES.finditer(segment)],
                    [m.end() for m in SENTENCES.finditer(segment)],
                )
                local_tables = [t for t in tables if t.start() < origin + len(segment) and t.end() > origin]
                protected = (
                    [(max(0, t.start()-origin), min(len(segment), t.end()-origin)) for t in local_tables
                     if tokenizer.count("passage: " + embedding_input(record, t.group(), heading, config.enriched)) <= config.budget]
                    if config.strategy != "fixed" else []
                )
                # Reserve enough space to repeat the largest local table header.
                headers = ["\n".join(t.group().splitlines()[:2]) + "\n" for t in local_tables]
                header_reserve = max(headers, key=tokenizer.count, default="")
                def render(body):
                    return embedding_input(record, body, heading, config.enriched, header_reserve)
                for a, b in _window_spans(segment, tokenizer, config.budget, config.overlap, breaks, render, protected):
                    lo, hi = origin + a, origin + b
                    table = next((t for t in local_tables if t.start() < lo < t.end()), None)
                    header = "\n".join(table.group().splitlines()[:2]) + "\n" if table else ""
                    pieces.append((lo, hi, heading, False, header, bool(left and a == 0)))
        record_chunks = []
        for index, (lo, hi, heading, parent_only, header, semantic_cut) in enumerate(pieces, 1):
            body = text[lo:hi]
            embedded = None if parent_only else embedding_input(record, body, heading, config.enriched, header or "")
            count = tokenizer.count("passage: " + embedded) if embedded is not None else 0
            oversized = count > config.budget
            digest = hashlib.sha256(f"{record['id']}:{lo}:{hi}:{record.get('section_hash')}".encode()).hexdigest()[:16]
            identity = f"{record['id']}-{digest}"
            chunk = {k: v for k, v in record.items() if k not in {"id", "text"}}
            if heading and heading not in (record.get("heading_path") or []):
                chunk["heading_path"] = [*(record.get("heading_path") or []), heading]
            chunk.update(id=identity, chunk_id=identity, record_id=record["id"],
                         source_record_id=record["id"], source_file=source_path,
                         page_url=record.get("source_page_url") or record.get("source_url"),
                         chunk_index=index, chunk_count=len(pieces), source_span=[lo, hi],
                         dataset_version=dataset_version, text=body, embedding_text=embedded,
                         word_count=len(body.split()), token_count=tokenizer.count(body)-2,
                         embedding_token_count=count, indexable=not parent_only and not oversized,
                         indexing_policy="parent_only" if parent_only else "oversized_atomic" if oversized else "eligible",
                         semantic_break_before=semantic_cut, table_header_repeated=bool(header),
                         shared_modules=record.get("metadata", {}).get("shared_modules", []))
            record_chunks.append(chunk)
        for index, chunk in enumerate(record_chunks):
            chunk["previous_chunk_id"] = record_chunks[index-1]["id"] if index else None
            chunk["next_chunk_id"] = record_chunks[index+1]["id"] if index+1 < len(record_chunks) else None
        chunks.extend(record_chunks)
    return chunks


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build source-backed NTI chunks")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--strategy", default="hybrid")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--without-context", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--percentile", type=int, default=90)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("output must differ from the authoritative source")
    if not args.model_dir and args.output.resolve() == DEFAULT_OUTPUT:
        parser.error("The canonical export requires --model-dir; choose another --output for proxy tokenization")
    if args.model_dir:
        from evals.chunking_model import E5
        tokenizer = E5(args.model_dir)
    else:
        tokenizer = UnicodeTokenizer()
    records = read_records(args.input)
    if validate_source_links(records):
        parser.error("some records have an invalid source URL")
    version = hashlib.sha256(args.input.read_bytes()).hexdigest()
    source = args.input.resolve()
    chunks = build_structured_chunks(
        records, ChunkConfig(args.strategy, args.chunk_size, args.overlap,
                             not args.without_context, args.percentile),
        tokenizer, source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else str(source), version,
    )
    write_jsonl(args.output, chunks)
    print(f"Read {len(records)} records; wrote {len(chunks)} chunks to {args.output}")


if __name__ == "__main__":
    main()
