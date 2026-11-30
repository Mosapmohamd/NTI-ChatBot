"""Create embedding-ready chunks from the canonical NTI section JSONL.

The source JSONL is treated as authoritative because each record already
contains cleaned section text and section/document metadata. Chunk sizes and
overlaps are measured in whitespace-delimited words; this is a deterministic
approximation, not a model-specific tokenizer.
"""

import argparse
import csv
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
        source_url = record.get("source_url")
        for index, (text, start, end) in enumerate(pieces, 1):
            chunk = {
                "id": "{}-{:04d}".format(record_id, index),
                "doc_id": record.get("doc_id"),
                "source_record_id": record.get("id"),
                "source_file": source_path,
                "source_url": source_url,
                "page_url": source_url,
                "recommendation_url": source_url,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--experiments", type=Path, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=40)
    args = parser.parse_args()
    if args.chunk_size < 1 or args.overlap < 0 or args.overlap >= args.chunk_size:
        parser.error("require chunk-size > overlap >= 0")

    records = read_records(args.input)
    invalid_source_links = validate_source_links(records)
    if invalid_source_links:
        raise ValueError(
            "Missing or invalid source_url for records: {}".format(
                ", ".join(str(record_id) for record_id in invalid_source_links[:20])
            )
        )
    source_path = str(args.input.resolve().relative_to(ROOT)).replace("\\", "/")
    chunks = build_chunks(records, args.chunk_size, args.overlap, source_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for chunk in chunks:
            output.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    args.experiments.parent.mkdir(parents=True, exist_ok=True)
    rows = [experiment_metrics(records, size, overlap) for size, overlap in EXPERIMENTS]
    with args.experiments.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        "Read {} records; wrote {} chunks ({} words, {} overlap) to {} and {} experiments to {}.".format(
            len(records),
            len(chunks),
            args.chunk_size,
            args.overlap,
            args.output,
            len(rows),
            args.experiments,
        )
    )


if __name__ == "__main__":
    main()
