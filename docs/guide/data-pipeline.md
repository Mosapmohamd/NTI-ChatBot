# Data pipeline

How NTI web pages become searchable chunks in Qdrant. All entry points run from the repo root
with `python -m pipelines.data.<module>`. Detailed per-step notes are in the main
[`README.md`](../../README.md).

```mermaid
flowchart LR
    W[nti.sci.eg] --> H[hierarchical_scraper<br/>crawl run]
    H --> CV[converter + validation]
    CV --> R[data/converted/nti_records.jsonl<br/>canonical dataset]
    R --> CH[backend/app/ingestion/chunking.py]
    CH --> C[data/chunked/chunks.jsonl]
    C --> BI[build_index rebuild / sync]
    BI --> Q[(Qdrant alias nti_chunks)]
```

## Stages

| Stage | Command | Output |
|---|---|---|
| Crawl | `python -m pipelines.data.hierarchical_scraper` | New run under `data/rebuild_runs/<run>/` (never overwrites) |
| Convert | `python -m pipelines.data.converter --input data/rebuild_runs/<run>/crawl_records.jsonl --output-root data/rebuild_runs/<run>` | `converted/nti_records.jsonl`, `nti_delta.jsonl`, `manifest.json`, quality reports |
| Replay | `python -m pipelines.data.replay <snapshot-run> <baseline-run>` | Reprocess a saved crawl |
| Enrich | `python -m pipelines.data.enrich BASELINE RUN [--include-news]` | Adds targeted pages/PDFs |
| Chunk | `cd backend && python -m app.ingestion.chunking` (`--chunk-size 512 --overlap 64` by default) | `data/chunked/chunks.jsonl` |
| Index | `cd backend && python -m app.retrieval.build_index sync` (or `rebuild`) | Qdrant collection behind the `nti_chunks` alias |

Legacy Markdown workflow (still available): `pipelines.data.scraper` → `data/raw/` →
`pipelines.data.cleaner` → `data/processed/` → `pipelines.data.markdown_converter` →
`data/converted_markdown/`.

## Data folders

| Path | Content |
|---|---|
| `data/pages/` | Hand-kept Markdown of key NTI pages (used to write the catalogs) |
| `data/processed/` | Cleaned Markdown per page |
| `data/converted/nti_records.jsonl` | **Canonical dataset** (one record per section, with metadata) |
| `data/chunked/chunks.jsonl` | Chunks that get embedded and indexed |
| `data/crawl_manifest.json`, `data/quality_report.*` | Crawl provenance and quality checks |

## Record metadata used for filtering

`initiative_id`, `record_type`, `section_type`, `language`, `audience_type`,
`student_years_allowed`, `max_years_since_graduation`, `employees_allowed`, `duration_hours`,
`locations`, `track_name`, `track_category`, `contact_email`, ... A field the website does not
state is absent/`null` — never guessed.

## Refreshing the knowledge base

1. Crawl and convert into a new run; review the quality report.
2. Promote the reviewed `nti_records.jsonl` to `data/converted/`.
3. Regenerate `data/chunked/chunks.jsonl`.
4. `python -m app.retrieval.build_index sync` (incremental) — or `rebuild` for a fresh
   versioned collection; `rollback` restores the previous one.
5. Run the retrieval evaluation (see [Evaluation & testing](evaluation-testing.md)).
