# NTI ChatBot

Embeddable chatbot for nti.sci.eg. Answers from official NTI sources with citations.

Folder ownership (do not edit another person's folder):
- P1 Mostafa: `backend/app/ingestion`, `backend/app/retrieval`
- P2 Mosap: `backend/app/chat`, `backend/app/speech`
- P3 Amr: `backend/app/catalog`
- P4 Aya: `widget/`
- P5 Manar: `admin/`, `backend/app/admin`, `evals/`

`backend/app/contract.py` is shared: change it only by agreement of all five.

Run backend tests: `cd backend && python -m pytest`

---

## NTI Data & Cleaning Pipeline

A reusable, idempotent, and safe data-cleaning pipeline that prepares scraped NTI website Markdown files for RAG ingestion.

### Workflow

```text
NTI Official Website
        │
        ▼
  pipelines/data/scraper.py   (writes to data/raw/)
        │
        ▼
    data/raw/           ← original scraped files, never touched
        │
        ▼
  pipelines/data/cleaner.py   ← cleaning pipeline
        │
        ▼
  data/processed/       ← clean files ready for RAG ingestion
        │
        ▼
  Future RAG Ingestion
```

### Data Directory Structure

```text
data/
│
├── raw/                   ← original scraped Markdown files (read-only)
│   ├── nti_overview.md
│   ├── hireready.md
│   └── ...
│
├── processed/             ← cleaned files (auto-generated, safe to delete and regenerate)
│   ├── nti_overview.md
│   ├── hireready.md
│   └── ...
│
│
├── cleaning_logs/         ← auto-generated per run
│   ├── cleaning_<timestamp>.log
│   ├── report_run_<timestamp>.json
│   └── report_run_<timestamp>.txt
│
└── tests/
    └── test_cleaner.py    ← 62 unit tests
```

### Installation

The cleaning pipeline uses the Python standard library only (Python 3.9+); no extra packages are required.

- Optional (for running cleaner tests with `pytest`): `pip install pytest`
- Optional (for running `pipelines/data/scraper.py`): `pip install requests beautifulsoup4 markdownify`

### Usage

Run from the repository root (or `cd data/` and omit `data/`):

```bash
# Clean all files in data/raw/ -> data/processed/
python -m pipelines.data.cleaner

# Preview changes without writing files (dry-run)
python -m pipelines.data.cleaner --dry-run

# Clean a single file
python -m pipelines.data.cleaner --file hireready.md

# Custom directories
python -m pipelines.data.cleaner --raw-dir custom/raw --processed-dir custom/processed

# Scrape and automatically clean afterwards
python -m pipelines.data.scraper --clean
```

#### Run Data Cleaner Tests

```bash
# Standalone (no pytest required):
python data/tests/test_cleaner.py

# With pytest:
python -m pytest data/tests/ -v
```

### What the Cleaner Does

`pipelines/data/cleaner.py` applies 10 modular cleaning operations in order:

| Step | Function | What it does |
|------|----------|-------------|
| 1 | `repair_encoding` | Conservatively repairs double-encoded UTF-8/Latin-1/Windows-1252 mojibake segments (e.g., smart quotes, dashes, `Naïve`, double-encoded Arabic) without corrupting mixed UTF-8 files; uncertain cases are preserved and flagged |
| 2 | `decode_html_entities` | Converts `&#x20;`, `&amp;`, `&quot;`, `&#39;`, etc. via `html.unescape()` |
| 3 | `remove_ui_elements` | Removes standalone modal close buttons (`Close`), breadcrumb labels, and tab-navigation labels while preserving meaningful sentences |
| 4 | `remove_repeated_social_links` | Removes duplicate footer social-media link clusters within a document |
| 5 | `remove_repeated_contact_footer` | Removes duplicate generic `Contact Us` navigation links within a document |
| 6 | `remove_industry_partners_ui` | Removes UI-only Industry Partners sections (empty carousels); preserves informational partnership descriptions |
| 7 | `centralize_general_links` / `remove_centralized_general_links` | Centralizes general NTI contact and social media links into `data/processed/nti_overview.md` (`## Official NTI Contact & Social Media`) and removes those general copies from other files while preserving program-specific emails (`D4m@nti.sci.eg`, `ETA@nti.sci.eg`, `DEY_Creativa@nti.sci.eg`) |
| 8 | `remove_navigation_links` | Removes website navigation links (e.g. `[Categories](cat6m.php)`, `[Tracks Details](cat4m.php)`, `[More Info](erp/)`) while preserving registration forms, PDFs (`WazefaTech.pdf`), and useful informational links |
| 9 | `remove_duplicate_sections` | Removes exact duplicate sections and intra-section duplicate paragraphs within the same file while preserving shared content across different Track/Location headings and across separate files |
| 10 | `normalize_markdown` | Normalises line endings, strips trailing whitespace, and collapses excessive blank lines while preserving Markdown structure |

#### Critical Preservation Rules

The pipeline **preserves**:
- All program descriptions, track details, and module contents
- Eligibility requirements, required documents, and application instructions
- FAQs and their answers
- Official email addresses, phone numbers, and support details
- Dates, deadlines, and program durations
- All Markdown structure (headings, lists, tables, code blocks, links) and YAML front-matter
- Valid Arabic and English Unicode

### Configuration & Extending Rules

All patterns, thresholds, and feature toggles live in `pipelines/data/cleaning_config.py`:

```python
CLEANING_CONFIG = {
    "repair_encoding": True,
    "decode_html_entities": True,
    "remove_ui_elements": True,
    "remove_repeated_social_links": True,
    "remove_repeated_contact_footer": True,
    "remove_industry_partners_ui": True,
    "centralize_general_links": True,
    "remove_navigation_links": True,
    "remove_exact_duplicate_sections": True,
    "normalize_markdown": True,
}
```

To add a new cleaning rule:
1. Add patterns/settings to `pipelines/data/cleaning_config.py` (e.g., `UI_ELEMENT_PATTERNS`, `SOCIAL_LINK_CONFIG`, `INDUSTRY_PARTNERS_CONFIG`).
2. If new logic is needed, add a function `my_new_rule(text: str, stats: CleaningStats) -> str` in `pipelines/data/cleaner.py` and wire it into `clean_document()` with a toggle in `CLEANING_CONFIG`.
3. Add test cases in `data/tests/test_cleaner.py` and run `python data/tests/test_cleaner.py`.

### Idempotency & Logs

- **Idempotent:** `clean(clean(document)) == clean(document)` — safe to re-run after every scrape.
- **Reports & logs:** Each run writes `cleaning_<timestamp>.log`, `report_run_<timestamp>.txt`, and `report_run_<timestamp>.json` to `data/cleaning_logs/`, including per-file counts and any items flagged for manual review.

---

## NTI JSONL Converter

Converts the clean Markdown in `data/processed/` into JSONL records for the future
chunking → embeddings → vector DB stage. It never edits the Markdown; it only reads it.

### Workflow

```text
data/processed/*.md  ──►  pipelines/data/markdown_converter.py  ──►  data/converted_markdown/
                                  ▲
                          pipelines/data/initiatives.yaml
```

### Output files (`data/converted_markdown/`)

| File | Purpose |
|------|---------|
| `nti_records.jsonl` | Full snapshot, one JSON record per line. This is the full snapshot for the Markdown workflow. |
| `nti_delta.jsonl` | Only records added/changed since the last run (`"op": "upsert"`) and removed ones (`"op": "delete"`). Use it for incremental vector-DB updates. |
| `manifest.json` | `id → section_hash` map used to compute the delta. Do not edit or delete; commit it. |
| `llm_cache.json` | Cached Gemini answers (only with `--llm`). |

### Record schema (fixed for all files)

`id`, `schema_version`, `doc_id`, `initiative_id`, `initiative`, `source_url`, `language`,
`scraped_at`, `content_hash`, `heading_path`, `section_type`, `title`, `text`,
`section_hash`, `metadata`.

- `section_type`: `course`, `course_part`, `shared_module`, `faq`, `terms`, `overview`, `contact`, `info`.
- `text` always starts with a breadcrumb (`Initiative > Category > Track > Section`) and is never rewritten.
- `id` is a deterministic hash, so re-running gives the same ids.
- Long sections are split on inner headings/bullets (max ~3.5K chars) with the same breadcrumb and metadata; `metadata.parent_id`, `part_index`, `part_total` link the parts.
- Repeated blocks (e.g. the 126-hour Career Development module) are stored once as `shared_module` and referenced from each track via `metadata.shared_modules`.
- "By Location" sections are folded into `metadata.locations` of each course.
- Each FAQ Q/A pair is its own record.

### Useful `metadata` fields (for retrieval filters)

`audience_type` (students / graduates / employees), `student_years_allowed`,
`student_years_only`, `max_years_since_graduation`, `employees_allowed`, `nationality`,
`funding`, `mode`, `attendance_min_pct`, `duration_hours`, `duration_months`,
`prerequisites`, `faculties_allowed`, `job_profiles`, `certifications`, `locations`,
`track_name`, `track_category`, `contact_email`.
A field that the website does not state is absent or `null` (unknown), never guessed.

### Where the metadata comes from

1. **Rules/regex** on the Markdown (hours, prerequisites, faculties, years, etc.).
2. **`pipelines/data/initiatives.yaml`**: hand-reviewed defaults per initiative (key = file name without `.md`). Track-specific values found in the text override them. Keys starting with `_` are notes.
3. **Optional LLM (`--llm`)**: `gemini-2.5-flash-lite` fills only missing eligibility fields. Every value must include a verbatim quote that exists in the source text, otherwise it is dropped. Rules/yaml always win; conflicts set `metadata.needs_review`. The LLM never touches `text`.

### Installation

```bash
pip install pyyaml
pip install google-genai      # only for --llm
```

### Usage

```bash
# Convert data/processed/ -> data/converted_markdown/ (no LLM)
python -m pipelines.data.markdown_converter

# With Gemini eligibility enrichment (needs GEMINI_API_KEY)
export GEMINI_API_KEY=your_key      # PowerShell: $env:GEMINI_API_KEY="your_key"
python -m pipelines.data.markdown_converter --llm

# Custom paths
python -m pipelines.data.markdown_converter --input custom/processed --initiatives pipelines/data/initiatives.yaml --out custom/converted
```

Re-run after every scrape + clean. Unchanged records produce no delta.
The run prints record counts and warnings (e.g. a course without `duration_hours`).

### Hierarchical crawl V3

The hierarchical crawler preserves the existing `data/raw/`, `data/processed/`, and
`data/converted/` snapshots. Each run writes to a new directory under
`data/rebuild_runs/` (or to a new path supplied with `--output-root`).

The crawler follows initiative detail links, discovers category links from the
site pages, and extracts track popup fragments directly. The website's popup
JavaScript uses jQuery `.load()` to fetch `data-target`-based HTML fragments;
the crawler follows that observed request template rather than simulating
browser clicks. It also archives the fetched HTML and records each source page.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r pipelines\data\requirements.txt
.\.venv\Scripts\python.exe -m pipelines.data.hierarchical_scraper

# Use the output directory printed by the crawler:
.\.venv\Scripts\python.exe -m pipelines.data.converter `
  --input data\rebuild_runs\<run>\crawl_records.jsonl `
  --output-root data\rebuild_runs\<run>

# Run the focused parser and converter tests:
.\.venv\Scripts\python.exe -m pip install -r pipelines\data\requirements-test.txt
.\.venv\Scripts\python.exe -m pytest tests\data\test_hierarchical_pipeline.py -q
```

The hierarchical run contains `raw/pages/`, `crawl_records.jsonl`,
`crawl_manifest.json`, `processed/`, `converted/nti_records.jsonl`,
`converted/nti_delta.jsonl`, `converted/manifest.json`, and machine-readable
and Markdown quality reports. The crawler refuses to reuse an existing output
directory, so it cannot overwrite an earlier crawl.

The committed core dataset is `data/converted/nti_records.jsonl`. The
raw response snapshots, intermediate crawl records, and run reports are
local crawl artifacts. Regenerate chunks from the new dataset in the
separate chunking workflow.

### NTI snapshot replay

The hierarchical crawler writes a new UTC-stamped run. To reprocess an
existing run with its fetch statuses, timestamps, and HTML snapshots, use:

```powershell
python -m pipelines.data.replay data/rebuild_runs/<snapshot-run> data/rebuild_runs/<baseline-run>
```

Use `converted/nti_records.jsonl` as the canonical source dataset.
The converter writes Markdown summaries under `processed/`.
`crawl_manifest.json` identifies the original snapshot run and
`reconciliation/audit.json` records source coverage and historical comparisons.
News is outside the configured knowledge base scope.

Duration mentions retain the source line, unit, and parsed number.
`duration_hours` covers the track detail itself. `total_hours` can also
include a linked shared module when its duration is absent from the track
detail. Unknown hours are omitted. Unresolved numeric conflicts retain their
evidence. Source content hashes identify raw response bytes, and section hashes
are computed from the canonical record content and selected metadata.
Embedded modal identity uses its source, markup ID, and section title.
FAQ pair identity uses the FAQ parent identity and question rather than the
answer or position. Use the reconciliation mapping when migrating older IDs.
For retrieval, aggregated FAQ sections provide parent context and individual
pairs provide the independently searchable entries.

### Targeted NTI enrichment

`python -m pipelines.data.enrich BASELINE RUN` applies public response snapshots from
`RUN/targeted_inventory.json` and preserves the verified baseline sources.
PDFs use Poppler's layout extraction or a reviewed Arabic transcription
stored alongside the source PDF. The ProGIG and Wazeefa-Tech financing
documents have unknown validity dates.

News is outside the core dataset. Adding `--include-news` exports a separate
JSONL from the archive and article snapshots supplied in the targeted
inventory. It discovers article URLs from the archive and does not guess IDs.

The link and PDF report distinguishes HTTP observations from extraction
outcomes. The duration report includes evidence lines and number spans.
Registration observations reused from the baseline are marked accordingly.

The current pipeline lives in `pipelines/data/`. Run its entry points from
the repository root with `python -m pipelines.data.<module>`. The
`validation` module is called by `converter`. The original Markdown
cleaner and converter remain available as `pipelines/data/cleaner.py` and
`pipelines/data/markdown_converter.py` for the legacy workflow.
