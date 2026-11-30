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
  data/nti_scraper.py   (writes to data/raw/)
        │
        ▼
    data/raw/           ← original scraped files, never touched
        │
        ▼
  data/nti_cleaner.py   ← cleaning pipeline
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
├── nti_scraper.py         ← website scraper (outputs to data/raw/)
├── nti_cleaner.py         ← main cleaning pipeline
├── cleaning_config.py     ← all configuration and patterns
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
- Optional (for running `data/nti_scraper.py`): `pip install requests beautifulsoup4 markdownify`

### Usage

Run from the repository root (or `cd data/` and omit `data/`):

```bash
# Clean all files in data/raw/ -> data/processed/
python data/nti_cleaner.py

# Preview changes without writing files (dry-run)
python data/nti_cleaner.py --dry-run

# Clean a single file
python data/nti_cleaner.py --file hireready.md

# Custom directories
python data/nti_cleaner.py --raw-dir custom/raw --processed-dir custom/processed

# Scrape and automatically clean afterwards
python data/nti_scraper.py --clean
```

#### Run Data Cleaner Tests

```bash
# Standalone (no pytest required):
python data/tests/test_cleaner.py

# With pytest:
python -m pytest data/tests/ -v
```

### What the Cleaner Does

`data/nti_cleaner.py` applies 10 modular cleaning operations in order:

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

All patterns, thresholds, and feature toggles live in `data/cleaning_config.py`:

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
1. Add patterns/settings to `data/cleaning_config.py` (e.g., `UI_ELEMENT_PATTERNS`, `SOCIAL_LINK_CONFIG`, `INDUSTRY_PARTNERS_CONFIG`).
2. If new logic is needed, add a function `my_new_rule(text: str, stats: CleaningStats) -> str` in `data/nti_cleaner.py` and wire it into `clean_document()` with a toggle in `CLEANING_CONFIG`.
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
data/processed/*.md  ──►  data/nti_converter.py  ──►  data/converted/
                                  ▲
                          data/initiatives.yaml
```

### Output files (`data/converted/`)

| File | Purpose |
|------|---------|
| `nti_records.jsonl` | Full snapshot, one JSON record per line. This is the file the next stage consumes. |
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
2. **`data/initiatives.yaml`**: hand-reviewed defaults per initiative (key = file name without `.md`). Track-specific values found in the text override them. Keys starting with `_` are notes.
3. **Optional LLM (`--llm`)**: `gemini-2.5-flash-lite` fills only missing eligibility fields. Every value must include a verbatim quote that exists in the source text, otherwise it is dropped. Rules/yaml always win; conflicts set `metadata.needs_review`. The LLM never touches `text`.

### Installation

```bash
pip install pyyaml
pip install google-genai      # only for --llm
```

### Usage

```bash
# Convert data/processed/ -> data/converted/ (no LLM)
python data/nti_converter.py

# With Gemini eligibility enrichment (needs GEMINI_API_KEY)
export GEMINI_API_KEY=your_key      # PowerShell: $env:GEMINI_API_KEY="your_key"
python data/nti_converter.py --llm

# Custom paths
python data/nti_converter.py --input custom/processed --initiatives data/initiatives.yaml --out custom/converted
```

Re-run after every scrape + clean. Unchanged records produce no delta.
The run prints record counts and warnings (e.g. a course without `duration_hours`).
