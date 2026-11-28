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
