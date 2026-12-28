# NTI ChatBot

Embeddable chatbot for nti.sci.eg. Answers from official NTI sources with citations.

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
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pipelines.data.hierarchical_scraper

# Use the output directory printed by the crawler:
.\.venv\Scripts\python.exe -m pipelines.data.converter `
  --input data\rebuild_runs\<run>\crawl_records.jsonl `
  --output-root data\rebuild_runs\<run>

# Run the focused parser and converter tests:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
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

---

## Retrieval & Query Processing 

Hybrid multilingual retrieval subsystem connecting Egyptian Arabic, Modern Standard Arabic, English, and mixed Arabic-English queries to `BAAI/bge-m3` dense search on Qdrant and synchronized Okapi BM25 sparse search with Reciprocal Rank Fusion (RRF).

### Architecture & Key Modules

- `backend/app/retrieval/query_processor.py`: Language and dialect detection (`ar-EG`, `ar-MSA`, `en`, `mixed`), conservative text normalization (preserving URLs, emails, percentages, dates, technical acronyms, and NTI track codes), Arabic clitic-aware alias matching across all 26 NTI track codes and 25 initiatives, controlled bilingual AR↔EN lexical expansion for sparse search, follow-up rewriting hook (`needs_clarification` guard when context is absent), and safe metadata filter extraction.
- `backend/app/retrieval/retriever.py`: `Retriever` and `BM25SparseIndex` supporting `dense`, `sparse`, and `hybrid` (RRF, `rrf_k=60`) modes, mode-specific score thresholds (`DENSE_MIN_SCORE=0.35`, `SPARSE_MIN_SCORE=0.0`, `HYBRID_MIN_SCORE=0.0`), filter parity with `VectorStore._or_unknown()`, chunk/text deduplication, per-record capping (`MAX_CHUNKS_PER_RECORD=2`), optional adjacent-chunk expansion, fail-open Qdrant degradation, and atomic sparse-index lifecycle controls (`sparse_source`, `allow_chunks_fallback`, `refresh_sparse_index()`, `sync_with_vector_store()`, `rebuild_with_vector_store()`).
- `backend/app/retrieval/evaluate.py`: Reproducible retrieval accuracy and uncached stage-latency benchmark CLI (`--backend bge-m3` or `--backend hash`, plus optional `--live-qdrant` to score against live Qdrant instead of in-memory `ExactDenseVectorStore`).
- `backend/app/config.py` & `requirements.txt`: Environment-configurable retrieval settings (preserving `MIN_SCORE=0.35`, `EMBEDDING_DIM=1024`, `ALLOWED_SOURCE_DOMAIN="nti.sci.eg"`) and runtime dependencies (`qdrant-client>=1.12,<2.0`, `sentence-transformers>=3.0`). `backend/app/contract.py` remains untouched (`RetrievalHit.to_contract()` and `RetrievalResponse.to_retrieved_chunks()` map to `RetrievedChunk`).

### Quick Start & Complete Run Guide

#### Prerequisites
- **Python 3.11+** (tested on Python 3.11 and 3.13)
- **Docker Desktop / Docker Engine** with Docker Compose (for Qdrant)
- **~3 GB free disk/RAM** when running `BAAI/bge-m3` embeddings locally (`HashEmbedder` works offline with no model download for unit tests and smoke checks)

#### 1. Create Virtual Environment & Install Dependencies
From the **repository root**:

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# If PowerShell blocks script activation, run:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

```bash
# macOS / Linux (bash/zsh)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### 2. Environment Variables (Host Defaults)
Defaults in `backend/app/config.py` and `backend/app/retrieval/vector_store.py` work out of the box when running on your host against Docker Qdrant:

| Variable | Host Default | Docker Compose (`backend`) | Notes |
|---|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | `http://qdrant:6333` | Use `localhost:6333` from host scripts |
| `QDRANT_COLLECTION` | `nti_chunks` | `nti_chunks` | Qdrant collection alias |
| `EMBEDDING_BACKEND` | `bge-m3` | `bge-m3` | Set `hash` only for offline smoke tests |
| `EMBEDDING_DEVICE` | `auto` | `auto` | Set `cpu` if no CUDA GPU or when sharing 4 GB VRAM with Ollama |
| `EMBEDDING_DIM` | `1024` | `1024` | Must match `BAAI/bge-m3` |
| `MIN_SCORE` | `0.35` | `0.35` | Applied to dense cosine scores only |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` | `dense`, `sparse`, or `hybrid` |
| `HF_HUB_OFFLINE` | unset | unset | Set `1` once `BAAI/bge-m3` is cached locally for faster startup |

Copy `.env.example` to `.env` before running the chat server (see **LLM settings (.env)** below).

#### 3. Start Qdrant & Index the Knowledge Base (First-Time Setup)
Ensure Docker Desktop is running, then start the Qdrant service from the **repository root**:

```powershell
docker compose up -d qdrant
# Legacy Compose v1 fallback: docker-compose up -d qdrant
docker compose ps
```

Inspect the Qdrant collection from `backend/` (`build_index.py` uses `app.*` package imports, so run it inside `backend/`):

```powershell
Push-Location backend
python -m app.retrieval.build_index info
```

- On a **fresh clone**, `info` will return `{"alias": "nti_chunks", "collection": null, "versions": [], "points": 0}` because Docker volumes are local. Build the initial index once (~2.3 GB `BAAI/bge-m3` download on first run):
  ```powershell
  # Windows (inside backend/):
  python -m app.retrieval.build_index rebuild --backend bge-m3 --chunks ..\data\chunked\chunks.jsonl

  # macOS / Linux (inside backend/):
  # python -m app.retrieval.build_index rebuild --backend bge-m3 --chunks ../data/chunked/chunks.jsonl
  ```
- Confirm it succeeded (`"points": 1137` for the current chunk snapshot):
  ```powershell
  python -m app.retrieval.build_index info
  Pop-Location
  ```
- **Safety:** Do **not** run `docker compose down -v` (which deletes the `qdrant_data` volume), and do not re-run `rebuild` if the collection is already populated unless you updated `data/chunked/chunks.jsonl` (use `sync` for incremental updates).

#### 4. Run Tests, Live Search & Evaluations

```powershell
# A. Run all backend tests (196 tests) and evaluation tests (11 tests) from repo root
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m pytest backend\tests -q

$env:PYTHONPATH = ".;backend"
.\.venv\Scripts\python.exe -m pytest evaluation\tests -q

# B. Quick CLI dense search against live Qdrant (run inside backend/)
Push-Location backend
python -m app.retrieval.build_index search "مين ينفع يقدم في منحة HireReady؟" -k 5
Pop-Location

# C. Offline pipeline smoke check (run from repository root; no Qdrant or BGE-M3 needed)
python -m backend.app.retrieval.evaluate --backend hash --top-k 5

# D. Full benchmark against live Qdrant (baseline 124 queries or expanded 160 queries, from repo root)
python -m backend.app.retrieval.evaluate --backend bge-m3 --live-qdrant --output docs/retrieval_eval_live_qdrant.json
python -m backend.app.retrieval.evaluate --queries docs/retrieval_eval_queries_expanded.jsonl --backend bge-m3 --live-qdrant --output docs/retrieval_eval_expanded_live_qdrant.json

# E. Optional in-memory BGE-M3 accuracy & uncached latency benchmarks (run from repository root)
python -m backend.app.retrieval.evaluate --backend bge-m3 --output docs/retrieval_eval_bge_m3.json
python -m backend.app.retrieval.evaluate --queries docs/retrieval_eval_queries_expanded.jsonl --backend bge-m3 --output docs/retrieval_eval_expanded_bge_m3.json
python -m backend.app.retrieval.evaluate --backend bge-m3 --latency-report --output docs/retrieval_latency_bge_m3.json
```

#### 5. Run the Full App (FastAPI Backend + Frontend Chat UI)

- **Start the backend + frontend UI together** (requires Docker Qdrant and Redis Stack, and `.env` configured with either `GROQ_API_KEY` or local Ollama):
  ```powershell
  # From repository root (use `python -m uvicorn` so Windows App Control does not block .exe shims):
  $env:EMBEDDING_DEVICE = "cpu"
  $env:HF_HUB_OFFLINE = "1"   # optional after BAAI/bge-m3 is cached locally
  .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
  ```
  - NTI Website + floating chat widget: `http://127.0.0.1:8000/`
  - This is the only way to open the project, for everyone on the team. `/index.html` and `/chatbot.html` forward to it, and opening `index.html` as a file jumps to it.
  - Health check / Chat API: `GET http://127.0.0.1:8000/health`, `POST http://127.0.0.1:8000/chat` (`{"session_id": "...", "message": "...", "lang": "ar|en"}`)
  - The semantic answer cache is enabled in **shadow mode** by default: it records cache matches but always returns a fresh answer. Start local dependencies with `docker compose up -d qdrant redis`; use `SEMANTIC_CACHE_ENABLED=false` to disable the cache.
  - Or start the backend and its dependencies via Compose: `docker compose up --build`
- **Using `Retriever` directly in Python** (from `backend/`):
  ```python
  from app.retrieval.retriever import Retriever

  retriever = Retriever.for_production()
  resp = retriever.retrieve("عايز تفاصيل تراك W005", mode="hybrid", top_k=5)
  ```

### Benchmark & Verification Status

- **Backend & evaluation test suites:** `196 passed` in `backend/tests/` and `11 passed` in `evaluation/tests/` (`0` failed, `0` skipped).
- **`BAAI/bge-m3` + `BM25` + `Hybrid (RRF)` evaluation:**
  - **Live Docker Qdrant baseline (`docs/retrieval_eval_live_qdrant.json`, 112 answerable queries, `1,123` points):** Dense `Hit@5 = 0.8571` (`MRR@10 = 0.7500`), Sparse `Hit@5 = 0.8393` (`MRR@10 = 0.7296`), **Hybrid `Hit@5 = 0.9196`**, **`Hit@10 = 0.9643`**, **`MRR@10 = 0.7768`**, `filter_false_exclusions = 0` (`12.886 ms` mean Hybrid retrieval latency over HTTP).
  - **Expanded 160-query benchmark (`docs/retrieval_eval_expanded_bge_m3.json`, 143 answerable across all 25 initiatives, in-memory `ExactDenseVectorStore`):** **Hybrid `Hit@5 = 0.9231`**, **`Hit@10 = 0.9650`**, **`MRR@10 = 0.7807`**, `filter_false_exclusions = 0`.
  - **In-memory baseline & GPU latency (`docs/retrieval_eval_bge_m3.json` & `docs/retrieval_latency_bge_m3.json`):** Hybrid `Hit@5 = 0.9196`, `Hit@10 = 0.9643`, `MRR@10 = 0.7768`; warm uncached GPU query latency `17.670 ms` mean (`17.612 ms` p50).
- **Local Qdrant status:** Docker `qdrant/qdrant:v1.12.4` verified running on `localhost:6333` with `1,137` indexed chunks under alias `nti_chunks`.

### Documentation & Artifacts (`docs/`)

- Technical architecture, benchmarks & Generation handover: `docs/retrieval.md`
- Complete step-by-step Member 3 final report: `docs/member3_final_report.md`
- Expanded 160-query benchmark & evaluation JSON: `docs/retrieval_eval_queries_expanded.jsonl`, `docs/retrieval_eval_expanded_bge_m3.json`
- Live Docker Qdrant baseline evaluation JSON: `docs/retrieval_eval_live_qdrant.json`
- In-memory `BAAI/bge-m3` reference & GPU latency JSONs: `docs/retrieval_eval_bge_m3.json`, `docs/retrieval_latency_bge_m3.json`
- Manual 11-query quality trace & candidate expansion queries: `docs/retrieval_quality_samples.json`, `docs/proposed_eval_queries.jsonl`



## Core Speech Recognition (ASR)

This module provides local audio preprocessing and Speech-to-Text (STT) transcription for the NTI Chatbot with selectable local model presets (`seif-ct2` default, `cohere-nano`, `cohere-2.0`).

### Features

- Audio input validation and loading (WAV, MP3, M4A, FLAC, OGG, OPUS, WEBM, AAC).
- Audio conversion to mono and resampling to 16 kHz float32.
- Supports both **CTranslate2 INT8 Whisper** (`seif-ct2`, default) and Hugging Face Transformers `cohere_asr_v2` (`cohere-nano`, `cohere-2.0`).
- Loaded **once** from local storage (`models/<model-dir>/`) and reused across requests.
- Preserves Arabic–English code-switching verbatim (no destructive text normalization).

### Model Setup (Local & Docker)

Model weights live under `models/` (ignored by Git via `.gitignore` and mounted read-only into Docker at `/srv/models`).

Download the default **`seif-ct2`** model once from the repository root:

```powershell
hf download Seif-Eldeen-Sameh/whisper-medium-arabic-codeswitched-ct2 --revision 7676461a26fc6d62d1d852f54749c24d9cc383f7 --local-dir models/whisper-medium-arabic-codeswitched-ct2
```

- **Default Model (`seif-ct2`):** `Seif-Eldeen-Sameh/whisper-medium-arabic-codeswitched-ct2` (`ct2_whisper`, INT8)
- **Optional Presets:** `cohere-nano` (`CohereLabs/cohere-transcribe-2.0-nano`), `cohere-2.0` (`CohereLabs/cohere-transcribe-2.0`)
- **Dependencies:** `ctranslate2`, `torch`, `transformers>=5.27.0`, `huggingface-hub`, `soundfile`, `librosa`, `python-multipart` (plus `libsndfile1` & `ffmpeg` in `backend/Dockerfile`)
- **Target sample rate:** 16,000 Hz (mono)
- **Supported language options:** Arabic (`ar`), English (`en`), and automatic (`auto`).
- **Docker:** `docker-compose.yml` mounts `./models:/srv/models:ro`; after downloading the model on the host and rebuilding (`docker compose up --build`), verify readiness at `GET http://localhost:8000/transcribe/status`.

### Configuration (`backend/app/config.py`)

Environment variables (all optional; defaults shown):
- `STT_MODEL_KEY=seif-ct2` (`seif-ct2` | `cohere-nano` | `cohere-2.0`)
- `STT_DEVICE=auto` (`auto` | `cuda` | `cpu`)
- `STT_COMPUTE_TYPE=int8`
- `STT_LOCAL_FILES_ONLY=true`
- `STT_TRANSCRIPT_MODE=verbatim`
- `STT_PREWARM=0` (set `1` to prewarm on startup)
- `VOICE_INPUT=true`

### API Endpoints

- `GET /transcribe/status` — Returns STT readiness metadata (`model`, `model_revision`, `local_files_present`, `loaded`, `device`, `transcript_mode`) without triggering a model load.
- `POST /transcribe` — Multipart form upload (`file`: audio file, `language`: `auto` | `ar` | `en`). Returns `{success, transcription, language, effective_language, audio_duration, processing_time, total_processing_time, model, model_revision, error}`.

### Frontend Voice Flow (`frontend/nti-website-ui/ask-nti-widget.js`)

User records audio via `MediaRecorder` (encoded to 16 kHz mono WAV in the browser) → POSTs audio to `POST /transcribe` → configured local STT model transcribes → transcript populates the chat input → user submits through the existing `POST /chat` RAG/LangGraph flow. Browser TTS (`demo-accessibility.js` / `window.speechSynthesis`) remains untouched. Falls back to browser `SpeechRecognition` only if `MediaRecorder` is unavailable.

### Module Structure

```text
backend/app/
├── config.py                     # Centralized STT_* presets & settings
├── speech_api.py                 # FastAPI /transcribe & /transcribe/status router
└── speech/
    ├── __init__.py
    ├── audio_preprocessing.py    # Validation, mono conversion, 16 kHz resampling
    └── speech_recognition.py     # Singleton CT2 Whisper / Cohere ASR service
```

### Testing

Run the STT, preprocessing, and API tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/data/test_audio_preprocessing.py tests/data/test_speech_recognition.py -v
```


## Test UI (internal)

A page to try the chatbot and see which chunks the model was given. Needs Qdrant (indexed) and Ollama running.

```powershell
# From repository root:
$env:DEBUG_UI = "1"
$env:EMBEDDING_DEVICE = "cpu"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open http://localhost:8000/test. The routes do not exist unless `DEBUG_UI=1`.


## Fixing false refusals ("I don't know" when the answer is in the data)

The bot was refusing or mis-answering questions whose answers were in the NTI data
(for example the Qena branch address, or whether the Agentic AI track is open to students).
Retrieval was finding the right chunks. The problems were in how chunks were scored,
shown to the model, and how the model's reply was validated.

### Problems and fixes

| File | Problem | Fix |
|---|---|---|
| `backend/app/chat/generator.py` (`_MARKER`) | The citation regex only matched `[1]`. The model often writes `[1, 2]`, so no citation was found and a correct answer was turned into a refusal. This is why the Qena question was refused even though the model answered it. | The regex now accepts `[1, 2]`, `[1,2]`, `[1،2]` and `[1-2]`. They are normalised to `[1][2]`, and an out-of-range number still causes a refusal. |
| `backend/app/chat/generator.py` (`reply == NO_ANSWER`) | Exact string match. A reply like `NO_ANSWER.` skipped the refusal check and then failed on the missing citation. | The reply is stripped of spaces, dots, quotes and backticks before comparing. |
| `backend/app/chat/generator.py` (`_SYSTEM` prompts, en and ar) | The model was not told how to cite, how to read long source lists, or how to answer eligibility questions. | Added three rules: cite as `[1][2]`, search long lists (many branches or governorates) for the exact item, and for "who can apply" questions answer from the Audience and say no if another group is eligible. |
| `backend/app/chat/hybrid_adapter.py` (chunk text) | The model only saw `title + text`. The audience metadata (students / graduates) was never sent, so it guessed "yes" for Agentic AI, which is graduates only. | Each chunk now starts with a header such as `[Program: … \| Track: … \| Section: … \| Audience: graduates]`. |
| `backend/app/chat/hybrid_adapter.py` (score) | A chunk found only by BM25 got score `0.0` and was dropped by the `MIN_SCORE` gate, even when it was an exact keyword match (a branch name). | A BM25-only hit ranked in the top 3 now gets `MIN_SCORE` and passes the gate. Weaker BM25-only hits are still dropped. |
| `backend/app/chat/hybrid_adapter.py` (`build_hybrid_retriever`) | The dense search only looked at 20 candidates, so the right chunk could fall outside them. | `dense_top_k=100`, `sparse_top_k=30`. |
| `backend/app/chat/rag_pipeline.py` | Only 5 chunks reached the model, so supporting chunks (for example the eligibility one) were often cut. | Default `top_k` raised from 5 to 8. On a slow CPU this makes the prompt longer, so lower it if responses time out. |
| `backend/tests/test_generator.py`, `backend/tests/test_hybrid_adapter.py` | No coverage for these cases. | Added tests for grouped citations, `NO_ANSWER.`, the metadata header and the BM25-only pass. Updated the old test that expected every BM25-only hit to score 0. |

### Known limitation

All NTI branch addresses are in one long chunk (`NTI Contact and Locations`). The fixes above let
the model read it correctly, but the cleaner solution is to split that page into one chunk per branch
in the chunking step.


## Deploy

One AWS Lightsail server with Docker Compose and HTTPS: [docs/DEPLOY_LIGHTSAIL.md](docs/DEPLOY_LIGHTSAIL.md).

## LLM settings (.env)

Copy `.env.example` to `.env` (it is git-ignored) and fill it in. The backend reads it automatically.

- `GROQ_API_KEY` set: answers come from Groq, model `GROQ_MODEL`.
- `GROQ_API_KEY` empty or missing: answers come from local Ollama, model `LLM_MODEL`.

Real environment variables (e.g. `set LLM_MODEL=...`) win over `.env`. Never commit a real key.

## Assistant (chat structure)

`POST /chat` goes through `app/assistant/graph.py`, a LangGraph graph with per-session memory
(SQLite checkpoint while the session is active):

```
START -> agent --(tool call)--> tools (ToolNode) --(knowledge, complaints)----------> update_memory -> END
                                                 --(personalization, interview)--> agent (Pass 2) -> update_memory -> END
         agent --(greeting, no tool)--------------------------------------------------> update_memory -> END
```

- `agent`: the LLM picks one of the four tools (`app/assistant/tools.py`) or answers a greeting.
- `complaints` (`app/assistant/complaint.py`): runs in the shared ToolNode with the graph state
  injected (`InjectedState`). It asks for what happened and which program (at most two
  questions), then drafts an email the visitor sends themselves (`ChatResponse.complaint`); nothing
  is sent. Personal data is scrubbed before the model writes the draft, and a fixed template is used
  if the model fails or its draft fails the checks (`app/chat/complaint.py`). It saves its progress
  in `state["complaint"]` with `Command(update=...)`, so the next message continues it; the agent is
  told a complaint is in progress. A different request drops an unfinished complaint. With session
  memory off, a complaint is one message only.
- The catalog (`app/catalog/*.yaml`) holds the approved programs and their contact emails.
