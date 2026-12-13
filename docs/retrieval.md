# NTI AI Assistant — Retrieval & Query Processing (Member 3)

> **Ownership note:** `README.md` currently assigns `backend/app/retrieval` to P1 (Mostafa). This implementation was delivered within the Member 3 task scope (`query_processor.py`, `retriever.py`, retrieval evaluation, tests, and retrieval config/dependencies) without modifying unrelated workstream modules or `backend/app/contract.py`.

---

## 1. Retrieval Architecture

The retrieval subsystem connects incoming multilingual user queries (Egyptian Arabic, Modern Standard Arabic, English, and mixed Arabic-English) to the existing BGE-M3 dense embedder and Qdrant vector store while adding synchronized BM25 sparse retrieval and Reciprocal Rank Fusion (RRF).

```text
User Query (+ optional conversation_context, explicit_filters)
   │
   ▼
QueryProcessor  (backend/app/retrieval/query_processor.py)
   ├─ Language & dialect detection   -> ar | en | mixed | unknown  (ar-EG | ar-MSA)
   ├─ Conservative normalization     -> preserves numbers, dates, %, URLs, emails, track codes, acronyms
   ├─ Contextual rewriting (opt.)    -> resolves follow-ups from context; flags missing context safely
   ├─ Controlled bilingual expansion -> curated NTI AR<->EN lexicon for sparse_query
   └─ Metadata filter extraction     -> hard VectorStore filters + soft_preferences
   │
   ▼
Retriever  (backend/app/retrieval/retriever.py)
   ├─ Dense path   -> Embedder.embed_query(dense_query) -> VectorStore.search(..., min_score)
   ├─ Sparse path  -> BM25SparseIndex.search(sparse_query, filters)  [scrolled from Qdrant or chunks.jsonl]
   ├─ Hybrid path  -> RRF fusion (1 / (rrf_k + rank)) over dense + sparse candidates
   ├─ Post-select  -> chunk/text deduplication, per-record cap, optional adjacent-chunk expansion
   └─ Output       -> RetrievalResponse / list[RetrievalHit] -> .to_retrieved_chunks() -> RetrievedChunk
```

### Integration with Existing Components
- **Embedder (`backend/app/retrieval/embedding.py`)**: Uses `BGEM3Embedder` (`BAAI/bge-m3`, 1024-d L2-normalized dense vectors) or `HashEmbedder` (`EMBEDDING_BACKEND=hash` for offline tests) via `embed_query()` and `embed_documents()`.
- **Vector Store (`backend/app/retrieval/vector_store.py`)**: Uses `VectorStore.search()` and its existing Qdrant payload schema (`nti_chunks` alias, single unnamed 1024-d cosine vector, keyword/integer payload indexes, `_or_unknown` eligibility logic). No Qdrant collection rebuild or schema migration is required.
- **Shared Contract (`backend/app/contract.py`)**: Unchanged. `RetrievalHit.to_contract()` and `RetrievalResponse.to_retrieved_chunks()` map results cleanly to `RetrievedChunk(text, url, title, score, kind)`.

---

## 2. Query Processing Flow (`query_processor.py`)

1. **Language & Dialect Detection (`detect_language`)**:
   - Deterministic script-based detector ignoring URLs, email addresses, and pure numbers.
   - Returns `language` (`ar`, `en`, `mixed`, `unknown`) and `dialect` (`ar-EG`, `ar-MSA`, `none`, `unknown`) using curated Egyptian Arabic lexical markers (`ايه`, `ازاي`, `امتى`, `فين`, `مين`, `كام`, `عشان`, `ينفع`, etc.).
2. **Conservative Text Normalization (`normalize_query`)**:
   - Protects URLs, emails, track codes (`[DEINSW]\d{3}`), and hyphenated/dotted technical tokens (`BGE-M3`, `React.JS`) before normalization.
   - Arabic: strips diacritics (`\u064B-\u065F\u0670`) and tatweel (`\u0640`), normalizes Alef variants (`أ إ آ ٱ -> ا`), collapses whitespace, and preserves `ة` and `ى` in `normalized_query` (folding `ى -> ي`, `ة -> ه`, and Arabic-Indic digits `٠-٩ -> 0-9` inside `tokenize_for_lexical()` for sparse matching).
   - English: normalizes whitespace and repeated punctuation, fixes ALL-CAPS shouting while preserving acronyms (`AI`, `ML`, `IT`, `NTI`, `CCNA`, `GPA`, `RAG`, `LLM`, `BGE-M3`, etc.), and never stems words.
3. **Controlled Query Rewriting (`_maybe_rewrite`)**:
   - Clear, self-contained queries are **never rewritten**.
   - Follow-ups (e.g., `"طب والسن؟"`, `"هل البرنامج ده للخريجين؟"`) resolve verified initiative/track entities from `conversation_context` when present, or route through an optional `QueryRewriter` protocol (`llm_rewriter`).
   - If `conversation_context` is unavailable, `needs_clarification=True` is set and retrieval stops before dense or sparse search, preventing unrelated hits from answering the unresolved follow-up.
4. **Controlled Bilingual Query Expansion (`_controlled_expand`)**:
   - Driven by `DEFAULT_EXPANSION_LEXICON` (configurable, capped at `max_expansion_terms=14`).
   - Bridges the Arabic-query / English-document gap in the NTI corpus (1,093 of 1,128 chunks are English) on `sparse_query`, while keeping `dense_query` clean and retaining the primary query as `retrieval_queries[0]`.
5. **Conservative Metadata Filter Extraction (`extract_metadata_filters`)**:
   - Extracts `initiative_id` only when **one** unambiguous initiative is mentioned (multi-initiative comparisons go to `soft_preferences["mentioned_initiatives"]`).
   - Extracts `track_code` only when **one** verified NTI code (`KNOWN_TRACK_CODES`) appears.
   - Extracts `audience` (`students`, `graduates`, `employees`) only on explicit program-target phrasing (e.g., `"برامج للخريجين"`), **not** on personal eligibility questions (e.g., `"أنا موظف، ينفع أقدم؟"` -> `soft_preferences`).
   - Extracts `student_year` (1–5) and `years_since_graduation` only from explicit user statements.
   - **Never** auto-filters `language` (since Arabic queries must match English NTI chunks) and **never** filters unindexed fields such as `location` (`"في القاهرة"` -> `soft_preferences["locations"]`).

---

## 3. Retrieval Modes, Hybrid Fusion & Filtering (`retriever.py`)

### Dense Retrieval
Embeds `processed.dense_query` via `Embedder.embed_query()` and calls `VectorStore.search()` with hard metadata filters and `dense_min_score` (default `config.DENSE_MIN_SCORE = 0.35`).

### Sparse Retrieval (`BM25SparseIndex`)
- **Why in-process BM25 instead of Qdrant sparse vectors or `FlagEmbedding`?**
  - The existing Qdrant collection uses an unnamed single dense vector (`VectorParams(size=1024, distance=COSINE)`); adding Qdrant sparse vectors would require recreating the collection (prohibited).
  - `FlagEmbedding` is not in the runtime dependencies, and `BGEM3Embedder` wraps `SentenceTransformer` (dense only).
  - The NTI corpus has 1,123 indexable chunks (~218k tokens). Pure-Python Okapi BM25 (`k1=1.2, b=0.75`) builds in **0.25s** directly from Qdrant payloads (`BM25SparseIndex.from_vector_store`) or `data/chunked/chunks.jsonl` (`from_chunks_file`), avoiding a disconnected source of truth and running in **~1.1 ms/query**.
- **Lifecycle & Source Explicitness**: `Retriever` accepts `sparse_source` (`"auto" | "vector_store" | "chunks_file"`) and `allow_chunks_fallback`, exposes `sparse_source` and `timings_ms` on `RetrievalResponse`, builds candidate indexes atomically in `refresh_sparse_index(force=...)` (preserving the prior valid index on failure and skipping unchanged collections), and provides `sync_with_vector_store()` / `rebuild_with_vector_store()`. See Section 7 for uncached latency, contract compatibility, and Generation handover details.
- Uses `tokenize_for_lexical()` (Unicode word tokens, Arabic/Latin boundary splitting for `لـHireReady`, Arabic punctuation stripping, Alef/Ya/Ta-Marbuta/digit folding, and preserved technical tokens like `bge-m3`).

### Hybrid Fusion (Reciprocal Rank Fusion)
Because dense cosine similarity (`[-1, 1]`), BM25 (`[0, 30+]`), and fused RRF scores (`<= 2/(rrf_k+1)`) are on incompatible scales, `Retriever` uses **Reciprocal Rank Fusion**:
$$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{sparse}\}} \frac{1}{k_{\text{rrf}} + \text{rank}_r(d)}$$
with `rrf_k = 60` (configurable) and separate thresholds per mode (`DENSE_MIN_SCORE`, `SPARSE_MIN_SCORE`, `HYBRID_MIN_SCORE`).

### Metadata Filtering & Unknown-Metadata Preservation
`matches_filters()` mirrors `VectorStore.search()` identically across both paths:
- Exact equality on `language`, `initiative_id`, `record_type`, `section_type`, `category_id`, `track_code`.
- Unknown-metadata preservation (`_or_unknown`) on `audience`, `student_year`, and `years_since_graduation` so chunks lacking eligibility metadata are never silently hidden.

### Ranking, Deduplication & Error Handling
- Deduplicates by `chunk_id` and normalized whitespace text.
- Configurable `MAX_CHUNKS_PER_RECORD` (default `2`) prevents a single long document from dominating Top-K while keeping distinct tracks/records.
- Optional `ENABLE_ADJACENT_EXPANSION` (default `False`) attaches `previous_chunk_id`/`next_chunk_id` snippets from the same `record_id` without altering primary ranks or URLs; the hybrid chat adapter passes those snippets to generation as context under the retrieved chunk's citation.
- Empty queries return immediately; unavailable Qdrant connections degrade gracefully to sparse results in `hybrid` mode (`degraded=True`) and fail safely in `dense` mode when `fail_open=True`.

---

## 4. Configuration & Dependencies

### Configuration (`backend/app/config.py`)
All retrieval parameters are environment-configurable while preserving existing defaults (`MIN_SCORE=0.35`, `EMBEDDING_DIM=1024`, `ALLOWED_SOURCE_DOMAIN="nti.sci.eg"`):
- `RETRIEVAL_MODE` (`"hybrid"`), `RETRIEVAL_TOP_K` (`5`), `DENSE_TOP_K` (`20`), `SPARSE_TOP_K` (`20`), `RRF_K` (`60`)
- `DENSE_MIN_SCORE` (`MIN_SCORE`), `SPARSE_MIN_SCORE` (`0.0`), `HYBRID_MIN_SCORE` (`0.0`)
- `BM25_K1` (`1.2`), `BM25_B` (`0.75`), `MAX_CHUNKS_PER_RECORD` (`2`)
- `ENABLE_QUERY_EXPANSION` (`true`), `ENABLE_QUERY_REWRITING` (`true`), `ENABLE_AUTO_FILTERS` (`true`), `ENABLE_ADJACENT_EXPANSION` (`false`)

### Dependencies (`backend/requirements.txt`)
Added the two runtime packages already imported by `vector_store.py` and `embedding.py`:
- `qdrant-client>=1.12,<2.0` (matches `qdrant/qdrant:v1.12.4` in `docker-compose.yml`)
- `sentence-transformers>=3.0` (required for `BGEM3Embedder`)

**Runtime note:** Loading `BAAI/bge-m3` requires ~2.3 GB disk/RAM/VRAM and PyTorch; `HashEmbedder` (`EMBEDDING_BACKEND=hash`) remains available for lightweight CI/unit testing. Live Docker Qdrant (`qdrant/qdrant:v1.12.4` on `localhost:6333`, collection `nti_chunks_v20261204115254`, `1,123` points) is verified with `qdrant-client 1.20.0`.

---

## 5. Evaluation Report (`evals/chunking_eval_queries.jsonl`)

### Evaluation Protocol
- **Ground truth:** `evals/chunking_eval_queries.jsonl` (124 frozen queries; **112 `answerable` queries** scored; 12 diagnostic/temporal/absent queries excluded from accuracy metrics, matching `evals/chunking_benchmark.py`).
- **Corpus:** `data/chunked/chunks.jsonl` (**1,123 indexable chunks**, `BAAI/bge-m3` 1024-d dense embeddings on `embedding_text` + `BM25SparseIndex`).
- **Settings:** `top_k=10`, `dense_top_k=20`, `sparse_top_k=20`, `rrf_k=60`, `bm25_k1=1.2`, `bm25_b=0.75`, `auto_filters=True`, `max_chunks_per_record=0` (raw ranking evaluation).
- **Filter safety check:** `filter_false_exclusions = 0` across all 112 answerable queries.

### Overall Comparison — Live Docker Qdrant (`docs/retrieval_eval_live_qdrant.json`)
Executed against live Qdrant (`qdrant:nti_chunks_v20261204115254`, `1,123` points) across all `112` answerable queries (`filter_false_exclusions = 0`, `BM25` built from live Qdrant payloads in `0.565 s`):

| Mode | Hit@1 | Hit@5 | Hit@10 | Recall@5 | Recall@10 | Precision@5 | Precision@10 | MRR@10 | nDCG@5 | nDCG@10 | Mean Latency (ms)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense (`BAAI/bge-m3` via Qdrant)** | 0.6518 | 0.8571 | 0.9107 | 0.8482 | 0.9018 | 0.1732 | 0.0920 | 0.7500 | 0.7642 | 0.7826 | 14.244 |
| **Sparse (`BM25 + Expansion`)** | **0.6607** | 0.8393 | 0.8571 | 0.8304 | 0.8482 | 0.1696 | 0.0866 | 0.7296 | 0.7501 | 0.7559 | **1.219** |
| **Hybrid (`RRF k=60`)** | **0.6607** | **0.9196** | **0.9643** | **0.9107** | **0.9554** | **0.1857** | **0.0973** | **0.7768** | **0.8023** | **0.8177** | 12.886 |

*\*Mean retrieval latency over live Qdrant HTTP + BM25 + RRF with cached query embeddings (query encoding mean `56.24 ms` on CPU in `.venv`). See [retrieval_eval_bge_m3.json](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/docs/retrieval_eval_bge_m3.json) for the in-memory `ExactDenseVectorStore` reference (`Dense Hit@5 = 0.8482`, `Hybrid Hit@5 = 0.9196`, `MRR@10 = 0.7768`).*

### Breakdown by Language & Split (Live Qdrant: Hybrid vs. Dense vs. Sparse)

| Cohort | Queries | Dense Hit@5 / MRR@10 | Sparse Hit@5 / MRR@10 | Hybrid Hit@5 / MRR@10 |
|---|---:|---:|---:|---:|
| **`ar-EG` (Egyptian Arabic)** | 79 | 0.8228 / 0.7070 | 0.7975 / 0.6873 | **0.9114 / 0.7384** |
| **`ar` (MSA)** | 2 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | **1.0000 / 1.0000** |
| **`en` (English)** | 13 | **1.0000 / 0.8846** | 0.9231 / 0.7372 | **1.0000** / 0.8462 |
| **`mixed` (AR + EN)** | 18 | 0.8889 / 0.8135 | **0.9444 / 0.8796** | 0.8889 / 0.8704 |
| **`development` split** | 57 | **0.9298 / 0.8300** | 0.8421 / 0.7636 | **0.9298** / 0.8098 |
| **`held_out` split** | 55 | 0.7818 / 0.6670 | 0.8364 / 0.6942 | **0.9091 / 0.7426** |

### Uncached End-to-End Latency (`docs/retrieval_latency_bge_m3.json`) & Quality Samples (`docs/retrieval_quality_samples.json`)
- **Uncached GPU stage latency (`111` warm queries, `top_k=5`, `ExactDenseVectorStore` in memory):**
  - Model load (`BAAI/bge-m3`): `35.229 s`; dense corpus encoding: `66.833 s`; sparse BM25 build: `0.253 s`.
  - Warm Hybrid total: **`17.670 ms` mean** (`17.612 ms` p50, `19.003 ms` p95), dominated by query embedding (`15.022 ms` mean on CUDA GPU); `query_processing_ms` = `0.443 ms`, `sparse_search_ms` = `0.813 ms`, `fusion_ms` = `0.273 ms`.
- **Manual quality trace (11 representative cases in `docs/retrieval_quality_samples.json`):** **`10/10`** answerable cases (Egyptian Arabic, MSA, English, mixed, track code `E005`, registration status, employed eligibility, Creativa vs. evening CCNA comparison, Smart Village location) retrieved expected records in Top-5. On the unanswerable case (`"إيه أسئلة امتحان القبول..."`), dense cosine still reached `0.4979 > 0.35`, proving `MIN_SCORE=0.35` alone cannot replace LLM groundedness abstention.

### Ablations Measured
- **`MIN_SCORE = 0.35` on Dense (`BAAI/bge-m3`)**: Produced identical metrics (`Hit@1=0.6518`, `Hit@5=0.8482`, `Hit@10=0.9107`, `MRR@10=0.7497`) to `dense_min_score=0.0`, confirming `0.35` does not drop valid answerable BGE-M3 matches.
- **Auto-filters ablation (`auto_filters=False` vs `True`)**: Disabling auto-filters lowered Dense (`Hit@1 0.6339`, `MRR@10 0.7282`), Sparse (`Hit@1 0.5446`, `MRR@10 0.6430`), and Hybrid (`Hit@1 0.6161`, `Hit@10 0.9554`, `MRR@10 0.7490`), confirming that conservative initiative/track-code filtering improves precision without any false exclusions.

---

## 6. How to Run Tests & Evaluation

### Backend Unit & Integration Tests (43 Passed)
```powershell
cd backend
python -m pytest -v
```

### Reproducible Retrieval Evaluation
From the repository root:
```powershell
# Live Qdrant BGE-M3 + BM25 + Hybrid evaluation (requires Docker Qdrant running and indexed)
python -m backend.app.retrieval.evaluate --backend bge-m3 --live-qdrant --output docs/retrieval_eval_live_qdrant.json

# Expanded 160-query benchmark (all 25 initiatives, track codes, locations, MSA, follow-ups)
python -m backend.app.retrieval.evaluate --queries docs/retrieval_eval_queries_expanded.jsonl --backend bge-m3 --output docs/retrieval_eval_expanded_bge_m3.json

# In-memory BGE-M3 baseline accuracy & uncached latency evaluation
python -m backend.app.retrieval.evaluate --backend bge-m3 --output docs/retrieval_eval_bge_m3.json
python -m backend.app.retrieval.evaluate --backend bge-m3 --latency-report --output docs/retrieval_latency_bge_m3.json

# Fast offline pipeline smoke evaluation (HashEmbedder)
python -m backend.app.retrieval.evaluate --backend hash --top-k 5
```

---

## 7. Generation Handover & Contract Compatibility (`backend/app/chat/`)

- **Production instantiation:** Use `Retriever.for_production()` (enforcing `sparse_source="vector_store", allow_chunks_fallback=False`) so stale `chunks.jsonl` is never used if Qdrant is down. *(Note: `backend/app/main.py` and `backend/app/chat/` do not instantiate `Retriever` yet — this remains an open integration task for the Generation phase.)* Call `retriever.refresh_sparse_index(force=False)` after any external `build_index.py sync` / `rebuild`.
- **Internal Retrieval Contract (`RetrievalResponse` / `RetrievalHit`):**
  - `RetrievalHit` preserves full chunk `text`, `rank` (1-based), `score`, `dense_score`, `sparse_score`, `fusion_score`, `retrieval_method`, and all Qdrant payload provenance (`chunk_id`, `record_id`, `doc_id`, `parent_id`, `track_id`, `page_url`, `source_page_url`, `apply_url`, `heading_path`, `dataset_version`, `chunk_index`, `chunk_count`, `previous_chunk_id`, `next_chunk_id`, `registration_status`, `scraped_at`, `metadata`), plus structural fields (`source_file`, `source_span`, `table_header_repeated`, `semantic_break_before`, `shared_modules`) when present in payload.
  - *Upstream Qdrant payload limitation:* `vector_store.py` (`PAYLOAD_FIELDS`) does not currently index `source_file`, `source_span`, `table_header_repeated`, `semantic_break_before`, or `shared_modules` into Qdrant payloads, so those remain `None`/empty on live Qdrant hits unless Member 1 later expands `PAYLOAD_FIELDS`.
  - `contract.RetrievedChunk` exposes only `(text, url, title, score, kind)` and omits operational fields (`registration_status`, `scraped_at`, `apply_url`, `source_page_url`, `dense_score`). Use `response.to_retrieved_chunks()` only at legacy `RetrievedChunk` boundaries unless the team approves extending `contract.py`.
- **Generation grounding:** The generator filters non-allowed domains before sending sources to the model, treats source text as untrusted reference material, and refuses the complete response if it contains an invalid citation marker. The hybrid adapter includes any attached adjacent snippets in the cited context.
- **Score threshold & sufficiency policy:** `RetrievalResponse.result_status` distinguishes `"ok"`, `"empty_query"`, `"needs_clarification"`, `"no_results"`, `"degraded_partial"`, and `"degraded_empty"`. **Never** evaluate `config.MIN_SCORE = 0.35` against `hit.score` in `hybrid` mode (`RRF <= 0.0328`) or `sparse` mode. Gate low-confidence dense matches on `hit.dense_score` (`below_dense_threshold`), and prompt the LLM to abstain (`refused=True` with NTI Contact Us link) whenever retrieved chunks do not directly answer the question.

---

## 8. Expanded Benchmark Coverage & Known Limitations

1. **Baseline vs. Expanded Benchmark:** The original `evals/chunking_eval_queries.jsonl` (`124` queries, `112` answerable) is 80.4% `faq_pair`, has `2` `ar` (MSA) queries, `0` track-code/location queries, `0` context-dependent follow-ups, and covers `13/25` initiatives. Preserving all `124` queries unchanged, [retrieval_eval_queries_expanded.jsonl](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/docs/retrieval_eval_queries_expanded.jsonl) adds `36` source-verified queries (`160` total; `143` answerable; `25/25` initiatives covered; `11` MSA queries; track codes, campuses/locations, comparisons, follow-ups, clarifications, and absent/out-of-scope queries).
2. **Expanded `BAAI/bge-m3` evaluation (`docs/retrieval_eval_expanded_bge_m3.json`, in-memory `ExactDenseVectorStore`):** Hybrid achieved **`Hit@5 = 0.9231`**, **`Hit@10 = 0.9650`**, **`MRR@10 = 0.7807`**, `filter_false_exclusions = 0`, including `1.0000` Hit@5 on `track_code` (`n=5`), `duration_and_location` (`n=4`), `comparison` (`n=6`), and `follow_up` (`n=2`). *(Note: cohorts with `n < 5` are explicitly flagged `sample_size_sufficient: false`.)*
3. **Cross-lingual FAQ structure:** Most NTI chunks are English (`1,093/1,128`) while user queries are mostly Arabic. Sparse retrieval relies on `DEFAULT_EXPANSION_LEXICON`; unseen synonyms rely on the `BAAI/bge-m3` dense path.
4. **Contextual rewriting without LLM:** Deterministic rewriting resolves follow-up pronouns only when a verified track code or initiative appears in `conversation_context`; complex multi-turn ellipsis requires wiring an optional `QueryRewriter` implementation.
5. **Local sparse index memory:** `BM25SparseIndex` resides in process memory (`1,123` chunks); call `retriever.refresh_sparse_index()` after out-of-process `VectorStore.sync()` or `VectorStore.rebuild()`.
