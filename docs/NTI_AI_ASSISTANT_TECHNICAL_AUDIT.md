# NTI AI Assistant — Comprehensive Technical Audit & Testing Readiness Report

**Audit Date:** 2026-12-21  
**Audit Type:** Read-Only Source-Code & Artifact Audit  
**Repository:** `NTI-ChatBot` (`main` branch, HEAD `a5ac648 Merge pull request #28 from Mosapmohamd/feat/single-chat-ui`)  
**Target System:** Official NTI AI Assistant (National Telecommunication Institute, Egypt)

---

## 1. Executive Summary

The NTI AI Assistant is a **production-oriented, multilingual (Arabic MSA, Egyptian Arabic, English, and mixed) Retrieval-Augmented Generation (RAG) chatbot** orchestrated by a **single-agent LangGraph application** with **native LLM tool calling**, **temporary per-session SQLite conversation memory**, **hybrid dense + sparse retrieval (BGE-M3 + Okapi BM25 + RRF)**, **deterministic grounded-answer validation**, and a **vanilla JavaScript chat widget** embedded into a local clone of the NTI website UI.

### Key Verified Findings

- **Orchestration is implemented with LangGraph**, NOT a bare stateless RAG endpoint. `MainAssistantAgent` ([backend/app/assistant/graph.py](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/backend/app/assistant/graph.py)) registers 4 callable tools executed via a shared LangGraph `ToolNode`:
  1. `knowledge` — **Implemented** (wraps `RagPipeline` with hybrid retrieval and deterministic claim validation).
  2. `personalization` — **Implemented** (profile extraction, skill-to-prerequisite/syllabus scoring over Qdrant tracks).
  3. `complaints` — **Implemented** (checks documented solutions first, scrubs PII, drafts a `mailto:` email card; never sends email).
  4. `interview` — **Placeholder** (returns `status: "not_implemented"`).
- **Temporary per-session conversational memory IS implemented** via LangGraph `SqliteSaver` (`SessionStore` in [backend/app/assistant/session_store.py](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/backend/app/assistant/session_store.py) + `memory.py`), including deterministic structured state, sliding window (`recent_messages`), threshold-triggered incremental LLM rolling summaries, contextual query rewriting, explicit termination tombstones, and background TTL cleanup (default 30 min TTL, 5 min sweep).
- **Hybrid retrieval is active in production** ([backend/app/retrieval/retriever.py](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/backend/app/retrieval/retriever.py)): `BAAI/bge-m3` (1024-d cosine via Qdrant) + in-process Okapi BM25 (scrolled from Qdrant payloads) fused with Reciprocal Rank Fusion (`rrf_k=60`).
- **Deterministic post-generation validation is extensive** ([backend/app/chat/generator.py](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/backend/app/chat/generator.py)): enforces number/currency/audience binding, email/URL/track-code verification, location reversal checks, cross-branch mixing guards, audience contradiction checks, source conflict reporting, and bracketed citation stripping.
- **No response streaming is implemented.** All LLM calls use `stream: False` and `temperature: 0`.
- **Voice input in the UI uses the browser Web Speech API**, NOT the repository's fine-tuned Whisper ASR module (`backend/app/speech/speech_recognition.py`), which is currently standalone/unwired to FastAPI.

### Critical Immediate Defects Discovered (Read-Only Audit — Not Fixed)

1. **Broken unstaged import in working tree (confirmed defect):** Unstaged changes in [backend/app/assistant/llm_adapter.py](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/backend/app/assistant/llm_adapter.py) import `_raise_for_groq_status` from `app.chat.llm`, **but `_raise_for_groq_status` does not exist** in [backend/app/chat/llm.py](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/backend/app/chat/llm.py). Loading `llm_adapter.py` will raise `ImportError`.
2. **Corpus size discrepancy (confirmed discrepancy):** Historical retrieval evaluations and [docs/retrieval.md](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/docs/retrieval.md) report **1,123 indexable chunks** (Qdrant collection `nti_chunks_v20261204115254`). The **current** [data/chunked/chunks.jsonl](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/data/chunked/chunks.jsonl) contains **658 total / 653 indexable / 5 non-indexable chunks** (`en: 637`, `mixed: 16`, 25 initiatives). Live Qdrant contents were not queried during this read-only audit (**Unverified** whether Qdrant currently holds 653 or 1,123 points).
3. **Contract mismatches (confirmed defects):**
   - `graph.py` emits `reply_kind="clarification"`, while `contract.ChatResponse` allows `Literal["answer", "partial", "clarify", "not_found", "chat", "off_topic"] | None`.
   - `session_store.py` registers `ProgramCard` and `ClarificationOption` in `SqliteSaver.with_allowlist(...)`, whereas `app.contract` defines `Program` and `Choice` (and `ComplaintDraft`).
   - `ask-nti-widget.js` hardcodes `maxlength="500"` on the chat input and `.slice(0, 500)` on speech transcripts, while `nti-chat-config.js` and `ChatRequest` allow `2000` characters.

### Git Status at Audit Time (Preserved Untouched)

- Branch: `main` (up to date with `origin/main`)
- Unstaged modified files (NOT modified by this audit):
  - `backend/app/assistant/llm_adapter.py` (imports non-existent `_raise_for_groq_status`, 2 insertions / 2 deletions)
  - `frontend/nti-website-ui/nti-chat-config.js` (`REQUEST_TIMEOUT_MS: 60000` → `300000`, 1 insertion / 1 deletion)

---

## 2. Actual Technology Stack

### Backend

| Technology | Version / Constraint | Where Used | Role in Implementation |
|---|---|---|---|
| Python | `3.12` (CI) / `3.13` (local bytecode) | Entire backend & pipelines | Primary backend & data pipeline language |
| FastAPI | `>=0.115` | `backend/app/main.py`, `chat_api.py`, `debug_ui.py` | REST API server, CORS middleware, static frontend fallback |
| Uvicorn (`[standard]`) | `>=0.30` | Runtime server | ASGI server (Unverified exact launch command in prod) |
| Pydantic | `>=2.7` | `contract.py`, `retriever.py`, `query_processor.py`, `evaluation/config.py` | Request/response schemas, internal models, filter validation |
| HTTPX | `>=0.27` | `backend/app/chat/llm.py` | Synchronous HTTP client for Groq and Ollama APIs |
| PyYAML | `>=6.0` | `backend/app/catalog/loader.py`, `pipelines/data/` | Loads `programs.yaml`, `tracks.yaml`, `locations.yaml`, `initiatives.yaml` |
| SQLite (stdlib) | Python bundled | `backend/app/assistant/session_store.py` | Temporary active-session registry & LangGraph checkpoints (WAL mode) |
| SQLAlchemy / Alembic / psycopg / pgvector | `>=2.0` / `>=1.13` / `>=3.2` / `>=0.3` | Listed in `requirements.txt` | **Declared in `requirements.txt` only** — not actively wired into `backend/app/` |

### AI, Orchestration & LLM

| Technology | Version / Exact Name | Where Used | Role in Implementation |
|---|---|---|---|
| LangGraph | `>=1.0` | `backend/app/assistant/graph.py`, `state.py`, `tools.py` | Single `MainAssistantAgent` state graph (`agent` → `tools` → `update_memory`), `ToolNode`, `Command`, `InjectedState` |
| `langgraph-checkpoint-sqlite` | `>=3.0` | `backend/app/assistant/session_store.py` | `SqliteSaver` temporary per-session state persistence |
| LangChain Core | Transitive via LangGraph | `graph.py`, `llm_adapter.py`, `tools.py` | `AIMessage`, `HumanMessage`, `SystemMessage`, `ToolMessage`, `StructuredTool`, `convert_to_openai_tool` |
| Groq API (Primary if `GROQ_API_KEY` set) | Default `qwen/qwen3.8-27b` (`GROQ_MODEL`) | `backend/app/chat/llm.py`, `llm_adapter.py` | OpenAI-compatible cloud chat completions (`/chat/completions`), `temperature=0`, `stream=False`, 3 retries on HTTP 429 |
| Ollama (Local fallback) | Default `gemma3:4b` in `config.py`; `gemma3-gpu:latest` in `.env.example` | `backend/app/chat/llm.py`, `llm_adapter.py` | Local `/api/chat`, `think: False`, `temperature: 0`, `num_ctx: 8192`, `stream: False` |
| Langfuse | `>=3.0` | `backend/app/assistant/observability.py` | Optional turn/agent tracing; no-op unless `LANGFUSE_ENABLED=true` AND keys present |
| `oddadmix/whisper-large-v3-turbo-arabic-dialectal` | HuggingFace ID | `backend/app/speech/speech_recognition.py` | **Standalone / Unwired** Arabic dialectal ASR (`torch`, `transformers`, `accelerate`, `soundfile`, `librosa`) |

### Retrieval and RAG

| Technology | Version / Exact Name | Where Used | Role in Implementation |
|---|---|---|---|
| Qdrant (`qdrant-client`) | `qdrant/qdrant:v1.12.4` (Docker), client `>=1.12,<2.0` | `backend/app/retrieval/vector_store.py` | Vector DB, cosine similarity, HNSW (`m=16, ef_construct=128`), keyword/integer payload indexes, versioned alias `nti_chunks` |
| `sentence-transformers` | `>=3.0` | `backend/app/retrieval/embedding.py` | Loads dense embedding model (`BGEM3Embedder`) |
| `BAAI/bge-m3` | 1024-d, `max_seq_length=1024` | `backend/app/retrieval/embedding.py` | Multilingual dense embeddings (L2-normalized; no query/doc instruction prefix) |
| `HashEmbedder` | Offline bag-of-words hashing (1024-d) | `backend/app/retrieval/embedding.py` | CI/unit tests ONLY (`EMBEDDING_BACKEND=hash`) |
| Okapi BM25 (custom pure Python) | `k1=1.2`, `b=0.75`, Lucene IDF | `backend/app/retrieval/retriever.py` | In-process sparse lexical index built from Qdrant payloads (`sparse_source="vector_store"`) |
| Reciprocal Rank Fusion (RRF) | `rrf_k=60` | `backend/app/retrieval/retriever.py` | Fuses dense cosine + BM25 lexical rankings into hybrid ranking |
| Reranker | None wired in production | `rag_pipeline.py` (hook slot only) | `reranker` parameter defaults to `None` in production |

### Data Engineering

| Technology | Version | Where Used | Role in Implementation |
|---|---|---|---|
| `beautifulsoup4` / `soupsieve` | `4.15.0` / `4.1.3` | `pipelines/data/` | HTML parsing for NTI website scraping |
| `requests` / `urllib3` / `certifi` / `charset-normalizer` / `idna` | `2.34.2` / `2.8.0` / `2026.11.20` / `3.5.3` / `3.20` | `pipelines/data/` | HTTP fetching during crawling |
| `markdownify` | `1.2.4` | `pipelines/data/markdown_converter.py`, `converter.py` | HTML-to-Markdown conversion |
| `trafilatura` | `>=1.12` | `requirements.txt` | Declared dependency (text extraction) |
| `numpy` / `onnxruntime` / `tokenizers` | `2.5.5` / `1.32.0` / `0.23.3` | `evals/chunking_benchmark.py`, `chunking_model.py` | Chunking experiment benchmarking with `Xenova/multilingual-e5-small` |

### Frontend & Infrastructure

| Technology | Version / Location | Role in Implementation |
|---|---|---|
| Vanilla JavaScript (ES2020+) + HTML5 + CSS3 | `frontend/nti-website-ui/ask-nti-widget.js`, `ask-nti-chat-hd.css`, `nti-chat-config.js`, `nti-complaint-mail.js` | Single embedded chat widget (`Ask NTI`), no frontend framework or bundler |
| Browser Web Speech API | `window.SpeechRecognition \|\| window.webkitSpeechRecognition` | Client-side voice-to-text in the chat widget |
| Docker & Docker Compose | `docker-compose.yml`, `backend/Dockerfile` | Deploys `qdrant:v1.12.4` (ports 6333/6334) and `backend` (port 8000) with volumes `qdrant_data`, `hf_cache`, and `./data:/data:ro` |
| GitHub Actions CI | `.github/workflows/ci.yml` | Runs `pytest` on `backend`, `tests/data`, and `node --test` on `frontend/nti-website-ui/tests/*.test.js` |

*(No secrets, API keys, tokens, or credentials from `.env` are exposed in this report.)*

---

## 3. Repository and Module Map

| Component | File / Directory | Responsibility | Key Dependencies | Status |
|---|---|---|---|---|
| FastAPI Entrypoint | `backend/app/main.py` | Creates app, CORS, lifespan (TTL loop + Langfuse flush), mounts `/health`, `/chat`, `/sessions/*`, optional `/debug/chat` + `/test`, serves `frontend/nti-website-ui/` fallback | `chat_api.py`, `debug_ui.py`, `session_store.py`, `observability.py` | Implemented |
| Config & `.env` Loader | `backend/app/config.py` | Loads `.env` (real env wins), defines retrieval, LLM, memory, and Langfuse settings | stdlib `os`, `pathlib` | Implemented |
| Shared Contract | `backend/app/contract.py` | Pydantic contracts (`ChatRequest`, `ChatResponse`, `RetrievedChunk`, `Program`, `Track`, `Location`, `ComplaintDraft`, `Choice`, `Profile`, etc.) | `pydantic` | Implemented |
| Public Chat API | `backend/app/chat_api.py` | `POST /chat`, `DELETE /sessions/{session_id}`, `POST /sessions/{session_id}/terminate` | `graph.py`, `session_store.py` | Implemented |
| Debug UI | `backend/app/debug_ui.py`, `backend/app/static/test.html` | `GET /test`, `POST /debug/chat` (only when `DEBUG_UI=1`), `build_pipeline()`, `RecordingLLM` | `rag_pipeline.py`, `demo.py`, `llm.py` | Implemented |
| Main Agent Graph | `backend/app/assistant/graph.py` | LangGraph 3-node state machine (`agent` → `tools` → `update_memory`), system prompt, direct greetings, scope guardrail, spellcheck | `langgraph`, `llm_adapter.py`, `memory.py`, `tools.py`, `observability.py` | Implemented |
| Agent State | `backend/app/assistant/state.py` | `AssistantState` TypedDict with per-turn message reset reducer + persistent memory slots | `langchain_core` | Implemented |
| LLM Tool Adapter | `backend/app/assistant/llm_adapter.py` | Exposes `bind_tools()` on top of `GroqLLM`/`OllamaLLM` for native tool calling | `chat/llm.py` | **Broken (unstaged import defect)** |
| Session Store | `backend/app/assistant/session_store.py` | SQLite active-session registry, `SqliteSaver` checkpointer, locks, TTL cleanup thread, tombstones | `sqlite3`, `langgraph-checkpoint-sqlite` | Implemented (allowlist typo) |
| Conversational Memory | `backend/app/assistant/memory.py` | Deterministic structured state extraction, sliding window, incremental LLM rolling summary, contextual query rewriting | `config.py`, `ThreadPoolExecutor` | Implemented |
| Tool Registry | `backend/app/assistant/tools.py` | Registers 4 LangGraph tools: `knowledge`, `personalization`, `complaints`, `interview` | `rag_pipeline.py`, `personalization.py`, `complaint.py` | 3 Implemented, 1 Placeholder |
| Personalization Service | `backend/app/assistant/personalization.py` | Multi-turn profile extraction, Qdrant track search (`top_k=100`), prerequisite/content skill scoring | `embedding.py`, `vector_store.py`, `chat/profile.py` | Implemented |
| Complaints Workflow | `backend/app/assistant/complaint.py` | Documented-solution check first, PII scrubbing, LLM draft + template fallback (`check_draft`), `ComplaintDraft` | `chat/complaint.py`, `privacy/scrub.py`, `catalog/loader.py` | Implemented |
| Langfuse Tracing | `backend/app/assistant/observability.py` | Optional Langfuse callback & turn span recording | `langfuse` (optional) | Implemented (disabled by default) |
| Query Processor | `backend/app/retrieval/query_processor.py` | Language/dialect detection, typo fix, normalization, rewriting hook, bilingual expansion, intent & decomposition, conservative filters | `spellcheck.py`, `config.py` | Implemented |
| Spellcheck | `backend/app/retrieval/spellcheck.py` | Deterministic AR/EN typo correction (dot-confusion, repeated letters, bounded Damerau-Levenshtein) with protected spans | stdlib | Implemented |
| Embedder | `backend/app/retrieval/embedding.py` | `BGEM3Embedder` (`BAAI/bge-m3`, 1024-d) & `HashEmbedder` (tests only) | `sentence-transformers` | Implemented |
| Vector Store | `backend/app/retrieval/vector_store.py` | Qdrant client wrapper, versioned collections, alias swaps, `sync`/`rebuild`/`rollback`, `_or_unknown` filtering | `qdrant-client` | Implemented |
| Hybrid Retriever | `backend/app/retrieval/retriever.py` | `BM25SparseIndex`, RRF fusion, location/intent preference reranking, dedup, diversity caps, adjacent-chunk attachment | `query_processor.py`, `embedding.py`, `vector_store.py` | Implemented |
| Index CLI | `backend/app/retrieval/build_index.py` | CLI for `rebuild`, `sync`, `search`, `info`, `rollback` | `vector_store.py`, `embedding.py` | Implemented |
| Retrieval Adapter | `backend/app/chat/hybrid_adapter.py` | Bridges `Retriever.for_production()` to `RagPipeline`, builds metadata headers, preserves `dense_score` / BM25 top-3 gating, attaches `#track-<id>` | `retriever.py`, `config.py` | Implemented |
| RAG Pipeline | `backend/app/chat/rag_pipeline.py` | Orchestrates non-factual check → retrieve → optional rerank → `filter_usable_chunks` → `generate_answer` | `generator.py` | Implemented |
| Generator & Validator | `backend/app/chat/generator.py` | Bilingual system prompts, score gating, claim splitting, deterministic fact/entity/number/currency/audience/location/conflict validation, citation stripping | `query_processor.py`, `config.py` | Implemented |
| LLM Client | `backend/app/chat/llm.py` | `GroqLLM` and `OllamaLLM` (`temperature=0`, `stream=False`) | `httpx` | Implemented |
| Stub Retriever | `backend/app/chat/stub_retriever.py` | Offline keyword search for demos/tests | `chunks.jsonl` | Utility / Dev only |
| Privacy Scrubber | `backend/app/privacy/scrub.py` | Redacts emails, Egyptian national IDs (14 digits starting 2/3), mobile/landline/international phones (Latin, Arabic-Indic, Persian digits) | stdlib `re` | Implemented |
| Static Catalog | `backend/app/catalog/` | Hand-verified YAML catalogs (`programs.yaml`, `tracks.yaml`, `locations.yaml`) + loaders & rules | `pyyaml`, `pydantic` | Partially used (complaints uses `programs.yaml`; personalization uses Qdrant) |
| Speech / ASR | `backend/app/speech/` | `audio_preprocessing.py` + `speech_recognition.py` (Whisper Large-v3-Turbo Arabic Dialectal) | `torch`, `transformers`, `librosa`, `soundfile` | **Standalone / Unwired to API** |
| Data Ingestion / Cleaning | `pipelines/data/` | `hierarchical_scraper.py`, `scraper.py`, `cleaner.py`, `cleaning_config.py`, `converter.py`, `markdown_converter.py`, `enrich.py`, `validation.py`, `initiatives.yaml` | `requests`, `beautifulsoup4`, `markdownify` | Implemented (offline CLI) |
| Chunking | `backend/app/ingestion/chunking.py` | Word-based boundary-aware chunking from `data/converted/nti_records.jsonl` to `data/chunked/chunks.jsonl` | stdlib | Implemented (offline CLI) |
| Frontend Website & Widget | `frontend/nti-website-ui/` | Local NTI site clone + `ask-nti-widget.js`, `ask-nti-chat-hd.css`, `nti-chat-config.js`, `nti-complaint-mail.js`, `nti-routes.json` | Vanilla JS, Web Speech API | Implemented |
| Evaluation Suites | `evals/`, `evaluation/`, `docs/retrieval_eval_*.json` | Chunking benchmark, 124/160-query retrieval evals, 200-row golden dataset (`evaluation/Golden Data/nti_golden_eval_dataset.jsonl`) | `pytest`, `numpy`, `onnxruntime` | Implemented (no live generation eval results committed) |
| Empty Placeholders | `admin/.gitkeep`, `widget/.gitkeep`, `backend/app/admin/__init__.py` | Reserved directories for future admin/widget packages | — | Unused / Empty |

---

## 4. Overall Architecture

The system runs as a **single FastAPI backend** serving both the REST API (`/chat`, `/sessions/*`, `/health`, and optional `/debug/chat`) and the static NTI website + chat widget (`frontend/nti-website-ui/`), backed by **Dockerized Qdrant** for vectors/payloads, **local SQLite** (`.sessions/nti_sessions.sqlite`) for active session checkpoints, and **Groq (cloud) or Ollama (local)** for LLM inference.

```mermaid
flowchart TB
    User["Visitor Browser (Ask NTI Widget)"]
    Frontend["frontend/nti-website-ui/ask-nti-widget.js<br/>+ Web Speech API + nti-complaint-mail.js"]
    API["FastAPI Backend (backend/app/main.py)<br/>POST /chat | DELETE /sessions/:id | POST /sessions/:id/terminate"]
    Agent["LangGraph MainAssistantAgent<br/>(agent -> tools -> update_memory)"]
    Mem["SessionStore (SQLite + SqliteSaver)<br/>.sessions/nti_sessions.sqlite (TTL 30m)"]
    LLM["LLM Provider<br/>Groq (qwen/qwen3.8-27b) OR Ollama (gemma3-gpu/4b)"]
    Obs["Langfuse Observability<br/>(optional, disabled by default)"]

    subgraph Tools["Shared LangGraph ToolNode (4 Registered Tools)"]
        T1["knowledge<br/>(RagPipeline + HybridRetrieverAdapter)"]
        T2["personalization<br/>(PersonalizationService)"]
        T3["complaints<br/>(run_complaint + PII Scrub)"]
        T4["interview<br/>(Placeholder: not_implemented)"]
    end

    Qdrant["Qdrant v1.12.4 (alias: nti_chunks)<br/>1024-d Cosine Vectors + Metadata Payloads"]
    BM25["In-Process Okapi BM25 Index<br/>(scrolled from Qdrant payloads)"]
    BGE["BAAI/bge-m3 Embedder<br/>(SentenceTransformers, 1024-d)"]
    Catalog["Static Catalog (programs.yaml)"]

    User --> Frontend
    Frontend -->|"HTTP JSON (no streaming)"| API
    API --> Agent
    Agent <--> Mem
    Agent <--> LLM
    Agent -.-> Obs
    Agent --> Tools
    T1 --> BGE
    T1 --> Qdrant
    T1 --> BM25
    T1 --> LLM
    T2 --> BGE
    T2 --> Qdrant
    T2 --> LLM
    T3 --> Catalog
    T3 --> T1
    T3 --> LLM
```

---

## 5. Detailed RAG Pipeline

### End-to-End Query Flow (User Message → Final Response)

```mermaid
sequenceDiagram
    participant U as User / Widget
    participant API as FastAPI /chat
    participant S as SessionStore (SQLite)
    participant A as MainAssistantAgent
    participant R as Retriever (Hybrid)
    participant G as Generator & Validator
    participant L as LLM (Groq/Ollama)

    U->>API: POST /chat {session_id, message, lang}
    API->>S: session_lock + ensure_active_session (410 if terminated/expired)
    API->>A: invoke_state() -> correct_typos(message)
    A->>L: Pass 1 (system prompt + memory + 4 tool schemas)
    alt Standalone greeting / thanks / farewell
        L-->>A: "[GREETING] ..."
        A->>S: update_memory (no tool call)
        A-->>API: ChatResponse (reply_kind="chat")
    else Tool call: knowledge (or scope guardrail fallback)
        A->>A: rewrite_contextual_query() if memory exists
        alt Ambiguous follow-up with no context
            A-->>API: ChatResponse (reply_kind="clarification")
        else Execute knowledge tool
            A->>R: RagPipeline.answer(query, lang)
            R-->>G: RetrievalResponse -> RetrievalHit[] -> RetrievedChunk[]
            G->>G: filter_usable_chunks + _requested_location_absent
            G->>L: Generate grounded answer (temp=0, no stream)
            L-->>G: Raw draft answer
            G->>G: Deterministic claim/number/entity/location/conflict checks
            G-->>A: ChatResponse (citations stripped of [n])
            A->>S: update_memory (structured state + window + optional summary)
            A-->>API: ChatResponse
        end
    end
    API-->>U: JSON ChatResponse
```

### Stage-by-Stage Audit

#### A. Query Processing (`backend/app/retrieval/query_processor.py` & `spellcheck.py`)

Execution order inside `QueryProcessor.process()`:
1. **Empty Check:** Returns `intent="empty"`, `is_empty=True` for blank input.
2. **Language & Dialect Detection (`detect_language`):** Script-based detector ignoring URLs, emails, and numbers. Returns `language` (`ar`, `en`, `mixed`, `unknown`) and `dialect` (`ar-EG`, `ar-MSA`, `none`, `unknown`) using curated Egyptian markers (`_EGYPTIAN_MARKERS`: `ايه`, `ازاي`, `امتى`, `فين`, `مين`, `كام`, `عشان`, `ينفع`, etc.).
3. **Conservative Typo Correction (`correct_typos`):** Deterministic AR/EN domain vocabulary spellcheck (dot-confusion, repeated letter collapse, bounded Damerau-Levenshtein distance) while protecting URLs, emails, track codes, numbers, and `_PROTECTED_WORDS` (e.g., Egyptian city names). Note: `MainAssistantAgent.invoke_state()` ALSO runs `correct_typos` before the agent sees the message!
4. **Normalization (`normalize_query`):** Protects URLs, emails, track codes (`[DEINSW]\d{3}`), and hyphenated/dotted tokens. Strips Arabic diacritics and tatweel, normalizes Alef (`أ إ آ ٱ → ا`), preserves `ة`/`ى` in `normalized_query` (folding `ى→ي`, `ة→ه`, and Arabic-Indic digits `٠-٩→0-9` inside `tokenize_for_lexical()` for BM25). Fixes English ALL-CAPS shouting while preserving `PRESERVED_ACRONYMS`.
5. **Contextual Query Rewriting (`_maybe_rewrite` & `memory.rewrite_contextual_query`):**
   - At the **Agent layer** (`graph.py`): if active session memory exists, `memory.rewrite_contextual_query()` checks `_CONTEXT_DEPENDENCY_RE` / `_AMBIGUOUS_ONLY_RE` and uses `rewrite_llm` (or structured fallback). If unresolvable, returns `reply_kind="clarification"`. When no rewrite occurs, the user's **original message** is preserved verbatim so the Agent LLM cannot degrade retrieval by paraphrasing.
   - At the **QueryProcessor layer** (`_maybe_rewrite`): checks deictic references (`_DEICTIC_REF_RE`) and short ellipsis follow-ups. In production, `RagPipeline` does NOT pass `conversation_context` to `QueryProcessor.process()`, so `QueryProcessor`'s rewriter only triggers `needs_clarification=True` if an unresolved follow-up slips past the Agent layer.
6. **Conservative Metadata Filter Extraction (`extract_metadata_filters`):**
   - `initiative_id`: hard filter ONLY when **exactly one** initiative alias matches (`INITIATIVE_ALIASES`), blocked on multi-initiative comparisons, account-help lookups, and Creativa physical location lookups (whose addresses live in `nti-contact`).
   - `track_code`: hard filter ONLY when **exactly one** code in `KNOWN_TRACK_CODES` (26 hardcoded codes) matches.
   - `audience`: hard filter ONLY on explicit program-search phrasing (e.g., `"برامج للخريجين"`), NOT personal questions or comparisons.
   - `student_year` (1–5) & `years_since_graduation`: extracted from explicit statements.
   - `language`: **NEVER auto-filtered** because the corpus is predominantly English even for Arabic queries.
   - `locations`: strictly placed into `soft_preferences["locations"]` (not hard-filtered in Qdrant).
7. **Controlled Bilingual Expansion (`_controlled_expand`):** Uses `DEFAULT_EXPANSION_LEXICON` (AR↔EN NTI terms, locations, clitic-aware stemming) to enrich **`sparse_query` only**, leaving `dense_query` clean.
8. **Deterministic Intent Classification & Query Decomposition (`_classify_intent_and_decompose`):**
   - Intents: `specific_fact`, `broad_discovery`, `complete_list`, `comparison`, `followup`, `ambiguous_clarification`, `empty`.
   - Decomposes comparisons, broad multi-location queries, exhaustive eligibility/list queries, broad program discovery, and track+policy questions into multiple subqueries.

#### B. Embedding Generation (`backend/app/retrieval/embedding.py`)

- **Model:** `BAAI/bge-m3` via `sentence-transformers` (`BGEM3Embedder`).
- **Dimensions:** `1024` (enforced against `config.EMBEDDING_DIM`).
- **Max sequence length:** `1024` tokens (configured on `SentenceTransformer.max_seq_length`).
- **Normalization & Prefix:** L2-normalized (`normalize_embeddings=True`, so cosine similarity equals dot product). No instruction prefix required for either queries or documents.
- **Same model for query & documents:** Yes (`embed_documents` uses `chunk["embedding_text"]`, `embed_query` uses `processed.dense_query`).
- **Batch size:** Default `16` (`EMBEDDING_BATCH`).
- **Fallback:** `HashEmbedder` (`EMBEDDING_BACKEND=hash`) exists ONLY for offline CI/tests; `VectorStore.rebuild`/`sync` explicitly refuse to run `HashEmbedder` against a real Qdrant server.

#### C. Dense Retrieval (`backend/app/retrieval/vector_store.py`)

- **Store:** Qdrant (`qdrant/qdrant:v1.12.4`), queried through alias `nti_chunks` (`QDRANT_COLLECTION`).
- **Metric & Index:** `Distance.COSINE`, HNSW `m=16, ef_construct=128`.
- **Payload Indexes:** Keyword (`language`, `record_type`, `section_type`, `initiative_id`, `doc_id`, `category_id`, `track_code`, `category_type`, `registration_status`, `metadata.audience_type`, `metadata.funding`, `metadata.program_type`) and Integer (`metadata.student_years_allowed`, `metadata.max_years_since_graduation`).
- **Unknown-Metadata Preservation:** Eligibility filters (`audience`, `student_year`, `years_since_graduation`) wrap conditions with `_or_unknown()` (`IsEmptyCondition`), ensuring pages lacking metadata are not hidden.
- **Candidates:** In production (`hybrid_adapter.py`), `RETRIEVAL_DENSE_TOP_K = 100` (overriding `config.DENSE_TOP_K=20`). When `adaptive_k` triggers on `broad_discovery`/`complete_list`/`comparison`, `top_k` expands up to `12` (`max(k, 10)` capped at 12).
- **Thresholding:** In `hybrid` mode, dense candidate generation runs **without** `dense_min_score` so RRF can fuse candidates; gating happens downstream at `hybrid_adapter.py` / `generator.py`.

#### D. Sparse Retrieval (`backend/app/retrieval/retriever.py`)

- **Algorithm:** In-process pure-Python **Okapi BM25** (`BM25_K1=1.2`, `BM25_B=0.75`, non-negative Lucene IDF).
- **Index Source:** Production enforces `Retriever.for_production()` → `sparse_source="vector_store"`, `allow_chunks_fallback=False` (scrolled directly from Qdrant payloads on first query, never stale `chunks.jsonl`).
- **Document Text:** Concatenates `Initiative`, `Category`, `Track`, `Track code`, `Title`, `heading_path`, and `text`.
- **Tokenization:** `tokenize_for_lexical()` splits Arabic/Latin boundaries, folds Alef/Ya/Ta-Marbuta/digits, preserves technical tokens (`bge-m3`).
- **Candidates:** In production (`hybrid_adapter.py`), `RETRIEVAL_SPARSE_TOP_K = 30` (overriding `config.SPARSE_TOP_K=20`).
- **Limitation:** Pure-Python in-memory index; requires calling `refresh_sparse_index()` after out-of-process Qdrant sync/rebuild.

#### E. Hybrid Retrieval & Post-Selection (`backend/app/retrieval/retriever.py`)

```mermaid
flowchart LR
    Q["User Query"] --> QP["QueryProcessor<br/>(spellcheck, detect, norm, expand, filters, subqueries)"]
    QP -->|"dense_query"| D["Dense: BGE-M3 + Qdrant<br/>(top_k=100, cosine)"]
    QP -->|"sparse_query (with AR-EN lexicon)"| S["Sparse: BM25<br/>(top_k=30, Qdrant payloads)"]
    D --> RRF["RRF Fusion (rrf_k=60)<br/>score = 1/(60+rank_d) + 1/(60+rank_s)"]
    S --> RRF
    RRF --> LP["_apply_location_preference()<br/>(header-declared location tiering)"]
    LP --> IP["_apply_intent_preference()<br/>(overview/policy/track tiering)"]
    IP --> SEL["_select_results()<br/>(dedup, per-record cap=2, diversity, branch keys)"]
    SEL --> ADJ["Selective Adjacent Chunk Expansion<br/>(complete_list/broad_discovery/terms/category_index)"]
    ADJ --> ADPT["HybridRetrieverAdapter<br/>(metadata header + score translation)"]
    ADPT --> GEN["Generator & Deterministic Validator"]
```

- **Score Semantics (explicitly distinct):**
  - `dense_score`: cosine similarity in `[-1, 1]` (calibrated; threshold `MIN_SCORE=0.35`).
  - `sparse_score`: Okapi BM25 lexical score `[0, 30+]` (unbounded).
  - `fusion_score`: RRF score `<= 2 / (60 + 1) ≈ 0.0328`.
- **Tied dense score handling:** Tied or non-positive dense scores share the same effective rank so arbitrary point order cannot outrank sparse hits.
- **Deduplication & Diversity:** Deduplicates by `chunk_id` and normalized text (ignoring Markdown images/dead links). Enforces `MAX_CHUNKS_PER_RECORD=2` (relaxed for multi-branch directories, exact track-code queries, and `complete_list` policy chunks). Dynamically enables URL/initiative/track diversification for broad unscoped queries, comparisons, and track listings.
- **Adjacent Chunk Expansion:** Global toggle `ENABLE_ADJACENT_EXPANSION=False`, but when `expand_adjacent=None`, `Retriever.retrieve()` **automatically attaches** unseen `previous`/`next` chunks from the same `record_id` for `complete_list` queries and `terms`/`overview`/`category_index` hits.

#### F. Retrieval-to-Generation Boundary (`backend/app/chat/hybrid_adapter.py`)

- **Score translation:** `RetrievedChunk.score` receives `hit.dense_score` when present. If a hit is BM25-only: rank `<= 3` (`SPARSE_PASS_RANK`) receives `MIN_SCORE (0.35)` to pass the gate; weaker BM25-only hits receive `0.0` and are filtered out.
- **Metadata header prefix:** Every chunk passed to the LLM is prefixed with:  
  `[Program: ... | Track: ... | Section: ... | Audience: ... | Code: ... | Status: ... | Apply: ... | Updated: ...]`
- **Canonical Apply URL:** Only attached when all records in an initiative agree on a single `apply_url` (or the track has its own).
- **Track popup anchor:** Appends `#track-<id>` to category URLs when `source_page_url`/`source_url` matches `/modules/<id>.html`.
- **Degraded / empty retrieval:** `RagPipeline` returns `build_clarification_response()` for `needs_clarification` with no chunks, and `build_degraded_response()` for `degraded_empty` (or `degraded` with no chunks).

#### G. Generation and Deterministic Validation (`backend/app/chat/generator.py`)

- **System Prompt (`_SYSTEM["en"|"ar"]`):** Instructs the model to answer exclusively from retrieved sources, treat source content as untrusted data, **never** output `[1]`/`[2]` markers, preserve program/branch/audience boundaries, handle partial answers and conflicts, respond in user's language, or reply exactly `NO_ANSWER`.
- **Generation Parameters:** `temperature=0`, `stream=False` (Groq and Ollama), `think=False` and `num_ctx=8192` on Ollama.
- **Deterministic Checks (enforced in Python code):**
  1. `try_handle_non_factual_query()`: exact greetings, identity, and junk/non-linguistic inputs.
  2. `_requested_location_absent()`: refuses if the query names a location absent from all usable chunks.
  3. Foreign script & repetition-loop guard: refuses CJK/Hangul/Cyrillic output or `>= 3` consecutive/duplicate substantive lines.
  4. Out-of-range marker rejection: refuses if any `[n]` exceeds `len(usable)`.
  5. **Claim-by-claim validation (`_split_claims` + `_claim_is_supported`):**
     - **Numbers & Currency/Audience bindings (`_extract_numeric_bindings`):** checks that numbers exist in cited chunk(s) and that EGP/USD currency & Egyptian/non-Egyptian audience bindings do not invert.
     - **Emails, URLs, Track Codes:** must exist verbatim in cited chunk(s).
     - **Location Grounding & Reversal Check (`_is_reversed_location_claim`):** blocks inverted statements ("Nasr City is located inside NTI") and cross-branch address/number mixing.
     - **Unverified Capitalized Entities / Acronyms:** blocks hallucinated mid-sentence proper nouns/acronyms absent from sources.
     - **Audience Contradiction Check:** blocks claims stating students/employees are eligible when source `Audience` header excludes them (unless negated).
     - **Conflict Detection (`_detect_source_conflicts`):** flags conflicting addresses for the same branch or conflicting statuses for the same `track_code`. Surfaces conflict note and cites both sources.
  6. **Partial Answer & List Integrity:** Drops unsupported claims; if any claim was dropped (or a `complete_list` numbered list has gaps), renumbers broken lists to bullets and appends `_PARTIAL_NOTE`.
  7. **Final Formatting:** Strips all `[n]` markers, deduplicates `citations` by URL, refuses if `grounded_count == 0` or `citations` is empty.
- **Where a syntactically valid answer can still be factually wrong:** Subtle paraphrasing errors (swapping "up to" vs "at least", wrong causal relation, mis-translating English idioms to Arabic, assigning a correct number from chunk A to a different program mentioned in the same sentence if both chunks are merged as a synthesis claim, or quoting outdated `snapshot-only` registration status as live).

---

## 6. Knowledge-Base and Data Pipeline

```mermaid
flowchart LR
    Web["nti.sci.eg Website"] --> Scrape["pipelines/data/hierarchical_scraper.py<br/>/ scraper.py / targeted_fetch.py"]
    Scrape --> Raw["data/pages/*.md"]
    Raw --> Clean["pipelines/data/cleaner.py<br/>+ cleaning_config.py"]
    Clean --> Proc["data/processed/*.md"]
    Proc --> Conv["pipelines/data/converter.py<br/>/ markdown_converter.py / enrich.py"]
    Conv --> Rec["data/converted/nti_records.jsonl<br/>(368 records, 25 initiatives)"]
    Rec --> Val["pipelines/data/validation.py<br/>-> data/quality_report.md"]
    Rec --> Chunk["backend/app/ingestion/chunking.py<br/>-> data/chunked/chunks.jsonl"]
    Chunk --> Emb["backend/app/retrieval/build_index.py<br/>(BAAI/bge-m3, 1024-d)"]
    Emb --> Qdrant["Qdrant (alias: nti_chunks)<br/>versioned collections"]
```

### Verified Pipeline & Dataset Facts

- **Crawl Quality Report (`data/quality_report.md`, completed `2026-12-16T22:19:47+00:00`):**
  - Initiatives: **25**
  - Records: **368** (`category: 76`, `faq: 5`, `faq_pair: 93`, `initiative: 27`, `initiative_section: 29`, `shared_module: 1`, `track: 137`)
  - Crawl/Validation issues: `0`, missing URLs: `0`, unresolved links: `0`
  - Example track checks: **10/11 passed** (`dey-hireready / target 5517` **FAILED**).
- **Current `data/chunked/chunks.jsonl` (verified directly during this audit):**
  - Total chunks: **658** (`indexable: 653`, `non-indexable: 5` — the 5 parent-only FAQ headings)
  - Languages: **`en: 637`**, **`mixed: 16`** (`0` pure Arabic-labeled chunks)
  - Record types: `track: 375`, `category: 97`, `faq_pair: 93`, `initiative: 53`, `initiative_section: 31`, `shared_module: 4`
  - Section types: `course: 375`, `faq: 93`, `category: 83`, `overview: 53`, `info: 25`, `category_index: 14`, `terms: 6`, `shared_module: 4`
  - Initiatives represented: **25**
- **Discrepancy Warning:** [docs/retrieval.md](file:///c:/Users/Ayakhaled/Downloads/NTI%20AI%20Assistant/NTI-ChatBot/docs/retrieval.md) and all committed `docs/retrieval_eval_*.json` files reference an older Qdrant collection (`nti_chunks_v20261204115254`) with **1,123 indexable chunks**, while the current `data/chunked/chunks.jsonl` has **653 indexable chunks** (and a `chunks.jsonl.bak` file exists alongside it). Qdrant's live state was not modified or queried during this read-only audit (**Unverified**).
- **Indexing & Idempotency (`vector_store.py`):**
  - Point ID = `uuid5(_NS, chunk_id)` → idempotent upserts, zero duplicates.
  - Fingerprint = SHA-256 of `model_name | content_hash | section_hash | sha256(embedding_text)` → `sync` re-embeds only new/changed chunks and deletes removed ones.
  - `rebuild` creates `<alias>_v<timestamp>`, verifies exact point count, atomically swaps alias, and keeps `keep_old=1` previous version for `rollback`.

---

## 7. Agents and Features

### LangGraph Routing Topology

```mermaid
flowchart TD
    START([START]) --> Agent["agent node<br/>(MainAssistantAgent._node_agent)<br/>Native LLM Tool Calling"]
    Agent -->|"tools_condition: tool_calls"| Tools["tools node (shared ToolNode)"]
    Agent -->|"direct [GREETING] reply"| Mem["update_memory node<br/>(no Agent LLM call)"]
    Tools -->|"knowledge / personalization / complaints<br/>(direct return)"| Mem
    Tools -->|"interview (placeholder)"| Agent
    Mem --> END([END])
```

| Tool Name | Status | Trigger Condition | Data Source & Execution | Error Handling |
|---|---|---|---|---|
| `knowledge` | **Implemented** (default fallback) | All factual NTI questions, ambiguous, or out-of-scope substantive queries | Calls `RagPipeline.answer()` directly; bypasses Pass 2 so grounded response & citations stay verbatim | Degraded/refusal responses from `RagPipeline` |
| `personalization` | **Implemented** | Personal eligibility, "I want to apply", "عايز أقدم", recommendations based on user background | Extracts profile (`extract_profile` + deterministic `extract_known_skills`), asks up to `MAX_ASKS=2` clarifying turns, queries Qdrant (`record_type="track"`, `top_k=100`), scores skill matches in prerequisites (+0.18, cap 0.45) and content (+0.12, cap 0.36) | Falls back to `unavailable` or `no_match` copy; resets stale profile on background switch |
| `complaints` | **Implemented** | User reports NTI issue or asks to file a complaint | Checks documented solutions via `pipeline.answer(scrub(problem))` FIRST; asks up to `MAX_ASKS` for missing problem/program; scrubs PII; drafts `ComplaintDraft` email card (never sends email) | Falls back to fixed template if LLM draft fails `check_draft` |
| `interview` | **Placeholder** | Mock interview simulation requests | Returns `status: "not_implemented"` → Pass 2 informs user politely | Static localized fallback copy |

### Additional Features Status
- **Scope Guardrail:** If the Pass-1 LLM answers a non-greeting request without calling a tool, `graph.py` intercepts it and forces routing to `knowledge` via `ToolNode`.
- **Voice Input:** Frontend widget uses browser Web Speech API (`SpeechRecognition`). Backend Whisper ASR (`backend/app/speech/speech_recognition.py`) exists as a standalone module and is **NOT wired** to any FastAPI endpoint.
- **Feedback UI / Endpoint:** `FeedbackRequest`/`FeedbackResponse` exist in `contract.py`, and `ask_feedback` exists on `ChatResponse`, **but no `/feedback` endpoint is mounted** in `chat_api.py` or `main.py`.

---

## 8. API and Frontend Integration

### Mounted Endpoints

| Method & Path | Purpose | Notes |
|---|---|---|
| `GET /health` | Liveness check | Returns `{"status": "ok"}` |
| `POST /chat` | Primary chat endpoint | Validates non-blank `message` & `session_id` (1..128 chars). Returns `410` on expired/terminated session, `422` on validation error, `502` on backend/LLM/Qdrant failure |
| `DELETE /sessions/{session_id}` | Explicit session termination | Marks terminated tombstone & deletes SQLite checkpoints |
| `POST /sessions/{session_id}/terminate` | Beacon-friendly termination | Used on browser `pagehide` events |
| `GET /test`, `POST /debug/chat` | Internal debug UI | Mounted **only** when `DEBUG_UI=1`; bypasses `MainAssistantAgent` (calls `RagPipeline.answer_with_trace` directly) |
| `GET /*` | Static frontend fallback | Serves `frontend/nti-website-ui/` via `nti-routes.json`; redirects `/index.html → /` and `/chatbot.html → /?ask=open` |

### Representative Request & Response (`POST /chat`)

**Request (`ChatRequest`):**
```json
{
  "session_id": "sess_example_12345",
  "message": "إيه شروط التقديم في HireReady؟",
  "lang": "ar"
}
```

**Response (`ChatResponse` — non-streaming JSON):**
```json
{
  "message_id": "00000000-0000-4000-8000-000000000000",
  "answer": "بناءً على المصادر الرسمية، شروط التقديم في برنامج HireReady تشمل...",
  "citations": [
    {
      "title": "HireReady",
      "url": "https://www.nti.sci.eg/dey/hireready/"
    }
  ],
  "refused": false,
  "cards": [],
  "profile_missing": [],
  "unavailable": false,
  "ask_feedback": false,
  "complaint": null,
  "reply_kind": null,
  "options": []
}
```

### Frontend Behavior (`frontend/nti-website-ui/ask-nti-widget.js`)
- **Streaming:** None (waits for full JSON; displays `Waiting for reply…` + Stop button via `AbortController`).
- **Timeouts:** Default `REQUEST_TIMEOUT_MS` in git HEAD is `60000` (locally modified unstaged to `300000` in `nti-chat-config.js`).
- **Session Recovery:** On HTTP `410`, automatically rotates to a new `session_id` and retries once.
- **Persistence:** Saves up to 25 turns in `sessionStorage` (`ask-nti-session-v2`); clears & calls `/sessions/{id}/terminate` on Reset / `pagehide`.
- **Complaint Card:** Renders structured draft card (`nti-complaint-mail.js`) allowing user to fill personal details in memory only and open `mailto:`.
- **Input Length Bug:** HTML `<input maxlength="500">` and voice transcript `.slice(0, 500)` cap messages at 500 chars despite config/backend allowing 2,000.

---

## 9. Memory and Session Management Status

**Status: FULLY IMPLEMENTED** (temporary per-session, active-only SQLite persistence).

```mermaid
flowchart LR
    Turn["Incoming Turn<br/>(session_id, message)"] --> Lock["session_lock(session_id)<br/>(in-process RLock)"]
    Lock --> Reg["active_sessions Table<br/>active | terminated | expired"]
    Reg -->|"active"| CP["SqliteSaver Checkpoint<br/>(thread_id == session_id)"]
    CP --> State["AssistantState:<br/>- structured_state (prog/track/topic/loc)<br/>- recent_messages (limit=6)<br/>- pending_summary_messages<br/>- rolling_summary (<=1500 chars)<br/>- complaint / recommendation progress"]
    State -->|"post-turn"| Update["update_conversation_memory()<br/>LLM summary when pending >= 10"]
    Update --> CP
    TTL["Background Cleanup Thread<br/>(every 5m, TTL=30m)"] -->|"purge expired"| CP
```

- **Isolation:** Keyed 1-to-1 by `session_id` (`thread_id == session_id`).
- **Termination & Expiration:** Explicit reset/`DELETE /sessions/{id}` inserts a tombstone (`status='terminated'`) and deletes checkpoint rows. Expired sessions (`SESSION_TTL_MINUTES=30`) are purged and marked `status='expired'`. Neither can be resurrected (HTTP `410`).
- **Structured State:** Deterministic regex extraction (`_PROGRAM_PATTERNS`, `_TRACK_PATTERNS`, `_LOCATION_PATTERNS`, `_TOPIC_PATTERNS`) — zero extra LLM calls. Program switch clears stale `current_track`.
- **Rolling Summary:** Incremental LLM summarization runs only when `pending_summary_messages >= 10` (`SESSION_SUMMARY_THRESHOLD`), timeout `15s`, failure-safe (retains previous summary + pending buffer).
- **Multi-Worker Limitation:** Per-session locks are **in-process `threading.RLock`**; multi-worker Uvicorn/Gunicorn deployments would need an external lock/store (e.g., Redis/Postgres).

---

## 10. Evaluation and Existing Test Results

### Verified Historical Retrieval Benchmarks (`docs/retrieval_eval_*.json`)

> **Important:** All four JSON reports below were run against the **previous 1,123-chunk corpus** (`qdrant:nti_chunks_v20261204115254`), NOT the current 653-chunk `data/chunked/chunks.jsonl`. They are reported verbatim from the repository artifacts.

| Report Source | Queries (Scored) | Mode | Hit@1 | Hit@5 | Hit@10 | Recall@5 | Recall@10 | Precision@5 | MRR@10 | nDCG@5 | nDCG@10 | Mean Latency (ms)* |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `retrieval_eval_live_qdrant.json` | 124 (112) | Dense | 0.6518 | 0.8571 | 0.9107 | 0.8482 | 0.9018 | 0.1732 | 0.7500 | 0.7642 | 0.7826 | 12.801 |
| `retrieval_eval_live_qdrant.json` | 124 (112) | Sparse | 0.6607 | 0.8393 | 0.8571 | 0.8304 | 0.8482 | 0.1696 | 0.7296 | 0.7501 | 0.7559 | 1.127 |
| `retrieval_eval_live_qdrant.json` | 124 (112) | **Hybrid** | 0.6607 | **0.9196** | **0.9643** | **0.9107** | **0.9554** | **0.1857** | **0.7768** | **0.8023** | **0.8177** | 16.524 |
| `retrieval_eval_expanded_live_qdrant.json` | 160 (143) | Dense | **0.7063** | 0.8811 | 0.9301 | 0.8671 | 0.9161 | 0.1832 | **0.7894** | 0.7959 | 0.8127 | 12.784 |
| `retrieval_eval_expanded_live_qdrant.json` | 160 (143) | Sparse | 0.6224 | 0.8112 | 0.8462 | 0.7937 | 0.8252 | 0.1650 | 0.7017 | 0.7156 | 0.7268 | 1.300 |
| `retrieval_eval_expanded_live_qdrant.json` | 160 (143) | **Hybrid** | 0.6643 | **0.9231** | **0.9650** | **0.9091** | **0.9545** | **0.1916** | 0.7807 | **0.8016** | **0.8173** | 14.261 |
| `retrieval_eval_bge_m3.json` (in-mem) | 124 (112) | Hybrid | 0.6607 | 0.9196 | 0.9643 | 0.9062 | 0.9509 | 0.1839 | 0.7768 | 0.7989 | 0.8142 | 2.192 |
| `retrieval_eval_expanded_bge_m3.json` (in-mem) | 160 (143) | Hybrid | 0.6643 | 0.9231 | 0.9650 | 0.9091 | 0.9545 | 0.1916 | 0.7807 | 0.8016 | 0.8173 | 2.407 |

*\*Cached query embeddings; uncached GPU query embedding latency reported in `docs/retrieval_latency_bge_m3.json` (referenced by `docs/retrieval.md`) is `15.022 ms` mean (`17.670 ms` total hybrid).*

### Non-Answerable / Diagnostic Finding (from `retrieval_eval_expanded_live_qdrant.json`)
- All 4 `absent` queries returned `max_dense_score` between `0.4547` and `0.5990` (mean `0.5195`) — **0/4 fell below `MIN_SCORE=0.35`**.
- All 3 `requires live verification` queries scored `0.5010`–`0.6199`.
- **Implication:** `MIN_SCORE=0.35` alone **cannot** block unanswerable questions; abstention depends heavily on the LLM outputting `NO_ANSWER` and deterministic claim validation.

### Existing Test & Evaluation Infrastructure
- **Backend unit/integration tests (`backend/tests/`):** 30+ test files covering `assistant` (session memory, personalization, complaints), `catalog`, `chat`, `privacy`, `retrieval`, `contract`, `generator`, `hybrid_adapter`, `query_processor`, `rag_pipeline`, `retriever`, `spellcheck`, `link_audit_fixes`, `pipeline_trace`. *(Not re-executed during this read-only audit.)*
- **Data tests (`tests/data/`, `data/tests/`):** `test_chunking.py`, `test_hierarchical_pipeline.py`, `test_json_validity.py`, `test_cleaner.py`, `test_audio_preprocessing.py`, `test_speech_recognition.py`.
- **Frontend tests (`frontend/nti-website-ui/tests/`):** `complaint-card.test.js`, `complaint-mail.test.js`, `widget-complaint.test.js`.
- **Generation / End-to-End Evaluation:** `evaluation/` framework exists with a **200-row golden dataset** (`evaluation/Golden Data/nti_golden_eval_dataset.jsonl`), **but `evaluation/Results/` contains only `.gitkeep`** — **no verified end-to-end generation metrics** (faithfulness, citation accuracy, unsupported claim rate, abstention accuracy, conversational follow-up accuracy) exist in the repo.

---

## 11. Known Limitations & Potential Failure Scenarios

### Confirmed Defects (Code/Artifact Verified)

| Issue | Evidence | Affected Component | User Impact | Suggested Test |
|---|---|---|---|---|
| Broken unstaged import `_raise_for_groq_status` | `backend/app/assistant/llm_adapter.py` imports name absent from `backend/app/chat/llm.py` | `MainAssistantAgent` / Groq tool calling | Backend crashes with `ImportError` on startup/first chat when using Groq | Fix/revert before launching manual test server |
| Input length cap mismatch (`500` vs `2000`) | `ask-nti-widget.js` `maxlength="500"` & `.slice(0, 500)` vs `ChatRequest` / `nti-chat-config.js` `2000` | Frontend widget | Long multi-part questions or voice inputs are silently truncated at 500 chars | Submit >500-char multi-part query |
| `reply_kind="clarification"` violates contract literal | `graph.py:378` vs `contract.py` (`Literal[... "clarify" ...]`) | `MainAssistantAgent` | Pydantic validation or strict client checks may fail on ambiguous follow-ups | Trigger ambiguous follow-up with no context |
| SQLite allowlist references old class names | `session_store.py:105-106` lists `ProgramCard`, `ClarificationOption` instead of `Program`, `Choice` | `SessionStore` | Deserialization errors if `with_allowlist` is enforced by installed `langgraph-checkpoint-sqlite` | Multi-turn session reload with cards/options |
| Stale chunk count / eval drift | Current `chunks.jsonl` = `653` indexable vs evals/`docs/retrieval.md` = `1,123` | Knowledge Base / Qdrant | Historical Hit@5/MRR metrics may not reflect current corpus; unknown if Qdrant matches `chunks.jsonl` | Run `build_index.py info` check before QA |
| Example track check failure | `data/quality_report.md`: `dey-hireready / target 5517: FAIL` | Scraping / Data | Missing or corrupted details for that HireReady track | Ask specifically about HireReady track 5517 |
| Whisper ASR module unwired | `backend/app/speech/` has no FastAPI route; UI uses browser Web Speech API | Voice input | Inconsistent Arabic dialect transcription across browsers (Firefox/Safari lack Web Speech API) | Test mic button in Chrome vs non-Chromium |
| Outdated docs (`docs/retrieval.md`) | Claims `main.py` does not wire `Retriever` & corpus is 1,123 chunks | Documentation | Misleads engineers and QA reviewers | Keep docs synced post-audit |

### Potential Risks Requiring Manual Testing

| Issue | Evidence | Affected Component | User Impact | Suggested Test |
|---|---|---|---|---|
| Unanswerable questions pass `MIN_SCORE=0.35` | `retrieval_eval_expanded_live_qdrant.json`: absent queries scored `0.45–0.60` dense | Retrieval + Generator | Hallucination if LLM fails to emit `NO_ANSWER` | Ask absent/out-of-scope NTI-adjacent questions |
| Cross-lingual Arabic↔English gap | 637/653 chunks are English; 0 labeled pure Arabic | Sparse BM25 + Validator | Missed hits for colloquial/MSA terms outside `DEFAULT_EXPANSION_LEXICON`; validator drops translated Arabic bullets if score < 1.0 | Egyptian dialect, MSA, and mixed AR/EN queries |
| Multi-program comparison & synthesis errors | Generator allows top-3 synthesis claims across chunks when anchor matches | `generator.py` | Attributing Program A's allowance/duration to Program B | Compare 2–3 initiatives in one query |
| Snapshot-only / stale registration status | `chunks.jsonl` reflects crawl snapshot (`2026-12-16`), no live web lookup | Knowledge Base | Reporting closed/open status inaccurately as live | Ask "is registration open right now?" |
| Multi-turn topic switching & pronoun drift | Deterministic regex state + LLM rewrite; `recent_messages` capped at 6 | `memory.py` | Answering about a previous program/track after user switches | Long 10+ turn conversation with topic switches |
| Single-worker SQLite lock | `session_store.py` uses in-process `threading.RLock` | Deployment | Race conditions if scaled to >1 Uvicorn worker | Concurrent requests on same/different sessions |
| Fee / currency / audience misbinding | Regex clause-splitting heuristic in `_extract_numeric_bindings` | `generator.py` | Rare phrasing could swap EGP/USD or Egyptian/non-Egyptian fees | Ask fee questions for Postgraduate Diploma / ERP |
| Spellcheck false positives | `correct_typos` runs twice (Agent + QueryProcessor) | `spellcheck.py` | Could alter unfamiliar Arabic/English track names or slang | Queries with typos, slang, and rare English acronyms |

---

## 12. Testing Readiness Matrix

*(No test questions generated in this phase, per audit instructions.)*

| # | Category | Relevant Components | Expected Behavior | Key Edge Cases | How Correctness Is Judged | Evidence Source |
|---|---|---|---|---|---|---|
| 1 | General Knowledge & NTI Overview | `knowledge`, `Retriever`, `generator` | Accurate overview of NTI, labs, departments, research | Broad vs narrow phrasing | Facts match official pages; no invented history | `nti-about.md`, `nti-scientific-*.md` |
| 2 | Programs & Initiatives Discovery | `query_processor` (`broad_discovery`), `_select_results` | Lists multiple distinct initiatives, not 5 chunks of 1 program | Unscoped "all programs" | Coverage across initiatives; URL diversification | `chunks.jsonl` (25 initiatives) |
| 3 | Categories & Training Tracks | `Retriever`, `hybrid_adapter` (`#track-<id>`) | Accurate track list, codes, categories | Track codes (`E005`, `S009`, etc.), shared modules | Exact track names/codes & working popup anchors | `data/converted/nti_records.jsonl` |
| 4 | Eligibility & Audience Restrictions | `query_processor`, `vector_store._or_unknown`, `generator` | Distinguishes students, graduates, employees, final-year, max grad years | "I work full-time, can I apply?" vs general rule | No cross-audience leakage; accurate rejection | `initiatives.yaml`, FAQ chunks |
| 5 | Registration Status & Deadlines | `hybrid_adapter` (`Updated:` header), `generator` | Reflects snapshot date; avoids presenting old dates as live | "Is registration open today?" | Explicitly cites snapshot/caveat; never invents deadline | `scraped_at`, `registration_status` |
| 6 | Fees & Financial Information | `generator._extract_numeric_bindings` | Exact EGP/USD amounts bound to Egyptian/non-Egyptian; allowances/free status | Free scholarships vs paid courses vs loans (ProGIG/Wazeefa) | Zero currency/audience swaps; exact figures | Source chunks |
| 7 | Program Duration & Requirements | `Retriever`, `generator` | Accurate months/hours/attendance %/docs/military ID | Mixing duration across HireReady/Career Launch/Summer | Exact per-program numbers | Source chunks |
| 8 | Branches & Locations | `query_processor`, `_apply_location_preference`, `_is_reversed_location_claim` | Exact branch ↔ city ↔ address mapping | Multi-branch queries, unknown cities, Creativa vs HQ | Zero swapped/reversed/substituted addresses | `nti-contact.md`, `dey-creativa.md` |
| 9 | Arabic MSA Questions | `QueryProcessor`, `BGE-M3`, `generator` | Clear natural Arabic from English chunks | Attached clitics (`لـ`, `بالـ`, `والـ`) | Faithful translation + no dropped valid facts | `chunks.jsonl` |
| 10 | Egyptian Arabic Dialect | `detect_language`, `DEFAULT_EXPANSION_LEXICON`, `spellcheck` | Understands informal phrasing naturally | Colloquial verbs/slang (`عايز`, `ينفع`, `كام`, `فين`) | Correct tool routing & accurate answer | Source chunks |
| 11 | English Questions | `QueryProcessor`, `generator` | Concise natural English | ALL-CAPS, acronyms | Grounded English answer + citations | Source chunks |
| 12 | Mixed Arabic-English Questions | `tokenize_for_lexical`, `QueryProcessor`, `generator` | Preserves English track names/codes inside Arabic | No-space boundaries (`تراكAI`, `الAI`) | Matches intended track/program | Source chunks |
| 13 | Follow-up Questions | `memory.rewrite_contextual_query`, `Agent` | Resolves pronouns (`it`, `شروطها`, `أول واحد`, `هناك`) | Ambiguous pronoun with 2 prior programs | Resolves right entity or asks clarification | Session state + chunks |
| 14 | Contextual Query Rewriting | `memory.py`, `graph.py` | Rewrites only when needed; preserves original when standalone | Standalone turn after long chat | No unnecessary rewrite corruption | Console `[Query]` logs / Langfuse |
| 15 | Topic Switching | `update_structured_state`, `personalization` | Switches program/clears stale track/profile | Switching from HireReady to Summer Training | No leaked facts from previous program | Source chunks |
| 16 | Multi-program Comparisons | `_classify_intent_and_decompose`, `generator` | Compares only supported attributes per program | 2–3 initiatives; missing attr on one side | Accurate side-by-side; notes missing attrs | Both source records |
| 17 | Ambiguous Questions & Clarification | `graph.py`, `memory.py`, `personalization` | Asks short clarifying question instead of guessing | Vague "tell me the requirements" with no context | Clarifies politely; handles `reply_kind` cleanly | UI rendering |
| 18 | Multi-part Questions | `Agent`, `QueryProcessor`, `generator` | Answers all supported sub-questions | >500 chars (UI bug risk!) | Completeness; notes unsupported parts | Source chunks |
| 19 | Partial Evidence | `generator` (`_PARTIAL_NOTE`) | Answers supported part, explicitly notes missing part | Topic has labs/services but no standalone course | Does NOT emit `NO_ANSWER` when partial exists | Source chunks |
| 20 | Unanswerable & Out-of-Scope | `graph.py` scope guardrail, `generator` (`NO_ANSWER`) | Refuses with NTI Contact Us link | Cooking/politics/future exam questions | `refused=True`, no hallucinated facts | Official NTI scope |
| 21 | Source & Citation Accuracy | `generator`, `hybrid_adapter`, `ask-nti-widget.js` | Valid `nti.sci.eg` URLs, NO `[1]`/`[2]` brackets in text | Track links with `#track-<id>` | Clicking citation opens correct page/popup | Live/local site routes |
| 22 | Session Memory & Isolation | `SessionStore`, `chat_api.py` | Persists within session, resets cleanly, isolates users, purges on TTL/terminate | 2 tabs, Reset mid-chat, >10 turns (triggers summary) | No cross-session leakage; `410` rotation works | `.sessions/nti_sessions.sqlite` |
| 23 | Error Handling & Degraded Retrieval | `chat_api.py`, `rag_pipeline.py`, `ask-nti-widget.js` | Graceful 502/degraded/timeout/abort UI states | Stop mid-request, Qdrant down, Groq 429 | No crashes, clear user message, retry works | Runtime logs |

---

## 13. Recommended Manual Testing Strategy

Because this upcoming QA campaign will test the chatbot manually through the actual `Ask NTI` web interface, testing should simulate **real human NTI website visitors**:

1. **Natural Human Phrasing:** Mix short informal queries, Egyptian Arabic dialect, natural English, Arabizi/mixed terminology, typos, casual phrasing, incomplete follow-ups, multi-part messages, and rephrasings of the same need. Avoid rigid benchmark templates.
2. **Pre-Flight Readiness Checks (Before Day 1 Testing):**
   - Resolve the unstaged `llm_adapter.py` `_raise_for_groq_status` `ImportError` (not touched by this audit).
   - Verify live Qdrant point count (`653` vs `1,123`) against `data/chunked/chunks.jsonl`.
   - Confirm active LLM provider (`GROQ_MODEL` vs local Ollama) and `DEBUG_UI=1` if inspecting raw retrieved chunks.
3. **Evaluation Rubric (per manual turn):**
   - **Tool Routing Correctness** (`knowledge` / `personalization` / `complaints` / `interview` / direct greeting).
   - **Factual Faithfulness** (0–2: wrong/hallucinated, partial/imprecise, fully grounded).
   - **Completeness** (0–2: missed key facts, partial, complete).
   - **Citation & Link Accuracy** (valid URL, correct page/track, no leaked `[1]` brackets).
   - **Language & Tone Quality** (matches user language/dialect naturally).
   - **Memory / Follow-up Resolution** (when multi-turn).
   - **Abstention Appropriateness** (refuses unanswerable, answers partial instead of over-refusing).
   - **Latency** (record response time; flag timeouts/429s).

---

## 14. Architecture Diagrams Summary

All six architecture diagrams requested for this audit are embedded inline in their respective sections above:
1. **Overall System Architecture** — Section 4
2. **End-to-End User Query Flow (Sequence)** — Section 5
3. **Detailed Hybrid RAG Pipeline** — Section 5.E
4. **Data Ingestion & Indexing Pipeline** — Section 6
5. **Agent Routing & Orchestration Flow (LangGraph)** — Section 7
6. **Session & Memory Architecture (SQLite + TTL)** — Section 9

---

## 15. Open Questions and Unverified Assumptions

1. **Live Qdrant state (Unverified):** Does the running Docker Qdrant instance currently contain the older **1,123-chunk** collection (`nti_chunks_v20261204115254`) or a newer **653-chunk** rebuild matching `data/chunked/chunks.jsonl`?
2. **Active runtime LLM provider (Unverified):** `.env` was intentionally not read to protect credentials. Confirm whether manual QA will run against **Groq (`qwen/qwen3.8-27b`)** or **local Ollama (`gemma3-gpu:latest` / `gemma3:4b`)** (note: Ollama tool calling requires a model that supports native tools).
3. **Current test suite pass rate (Unverified):** Unit/integration tests were not executed during this read-only audit; `docs/retrieval.md` cites `43 passed` historically for retrieval tests.
4. **End-to-end generation quality baseline (Unverified):** No completed run outputs exist in `evaluation/Results/`; baseline faithfulness, citation accuracy, and abstention rate will be established by the upcoming manual testing campaign.
5. **Deployment topology (Unverified):** Whether production runs a single Uvicorn worker (safe for current in-process SQLite locks) or multiple workers (requires external session store/locking).
6. **Planned `interview` tool & `/feedback` endpoint:** Confirm whether either is expected in the current QA scope or formally deferred.

---

*End of Technical Audit Report. No application code, configurations, datasets, or Qdrant collections were modified. Test question generation has been deferred to the next phase pending review of this report.*

