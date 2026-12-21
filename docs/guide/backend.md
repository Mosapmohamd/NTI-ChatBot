# Backend modules

The backend is the Python package `app` in `backend/app/`. Run commands from `backend/`
(or use `--app-dir backend`) so `app.*` imports resolve.

## Entry points

| File | Role |
|---|---|
| `main.py` | `create_app()` factory: CORS, `/health`, assistant router, debug router (when `DEBUG_UI=1`), static frontend fallback, session cleanup on startup/shutdown. `app = create_app()` is what Uvicorn serves |
| `chat_api.py` | `POST /chat`, `DELETE /sessions/{id}`, `POST /sessions/{id}/terminate`; lazily builds the singleton assistant and session store |
| `contract.py` | Shared Pydantic models and protocols (`ChatRequest`, `ChatResponse`, `Program`, `Track`, `Location`, `Profile`, `ComplaintDraft`, `Embedder`, `LLMClient`, ...). Additive changes only |
| `config.py` | Environment settings and the `.env` loader |
| `urls.py` | `host_allowed()` — the single rule for "is this an official NTI URL" |
| `debug_ui.py` | `/test` + `/debug/chat`; `build_pipeline()` builds the production `RagPipeline` (hybrid retriever + LLM) |

## `assistant/` — LangGraph orchestration

| File | Role |
|---|---|
| `graph.py` | `MainAssistantAgent`, `build_main_assistant()`, system prompt, graph wiring (`agent` → `tools` → `update_memory`) |
| `tools.py` | `ToolRegistry` and the four tools: `knowledge`, `personalization`, `complaints`, `interview` (placeholder) |
| `llm_adapter.py` | `bind_tools()` tool-calling adapter over the project's Groq/Ollama clients |
| `state.py` | `AssistantState` — what is checkpointed per session |
| `memory.py` | Structured state, recent messages, rolling summary, contextual query rewriting |
| `session_store.py` | SQLite `SqliteSaver`, session registry, TTL expiry, explicit termination |
| `personalization.py` | Track recommendations from the Qdrant index (profile → candidates → ranking) |
| `complaint.py` | Multi-turn complaint flow (at most two questions) → email draft |
| `test.py` | Tool-selection evaluation: does the agent pick the expected tool? |

## `chat/` — answering

| File | Role |
|---|---|
| `rag_pipeline.py` | `RagPipeline`: retrieve → optional rerank → generate; `answer_with_trace()` for debugging/eval |
| `generator.py` | Prompt building, score gate (`filter_usable_chunks`), citation validation, refusals, degraded/clarification replies |
| `hybrid_adapter.py` | Adapts `retrieval.Retriever` to the pipeline; adds a metadata header (`Program / Track / Section / Audience`) to each chunk |
| `llm.py` | `GroqLLM`, `OllamaLLM`, `make_llm()` |
| `prompts.py` | Answer, complaint and track-pick prompts and JSON schemas |
| `intent.py` | Rule-based intent detection (complaint, tracks, location, recommendation, small talk, ...) |
| `profile.py` | Extract and validate what the visitor says about themself; what is still missing |
| `track_list.py`, `track_picks.py` | Rule-based track candidates; the model picks at most 3 and every pick is checked |
| `complaint.py` | Pure complaint rules: program detection, draft checks |
| `copy.py` | Every fixed sentence the bot writes, in Arabic and English |
| `demo.py` | Terminal demo; `make_retriever("stub" \| "hybrid")` |
| `batch_run.py`, `evaluation.py` | Batch question runs and deterministic answer-quality evaluation |
| `stub_retriever.py` | Offline keyword retriever for development |

## `retrieval/` — search

| File | Role |
|---|---|
| `query_processor.py` | Language/dialect detection, normalization, follow-up rewriting, bilingual expansion, metadata filters |
| `retriever.py` | `Retriever` (dense / sparse / hybrid RRF), `BM25SparseIndex`, dedup and per-record caps, fail-open Qdrant handling |
| `vector_store.py` | Qdrant `VectorStore`: versioned collections behind an alias, incremental `sync`, `rebuild`, `rollback`, filtered `search` |
| `embedding.py` | `BGEM3Embedder` (1024-d, L2-normalized) and `HashEmbedder` (tests only) |
| `normalize.py` | Arabic normalization, aliases/terms/synonyms expansion (`aliases.yaml`, `terms.yaml`, `synonyms.yaml`) |
| `build_index.py` | CLI: `info`, `rebuild`, `sync`, `rollback`, `search` |
| `evaluate.py` | Retrieval accuracy and latency benchmark CLI |

See [`docs/retrieval.md`](../retrieval.md) for the full design and benchmark numbers.

## `catalog/` — reviewed facts

YAML catalogs written by hand from NTI pages; only `approved: true` entries load.

| File | Content |
|---|---|
| `programs.yaml` + `loader.py` | Programs/opportunities (`Program` model): qualifications, dates, apply URL, contact email |
| `tracks.yaml` + `tracks.py` | Tracks per program, registration status |
| `locations.yaml` + `locations.py` | Headquarters and Creativa hubs: names, addresses, phones |
| `rules.py` | Eligibility, recommendation, application checklist, open/closed logic |
| `qualifications.py` | `QUALIFICATION_RANK` ordering |

The loader refuses the file when an approved entry breaks a rule (missing `checked_on`, URL
outside `nti.sci.eg`, duplicate id, unknown qualification, ...). See the header of
`programs.yaml` for the review workflow.

## Other packages

| Package | Role |
|---|---|
| `ingestion/chunking.py` | Builds embedding-ready chunks (`data/chunked/chunks.jsonl`) from the canonical records |
| `privacy/scrub.py` | `scrub()` replaces emails, Egyptian national IDs and phone numbers (Latin, Arabic-Indic and Persian digits) |
| `speech/` | `audio_preprocessing.py` (validate, load, mono, 16 kHz) and `speech_recognition.py` (`SpeechRecognizer`, model `oddadmix/whisper-large-v3-turbo-arabic-dialectal`, languages `ar` / `en` / `auto`) |

## Extending

- **New tool** — implement a handler, register a `ToolRegistration` in
  `assistant/tools.py::build_default_registry`, describe it in `ASSISTANT_SYSTEM_PROMPT`, and add a
  case to `assistant/test.py` and `tests/assistant/`.
- **New response field** — add it to `contract.py` with a default (never rename or remove), then
  render it in the widget.
- **New program/track/location** — add it to the YAML with `approved: false`, review it against
  the source page, then set `approved: true` and `checked_on`.
- **Swap the LLM** — set `GROQ_*` or `OLLAMA_URL`/`LLM_MODEL`; any client with
  `__call__(messages) -> str` works with `RagPipeline`.
