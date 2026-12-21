# Architecture

## High-level view

```mermaid
flowchart LR
    U[Visitor] -->|chat| W[Ask NTI widget<br/>frontend/nti-website-ui]
    W -->|POST /chat| API[FastAPI<br/>backend/app/main.py]
    API --> G[LangGraph Main Assistant<br/>assistant/graph.py]
    G -->|tool call| K[knowledge<br/>RAG pipeline]
    G -->|tool call| P[personalization]
    G -->|tool call| C[complaints]
    G -.->|placeholder| I[interview]
    K --> R[Hybrid retriever<br/>BGE-M3 + BM25 + RRF]
    P --> R
    R --> Q[(Qdrant<br/>nti_chunks)]
    K --> L[LLM<br/>Groq or Ollama]
    G --> L
    G --> S[(SQLite session memory<br/>.sessions/)]
    D[pipelines/data + ingestion] -->|chunks.jsonl| B[build_index] --> Q
```

| Layer | Technology | Location |
|---|---|---|
| Web UI | Static HTML/CSS/JS (no framework) | `frontend/nti-website-ui/` |
| API | FastAPI + Uvicorn | `backend/app/main.py`, `backend/app/chat_api.py` |
| Orchestration | LangGraph (`StateGraph`, `ToolNode`, `SqliteSaver`) | `backend/app/assistant/` |
| Retrieval | `BAAI/bge-m3` dense vectors in Qdrant + in-memory Okapi BM25, fused with RRF | `backend/app/retrieval/` |
| Generation | Groq (OpenAI-compatible API) when `GROQ_API_KEY` is set, otherwise local Ollama | `backend/app/chat/llm.py` |
| Knowledge base | Canonical NTI records → chunks → Qdrant collection alias `nti_chunks` | `data/`, `pipelines/data/`, `backend/app/ingestion/` |
| Speech | Whisper Large-v3-Turbo Arabic dialectal checkpoint | `backend/app/speech/` |

## Request flow (`POST /chat`)

1. The widget sends `{session_id, message, lang}` (`ChatRequest` in `backend/app/contract.py`).
2. `chat_api.py` trims and validates the message and session id, then calls
   `MainAssistantAgent.handle()`.
3. The LangGraph graph runs (thread id = session id):

```text
START -> agent --(tool call)--> tools (ToolNode) --(knowledge, complaints, personalization)--> update_memory -> END
                                                 --(interview)--------------------------------> agent (Pass 2) -> update_memory -> END
         agent --(greeting / thanks / farewell, no tool)-------------------------------------> update_memory -> END
```

   - **`agent`** — the LLM, given the system prompt and the session memory, either calls one of
     four tools or answers a pure greeting directly (prefixed internally with `[GREETING]`).
   - **`tools`** — one shared `ToolNode` that runs the chosen tool:
     | Tool | Status | Purpose |
     |---|---|---|
     | `knowledge` | implemented, default | Grounded RAG answer with citations; also handles out-of-scope questions (refusal) |
     | `personalization` | implemented | Profile extraction + track recommendations from the Qdrant index |
     | `complaints` | implemented | Collects the problem and program, drafts an email (`ChatResponse.complaint`); never sends anything |
     | `interview` | placeholder | Reserved for mock interviews |
   - **`update_memory`** — no LLM call on normal turns: stores the exchange, updates structured
     state and the recent-message window, and triggers an incremental summary only when
     `SESSION_SUMMARY_THRESHOLD` messages are pending.
4. The `ChatResponse` (answer, citations, `refused`, `reply_kind`, `options`, `complaint`, ...)
   is returned to the widget.

Errors: a terminated/expired session returns **410**; any backend failure (Qdrant or the model
down) returns **502** instead of crashing.

## RAG pipeline (`knowledge` tool)

`backend/app/chat/rag_pipeline.py` — `retrieve → (optional rerank) → generate`:

1. `try_handle_non_factual_query` answers greetings / identity questions without retrieval.
2. The hybrid retriever (`chat/hybrid_adapter.py` → `retrieval/retriever.py`):
   - `QueryProcessor` detects language/dialect (`ar-EG`, `ar-MSA`, `en`, `mixed`), normalizes,
     expands Arabic↔English terms for the sparse query, and extracts safe metadata filters.
   - Dense search: BGE-M3 query vector → Qdrant (`VectorStore.search`).
   - Sparse search: BM25 over the same payloads (filter parity with Qdrant).
   - Hybrid: Reciprocal Rank Fusion (`RRF_K=60`), dedup, per-record cap.
3. `filter_usable_chunks` applies the score gate (`MIN_SCORE` for dense cosine; BM25-only
   top hits are allowed through).
4. `generate_answer` builds the prompt, calls the LLM, and **validates** the reply: every claim
   must cite a numbered source (`[1]`, `[1][2]`); an invalid or uncited reply becomes a refusal
   that links to the Contact Us page (`CONTACT_URL`).

Citations are only ever URLs on `ALLOWED_SOURCE_DOMAIN` (`backend/app/urls.py`).

## Session memory

`backend/app/assistant/session_store.py` + `memory.py`:

- LangGraph `SqliteSaver` checkpoint per session, stored at `SESSION_MEMORY_DB_PATH`.
- Memory = structured state (programs/tracks mentioned, profile facts), the last
  `SESSION_RECENT_MESSAGES_LIMIT` messages, and a rolling summary.
- Follow-up questions ("طب والسن؟") are rewritten into standalone queries before retrieval.
- A session is deleted immediately on `DELETE /sessions/{id}` (widget close/reset/pagehide) and
  expires after `SESSION_TTL_MINUTES` of inactivity (background cleanup every
  `SESSION_CLEANUP_INTERVAL_MINUTES`).
- Locks are in-process: run **one Uvicorn worker** unless you add a shared store/lock.

## Design principles

- **Grounded only** — the bot never answers from the model's own knowledge; no evidence → refusal.
- **Deterministic where possible** — intents, track lists, catalog rules and fixed replies
  (`chat/intent.py`, `chat/track_list.py`, `catalog/rules.py`, `chat/copy.py`) use rules, not the LLM.
- **Human-reviewed catalogs** — `catalog/*.yaml` entries load only when `approved: true`.
- **Privacy** — `privacy/scrub.py` removes emails, Egyptian national IDs and phone numbers
  before anything is stored or sent to the complaint-drafting model.
- **Stable contract** — `contract.py` only changes additively (new fields have defaults).
