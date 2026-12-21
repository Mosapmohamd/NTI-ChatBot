# Configuration

All settings are environment variables. `backend/app/config.py` loads `.env` from the repo root
and from `backend/` (real environment variables win), so copy `.env.example` to `.env` to start.
Never commit `.env`.

## LLM

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | _(empty)_ | When set, Groq is used for all LLM calls; when empty, Ollama is used |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq model id |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible base URL |
| `OLLAMA_URL` | `http://localhost:11434` | Local Ollama server |
| `LLM_MODEL` | `gemma3:4b` (`.env.example`: `gemma3-gpu:latest`) | Ollama model name |

Both clients use temperature 0 and no streaming; Groq retries HTTP 429 up to 3 times.

## Retrieval & embeddings

| Variable | Default | Description |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server (`http://qdrant:6333` inside Compose) |
| `QDRANT_API_KEY` | _(unset)_ | For a secured Qdrant |
| `QDRANT_PATH` | _(unset)_ | Use local on-disk Qdrant instead of a server |
| `QDRANT_COLLECTION` | `nti_chunks` | Collection **alias** the app queries |
| `EMBEDDING_BACKEND` | `bge-m3` | `hash` = offline deterministic embedder for tests only |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Hugging Face model id |
| `EMBEDDING_DEVICE` | auto | `cpu`, `cuda` or `mps`; `cpu` to keep the GPU free for Ollama |
| `EMBEDDING_BATCH` | `16` | Embedding batch size |
| `EMBEDDING_DIM` | `1024` | Must match the model |
| `HF_HUB_OFFLINE` | _(unset)_ | `1` after the model is cached locally |
| `RETRIEVAL_MODE` | `hybrid` | `dense`, `sparse` or `hybrid` |
| `RETRIEVAL_TOP_K` | `5` | Final hits returned by the retriever |
| `DENSE_TOP_K` / `SPARSE_TOP_K` | `20` / `20` | Candidates per path before fusion (the chat app's hybrid adapter fixes them at 100 / 30 in `chat/hybrid_adapter.py`) |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `MIN_SCORE` | `0.35` | Answer gate on dense cosine scores; below it the bot refuses |
| `DENSE_MIN_SCORE` / `SPARSE_MIN_SCORE` / `HYBRID_MIN_SCORE` | `MIN_SCORE` / `0.0` / `0.0` | Per-mode thresholds |
| `BM25_K1` / `BM25_B` | `1.2` / `0.75` | BM25 parameters |
| `MAX_CHUNKS_PER_RECORD` | `2` | Cap of chunks from one source record |
| `DIVERSIFY_URLS` | `false` | Prefer one chunk per page (broad questions list several programs) |
| `ENABLE_QUERY_EXPANSION` | `true` | Arabic↔English expansion of the sparse query |
| `ENABLE_QUERY_REWRITING` | `true` | Rewrite follow-ups using context |
| `ENABLE_AUTO_FILTERS` | `true` | Extract metadata filters from the query |
| `ENABLE_ADJACENT_EXPANSION` | `false` | Attach neighbouring chunks of the same record |
| `PERSONALIZATION_MIN_SCORE` | `0.45` | Score gate for track recommendation candidates |

## Session memory

| Variable | Default | Description |
|---|---|---|
| `SESSION_MEMORY_ENABLED` | `true` | Per-session LangGraph memory; `false` = stateless turns |
| `SESSION_RECENT_MESSAGES_LIMIT` | `6` | Messages kept verbatim |
| `SESSION_SUMMARY_THRESHOLD` | `10` | Pending messages before a rolling summary is generated |
| `SESSION_SUMMARY_MAX_CHARS` | `1500` | Summary size cap |
| `SESSION_SUMMARY_TIMEOUT` | `15` | Seconds allowed for the summary LLM call |
| `SESSION_MEMORY_DB_PATH` | `.sessions/nti_sessions.sqlite` | SQLite file for checkpoints |
| `SESSION_TTL_MINUTES` | `30` | Inactivity before a session expires |
| `SESSION_CLEANUP_INTERVAL_MINUTES` | `5` | Expiry sweep interval |

## App & domain

| Variable | Default | Description |
|---|---|---|
| `ALLOWED_SOURCE_DOMAIN` | `nti.sci.eg` | Only URLs on this host (or `www.`) can be cited/crawled |
| `CONTACT_URL` | `https://www.nti.sci.eg/contact_us.html` | Where refusals send the visitor |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins for a separately hosted frontend |
| `DEBUG_UI` | _(unset)_ | `1` mounts `/test` and `/debug/chat` |

## Data pipeline

| Variable | Used by | Description |
|---|---|---|
| `GEMINI_API_KEY` | `pipelines.data.markdown_converter --llm` | Optional eligibility enrichment |

## Frontend

`frontend/nti-website-ui/nti-chat-config.js` (public — never put secrets here):

```js
window.NTI_CHAT_CONFIG = {
  API_BASE_URL: "http://localhost:8000",
  CHAT_ENDPOINT: "/chat",
  REQUEST_TIMEOUT_MS: 60000,
  MAX_MESSAGE_LENGTH: 2000
};
```
