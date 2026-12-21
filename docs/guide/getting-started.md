# Getting started

## Prerequisites

- Python 3.11+ (CI uses 3.12)
- Docker with Docker Compose (for Qdrant)
- An LLM: a Groq API key **or** a local [Ollama](https://ollama.com) with a model pulled
- ~3 GB disk/RAM for the `BAAI/bge-m3` embedding model (downloaded on first use)
- Node.js 22 (only to run the widget tests)

## 1. Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Configure

```bash
cp .env.example .env
```

Fill in either `GROQ_API_KEY` (cloud) or leave it empty and set `OLLAMA_URL` / `LLM_MODEL`
(local). `.env` is git-ignored and loaded automatically from the repo root or `backend/`;
real environment variables override it. See [Configuration](configuration.md).

## 3. Start Qdrant and build the index (first run only)

```bash
docker compose up -d qdrant
cd backend
python -m app.retrieval.build_index info          # "points": 0 on a fresh clone
python -m app.retrieval.build_index rebuild --backend bge-m3 --chunks ../data/chunked/chunks.jsonl
python -m app.retrieval.build_index info          # now reports the indexed chunk count
cd ..
```

`build_index` commands:

| Command | Effect |
|---|---|
| `info` | Alias, active collection, versions, point count |
| `rebuild` | Build a new versioned collection and atomically switch the alias |
| `sync` | Re-embed only new/changed chunks, delete removed ones |
| `rollback` | Point the alias back to the previous version |
| `search "<query>" -k 5` | Dense search from the CLI (filters: `--initiative`, `--audience`, `--year`, ...) |

> Do not run `docker compose down -v` — it deletes the `qdrant_data` volume and the index.

## 4. Run the app

```bash
EMBEDDING_DEVICE=cpu python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

| URL | What |
|---|---|
| `http://127.0.0.1:8000/` | NTI website copy with the floating "Ask NTI" widget |
| `http://127.0.0.1:8000/chatbot.html` | Standalone chat page |
| `http://127.0.0.1:8000/health` | Health check |
| `http://127.0.0.1:8000/test` | Internal debug UI (only when `DEBUG_UI=1`) |
| `http://127.0.0.1:8000/docs` | FastAPI's interactive OpenAPI docs |

The first question takes longer while BGE-M3 loads. Set `HF_HUB_OFFLINE=1` once the model is
cached to skip the Hugging Face check on startup.

### Windows one-click demo

```bat
demo.bat            :: start Qdrant, the LLM (Groq or Ollama) and the app, then open /test
demo.bat rebuild    :: also rebuild the Qdrant index first
```

### Docker Compose (Qdrant + backend)

```bash
docker compose up --build
```

The `backend` service is built from `backend/Dockerfile` (Python 3.12, `uvicorn app.main:app`
on port 8000), talks to `http://qdrant:6333`, caches models in the `hf_cache` volume and mounts
`./data` read-only. Pass the LLM settings (`GROQ_API_KEY` or `OLLAMA_URL`) as environment variables.

## 5. Try it from the terminal

```bash
cd backend
python -m app.chat.demo "Who can apply to DEY Career Launch?" --retriever hybrid   # one question → ChatResponse JSON
python run_questions.py questions.txt       # batch questions → results_<time>.csv
python run_questions.py questions.txt --retrieval-only
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `502` from `/chat` | Qdrant or the LLM is unreachable — check `docker compose ps`, `ollama list`, or `GROQ_API_KEY` |
| Every answer is a refusal | Index is empty (`build_index info`) or `MIN_SCORE` is too high |
| GPU out of memory with Ollama | `EMBEDDING_DEVICE=cpu` keeps BGE-M3 off the GPU |
| `410` from `/chat` | The session was closed or expired — the widget starts a new `session_id` |
| Slow answers on CPU | Use Groq, or lower `RagPipeline(top_k=...)` in `debug_ui.build_pipeline` |
