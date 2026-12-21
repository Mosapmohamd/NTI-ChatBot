# NTI ChatBot — Project Documentation

NTI ChatBot is an embeddable, bilingual (Arabic / English) assistant for the
National Telecommunication Institute website (`nti.sci.eg`). It answers questions
only from official NTI pages, cites its sources, recommends tracks, and drafts
complaint emails that the visitor sends themselves.

## Contents

| Guide | What it covers |
|---|---|
| [Architecture](architecture.md) | Components, request flow, LangGraph assistant, RAG pipeline |
| [Getting started](getting-started.md) | Install, index the knowledge base, run the app locally or with Docker |
| [Configuration](configuration.md) | Every environment variable and its default |
| [HTTP API](api.md) | Endpoints, request/response schemas, error codes |
| [Backend modules](backend.md) | What each package under `backend/app/` does |
| [Data pipeline](data-pipeline.md) | Scrape → clean → convert → chunk → index |
| [Frontend & widget](frontend.md) | The NTI site copy, the chat widget and its configuration |
| [Evaluation & testing](evaluation-testing.md) | Test suites, CI, retrieval and answer-quality evaluation |

Deeper, topic-specific references that already exist:

- [`docs/retrieval.md`](../retrieval.md) — retrieval & query-processing design and benchmarks.
- [`README.md`](../../README.md) — detailed notes on the cleaner, converter, crawler, ASR and fixes.
- [`frontend/nti-website-ui/README.md`](../../frontend/nti-website-ui/README.md) — widget integration notes.

## Repository layout

```text
NTI-ChatBot/
├── backend/                 FastAPI app (package `app`), Dockerfile, backend tests
│   ├── app/
│   │   ├── main.py          FastAPI factory: /health, /chat, sessions, debug UI, static site
│   │   ├── chat_api.py      POST /chat and session termination routes
│   │   ├── contract.py      Shared Pydantic models (ChatRequest, ChatResponse, ...)
│   │   ├── config.py        Environment settings (+ .env loader)
│   │   ├── assistant/       LangGraph main agent, tools, session memory
│   │   ├── chat/            RAG pipeline, answer generation, intents, fixed copy, LLM clients
│   │   ├── retrieval/       Query processing, BGE-M3 embeddings, Qdrant, BM25, hybrid RRF
│   │   ├── catalog/         Hand-reviewed YAML catalogs (programs, tracks, locations) + rules
│   │   ├── ingestion/       Chunking of the canonical NTI records
│   │   ├── privacy/         PII scrubbing (emails, national IDs, phones)
│   │   ├── speech/          Whisper-based Arabic/English speech recognition
│   │   └── static/test.html Internal debug UI
│   └── tests/
├── pipelines/data/          Scraper, crawler, cleaner, converters, enrichment
├── data/                    Pages, processed Markdown, converted records, chunks (chunks.jsonl)
├── frontend/nti-website-ui/ Static copy of the NTI website + the "Ask NTI" chat widget
├── evaluation/              Two-stage RAG evaluation (golden dataset → predictions → metrics)
├── evals/                   Chunking benchmark and evaluation artifacts
├── tests/data/              Data-pipeline, chunking and ASR tests
├── docs/                    Documentation and benchmark outputs
├── docker-compose.yml       Qdrant + backend
├── demo.bat                 One-click Windows demo launcher
├── requirements.txt         Python dependencies (whole repo)
└── .env.example             Template for local secrets/settings
```
