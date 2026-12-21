# Evaluation & testing

## Test suites

| Suite | Command | Covers |
|---|---|---|
| Backend | `cd backend && python -m pytest -q` | API, contract, assistant graph & tools, memory, retrieval, generator, catalog, privacy |
| Evaluation package | `PYTHONPATH=.:backend python -m pytest evaluation/tests -q` | Golden dataset loader, metrics, pipeline stages |
| Data / chunking / ASR | `python -m pytest tests/data -q` | Crawler & converter, chunking, JSON validity, audio preprocessing, speech recognition |
| Widget | `node --test frontend/nti-website-ui/tests/*.test.js` | Complaint card and email |

Unit tests use fakes (`HashEmbedder`, `FakeLLM`, in-memory stores), so they need neither Qdrant,
the BGE-M3 model nor an LLM.

## CI

`.github/workflows/ci.yml` runs on every push and pull request:

- **backend** — Python 3.12, `pip install -r requirements.txt`, `pytest` in `backend/`.
- **data** — `pytest tests/data`.
- **widget** — Node 22, `node --test` on the widget tests.

## Retrieval benchmark

`backend/app/retrieval/evaluate.py` scores dense, sparse and hybrid retrieval (Hit@k, MRR@10,
filter false exclusions, latency).

```bash
# Offline smoke check (no Qdrant, no model download)
python -m backend.app.retrieval.evaluate --backend hash --top-k 5

# Against live Qdrant
python -m backend.app.retrieval.evaluate --backend bge-m3 --live-qdrant --output docs/retrieval_eval_live_qdrant.json

# Expanded query set
python -m backend.app.retrieval.evaluate --queries docs/retrieval_eval_queries_expanded.jsonl --backend bge-m3 --live-qdrant
```

Latest results and their interpretation: [`docs/retrieval.md`](../retrieval.md).

## End-to-end RAG evaluation (`evaluation/`)

Two stages, so expensive generation runs once and metrics can be recomputed offline:

```bash
# Stage 1 — run the pipeline on the golden dataset and save predictions
python -m evaluation.generate_predictions --mode end_to_end --top-k 5 --max-questions 10

# Stage 2 — score saved predictions (no Qdrant / LLM calls)
python -m evaluation.evaluate_predictions --experiment <experiment_id> --mode end_to_end
```

- Golden dataset: `evaluation/Golden Data/nti_golden_eval_dataset.jsonl`.
- Results: `evaluation/Results/<experiment_id>/`.
- Metrics (`evaluation/metrics.py`) are deterministic or embedding-based — no LLM-as-a-judge.
- Useful filters: `--languages`, `--difficulties`, `--question-types`, `--question-ids`,
  `--retrieval-mode`, `--in-memory`.

## Other checks

| Tool | Purpose |
|---|---|
| `python -m app.assistant.test` (from `backend/`) | Does the agent pick the right tool for each message? |
| `python run_questions.py questions.txt [--retrieval-only]` (from `backend/`) | Batch questions → CSV for manual review |
| `/test` debug UI (`DEBUG_UI=1`) | See retrieved chunks, gate decisions, raw model reply and latency |
| `evals/` | Chunking benchmark, experiments and reports |
