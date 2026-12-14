"""NTI ChatBot two-stage RAG evaluation package."""

from pathlib import Path

EVALUATION_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALUATION_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
DEFAULT_DATASET_PATH = EVALUATION_DIR / "Golden Data" / "nti_golden_eval_dataset.jsonl"
DEFAULT_RESULTS_DIR = EVALUATION_DIR / "Results"
DEFAULT_CHUNKS_PATH = REPO_ROOT / "data" / "chunked" / "chunks.jsonl"
