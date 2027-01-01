"""Settings read from environment variables (defaults from the plan)."""

import os
from pathlib import Path


def load_env_file(path) -> None:
    """Read KEY=VALUE lines from a .env file into os.environ. Real environment variables win."""
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


# Secrets and per-machine settings live in .env (never committed; see .env.example).
for _env in (Path(__file__).resolve().parents[2] / ".env", Path(__file__).resolve().parents[1] / ".env"):
    load_env_file(_env)


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Below this retrieval score the bot refuses and links to Contact Us (tune in Task 5.3).
MIN_SCORE: float = _float("MIN_SCORE", 0.35)
# BGE-M3 dense vector size.
EMBEDDING_DIM: int = _int("EMBEDDING_DIM", 1024)
# Citations and crawling are limited to this domain.
ALLOWED_SOURCE_DOMAIN: str = os.environ.get("ALLOWED_SOURCE_DOMAIN", "nti.sci.eg")
# Where a refusal sends the visitor (found in the scraped NTI pages).
CONTACT_URL: str = os.environ.get("CONTACT_URL", "https://www.nti.sci.eg/contact_us.html")
# Local LLM served by Ollama (Task D1 picks the final model).
OLLAMA_URL: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL: str = os.environ.get("LLM_MODEL", "gemma3:4b")

# Retrieval and query-processing defaults (Member 3).
RETRIEVAL_MODE: str = os.environ.get("RETRIEVAL_MODE", "hybrid").strip().lower()
RETRIEVAL_TOP_K: int = _int("RETRIEVAL_TOP_K", 5)
DENSE_TOP_K: int = _int("DENSE_TOP_K", 20)
SPARSE_TOP_K: int = _int("SPARSE_TOP_K", 20)
RRF_K: int = _int("RRF_K", 60)

# Mode-specific score thresholds (dense cosine, BM25 lexical, and RRF are on different scales).
DENSE_MIN_SCORE: float = _float("DENSE_MIN_SCORE", MIN_SCORE)
SPARSE_MIN_SCORE: float = _float("SPARSE_MIN_SCORE", 0.0)
HYBRID_MIN_SCORE: float = _float("HYBRID_MIN_SCORE", 0.0)

# BM25 lexical scoring parameters.
BM25_K1: float = _float("BM25_K1", 1.2)
BM25_B: float = _float("BM25_B", 0.75)

# Result selection and query-processing toggles.
MAX_CHUNKS_PER_RECORD: int = _int("MAX_CHUNKS_PER_RECORD", 2)
# Prefer one chunk per page in the final results so broad questions show several programs.
DIVERSIFY_URLS: bool = _bool("DIVERSIFY_URLS", False)
ENABLE_QUERY_EXPANSION: bool = _bool("ENABLE_QUERY_EXPANSION", True)
ENABLE_QUERY_REWRITING: bool = _bool("ENABLE_QUERY_REWRITING", True)
ENABLE_AUTO_FILTERS: bool = _bool("ENABLE_AUTO_FILTERS", True)
ENABLE_ADJACENT_EXPANSION: bool = _bool("ENABLE_ADJACENT_EXPANSION", False)

# Temporary per-session conversation memory (LangGraph + SQLite).
SESSION_MEMORY_ENABLED: bool = _bool("SESSION_MEMORY_ENABLED", True)
SESSION_RECENT_MESSAGES_LIMIT: int = _int("SESSION_RECENT_MESSAGES_LIMIT", 6)
SESSION_SUMMARY_THRESHOLD: int = _int("SESSION_SUMMARY_THRESHOLD", 10)
SESSION_SUMMARY_MAX_CHARS: int = _int("SESSION_SUMMARY_MAX_CHARS", 1500)
SESSION_SUMMARY_TIMEOUT: float = _float("SESSION_SUMMARY_TIMEOUT", 15.0)
SESSION_MEMORY_DB_PATH: str = os.environ.get(
    "SESSION_MEMORY_DB_PATH",
    str(Path(__file__).resolve().parents[2] / ".sessions" / "nti_sessions.sqlite"),
)
SESSION_TTL_MINUTES: float = _float("SESSION_TTL_MINUTES", 30.0)
SESSION_CLEANUP_INTERVAL_MINUTES: float = _float("SESSION_CLEANUP_INTERVAL_MINUTES", 5.0)

# Semantic cache of the knowledge tool's answers (Redis Stack). Off unless enabled.
SEMANTIC_CACHE_ENABLED: bool = _bool("SEMANTIC_CACHE_ENABLED", True)
# Look up and record what would be served, but always answer fresh (to measure false hits first).
SEMANTIC_CACHE_SHADOW: bool = _bool("SEMANTIC_CACHE_SHADOW", True)
REDIS_URL: str = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
# Cosine similarity a cached question needs to answer a new one. A STARTING POINT, not a tuned value:
# choose it with `python eval_semantic_cache.py` (the threshold sweep) on your own questions.
SEMANTIC_CACHE_THRESHOLD: float = _float("SEMANTIC_CACHE_THRESHOLD", 0.93)
SEMANTIC_CACHE_TTL_SECONDS: float = _float("SEMANTIC_CACHE_TTL_SECONDS", 6 * 3600)
SEMANTIC_CACHE_TIMEOUT_MS: float = _float("SEMANTIC_CACHE_TIMEOUT_MS", 50.0)

# Langfuse observability / tracing (disabled unless enabled AND keys are provided).
LANGFUSE_ENABLED: bool = _bool("LANGFUSE_ENABLED", False)
LANGFUSE_PUBLIC_KEY: str = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
LANGFUSE_SECRET_KEY: str = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
LANGFUSE_HOST: str = (
    os.environ.get("LANGFUSE_HOST", "").strip()
    or os.environ.get("LANGFUSE_BASE_URL", "").strip()
    or "https://cloud.langfuse.com"
)

# Speech-to-Text (STT) configuration.
# Supported STT_MODEL_KEY presets: "seif-ct2" | "cohere-nano" | "cohere-2.0" | "cohere-api"
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
STT_PRESETS: dict[str, dict[str, str]] = {
    "seif-ct2": {
        "name": "Seif-Eldeen-Sameh/whisper-medium-arabic-codeswitched-ct2",
        "revision": "7676461a26fc6d62d1d852f54749c24d9cc383f7",
        "path": str(PROJECT_ROOT / "models" / "whisper-medium-arabic-codeswitched-ct2"),
        "backend": "ct2_whisper",
    },
    "cohere-nano": {
        "name": "CohereLabs/cohere-transcribe-2.0-nano",
        "revision": "d99838e261282b5198596c33d7a106ca66230ff0",
        "path": str(PROJECT_ROOT / "models" / "cohere-transcribe-2.0-nano"),
        "backend": "cohere_asr_v2",
    },
    "cohere-2.0": {
        "name": "CohereLabs/cohere-transcribe-2.0",
        "revision": "e7a14c47621a0b2f905fe22e42f601ac0e218201",
        "path": str(PROJECT_ROOT / "models" / "cohere-transcribe-2.0"),
        "backend": "cohere_asr_v2",
    },
    # Hosted: Cohere's Audio Transcriptions API (no local model, no GPU); needs COHERE_API_KEY.
    "cohere-api": {
        "name": "cohere-transcribe-2.0",
        "revision": "hosted-api",
        "path": "",
        "backend": "cohere_api",
    },
}
# Single place to choose the STT model: set STT_MODEL_KEY in .env
# Valid values: "seif-ct2" | "cohere-nano" | "cohere-2.0" | "cohere-api"
STT_MODEL_KEY: str = (os.environ.get("STT_MODEL_KEY") or "seif-ct2").strip().lower()
if STT_MODEL_KEY not in STT_PRESETS:
    raise ValueError(
        f"Unknown STT_MODEL_KEY={STT_MODEL_KEY!r}. "
        f"Choose one of: {', '.join(STT_PRESETS)}"
    )
_STT_DEFAULT = STT_PRESETS[STT_MODEL_KEY]
STT_BACKEND: str = os.environ.get("STT_BACKEND", _STT_DEFAULT["backend"]).strip().lower()
STT_MODEL_NAME: str = os.environ.get("STT_MODEL_NAME", _STT_DEFAULT["name"]).strip()
STT_MODEL_REVISION: str = os.environ.get("STT_MODEL_REVISION", _STT_DEFAULT["revision"]).strip()
STT_MODEL_PATH: Path = Path(os.environ.get("STT_MODEL_PATH", _STT_DEFAULT["path"]))
STT_DEVICE: str = os.environ.get("STT_DEVICE", "auto").strip().lower()
STT_COMPUTE_TYPE: str = os.environ.get("STT_COMPUTE_TYPE", "int8").strip().lower()
STT_BEAM_SIZE: int = _int("STT_BEAM_SIZE", 1)
STT_LOCAL_FILES_ONLY: bool = _bool("STT_LOCAL_FILES_ONLY", True)
STT_TRANSCRIPT_MODE: str = os.environ.get("STT_TRANSCRIPT_MODE", "verbatim").strip().lower()
STT_AUTO_LANG_MIN_SECONDS: float = _float("STT_AUTO_LANG_MIN_SECONDS", 4.0)
STT_MAX_DURATION_SECONDS: float = _float("STT_MAX_DURATION_SECONDS", 30.0)
VOICE_INPUT: bool = _bool("VOICE_INPUT", True)
# cohere-api only: the key stays in .env (git-ignored); the model is STT_MODEL_NAME
# ("cohere-transcribe-2.0" or "cohere-transcribe-2.0-nano").
COHERE_API_KEY: str = os.environ.get("COHERE_API_KEY", "").strip()
COHERE_STT_URL: str = os.environ.get("COHERE_STT_URL", "https://api.cohere.com/v2/audio/transcriptions").strip()
COHERE_STT_TIMEOUT_S: float = _float("COHERE_STT_TIMEOUT_S", 60.0)

# Visitor feedback (star rating after a thanks): one SQLite file, one row per chat.
FEEDBACK_DB_PATH: str = os.environ.get(
    "FEEDBACK_DB_PATH",
    str(Path(__file__).resolve().parents[2] / ".sessions" / "nti_feedback.sqlite"),
)
# Keys the stored hash of a session id (the raw id is never stored). Set your own in .env.
FEEDBACK_HASH_SECRET: str = os.environ.get("FEEDBACK_HASH_SECRET", "nti-chatbot-feedback")
APP_VERSION: str = os.environ.get("APP_VERSION", "dev")

# Per-client-IP limits (app/rate_limit.py). 0 turns a single limit off.
RATE_LIMIT_ENABLED: bool = _bool("RATE_LIMIT_ENABLED", True)
RATE_LIMIT_CHAT_PER_MIN: int = _int("RATE_LIMIT_CHAT_PER_MIN", 20)
RATE_LIMIT_TRANSCRIBE_PER_MIN: int = _int("RATE_LIMIT_TRANSCRIBE_PER_MIN", 6)
RATE_LIMIT_FEEDBACK_PER_MIN: int = _int("RATE_LIMIT_FEEDBACK_PER_MIN", 5)
RATE_LIMIT_CHAT_PER_DAY: int = _int("RATE_LIMIT_CHAT_PER_DAY", 300)
RATE_LIMIT_TRANSCRIBE_PER_DAY: int = _int("RATE_LIMIT_TRANSCRIBE_PER_DAY", 40)
