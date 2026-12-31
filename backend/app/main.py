import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse

from app import config  # noqa: F401  (importing it loads .env before DEBUG_UI is read)
from app.assistant.graph import build_main_assistant
from app.assistant.observability import flush_langfuse
from app.assistant.session_store import SessionStore
from app.chat_api import (
    build_assistant,
    create_router as create_assistant_router,
    get_default_session_store,
    shutdown_default_session_store,
)
from app.feedback.routes import create_router as create_feedback_router
from app.feedback.store import FeedbackStore, SqliteFeedbackStore
from app.public_errors import install_error_handlers
from app.rate_limit import Limit, RateLimiter, RateLimitMiddleware
from app.speech.speech_recognition import get_speech_recognizer
from app.speech_api import create_speech_router

logger = logging.getLogger(__name__)

ENTRY_REDIRECTS = {"/index.html": "/", "/chatbot.html": "/?ask=open"}
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend" / "nti-website-ui"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


def _rate_limiter(clock) -> RateLimiter:
    return RateLimiter(
        {
            "/chat": Limit(config.RATE_LIMIT_CHAT_PER_MIN, config.RATE_LIMIT_CHAT_PER_DAY),
            "/transcribe": Limit(config.RATE_LIMIT_TRANSCRIBE_PER_MIN, config.RATE_LIMIT_TRANSCRIBE_PER_DAY),
            "/feedback": Limit(config.RATE_LIMIT_FEEDBACK_PER_MIN),
        },
        clock=clock,
    )


def create_app(
    get_pipeline=None,
    get_assistant=None,
    get_llm=None,
    session_store: SessionStore | None = None,
    get_recognizer=None,
    feedback_store: FeedbackStore | None = None,
    rate_limit_clock=time.monotonic,
) -> FastAPI:
    feedback = feedback_store or SqliteFeedbackStore(config.FEEDBACK_DB_PATH)  # file made on first use
    use_default_store = get_assistant is None and get_pipeline is None and session_store is None
    default_mode = get_pipeline is None and get_assistant is None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        active_store = session_store
        if active_store is None and use_default_store:
            active_store = get_default_session_store()
        if active_store is not None:
            active_store.start_cleanup_loop()
        stt_prewarm_env = os.environ.get("STT_PREWARM", "0").strip().lower()
        if default_mode and stt_prewarm_env in {"1", "true", "yes", "on"}:
            def _warm_speech() -> None:
                if not config.VOICE_INPUT:
                    return
                try:
                    rec = get_speech_recognizer()
                    if not rec.has_local_model() and rec.local_files_only:
                        logger.warning("Skipping STT prewarm: local model missing at %s", rec.model_path)
                        return
                    logger.info("Prewarming STT model (%s)...", rec.model_id)
                    rec.load_model()
                    logger.info("STT model prewarmed in %.2fs.", rec.load_time_sec or 0.0)
                except Exception:
                    logger.exception("STT model prewarm failed")

            threading.Thread(target=_warm_speech, name="prewarm-stt", daemon=True).start()
        try:
            yield
        finally:
            if session_store is not None:
                session_store.stop_cleanup_loop()
            elif use_default_store:
                shutdown_default_session_store()
            flush_langfuse()

    # /docs, /redoc and /openapi.json describe every route and model: off unless asked for.
    show_docs = _env_flag("API_DOCS") or os.environ.get("DEBUG_UI") == "1"
    app = FastAPI(
        title="NTI Chatbot",
        lifespan=lifespan,
        docs_url="/docs" if show_docs else None,
        redoc_url="/redoc" if show_docs else None,
        openapi_url="/openapi.json" if show_docs else None,
    )
    # Every error body is a sentence for the visitor; details go to the server log only.
    install_error_handlers(app)
    # Added before CORS so that CORS wraps it and a 429 still carries the CORS headers.
    if config.RATE_LIMIT_ENABLED:
        app.add_middleware(RateLimitMiddleware, limiter=_rate_limiter(rate_limit_clock))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    if get_assistant is not None:
        app.include_router(
            create_assistant_router(
                get_assistant,
                get_session_store=(lambda: session_store) if session_store is not None else None,
                feedback_store=feedback,
                feedback_secret=config.FEEDBACK_HASH_SECRET,
            )
        )
    elif get_pipeline is not None:
        # Wrap an injected RagPipeline in the LLM-driven LangGraph MainAssistantAgent so
        # LangGraph remains the sole orchestration layer even with custom pipeline injection.
        # Only enable SQLite persistence here if a session_store was explicitly supplied.
        app.include_router(
            create_assistant_router(
                lambda: build_main_assistant(
                    get_pipeline(),
                    llm=get_llm() if get_llm is not None else None,
                    session_store=session_store,
                    enable_memory=session_store is not None,
                ),
                get_session_store=lambda: session_store,
                feedback_store=feedback,
                feedback_secret=config.FEEDBACK_HASH_SECRET,
            )
        )
    else:
        app.include_router(
            create_assistant_router(
                build_assistant,
                get_session_store=lambda: session_store or get_default_session_store(),
                feedback_store=feedback,
                feedback_secret=config.FEEDBACK_HASH_SECRET,
            )
        )

    app.include_router(
        create_feedback_router(feedback, secret=config.FEEDBACK_HASH_SECRET, app_version=config.APP_VERSION)
    )
    app.include_router(create_speech_router(get_recognizer=get_recognizer))

    if get_pipeline is None:
        from app.debug_ui import build_pipeline
        get_pipeline = build_pipeline

    if os.environ.get("DEBUG_UI") == "1":
        from app.debug_ui import create_router
        app.include_router(create_router(get_pipeline))

    if FRONTEND_DIR.is_dir():
        root = FRONTEND_DIR.resolve()
        routes_path = root / "nti-routes.json"
        routes: dict[str, str] = (
            json.loads(routes_path.read_text(encoding="utf-8"))
            if routes_path.is_file()
            else {}
        )

        @app.middleware("http")
        async def serve_frontend_fallback(request: Request, call_next):
            # The site has a single entry point, "/". Old entry points forward to it.
            if request.method in ("GET", "HEAD") and request.url.path in ENTRY_REDIRECTS:
                return RedirectResponse(ENTRY_REDIRECTS[request.url.path])
            response = await call_next(request)
            if response.status_code != 404 or request.method not in ("GET", "HEAD"):
                return response
            path = request.url.path
            full_target = f"{path}?{request.url.query}" if request.url.query else path
            mapped = routes.get(full_target) or routes.get(path)
            rel = (mapped or path).lstrip("/") or "index.html"
            candidate = (root / rel).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                return response
            if candidate.is_dir():
                candidate = (candidate / "index.html").resolve()
            if not candidate.is_file():
                return response
            return FileResponse(candidate)

    return app


app = create_app()
