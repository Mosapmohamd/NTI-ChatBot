from contextlib import asynccontextmanager
import json
import os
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

ENTRY_REDIRECTS = {"/index.html": "/", "/chatbot.html": "/?ask=open"}
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend" / "nti-website-ui"


def _cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


def create_app(
    get_pipeline=None,
    get_assistant=None,
    get_llm=None,
    session_store: SessionStore | None = None,
) -> FastAPI:
    use_default_store = get_assistant is None and get_pipeline is None and session_store is None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        active_store = session_store
        if active_store is None and use_default_store:
            active_store = get_default_session_store()
        if active_store is not None:
            active_store.start_cleanup_loop()
        try:
            yield
        finally:
            if session_store is not None:
                session_store.stop_cleanup_loop()
            elif use_default_store:
                shutdown_default_session_store()
            flush_langfuse()

    app = FastAPI(title="NTI Chatbot", lifespan=lifespan)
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
            )
        )
    else:
        app.include_router(
            create_assistant_router(
                build_assistant,
                get_session_store=lambda: session_store or get_default_session_store(),
            )
        )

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
            headers = (
                {"Cache-Control": "no-cache, no-store, must-revalidate"}
                if candidate.suffix.lower() == ".html"
                or candidate.name in {
                    "demo-chatbot.js",
                    "ask-nti-widget.js",
                    "ask-nti-chat-hd.css",
                    "nti-local-links.js",
                    "include-html.min.js",
                    "demo-accessibility.js",
                }
                else None
            )
            return FileResponse(candidate, headers=headers)

    return app


app = create_app()
