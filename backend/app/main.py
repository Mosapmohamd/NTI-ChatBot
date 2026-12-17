import os

from fastapi import FastAPI

from app import config  # noqa: F401  (importing it loads .env before DEBUG_UI is read)


def create_app() -> FastAPI:
    app = FastAPI(title="NTI Chatbot")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    from app.chat_api import build_orchestrator, create_router as create_chat_router
    app.include_router(create_chat_router(build_orchestrator))

    if os.environ.get("DEBUG_UI") == "1":
        from app.debug_ui import build_pipeline, create_router
        app.include_router(create_router(build_pipeline))

    return app


app = create_app()
