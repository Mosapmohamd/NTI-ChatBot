import os

from fastapi import FastAPI


def create_app() -> FastAPI:
    app = FastAPI(title="NTI Chatbot")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    if os.environ.get("DEBUG_UI") == "1":
        from app.debug_ui import build_pipeline, create_router
        app.include_router(create_router(build_pipeline))

    return app


app = create_app()
