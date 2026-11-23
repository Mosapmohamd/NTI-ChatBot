from fastapi import FastAPI

app = FastAPI(title="NTI Chatbot")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
