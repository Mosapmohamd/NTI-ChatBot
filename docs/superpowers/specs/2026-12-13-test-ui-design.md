# Test UI for the NTI chatbot - design

## Intent
A page the team uses to try the chatbot by hand and see what the model was given, so retrieval and generation mistakes (false refusals, wrong numbers, wrong citations) are found without reading JSON. It is an internal testing tool, not the final website widget.

## Goals
- Ask a question, get the answer, citations and refusal state.
- Show the chunks the model saw (title, URL, dense score) and whether each passed `MIN_SCORE`.
- Show latency and model name.
- One-click sample questions (English, Arabic, out-of-scope).

## Non-goals / anti-goals
- No login, no stored conversations, no final widget styling, no voice.
- Must not change `ChatRequest`/`ChatResponse` in `contract.py` (changes need all five members).
- Must not be reachable in production: disabled unless `DEBUG_UI=1`.

## Constraints
- Single static HTML file, no build step.
- Reuse the existing pipeline: `RagPipeline.answer_with_trace`, hybrid retriever, `OllamaLLM` (default `gemma3-gpu:latest`).
- Language auto-detected with `detect_lang` from `app.chat.demo`.

## Approaches
1. **Single HTML page + `POST /debug/chat` in FastAPI (chosen).** No new tooling, ships with the backend, works on every teammate's machine with `uvicorn`.
2. Streamlit/Gradio app. Faster to draw but adds a dependency and a second process, and cannot become the embeddable widget later.
3. React app in `widget/`. Right long-term, too heavy for a test tool and blocks on a frontend decision the team has not made.

## Design
- `GET /test` serves the HTML. `POST /debug/chat {message, lang?}` returns `{response: ChatResponse, chunks: [{title,url,score,passed_gate,text}], latency_ms, model, min_score}`. Both routes exist only when `DEBUG_UI=1`.
- Pipeline is built lazily on first request (hybrid retriever + Ollama) and injectable for tests.
- Page: question box, answer with citation links, a clear refusal banner, collapsible "what the model saw" list, sample-question buttons.

## Left to the builder
Exact styling, RTL handling for Arabic answers, error display when Ollama or Qdrant is down.

## Possible later
Thumbs up/down per answer appended to a CSV, to feed the human grading needed for the 70% gate.
