# HTTP API

Base URL (local): `http://localhost:8000`. FastAPI also serves interactive docs at `/docs` and
the OpenAPI schema at `/openapi.json`. All models live in `backend/app/contract.py`.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check → `{"status": "ok"}` |
| `POST` | `/chat` | Send a visitor message, get the assistant reply |
| `DELETE` | `/sessions/{session_id}` | End a session and delete its stored memory |
| `POST` | `/sessions/{session_id}/terminate` | Same, for `navigator.sendBeacon` on page hide |
| `GET` | `/test` | Debug UI page (only when `DEBUG_UI=1`) |
| `POST` | `/debug/chat` | Run the RAG pipeline and return the chunks the model saw (only when `DEBUG_UI=1`) |
| `GET` | `/*` | Any other unmatched `GET` serves a file from `frontend/nti-website-ui/` (routes mapped via `nti-routes.json`) |

## `POST /chat`

### Request — `ChatRequest`

| Field | Type | Rules |
|---|---|---|
| `session_id` | string | 1–100 chars, stable per browser chat |
| `message` | string | 1–2000 chars, not blank |
| `lang` | `"ar"` \| `"en"` | Reply language |

```json
{"session_id": "b7f1c2e4", "message": "مين ينفع يقدم في منحة HireReady؟", "lang": "ar"}
```

### Response — `ChatResponse`

| Field | Type | Meaning |
|---|---|---|
| `message_id` | string | Id of this reply |
| `answer` | string | Text shown to the visitor (Markdown, citation markers like `[1]`) |
| `citations` | `[{title, url}]` | Sources, always on `nti.sci.eg` |
| `refused` | bool | `true` when the bot could not answer from the sources |
| `cards` | `Program[]` | Program cards (recommendations) |
| `profile_missing` | string[] | Profile fields the bot still needs for a recommendation |
| `unavailable` | bool | The model could not be reached (not an answer, not a refusal) |
| `ask_feedback` | bool | Widget should show the feedback prompt |
| `complaint` | `ComplaintDraft` \| null | Drafted email: `to`, `subject`, `body`, `program_id`, `source_url` |
| `reply_kind` | `answer` \| `partial` \| `clarify` \| `not_found` \| `chat` \| `off_topic` \| null | Kind of reply |
| `options` | `[{label, value}]` | Buttons for a `clarify` reply; send `value` back as the next message |

```json
{
  "message_id": "4f0c…",
  "answer": "HireReady is open to graduates … [1]",
  "citations": [{"title": "HireReady", "url": "https://www.nti.sci.eg/dey/hireready.html"}],
  "refused": false,
  "cards": [],
  "profile_missing": [],
  "unavailable": false,
  "ask_feedback": false,
  "complaint": null,
  "reply_kind": "answer",
  "options": []
}
```

### Errors

| Status | When |
|---|---|
| `422` | Blank message, invalid `session_id`, or schema validation failure |
| `410` | The session was terminated or expired — start a new `session_id` |
| `502` | A dependency failed (Qdrant, embedding model or LLM); `detail` has the error |

## Session termination

```bash
curl -X DELETE http://localhost:8000/sessions/b7f1c2e4
# {"session_id": "b7f1c2e4", "status": "terminated", "existed": true}
```

## `POST /debug/chat` (DEBUG_UI=1)

Request: `{"message": "...", "lang": "ar" | "en" | null}` (language auto-detected when null).

Response: `response` (a `ChatResponse`), `chunks` (`title`, `url`, `score`, `text`,
`passed_gate`), `raw_reply` (the model's raw text), `latency_ms`, `model`, `min_score`.

## Examples

```bash
curl -s http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-1","message":"What tracks does DEY have?","lang":"en"}'
```

```js
const res = await fetch("http://localhost:8000/chat", {
  method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({session_id, message, lang: "ar"}),
});
const reply = await res.json();
```
