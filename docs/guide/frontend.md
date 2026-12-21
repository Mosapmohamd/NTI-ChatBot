# Frontend & chat widget

`frontend/nti-website-ui/` is a static copy of the NTI website with the "Ask NTI" chat widget.
There is no build step and no framework. The widget is presentation and transport only — it has
no retrieval, prompts, model code or secrets.

## How it is served

- **With the backend** — `backend/app/main.py` serves this folder for any unmatched `GET`
  (paths can be remapped in `nti-routes.json`), so `http://localhost:8000/` shows the site.
- **On its own** — `cd frontend/nti-website-ui && python -m http.server 5500`, then set
  `API_BASE_URL` to the backend and add the frontend origin to the backend's `CORS_ORIGINS`.

## Key files

| File | Role |
|---|---|
| `index.html` | Site home; loads `demo-chatbot.js` (floating widget) and `demo-accessibility.js` |
| `demo-chatbot.js` | Bootstraps the widget on a page |
| `ask-nti-widget.js` + `ask-nti-chat-hd.css` | The floating chat window: sends `/chat`, renders answers, citations, cards, clarify buttons, complaint card; ends the session with `DELETE /sessions/{id}` |
| `chatbot.html` + `nti-chat-client.js` | Full-page chat client |
| `nti-chat-config.js` | `API_BASE_URL`, `CHAT_ENDPOINT`, `REQUEST_TIMEOUT_MS`, `MAX_MESSAGE_LENGTH` |
| `nti-complaint-mail.js` | Turns a `ComplaintDraft` into a `mailto:` the visitor sends |
| `nti-local-links.js`, `nti-popup-links.js`, `nti-routes.json`, `track-codes.json` | Map official NTI links to local pages and track popups |
| `tests/*.test.js` | Complaint card / mail tests (`node --test`) |

## Contract

The widget sends `ChatRequest` and renders `ChatResponse` — see [HTTP API](api.md). When a reply
has `reply_kind: "clarify"`, each `options[i].label` is a button whose `value` is sent back as
the next message.

## Running the widget tests

```bash
node --test frontend/nti-website-ui/tests/*.test.js
```

(The jsdom-based tests skip when `jsdom` is not installed.)
