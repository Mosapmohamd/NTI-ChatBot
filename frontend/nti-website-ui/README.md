# NTI Website — Frontend Only

Static NTI website frontend for local team integration.

## Run locally

Run the backend (see the root README) and open http://127.0.0.1:8000/. The backend serves this
folder and the chat API from the same port, so everyone on the team sees the same site and the
same chat. Do not serve this folder separately.

## Chatbot frontend integration

The floating Ask NTI launcher and chat window are included on pages that load `demo-chatbot.js`. The widget is presentation + transport only: it contains no retrieval, RAG pipeline, prompts, model code, or provider SDK.

### API contract (from the team repository)

- Method: `POST`
- Path: `/chat`
- Default base URL: the page's own origin
- Request body:
  ```json
  {"session_id":"<stable-session-id>","message":"Your question","lang":"ar"}
  ```
- Response fields consumed:
  ```json
  {
    "message_id": "message-id",
    "answer": "Assistant answer",
    "citations": [{"title":"Source title","url":"https://www.nti.sci.eg/page"}],
    "refused": false,
    "cards": [],
    "profile_missing": []
  }
  ```

The request and response fields match `backend/app/contract.py` (`ChatRequest` / `ChatResponse`) in `Mosapmohamd/NTI-ChatBot`.

### Configure the API

Edit `nti-chat-config.js`:

```js
window.NTI_CHAT_CONFIG = {
  API_BASE_URL: "https://api.example.org", // only when the API is on another origin
  CHAT_ENDPOINT: "/chat",
  REQUEST_TIMEOUT_MS: 60000
};
```

By default the widget calls the origin that served the page (`http://localhost:8000` for a page
opened as a file), so nothing changes between environments. To use another backend, set
`window.NTI_CHAT_CONFIG.API_BASE_URL` before the widget loads. Do not put secrets in this public frontend config.

### Backend integration status

The current backend mounts `POST /chat` from `backend/app/chat/api.py` and returns the `ChatResponse` object directly (not nested under a `response` property). The widget sends `session_id`, `message`, and `lang`, then renders `answer`, `citations`, `cards`, `profile_missing`, and clarification `options`.

When frontend and API use different origins (for example, a Cloudflare Pages frontend calling a separately hosted FastAPI service), set `API_BASE_URL` to the deployed backend origin and configure the backend's `CORS_ORIGINS` environment variable to include the exact frontend origin.

## Included behavior

- Floating launcher and responsive chat window
- Session ID persistence for the browser tab
- Arabic/English language hint in the request
- Loading, timeout, network/API error states
- New conversation / reset
- Safe rendering of answer text, citations, and program cards
- Browser speech input when supported

No backend code is copied into this repository.
