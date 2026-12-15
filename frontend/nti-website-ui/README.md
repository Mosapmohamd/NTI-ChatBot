# NTI Website — Frontend Only

Static NTI website frontend for local team integration.

## Run locally

```powershell
python -m http.server 5500
```

Open http://localhost:5500.

## Chatbot frontend integration

The floating Ask NTI launcher and chat window are included on pages that load `demo-chatbot.js`. The widget is presentation + transport only: it contains no retrieval, RAG pipeline, prompts, model code, or provider SDK.

### API contract (from the team repository)

- Method: `POST`
- Path: `/chat`
- Default base URL: `http://localhost:8000`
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
  API_BASE_URL: "http://localhost:8000",
  CHAT_ENDPOINT: "/chat",
  REQUEST_TIMEOUT_MS: 60000
};
```

For another environment, change only `API_BASE_URL`. Do not put secrets in this public frontend config.

### Backend integration status

At the time this frontend adapter was prepared, the team repository defines the Pydantic chat contract but `backend/app/main.py` exposes `/health` and an optional internal `/debug/chat`; it does **not yet expose the final `POST /chat` endpoint**. The widget is therefore ready against the agreed contract, but real answers will remain unavailable until the team mounts that endpoint.

When frontend and API use different origins, the FastAPI app must configure CORS to allow the frontend origin (for local use: `http://localhost:5500`).

## Included behavior

- Floating launcher and responsive chat window
- Session ID persistence for the browser tab
- Arabic/English language hint in the request
- Loading, timeout, network/API error states
- New conversation / reset
- Safe rendering of answer text, citations, and program cards
- Browser speech input when supported

No backend code is copied into this repository.
