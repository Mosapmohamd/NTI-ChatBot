/* Frontend integration settings. No model, prompt, retrieval, or RAG logic lives here. */
window.NTI_CHAT_CONFIG = Object.assign({
  // The backend serves this site, so the API is the page's own origin. A page opened as a file has none.
  API_BASE_URL: window.location.protocol.startsWith("http") ? window.location.origin : "http://localhost:8000",
  CHAT_ENDPOINT: "/chat",
  REQUEST_TIMEOUT_MS: 60000,
  MAX_MESSAGE_LENGTH: 2000
}, window.NTI_CHAT_CONFIG || {});
