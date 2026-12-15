/* Frontend integration settings. No model, prompt, retrieval, or RAG logic lives here. */
window.NTI_CHAT_CONFIG = Object.assign({
  API_BASE_URL: "http://localhost:8000",
  CHAT_ENDPOINT: "/debug/chat",
  REQUEST_TIMEOUT_MS: 60000,
  MAX_MESSAGE_LENGTH: 2000
}, window.NTI_CHAT_CONFIG || {});
