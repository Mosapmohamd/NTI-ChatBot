/* Frontend integration settings. No model, prompt, retrieval, or RAG logic lives here. */
const defaultApiBase =
  typeof location !== "undefined" &&
  location.protocol &&
  (location.protocol === "https:" ||
    (location.protocol === "http:" &&
      (location.port === "8000" ||
        (location.hostname !== "localhost" && location.hostname !== "127.0.0.1"))))
    ? location.origin
    : "http://localhost:8000";

window.NTI_CHAT_CONFIG = Object.assign({
  API_BASE_URL: defaultApiBase,
  CHAT_ENDPOINT: "/chat",
  REQUEST_TIMEOUT_MS: 180000,
  MAX_MESSAGE_LENGTH: 2000
}, window.NTI_CHAT_CONFIG || {});
