"use strict";
// Run: node --test frontend/nti-website-ui/tests/   (needs jsdom, else skipped)
// Ensures raw API/internal errors are never shown to visitors in the chat widget.
const test = require("node:test");
const { after } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

let JSDOM = null;
try { ({ JSDOM } = require("jsdom")); } catch {}
const opts = { skip: JSDOM ? false : "jsdom is not installed" };
const widget = fs.readFileSync(path.join(__dirname, "..", "ask-nti-widget.js"), "utf8");

const windows = [];
after(() => windows.forEach(w => w.close()));

function boot(fetchImpl) {
  const dom = new JSDOM("<!doctype html><body></body>", {
    url: "https://nti.sci.eg/",
    runScripts: "outside-only",
    pretendToBeVisual: true,
  });
  const w = dom.window;
  windows.push(w);
  w.NTI_CHAT_CONFIG = { API_BASE_URL: "http://api.test", CHAT_ENDPOINT: "/chat" };
  w.fetch = fetchImpl;
  w.HTMLElement.prototype.scrollIntoView = () => {};
  w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  w.console.error = () => {};
  Object.defineProperty(w.navigator, "mediaDevices", {
    value: { getUserMedia: async () => ({ getTracks: () => [] }) },
  });
  w.MediaRecorder = class {
    start() {}
    stop() {
      this.ondataavailable({ data: new w.Blob(["x"]) });
      this.onstop();
    }
  };
  w.eval(widget);
  return w;
}

const settle = () => new Promise(r => setTimeout(r, 100));

async function ask(w, text) {
  w.document.querySelector("#nti-chat-form input").value = text;
  w.document.getElementById("nti-chat-form").dispatchEvent(
    new w.Event("submit", { bubbles: true, cancelable: true })
  );
  await settle();
  return [...w.document.querySelectorAll(".nti-chat-reply")].at(-1).textContent;
}

test("502 English error shows friendly message without leaking internals", opts, async () => {
  const w = boot(async () => ({
    ok: false,
    status: 502,
    json: async () => ({ detail: "RuntimeError: Ollama offline" }),
  }));
  const reply = await ask(w, "What is HireReady?");
  assert.match(reply, /something went wrong/i);
  assert.doesNotMatch(reply, /Ollama|RuntimeError|FastAPI|CORS|HTTP 502|502/i);
});

test("500 Arabic error shows friendly Arabic message without leaking internals", opts, async () => {
  const w = boot(async () => ({
    ok: false,
    status: 500,
    json: async () => ({ detail: "Internal traceback detail" }),
  }));
  const reply = await ask(w, "ايه هي HireReady؟");
  assert.match(reply, /حدث خطأ مؤقت/);
  assert.doesNotMatch(reply, /traceback|FastAPI|CORS|HTTP 500|500/i);
});

test("503 busy error shows temporary busy copy", opts, async () => {
  const w = boot(async () => ({
    ok: false,
    status: 503,
    json: async () => ({ detail: "Provider overloaded" }),
  }));
  const reply = await ask(w, "Tell me about DEY");
  assert.match(reply, /temporarily busy/i);
  assert.doesNotMatch(reply, /Provider overloaded|FastAPI|CORS|503/i);
});

test("network failure shows friendly error instead of FastAPI/CORS instructions", opts, async () => {
  const w = boot(async () => { throw new Error("Failed to fetch"); });
  const reply = await ask(w, "What are NTI branches?");
  assert.match(reply, /something went wrong/i);
  assert.doesNotMatch(reply, /Failed to fetch|FastAPI|CORS/i);
});

test("malformed response without answer hides technical wording", opts, async () => {
  const w = boot(async () => ({
    ok: true,
    status: 200,
    json: async () => ({ unexpected: true }),
  }));
  const reply = await ask(w, "ايه المقر؟");
  assert.match(reply, /حدث خطأ مؤقت/);
  assert.doesNotMatch(reply, /ChatResponse|FastAPI|answer/i);
});

test("voice 503 error hides Cohere/API details", opts, async () => {
  const w = boot(async () => ({
    ok: false,
    status: 503,
    json: async () => ({ detail: "Cohere HTTP 401: invalid COHERE_API_KEY" }),
  }));
  const mic = w.document.getElementById("nti-chat-mic");
  mic.click();
  await settle();
  mic.click();
  await settle();
  const status = w.document.getElementById("nti-chat-status").textContent;
  assert.match(status, /Could not transcribe audio right now/);
  assert.match(status, /تعذّر تحويل الصوت/);
  assert.doesNotMatch(status, /Voice error|Cohere|401|COHERE_API_KEY/i);
});
