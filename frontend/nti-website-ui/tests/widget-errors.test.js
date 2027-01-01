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

function boot(fetchImpl, { url = "https://nti.sci.eg/", debug } = {}) {
  const dom = new JSDOM("<!doctype html><body></body>", {
    url,
    runScripts: "outside-only",
    pretendToBeVisual: true,
  });
  const w = dom.window;
  windows.push(w);
  w.NTI_CHAT_CONFIG = { API_BASE_URL: "http://api.test", CHAT_ENDPOINT: "/chat", ...(debug === undefined ? {} : { DEBUG: debug }) };
  w.fetch = fetchImpl;
  w.HTMLElement.prototype.scrollIntoView = () => {};
  w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  w.consoleCalls = [];
  for (const level of ["error", "warn", "log", "info", "debug"]) {
    w.console[level] = (...args) => w.consoleCalls.push([level, ...args]);
  }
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

test("410 after the automatic retry shows the backend's expiry text and a new-chat button", opts, async () => {
  const bodies = [];
  const w = boot(async (_url, init) => {
    bodies.push(JSON.parse(init.body));
    return {
      ok: false,
      status: 410,
      json: async () => ({ detail: "This chat session has expired. Please start a new conversation." }),
    };
  });
  const reply = await ask(w, "What is HireReady?");
  assert.equal(bodies.length, 2, "the widget still retries once with a fresh session");
  assert.match(reply, /session has expired/i);
  assert.doesNotMatch(reply, /something went wrong/i);
  const button = w.document.querySelector(".nti-chat-reply .nti-chat-new-chat");
  assert.ok(button, "a new-chat button is offered");
  assert.equal(button.textContent, "Start a new chat");
  button.click();
  await settle();
  assert.equal(w.document.querySelectorAll(".nti-chat-reply").length, 0, "the chat is cleared");
});

test("410 without a detail falls back to fixed Arabic expiry copy", opts, async () => {
  const w = boot(async () => ({ ok: false, status: 410, json: async () => ({}) }));
  const reply = await ask(w, "ايه هي HireReady؟");
  assert.match(reply, /انتهت صلاحية هذه المحادثة/);
  assert.equal(w.document.querySelector(".nti-chat-new-chat").textContent, "ابدأ محادثة جديدة");
});

async function recordOnce(w) {
  const mic = w.document.getElementById("nti-chat-mic");
  mic.click();
  await settle();
  mic.click();
  await settle();
  return w.document.getElementById("nti-chat-status").textContent;
}

test("voice 422 shows the backend's diagnostic text (silent recording)", opts, async () => {
  const detail = "التسجيل شبه صامت. تأكد من الميكروفون وحاول مرة أخرى. / The recording is almost silent. Check the microphone and try again.";
  const w = boot(async () => ({
    ok: false,
    status: 422,
    json: async () => ({ detail }),
  }));
  const status = await recordOnce(w);
  assert.equal(status, detail);
});

test("voice 422 without a detail shows a generic record-again message", opts, async () => {
  const w = boot(async () => ({ ok: false, status: 422, json: async () => ({}) }));
  const status = await recordOnce(w);
  assert.match(status, /Could not read the recording/);
  assert.doesNotMatch(status, /Could not transcribe audio right now/);
});

test("on the live site a failed chat or voice request writes nothing to the console", opts, async () => {
  const w = boot(async () => { throw new Error("Failed to fetch http://10.0.0.5:8000/chat"); });
  await ask(w, "What is HireReady?");
  await recordOnce(w);
  assert.deepEqual(w.consoleCalls, []);
});

test("developers still get the technical log on localhost or with DEBUG", opts, async () => {
  const local = boot(async () => { throw new Error("Failed to fetch"); }, { url: "http://localhost:8000/" });
  await ask(local, "What is HireReady?");
  assert.ok(local.consoleCalls.some(([level, label]) => level === "error" && /Chat request failed/.test(label)));

  const flagged = boot(async () => { throw new Error("Failed to fetch"); }, { debug: true });
  await ask(flagged, "What is HireReady?");
  assert.ok(flagged.consoleCalls.length > 0);
});

test("422 chat error shows a friendly message without leaking details to UI or console", opts, async () => {
  const en = boot(async () => ({
    ok: false,
    status: 422,
    json: async () => ({ detail: "loc: body.message, type: string_too_long" }),
  }));
  const enReply = await ask(en, "What is HireReady?");
  assert.equal(enReply, "Please check your message and try again.");
  assert.doesNotMatch(enReply, /loc|string_too_long|422/i);
  assert.deepEqual(en.consoleCalls, []);

  const ar = boot(async () => ({
    ok: false,
    status: 422,
    json: async () => ({ detail: "validation error detail" }),
  }));
  const arReply = await ask(ar, "ايه هي HireReady؟");
  assert.equal(arReply, "يرجى التحقق من رسالتك والمحاولة مرة أخرى.");
  assert.deepEqual(ar.consoleCalls, []);
});
