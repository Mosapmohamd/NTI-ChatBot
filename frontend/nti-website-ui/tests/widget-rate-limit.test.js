"use strict";
// Run: node --test frontend/nti-website-ui/tests/   (needs jsdom, else skipped)
// The widget's words when the backend answers 429.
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

function boot(retryAfter) {
  const dom = new JSDOM("<!doctype html><body></body>", { url: "https://nti.sci.eg/", runScripts: "outside-only", pretendToBeVisual: true });
  const w = dom.window;
  windows.push(w);
  w.NTI_CHAT_CONFIG = { API_BASE_URL: "http://api.test", CHAT_ENDPOINT: "/chat" };
  w.fetch = async () => ({
    ok: false,
    status: 429,
    headers: { get: name => (name.toLowerCase() === "retry-after" ? retryAfter : null) },
    json: async () => ({ detail: "Too many requests. Try again in 40 seconds." }),
  });
  w.HTMLElement.prototype.scrollIntoView = () => {};
  w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  // Enough of the recording API for the microphone button to upload something.
  Object.defineProperty(w.navigator, "mediaDevices", { value: { getUserMedia: async () => ({ getTracks: () => [] }) } });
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
  w.document.getElementById("nti-chat-form").dispatchEvent(new w.Event("submit", { bubbles: true, cancelable: true }));
  await settle();
  return [...w.document.querySelectorAll(".nti-chat-reply")].at(-1).textContent;
}

test("a limited Arabic question gets a friendly Arabic message with the wait", opts, async () => {
  const reply = await ask(boot("40"), "ايه هي HireReady؟");
  assert.match(reply, /رسائل كتير.*40/);
  assert.doesNotMatch(reply, /Too many requests|FastAPI|CORS|429/);
});

test("a limited English question gets an English message", opts, async () => {
  const reply = await ask(boot("40"), "What is HireReady?");
  assert.match(reply, /too many messages.*40 seconds/i);
  assert.doesNotMatch(reply, /FastAPI|CORS|429/);
});

test("a long wait, such as a daily cap, is not counted out in seconds", opts, async () => {
  const reply = await ask(boot("50000"), "What is HireReady?");
  assert.match(reply, /try again later/i);
  assert.doesNotMatch(reply, /50000/);
});

test("a limited voice message gets a friendly message", opts, async () => {
  const w = boot("40");
  const mic = w.document.getElementById("nti-chat-mic");
  mic.click();
  await settle();
  mic.click();
  await settle();
  const status = w.document.getElementById("nti-chat-status").textContent;
  assert.match(status, /40 seconds/);
  assert.match(status, /رسايل صوتية كتير/);
  assert.doesNotMatch(status, /Too many requests|Voice error|429/);
});
