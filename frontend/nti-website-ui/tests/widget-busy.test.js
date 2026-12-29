"use strict";
// Run: node --test frontend/nti-website-ui/tests/   (needs jsdom, else skipped)
// The widget's words when the language model is busy (503).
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

async function ask(text) {
  const dom = new JSDOM("<!doctype html><body></body>", { url: "https://nti.sci.eg/", runScripts: "outside-only", pretendToBeVisual: true });
  const w = dom.window;
  windows.push(w);
  w.NTI_CHAT_CONFIG = { API_BASE_URL: "http://api.test", CHAT_ENDPOINT: "/chat" };
  w.fetch = async () => ({
    ok: false,
    status: 503,
    headers: { get: () => "10" },
    json: async () => ({ detail: "The assistant is busy, please try again in a moment" }),
  });
  w.HTMLElement.prototype.scrollIntoView = () => {};
  w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  w.eval(widget);
  w.document.querySelector("#nti-chat-form input").value = text;
  w.document.getElementById("nti-chat-form").dispatchEvent(new w.Event("submit", { bubbles: true, cancelable: true }));
  await new Promise(r => setTimeout(r, 100));
  return [...w.document.querySelectorAll(".nti-chat-reply")].at(-1).textContent;
}

test("a busy assistant says so in English, without the technical wrapper", opts, async () => {
  const reply = await ask("What is HireReady?");
  assert.match(reply, /The assistant is busy, please try again in a moment/);
  assert.doesNotMatch(reply, /FastAPI|CORS|503/);
});

test("a busy assistant says so in Arabic to an Arabic question", opts, async () => {
  const reply = await ask("ايه هي HireReady؟");
  assert.match(reply, /المساعد مشغول/);
  assert.doesNotMatch(reply, /busy|FastAPI|CORS/);
});
