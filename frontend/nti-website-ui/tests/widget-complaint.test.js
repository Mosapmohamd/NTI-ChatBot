"use strict";
// Loads the real widget in jsdom with a fake /chat reply. Needs jsdom (see complaint-card.test.js).
const test = require("node:test");
const { after } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

let JSDOM = null;
try { ({ JSDOM } = require("jsdom")); } catch {}
const opts = { skip: JSDOM ? false : "jsdom is not installed" };
const dir = path.join(__dirname, "..");
const read = f => fs.readFileSync(path.join(dir, f), "utf8");

const DRAFT = {
  to: "D4m@nti.sci.eg", subject: "شكوى HireReady",
  body: "مشكلة في التسجيل\n\n[الاسم / Name]\n[الرقم القومي / National ID]\n[رقم التليفون / Phone]",
  program_id: "hireready", source_url: "https://nti.sci.eg/contact_us.html",
};

const windows = [];
after(() => windows.forEach(w => w.close()));
async function boot(reply, { withHelper = true } = {}) {
  const dom = new JSDOM("<!doctype html><body></body>", { url: "https://nti.sci.eg/", runScripts: "outside-only", pretendToBeVisual: true });
  const w = dom.window;
  windows.push(w); // the widget's idle timer is real: closed in after() so node can exit
  const calls = [];
  w.NTI_CHAT_CONFIG = { API_BASE_URL: "http://api.test", CHAT_ENDPOINT: "/chat" };
  w.fetch = async (url, init) => {
    calls.push({ url, body: JSON.parse(init.body) });
    return { ok: true, json: async () => reply };
  };
  w.HTMLElement.prototype.scrollIntoView = () => {};
  w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  if (withHelper) w.eval(read("nti-complaint-mail.js"));
  w.eval(read("ask-nti-widget.js"));
  await say(w, "عندي شكوى");
  return { w, calls, say: text => say(w, text) };
}
async function say(w, text) {
  const before = w.document.querySelectorAll(".nti-chat-reply").length;
  w.document.querySelector("#nti-chat-form input").value = text;
  w.document.getElementById("nti-chat-form").dispatchEvent(new w.Event("submit", { bubbles: true, cancelable: true }));
  for (let i = 0; i < 50; i++) {
    await new Promise(r => setTimeout(r, 10));
    const replies = w.document.querySelectorAll(".nti-chat-reply");
    if (replies.length > before && !w.document.querySelector(".nti-chat-typing")) break;
  }
  await new Promise(r => setTimeout(r, 20));
}
const reply = complaint => ({ message_id: "m1", answer: "جهزتلك الإيميل", citations: [], refused: false, cards: [], complaint });

test("a /chat reply with a complaint shows the card under the answer", opts, async () => {
  const { w } = await boot(reply(DRAFT));
  const card = w.document.querySelector(".nti-chat-complaint-card");
  assert.ok(card, "card rendered");
  assert.match(w.document.querySelector(".nti-chat-reply").textContent, /جهزتلك الإيميل/);
  assert.equal(card.querySelector("[data-field=to]").value, "D4m@nti.sci.eg");
});

test("what the visitor types in the card is not saved with the conversation", opts, async () => {
  const { w, say } = await boot(reply(DRAFT));
  const id = w.document.querySelector("[data-field=nationalId]");
  id.value = "29801010101010";
  id.dispatchEvent(new w.Event("input", { bubbles: true }));
  w.document.querySelector("[data-field=name]").value = "Mosap";
  w.document.querySelector("[data-field=name]").dispatchEvent(new w.Event("input", { bubbles: true }));
  // A second turn saves the session and re-renders every card.
  await say("تاني");
  assert.equal(w.document.querySelector("[data-field=nationalId]").value, "29801010101010", "typed value survives the re-render");
  const stored = JSON.stringify(Object.fromEntries(Object.entries(w.sessionStorage)));
  assert.ok(!stored.includes("29801010101010"));
  assert.ok(!stored.includes("Mosap"));
  assert.ok(stored.includes("D4m@nti.sci.eg"), "the scrubbed draft itself is saved so the card survives a reload");
});

test("the typed details are not in the request the widget sends", opts, async () => {
  const { calls } = await boot(reply(DRAFT));
  assert.equal(calls.length, 1);
  assert.deepEqual(Object.keys(calls[0].body).sort(), ["lang", "message", "session_id"]);
});

test("a reply without a complaint has no card", opts, async () => {
  const { w } = await boot({ message_id: "m", answer: "أهلا", citations: [], refused: false, cards: [] });
  assert.equal(w.document.querySelector(".nti-chat-complaint-card"), null);
});

test("a malformed complaint is ignored and the answer still shows", opts, async () => {
  const { w } = await boot(reply({ subject: 5 }));
  assert.equal(w.document.querySelector(".nti-chat-complaint-card"), null);
  assert.match(w.document.querySelector(".nti-chat-reply").textContent, /جهزتلك الإيميل/);
});

test("the widget still works when the helper script did not load", opts, async () => {
  const { w } = await boot(reply(DRAFT), { withHelper: false });
  assert.equal(w.document.querySelector(".nti-chat-complaint-card"), null);
  assert.match(w.document.querySelector(".nti-chat-reply").textContent, /جهزتلك الإيميل/);
});
