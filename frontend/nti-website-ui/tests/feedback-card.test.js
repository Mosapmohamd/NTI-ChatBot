"use strict";
// Run: node --test frontend/nti-website-ui/tests/
// The DOM and widget tests need jsdom (see complaint-card.test.js); without it they are skipped.
const test = require("node:test");
const { after } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

let JSDOM = null;
try { ({ JSDOM } = require("jsdom")); } catch {}
const opts = { skip: JSDOM ? false : "jsdom is not installed" };
const fb = require("../nti-feedback.js");
const dir = path.join(__dirname, "..");
const read = f => fs.readFileSync(path.join(dir, f), "utf8");

// --- pure functions ------------------------------------------------------------------------

test("endpointFor joins the API base and /feedback, whatever the trailing slash", () => {
  assert.equal(fb.endpointFor({ API_BASE_URL: "http://localhost:8000" }), "http://localhost:8000/feedback");
  assert.equal(fb.endpointFor({ API_BASE_URL: "http://localhost:8000/" }), "http://localhost:8000/feedback");
  assert.equal(fb.endpointFor({}), "/feedback");
  assert.equal(fb.endpointFor(undefined), "/feedback");
});

test("buildBody: a rating carries stars and the trimmed comment, a skip carries neither", () => {
  assert.deepEqual(fb.buildBody({ sessionId: "s1", stars: 4, comment: "  جميل  ", trigger: "thanks" }),
    { session_id: "s1", outcome: "rated", stars: 4, comment: "جميل", trigger: "thanks" });
  assert.deepEqual(fb.buildBody({ sessionId: "s1", stars: 5, comment: "   ", trigger: "thanks" }),
    { session_id: "s1", outcome: "rated", stars: 5, trigger: "thanks" });
  assert.deepEqual(fb.buildBody({ sessionId: "s1", skipped: true, comment: "ignored", stars: 3, trigger: "thanks" }),
    { session_id: "s1", outcome: "skipped", trigger: "thanks" });
});

test("buildBody caps the comment at the backend's 500 characters", () => {
  const body = fb.buildBody({ sessionId: "s1", stars: 2, comment: "ا".repeat(900), trigger: "thanks" });
  assert.equal(body.comment.length, 500);
});

// --- the card ------------------------------------------------------------------------------

function setup({ status = 200, lang = "ar" } = {}) {
  const dom = new JSDOM("<!doctype html><body><div id='host'></div></body>", { url: "https://nti.sci.eg/" });
  const doc = dom.window.document;
  const posts = [];
  let done = 0;
  const fetchFn = async (url, init) => {
    posts.push({ url, body: JSON.parse(init.body) });
    return { ok: status >= 200 && status < 300, status };
  };
  const card = fb.buildCard(doc, { sessionId: "s1", endpoint: "http://api.test/feedback", fetch: fetchFn, lang, onDone: () => { done++; } });
  doc.getElementById("host").append(card);
  const q = sel => card.querySelector(sel);
  const flush = () => new Promise(r => setTimeout(r, 0));
  return { dom, doc, card, posts, q, flush, done: () => done };
}

test("the card shows five star buttons, a skip button, and no submit until a star is picked", opts, () => {
  const { q, card } = setup();
  assert.equal(card.querySelectorAll("[data-star]").length, 5);
  assert.ok(q("[data-role=skip]"));
  assert.equal(q("[data-role=submit]").disabled, true);
  assert.equal(q("[data-role=comment]").hidden, true);
});

test("picking a star enables sending, reveals the comment box and marks the stars", opts, () => {
  const { q, card } = setup();
  q("[data-star='4']").click();
  assert.equal(q("[data-role=submit]").disabled, false);
  assert.equal(q("[data-role=comment]").hidden, false);
  const pressed = [...card.querySelectorAll("[data-star]")].map(b => b.getAttribute("aria-pressed"));
  assert.deepEqual(pressed, ["true", "true", "true", "true", "false"]);
});

test("sending posts the rating once, then replaces the card body with a thank-you", opts, async () => {
  const { q, posts, flush, card, done } = setup();
  q("[data-star='5']").click();
  q("[data-role=comment]").value = "ممتاز";
  q("[data-role=submit]").click();
  q("[data-role=submit]").click(); // a double click must not post twice
  await flush();
  assert.equal(posts.length, 1);
  assert.deepEqual(posts[0].body, { session_id: "s1", outcome: "rated", stars: 5, comment: "ممتاز", trigger: "thanks" });
  assert.equal(posts[0].url, "http://api.test/feedback");
  assert.ok(q("[data-role=thanks]"));
  assert.equal(card.querySelectorAll("[data-star]").length, 0);
  assert.equal(done(), 1);
});

test("skipping posts a skip with no stars", opts, async () => {
  const { q, posts, flush } = setup();
  q("[data-role=skip]").click();
  await flush();
  assert.deepEqual(posts[0].body, { session_id: "s1", outcome: "skipped", trigger: "thanks" });
  assert.ok(q("[data-role=thanks]"));
});

test("a 409 (the chat already has its feedback) is treated as done", opts, async () => {
  const { q, flush } = setup({ status: 409 });
  q("[data-star='3']").click();
  q("[data-role=submit]").click();
  await flush();
  assert.ok(q("[data-role=thanks]"));
});

test("a failed post keeps the card, says so, and lets the visitor try again", opts, async () => {
  const { q, flush, card, done } = setup({ status: 503 });
  q("[data-star='2']").click();
  q("[data-role=submit]").click();
  await flush();
  assert.equal(q("[data-role=thanks]"), null);
  assert.equal(q("[data-role=error]").hidden, false);
  assert.equal(q("[data-role=submit]").disabled, false);
  assert.equal(card.querySelectorAll("[data-star]").length, 5);
  assert.equal(done(), 0);
});

test("English text is used when the reply is English", opts, () => {
  const { card } = setup({ lang: "en" });
  assert.match(card.textContent, /Rate this chat/i);
});

test("the style is injected once, however many cards are built", opts, () => {
  const { doc, card } = setup();
  fb.buildCard(doc, { sessionId: "s2", endpoint: "/feedback", fetch: async () => ({ ok: true }) });
  assert.equal(doc.querySelectorAll("style[data-nti-feedback]").length, 1);
  assert.ok(card);
});

// --- the widget hook -----------------------------------------------------------------------

// The idle timer is real (five minutes in the browser): close every window so node can exit.
const windows = [];
after(() => windows.forEach(w => w.close()));
async function boot(reply, { withHelper = true, config = {} } = {}) {
  const dom = new JSDOM("<!doctype html><body></body>", { url: "https://nti.sci.eg/", runScripts: "outside-only", pretendToBeVisual: true });
  const w = dom.window;
  windows.push(w);
  const calls = [];
  w.NTI_CHAT_CONFIG = { API_BASE_URL: "http://api.test", CHAT_ENDPOINT: "/chat", ...config };
  w.fetch = async (url, init) => {
    calls.push({ url, method: (init && init.method) || "GET", body: init && init.body ? JSON.parse(init.body) : null });
    return { ok: true, status: 200, json: async () => reply };
  };
  w.HTMLElement.prototype.scrollIntoView = () => {};
  w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  if (withHelper) w.eval(read("nti-feedback.js"));
  w.eval(read("ask-nti-widget.js"));
  const input = w.document.querySelector("#nti-chat-form input");
  input.value = "شكرا";
  w.document.getElementById("nti-chat-form").dispatchEvent(new w.Event("submit", { bubbles: true, cancelable: true }));
  for (let i = 0; i < 50; i++) {
    await new Promise(r => setTimeout(r, 10));
    if (w.document.querySelector(".nti-chat-reply") && !w.document.querySelector(".nti-chat-typing")) break;
  }
  await new Promise(r => setTimeout(r, 20));
  return { w, calls };
}
const reply = askFeedback => ({ message_id: "m1", answer: "العفو!", citations: [], refused: false, cards: [], ask_feedback: askFeedback });

test("a reply with ask_feedback shows the rating card under the answer", opts, async () => {
  const { w } = await boot(reply(true));
  assert.ok(w.document.querySelector(".nti-feedback-card"));
  assert.match(w.document.querySelector(".nti-chat-reply").textContent, /العفو/);
});

test("a reply without ask_feedback shows no rating card", opts, async () => {
  const { w } = await boot(reply(false));
  assert.equal(w.document.querySelector(".nti-feedback-card"), null);
});

test("the rating is posted to /feedback with the widget's own session id", opts, async () => {
  const { w, calls } = await boot(reply(true));
  w.document.querySelector("[data-star='5']").click();
  w.document.querySelector("[data-role=submit]").click();
  await new Promise(r => setTimeout(r, 20));
  const chat = calls.find(c => c.url.endsWith("/chat"));
  const post = calls.find(c => c.url === "http://api.test/feedback");
  assert.ok(post, "a post to /feedback was made");
  assert.equal(post.body.session_id, chat.body.session_id);
  assert.equal(post.body.stars, 5);
});

test("without the helper file the widget still works and shows no card", opts, async () => {
  const { w } = await boot(reply(true), { withHelper: false });
  assert.equal(w.document.querySelector(".nti-feedback-card"), null);
  assert.match(w.document.querySelector(".nti-chat-reply").textContent, /العفو/);
});

test("demo-chatbot.js loads the feedback helper before the widget", () => {
  const loader = read("demo-chatbot.js");
  assert.match(loader, /nti-feedback\.js/);
  assert.ok(loader.indexOf("nti-feedback.js") < loader.indexOf("mount)"));
});

// --- new chat and idle -----------------------------------------------------------------------

const wait = ms => new Promise(r => setTimeout(r, ms));
const fast = { FEEDBACK_IDLE_MS: 80, FEEDBACK_RESET_DELAY_MS: 5 };
const turnsShown = w => w.document.querySelectorAll(".nti-chat-user-message").length;
const feedbackPosts = calls => calls.filter(c => c.url === "http://api.test/feedback");

test("new chat after an answer shows the rating card first and keeps the conversation", opts, async () => {
  const { w } = await boot(reply(false), { config: fast });
  w.document.getElementById("nti-chat-reset").click();
  await wait(10);
  assert.ok(w.document.querySelector(".nti-feedback-card"), "the card appears");
  assert.equal(turnsShown(w), 1, "the conversation is still there");
});

test("rating from the new-chat card is sent as new_chat, then the chat resets", opts, async () => {
  const { w, calls } = await boot(reply(false), { config: fast });
  w.document.getElementById("nti-chat-reset").click();
  await wait(10);
  w.document.querySelector("[data-star='4']").click();
  w.document.querySelector("[data-role=submit]").click();
  await wait(60);
  assert.equal(feedbackPosts(calls)[0].body.trigger, "new_chat");
  assert.equal(turnsShown(w), 0, "the new chat is empty");
  assert.equal(w.document.querySelector(".nti-feedback-card"), null);
});

test("skipping the new-chat card also starts the new chat", opts, async () => {
  const { w, calls } = await boot(reply(false), { config: fast });
  w.document.getElementById("nti-chat-reset").click();
  await wait(10);
  w.document.querySelector("[data-role=skip]").click();
  await wait(60);
  assert.equal(feedbackPosts(calls)[0].body.outcome, "skipped");
  assert.equal(turnsShown(w), 0);
});

test("a second click on new chat while the card is open starts the new chat anyway", opts, async () => {
  const { w } = await boot(reply(false), { config: fast });
  const reset = w.document.getElementById("nti-chat-reset");
  reset.click();
  await wait(10);
  reset.click();
  await wait(10);
  assert.equal(turnsShown(w), 0);
});

test("new chat on an empty conversation resets at once, with no card", opts, async () => {
  const { w } = await boot(reply(false), { config: fast });
  const reset = w.document.getElementById("nti-chat-reset");
  reset.click(); await wait(10); reset.click(); await wait(10);
  reset.click(); await wait(10);
  assert.equal(w.document.querySelector(".nti-feedback-card"), null);
});

test("new chat after the chat was already rated resets at once", opts, async () => {
  const { w } = await boot(reply(true), { config: fast });
  w.document.querySelector("[data-role=skip]").click();
  await wait(30);
  w.document.getElementById("nti-chat-reset").click();
  await wait(30);
  assert.equal(turnsShown(w), 0);
  assert.equal(w.document.querySelector(".nti-feedback-card"), null);
});

test("without the helper file, new chat resets at once", opts, async () => {
  const { w } = await boot(reply(false), { withHelper: false, config: fast });
  w.document.getElementById("nti-chat-reset").click();
  await wait(10);
  assert.equal(turnsShown(w), 0);
});

test("after the idle time the card appears without clearing the chat, sent as idle", opts, async () => {
  const { w, calls } = await boot(reply(false), { config: fast });
  assert.equal(w.document.querySelector(".nti-feedback-card"), null);
  await wait(150);
  assert.ok(w.document.querySelector(".nti-feedback-card"));
  assert.equal(turnsShown(w), 1);
  w.document.querySelector("[data-star='3']").click();
  w.document.querySelector("[data-role=submit]").click();
  await wait(30);
  assert.equal(feedbackPosts(calls)[0].body.trigger, "idle");
  assert.equal(turnsShown(w), 1, "idle never clears the chat");
});

test("the idle card is not added again once the chat has been rated", opts, async () => {
  const { w } = await boot(reply(true), { config: fast });
  w.document.querySelector("[data-role=skip]").click();
  await wait(200);
  assert.equal(w.document.querySelectorAll(".nti-feedback-card").length, 1);
});

test("the idle time is five minutes by default", () => {
  assert.match(read("ask-nti-widget.js"), /FEEDBACK_IDLE_MS\) \|\| 300000/);
});
