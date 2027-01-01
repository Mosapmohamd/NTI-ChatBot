"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

class MiniElement {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attributes = new Map();
    this.className = "";
    this.textContent = "";
    this.dir = "";
    this.hidden = false;
    this.type = "";
    this.onclick = null;
  }
  setAttribute(k, v) { this.attributes.set(k, String(v)); }
  getAttribute(k) { return this.attributes.has(k) ? this.attributes.get(k) : null; }
  append(...nodes) { for (const n of nodes) this.children.push(n); }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  querySelectorAll(selector) {
    const out = [];
    const cls = selector.startsWith(".") ? selector.slice(1) : null;
    const walk = node => {
      for (const ch of node.children || []) {
        if (cls && String(ch.className || "").split(/\s+/).includes(cls)) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  click() { if (typeof this.onclick === "function") this.onclick(); }
}

function loadWidgetHelper() {
  const byId = new Map();
  const makeShell = () => {
    const ids = [
      "nti-chat-preview", "nti-chat-reopen", "nti-chat-form", "nti-chat-stop",
      "nti-chat-mic", "nti-chat-history", "nti-chat-status", "nti-chat-sources",
      "nti-chat-close", "nti-chat-reset",
    ];
    for (const id of ids) {
      const el = new MiniElement("div");
      el.remove = () => {};
      el.focus = () => {};
      el.classList = { toggle() {}, add() {}, remove() {} };
      el.addEventListener = () => {};
      el.querySelector = () => {
        const inp = new MiniElement("input");
        inp.value = "";
        inp.addEventListener = () => {};
        inp.focus = () => {};
        return inp;
      };
      byId.set(id, el);
    }
  };
  makeShell();

  const document = {
    head: { append() {} },
    body: { insertAdjacentHTML() {}, append() {} },
    getElementById: id => byId.get(id) || null,
    querySelector: () => null,
    createElement: tag => new MiniElement(tag),
    createTextNode: txt => ({ nodeType: 3, textContent: String(txt) }),
  };

  const sandbox = {
    window: null,
    document,
    URL,
    URLSearchParams,
    location: { origin: "http://127.0.0.1:8000", search: "", pathname: "/", hash: "" },
    sessionStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    navigator: { language: "ar-EG" },
    matchMedia: () => ({ matches: false }),
    setTimeout,
    clearTimeout,
    console,
  };
  sandbox.window = sandbox;
  sandbox.window.addEventListener = () => {};

  const widgetPath = path.resolve(__dirname, "..", "ask-nti-widget.js");
  vm.runInNewContext(fs.readFileSync(widgetPath, "utf8"), sandbox, { filename: "ask-nti-widget.js" });
  return { iq: sandbox.window.__NTI_WIDGET_IQ__, document };
}

const { iq, document } = loadWidgetHelper();
assert(iq && typeof iq.renderInterviewQuestionBank === "function", "__NTI_WIDGET_IQ__ must be exported");

let passed = 0;
function test(name, fn) {
  fn();
  passed += 1;
  console.log("PASS:", name);
}

test("1. Multiple questions render as separate cards with compact header and badges", () => {
  const payload = {
    initiative_id: "hireready",
    initiative_name_en: "Digital Egypt Youth (DEY) – HireReady",
    initiative_name_ar: "هاير ريدي",
    track_id: "hireready-agentic-ai-developer",
    track_name: "Agentic AI Developer",
    total_questions: 2,
    category_filter: "Technical",
    difficulty_filter: "Intermediate",
    disclaimer: "These are AI-generated practice questions.",
    questions: [
      { id: 1, number: 1, question: "What is an AI Agent?", expected_answer: "An autonomous LLM loop.", category: "Fundamentals", difficulty: "Beginner" },
      { id: 2, number: 2, question: "How do tool calls work?", expected_answer: "Structured JSON schemas.", category: "Technical", difficulty: "Intermediate" },
    ],
  };
  const container = document.createElement("div");
  assert.strictEqual(iq.renderInterviewQuestionBank(container, payload), true);
  assert(container.querySelector(".nti-iq-header"), "Header must exist");
  assert.strictEqual(container.querySelector(".nti-iq-title").textContent, "Agentic AI Developer");
  assert.strictEqual(container.querySelectorAll(".nti-iq-pill--filter").length, 2);

  const cards = container.querySelectorAll(".nti-iq-card");
  assert.strictEqual(cards.length, 2);
  assert(cards[0].querySelector(".nti-iq-diff--beginner"), "Beginner badge expected");
  assert(cards[1].querySelector(".nti-iq-diff--intermediate"), "Intermediate badge expected");
  assert.strictEqual(cards[0].querySelector(".nti-iq-cat").textContent, "Fundamentals");
  assert.strictEqual(cards[1].querySelector(".nti-iq-cat").textContent, "Technical");
});

test("2. Expected answers start collapsed and expand/collapse independently per card", () => {
  const payload = {
    initiative_id: "hireready",
    initiative_name_en: "HireReady",
    initiative_name_ar: "هاير ريدي",
    track_id: "t1",
    track_name: "Agentic AI Developer",
    total_questions: 2,
    disclaimer: "AI practice",
    questions: [
      { id: 1, number: 1, question: "Q1?", expected_answer: "A1", category: "Fundamentals", difficulty: "Beginner" },
      { id: 2, number: 2, question: "Q2?", expected_answer: "A2", category: "Practical", difficulty: "Advanced" },
    ],
  };
  const container = document.createElement("div");
  iq.renderInterviewQuestionBank(container, payload);
  const cards = container.querySelectorAll(".nti-iq-card");
  const btn1 = cards[0].querySelector(".nti-iq-toggle");
  const ans1 = cards[0].querySelector(".nti-iq-answer");
  const btn2 = cards[1].querySelector(".nti-iq-toggle");
  const ans2 = cards[1].querySelector(".nti-iq-answer");

  assert.strictEqual(ans1.hidden, true);
  assert.strictEqual(ans2.hidden, true);
  assert.strictEqual(btn1.getAttribute("aria-expanded"), "false");

  // Expand card 1 -> card 2 must stay collapsed!
  btn1.click();
  assert.strictEqual(ans1.hidden, false);
  assert.strictEqual(btn1.getAttribute("aria-expanded"), "true");
  assert.strictEqual(ans2.hidden, true);
  assert.strictEqual(btn2.getAttribute("aria-expanded"), "false");

  // Collapse card 1 again
  btn1.click();
  assert.strictEqual(ans1.hidden, true);
  assert.strictEqual(btn1.getAttribute("aria-expanded"), "false");
});

test("3. Empty results are handled gracefully", () => {
  const payload = {
    initiative_id: "hireready",
    initiative_name_en: "HireReady",
    initiative_name_ar: "هاير ريدي",
    track_id: "t1",
    track_name: "Agentic AI Developer",
    total_questions: 0,
    disclaimer: "هذه أسئلة تدريبية.",
    questions: [],
  };
  const container = document.createElement("div");
  iq.renderInterviewQuestionBank(container, payload);
  assert.strictEqual(container.querySelectorAll(".nti-iq-card").length, 0);
  assert(container.querySelector(".nti-iq-empty"), "Empty state notice must render");
});

test("4. Arabic RTL and English LTR content render with proper direction", () => {
  const payload = {
    initiative_id: "hireready",
    initiative_name_en: "HireReady",
    initiative_name_ar: "هاير ريدي",
    track_id: "t1",
    track_name: "Agentic AI Developer",
    total_questions: 2,
    disclaimer: "هذه أسئلة تدريبية مُعدّة بالذكاء الاصطناعي.",
    questions: [
      { id: 1, number: 1, question: "ما هو الذكاء الاصطناعي الوكيلي؟", expected_answer: "نظام يعتمد على وكلاء.", category: "Fundamentals", difficulty: "Beginner" },
      { id: 2, number: 2, question: "What is RAG?", expected_answer: "Retrieval-Augmented Generation.", category: "Technical", difficulty: "Intermediate" },
    ],
  };
  const container = document.createElement("div");
  iq.renderInterviewQuestionBank(container, payload);
  assert.strictEqual(container.querySelector(".nti-iq-wrap").dir, "rtl");
  const cards = container.querySelectorAll(".nti-iq-card");
  assert.strictEqual(cards[0].dir, "rtl");
  assert.strictEqual(cards[1].dir, "ltr");
});

test("5. Widget renders continuation follow-up prompt in a separate message bubble after the cards", () => {
  const widgetSrc = fs.readFileSync(path.resolve(__dirname, "..", "ask-nti-widget.js"), "utf8");
  const idxHistory = widgetSrc.indexOf("history.append(question, reply);");
  const idxBubble = widgetSrc.indexOf("followupReply.className = 'nti-chat-reply nti-iq-followup-bubble'");
  const idxAppend = widgetSrc.indexOf("history.append(followupReply);");
  assert(idxHistory !== -1 && idxBubble > idxHistory && idxAppend > idxBubble,
    "Follow-up continuation message must render in its own separate reply bubble appended after the cards bubble");
});

test("6. Widget maps optional chatResult.followup safely and renders it after sources and cards", () => {
  const widgetSrc = fs.readFileSync(path.resolve(__dirname, "..", "ask-nti-widget.js"), "utf8");
  assert(widgetSrc.includes("typeof chatResult.followup === 'string' && chatResult.followup.trim()"),
    "Widget must safely normalize optional followup string and default to null when absent");
  const idxSources = widgetSrc.indexOf("nti-chat-source-links");
  const idxCards = widgetSrc.indexOf("nti-chat-program-cards");
  const idxFollowup = widgetSrc.indexOf("const followupText = renderedInterviewCards ? turn.answer : turn.followup;");
  assert(idxSources !== -1 && idxCards !== -1 && idxFollowup > idxSources && idxFollowup > idxCards,
    "Optional followup must render strictly after sources and program cards");
});

console.log(`\nALL ${passed} FRONTEND INTERVIEW QUESTION CARD TESTS PASSED!`);
