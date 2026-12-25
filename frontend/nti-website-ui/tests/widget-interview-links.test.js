"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

// Minimal DOM shim so ask-nti-widget.js runs in Node.js without external dependencies.
class MiniClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromString(str) {
    this._set = new Set(String(str || "").split(/\s+/).filter(Boolean));
  }
  add(...cls) {
    for (const c of cls) if (c) this._set.add(c);
  }
  remove(...cls) {
    for (const c of cls) this._set.delete(c);
  }
  toggle(c, force) {
    const on = force === undefined ? !this._set.has(c) : Boolean(force);
    if (on) this._set.add(c);
    else this._set.delete(c);
    return on;
  }
  contains(c) {
    return this._set.has(c);
  }
  toString() {
    return [...this._set].join(" ");
  }
}

class MiniElement {
  constructor(tagName) {
    this.tagName = tagName.toUpperCase();
    this.attributes = {};
    this.children = [];
    this.parentNode = null;
    this.textContent = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.dir = "";
    this.href = "";
    this.target = "";
    this.rel = "";
    this.title = "";
    this.type = "";
    this.id = "";
    this.dataset = {};
    this.style = {};
    this._listeners = {};
    this.classList = new MiniClassList(this);
  }
  set className(val) {
    this.classList._syncFromString(val);
    this.attributes.class = this.classList.toString();
  }
  get className() {
    return this.classList.toString();
  }
  get childElementCount() {
    return this.children.filter(c => c instanceof MiniElement).length;
  }
  setAttribute(name, val) {
    const str = String(val);
    this.attributes[name] = str;
    if (name === "class") this.classList._syncFromString(str);
    if (name === "id") this.id = str;
    if (name === "href") this.href = str;
    if (name === "dir") this.dir = str;
  }
  getAttribute(name) {
    if (name === "href" && this.href) return this.href;
    if (name === "dir" && this.dir) return this.dir;
    return Object.prototype.hasOwnProperty.call(this.attributes, name) ? this.attributes[name] : null;
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n == null) continue;
      if (typeof n === "string") {
        this.children.push({ nodeType: 3, textContent: n });
      } else {
        n.parentNode = this;
        this.children.push(n);
      }
    }
  }
  appendChild(n) {
    this.append(n);
    return n;
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }
  remove() {
    if (this.parentNode) {
      this.parentNode.children = this.parentNode.children.filter(c => c !== this);
    }
  }
  addEventListener(type, fn) {
    (this._listeners[type] = this._listeners[type] || []).push(fn);
  }
  dispatchClick() {
    const evt = { stopPropagation() {}, preventDefault() {}, target: this };
    for (const fn of this._listeners.click || []) fn(evt);
  }
  focus() {}
  querySelector(sel) {
    return this.querySelectorAll(sel)[0] || null;
  }
  querySelectorAll(sel) {
    const out = [];
    const match = el => {
      if (!(el instanceof MiniElement)) return false;
      if (sel.startsWith(".")) return el.classList.contains(sel.slice(1));
      if (sel.startsWith("#")) return el.id === sel.slice(1);
      if (sel === "[type=submit]") return el.type === "submit";
      return el.tagName === sel.toUpperCase();
    };
    const walk = node => {
      for (const ch of node.children || []) {
        if (ch instanceof MiniElement) {
          if (match(ch)) out.push(ch);
          walk(ch);
        }
      }
    };
    walk(this);
    return out;
  }
}

function loadWidgetHelpers() {
  const elementsById = new Map();
  const makeTracked = (tag, id) => {
    const el = new MiniElement(tag);
    el.id = id;
    elementsById.set(id, el);
    return el;
  };
  const preview = makeTracked("aside", "nti-chat-preview");
  const chatBody = new MiniElement("div");
  chatBody.className = "chat-body";
  preview.append(chatBody);
  makeTracked("button", "nti-chat-reopen");
  makeTracked("button", "nti-chat-close");
  makeTracked("button", "nti-chat-reset");
  const form = makeTracked("form", "nti-chat-form");
  const input = new MiniElement("input");
  const submit = new MiniElement("button");
  submit.type = "submit";
  form.append(input, submit);
  makeTracked("button", "nti-chat-stop");
  makeTracked("button", "nti-chat-mic");
  makeTracked("div", "nti-chat-history");
  makeTracked("p", "nti-chat-status");
  makeTracked("ul", "nti-chat-sources");

  const document = {
    head: new MiniElement("head"),
    body: {
      insertAdjacentHTML() {},
      append() {},
    },
    getElementById(id) {
      return elementsById.get(id) || null;
    },
    querySelector() {
      return null;
    },
    createElement(tag) {
      return new MiniElement(tag);
    },
    createElementNS(_ns, tag) {
      return new MiniElement(tag);
    },
    createTextNode(txt) {
      return { nodeType: 3, textContent: String(txt) };
    },
  };

  const storage = new Map();
  const sandbox = {
    window: null,
    document,
    URL,
    URLSearchParams,
    location: { origin: "http://127.0.0.1:8000", search: "", pathname: "/", hash: "" },
    sessionStorage: {
      getItem: k => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
      removeItem: k => storage.delete(k),
    },
    navigator: { language: "ar-EG" },
    matchMedia: () => ({ matches: false }),
    setTimeout,
    clearTimeout,
    console,
  };
  sandbox.window = sandbox;
  sandbox.window.addEventListener = () => {};

  const widgetPath = path.resolve(__dirname, "..", "ask-nti-widget.js");
  const code = fs.readFileSync(widgetPath, "utf8");
  vm.runInNewContext(code, sandbox, { filename: "ask-nti-widget.js" });
  return { helpers: sandbox.window.__NTI_WIDGET_INTERVIEW__, document };
}

const { helpers, document } = loadWidgetHelpers();
assert(helpers, "__NTI_WIDGET_INTERVIEW__ helpers must be exported");

let passed = 0;
function runTest(name, fn) {
  fn();
  passed += 1;
  console.log("PASS:", name);
}

runTest("1. Arabic user query with English questions preserves RTL header and LTR question direction", () => {
  const answer = [
    "**Common Track-Specific Interview Questions / أسئلة شائعة مرتبطة بالتراك** (NTI HireReady — AI):",
    "_These are common preparation questions for the track, not evidence that NTI interviewers actually asked them / أسئلة شائعة للاستعداد وليست دليلاً على طرحها في NTI._",
    "1. [How do you keep up with AI and machine learning advancements?](https://verticalinstitute.com/ai-interview-questions) [↗](https://verticalinstitute.com/ai-interview-questions)",
    "   Source / المصدر: verticalinstitute.com · Page Verified / تم التحقق من الصفحة",
  ].join("\n");

  const parsed = helpers.parseInterviewResponse(answer, [
    { title: "Vertical Institute", url: "https://verticalinstitute.com/ai-interview-questions" },
  ]);
  assert(parsed, "Should detect Interview Search response");
  assert.strictEqual(parsed.sections.length, 1);
  assert.strictEqual(parsed.sections[0].kind, "common");

  const container = document.createElement("div");
  helpers.renderInterviewResponse(container, parsed, "عايز أسئلة مقابلة HireReady تراك AI");

  assert.strictEqual(container.dir, "rtl");
  const title = container.querySelector(".nti-iv-title");
  assert.strictEqual(title.dir, "rtl");
  assert.strictEqual(title.textContent, "أسئلة شائعة مرتبطة بالتراك");

  const qText = container.querySelector(".nti-iv-q-text");
  assert.strictEqual(qText.dir, "ltr");
  assert.strictEqual(qText.textContent, "How do you keep up with AI and machine learning advancements?");
});

runTest("2. English user query with English questions renders LTR layout", () => {
  const answer = [
    "**Common Track-Specific Interview Questions** (NTI HireReady — Data Science):",
    "_These are common preparation questions for the track, not evidence that NTI interviewers actually asked them._",
    "1. [Explain bias-variance tradeoff in supervised learning?](https://www.linkedin.com/pulse/ds-questions) [↗](https://www.linkedin.com/pulse/ds-questions)",
    "   Source: LinkedIn · Page Verified",
  ].join("\n");

  const parsed = helpers.parseInterviewResponse(answer, []);
  const container = document.createElement("div");
  helpers.renderInterviewResponse(container, parsed, "Give me Data Science interview questions for HireReady");

  assert.strictEqual(container.dir, "ltr");
  assert.strictEqual(container.querySelector(".nti-iv-title").dir, "ltr");
  assert.strictEqual(container.querySelector(".nti-iv-q-text").dir, "ltr");
});

runTest("3 & 7 & 8. Single source renders clickable chip AND clickable external-link arrow opening in new tab", () => {
  const url = "https://verticalinstitute.com/ai-interview-questions";
  const answer = [
    "**أسئلة شائعة مرتبطة بالتراك** (NTI HireReady — AI):",
    "1. [What is overfitting and how do you prevent it?](https://verticalinstitute.com/ai-interview-questions) [↗](https://verticalinstitute.com/ai-interview-questions)",
    "   المصدر: verticalinstitute.com · تم التحقق من الصفحة",
  ].join("\n");

  const parsed = helpers.parseInterviewResponse(answer, [{ title: "Vertical Institute", url }]);
  const container = document.createElement("div");
  helpers.renderInterviewResponse(container, parsed, "أسئلة AI");

  const arrow = container.querySelector(".nti-iv-arrow");
  assert(arrow && arrow.tagName === "A", "Arrow must be a real <a> link");
  assert.strictEqual(arrow.href, url);
  assert.strictEqual(arrow.target, "_blank");
  assert.strictEqual(arrow.rel, "noopener noreferrer");

  const chip = container.querySelector(".nti-iv-chip");
  assert(chip && chip.tagName === "A", "Source chip must be a real <a> link");
  assert.strictEqual(chip.href, url);
  assert.strictEqual(chip.target, "_blank");
  assert.strictEqual(chip.rel, "noopener noreferrer");
  assert.strictEqual(chip.querySelector(".nti-iv-chip-label").textContent, "Vertical Institute");
  assert.strictEqual(container.querySelector(".nti-iv-chip-more"), null, "Single source should not show +N");
});

runTest("4 & 9. Multiple sources show first chip + clickable +N toggle revealing remaining chips", () => {
  const answer = [
    "**Actual Interview Questions — Exact Track** (NTI HireReady — AI):",
    "1. [Explain backpropagation in neural networks?](https://www.linkedin.com/posts/nti-ai-1) [↗](https://www.linkedin.com/posts/nti-ai-1)",
    "   Source: [LinkedIn](https://www.linkedin.com/posts/nti-ai-1), [Reddit](https://www.reddit.com/r/Egypt/comments/123), [Medium](https://medium.com/nti-ai-prep) · Page Verified",
  ].join("\n");

  const parsed = helpers.parseInterviewResponse(answer, [
    { title: "LinkedIn", url: "https://www.linkedin.com/posts/nti-ai-1" },
    { title: "Reddit", url: "https://www.reddit.com/r/Egypt/comments/123" },
    { title: "Medium", url: "https://medium.com/nti-ai-prep" },
  ]);
  const container = document.createElement("div");
  helpers.renderInterviewResponse(container, parsed, "HireReady AI interview questions");

  const card = container.querySelector(".nti-iv-card");
  const moreBtn = card.querySelector(".nti-iv-chip-more");
  const drawer = card.querySelector(".nti-iv-chip-drawer");
  assert(moreBtn, "+N button must exist for multi-source question");
  assert.strictEqual(moreBtn.textContent, "+2");
  assert.strictEqual(drawer.hidden, true);
  assert.strictEqual(moreBtn.getAttribute("aria-expanded"), "false");

  // Click +2 -> expands drawer with Reddit & Medium chips
  moreBtn.dispatchClick();
  assert.strictEqual(drawer.hidden, false);
  assert.strictEqual(moreBtn.getAttribute("aria-expanded"), "true");
  const extraChips = drawer.querySelectorAll(".nti-iv-chip");
  assert.strictEqual(extraChips.length, 2);
  assert.strictEqual(extraChips[0].href, "https://www.reddit.com/r/Egypt/comments/123");
  assert.strictEqual(extraChips[1].href, "https://medium.com/nti-ai-prep");

  // Response-level multi-source footer also exposes +2
  const footer = container.querySelector(".nti-iv-sources-footer");
  assert(footer, "Response-level multi-source footer should render when > 1 unique citations exist");
  assert.strictEqual(footer.querySelector(".nti-iv-chip-more").textContent, "+2");
});

runTest("5. Question with no source URL renders NO decorative arrow and no broken link", () => {
  const answer = [
    "**أسئلة من تجارب مقابلات فعلية — نفس التراك** (NTI HireReady — AI):",
    "1. Tell me about a machine learning project you built.",
    "   المصدر: غير متوفر · مقتطف فقط",
  ].join("\n");

  const parsed = helpers.parseInterviewResponse(answer, []);
  const container = document.createElement("div");
  helpers.renderInterviewResponse(container, parsed, "أسئلة AI");

  assert.strictEqual(container.querySelector(".nti-iv-arrow"), null, "No arrow when URL is absent");
  const staticChip = container.querySelector(".nti-iv-chip-static");
  assert(staticChip && staticChip.tagName === "SPAN", "Static label without broken href");
});

runTest("6. Long multi-line question preserves exact wording and structure", () => {
  const longQ =
    "Walk me through an end-to-end production RAG architecture including chunking strategy, hybrid dense/BM25 retrieval, cross-encoder reranking, grounding validation, and latency tradeoffs when serving Arabic and English queries at scale?";
  const answer = [
    "**Common Track-Specific Interview Questions** (NTI HireReady — AI):",
    `1. [${longQ}](https://futurense.com/ai-rag-questions) [↗](https://futurense.com/ai-rag-questions)`,
    "   Source: futurense.com · Page Verified",
  ].join("\n");

  const parsed = helpers.parseInterviewResponse(answer, []);
  const container = document.createElement("div");
  helpers.renderInterviewResponse(container, parsed, "HireReady AI");

  assert.strictEqual(container.querySelector(".nti-iv-q-text").textContent, longQ);
  assert.strictEqual(container.querySelector(".nti-iv-arrow").href, "https://futurense.com/ai-rag-questions");
});

runTest("10. Non-interview responses are untouched and unsafe URLs are rejected", () => {
  assert.strictEqual(
    helpers.parseInterviewResponse("شروط التقديم في HireReady هي أن تكون خريجاً مصرياً.", []),
    null
  );
  assert.strictEqual(helpers.safeExternalUrl("javascript:alert(1)"), null);
  assert.strictEqual(helpers.safeExternalUrl("http://127.0.0.1:9000/secret"), null);
  assert.strictEqual(helpers.safeExternalUrl("https://user:pass@example.com/a"), null);
  const safe = helpers.safeExternalUrl("https://verticalinstitute.com/ai");
  assert(safe && safe.isExternal === true && safe.url.href === "https://verticalinstitute.com/ai");
});

runTest("11. Track names with nested parentheses like Natural Language Processing (NLP) parse and render as cards", () => {
  const answer = [
    "**Common Track-Specific Interview Questions** (NTI Creativa — Natural Language Processing (NLP)):",
    "_These are common preparation questions for the track, not evidence that NTI interviewers actually asked them._",
    "1. [What does a NLP Engineer do?](https://www.finalroundai.com/blog/nlp-engineer-interview-questions) [↗](https://www.finalroundai.com/blog/nlp-engineer-interview-questions)",
    "   Source: finalroundai.com · Page Verified",
  ].join("\n");

  const parsed = helpers.parseInterviewResponse(answer, [
    { title: "Final Round AI", url: "https://www.finalroundai.com/blog/nlp-engineer-interview-questions" },
  ]);
  assert(parsed, "Should detect interview response with nested parentheses in track name");
  assert.strictEqual(parsed.sections.length, 1);
  assert.strictEqual(parsed.sections[0].targetLabel, "NTI Creativa — Natural Language Processing (NLP)");
  assert.strictEqual(parsed.sections[0].items.length, 1);

  const container = document.createElement("div");
  helpers.renderInterviewResponse(container, parsed, "Creativa");
  assert(container.querySelector(".nti-iv-card"), "Should render question card");
  assert.strictEqual(
    container.querySelector(".nti-iv-arrow").href,
    "https://www.finalroundai.com/blog/nlp-engineer-interview-questions"
  );
  assert(container.querySelector(".nti-iv-chip"), "Should render clickable source chip");
});

console.log(`\nALL ${passed} FRONTEND INTERVIEW UI TESTS PASSED!`);
