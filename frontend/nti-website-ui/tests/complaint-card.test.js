"use strict";
// DOM tests for the complaint card. They need jsdom, which the repo does not install:
//   cd /tmp && npm i jsdom && NODE_PATH=/tmp/node_modules node --test frontend/nti-website-ui/tests/
// Without jsdom they are skipped (the pure-function tests in complaint-mail.test.js still run).
const test = require("node:test");
const assert = require("node:assert/strict");

let JSDOM = null;
try { ({ JSDOM } = require("jsdom")); } catch {}
const mail = require("../nti-complaint-mail.js");
const opts = { skip: JSDOM ? false : "jsdom is not installed" };

const BODY = "مشكلة في التسجيل\n\n[الاسم / Name]\n[الرقم القومي / National ID]\n[رقم التليفون / Phone]\n[البرنامج أو التراك / Program or track]: HireReady";
const DRAFT = { to: "D4m@nti.sci.eg", subject: "شكوى HireReady", body: BODY, program_id: "hireready", source_url: "https://nti.sci.eg/contact_us.html" };

function setup(draft = DRAFT, extra = {}) {
  const dom = new JSDOM("<!doctype html><body><div id='host'></div></body>", { url: "https://nti.sci.eg/" });
  const doc = dom.window.document;
  const copied = [];
  const safeUrl = v => { try { const u = new URL(v); return ["http:", "https:"].includes(u.protocol) ? u : null; } catch { return null; } };
  const state = extra.state || {};
  const card = mail.buildCard(doc, mail.normalizeDraft(draft), { safeUrl, copy: t => { copied.push(t); return Promise.resolve(); }, state });
  doc.getElementById("host").append(card);
  const type = (el, value) => { el.value = value; el.dispatchEvent(new dom.window.Event("input", { bubbles: true })); };
  const q = sel => card.querySelector(sel);
  return { dom, doc, card, copied, state, type, q };
}
const param = (href, key) => new URLSearchParams(href.split("?")[1]).get(key);

test("card shows a read-only To, editable subject and body, three personal fields and the buttons", opts, () => {
  const { q } = setup();
  assert.equal(q("[data-field=to]").value, "D4m@nti.sci.eg");
  assert.equal(q("[data-field=to]").readOnly, true);
  assert.equal(q("[data-field=subject]").value, DRAFT.subject);
  assert.equal(q("[data-field=body]").value, BODY);
  for (const f of ["name", "nationalId", "phone"]) assert.ok(q(`[data-field=${f}]`), f);
  assert.ok(q("a[data-action=mailto]").href.startsWith("mailto:D4m@nti.sci.eg?"));
  assert.ok(q("a[data-action=gmail]").href.startsWith("https://mail.google.com/mail/?"));
  assert.equal(q("a[data-action=gmail]").target, "_blank");
  assert.match(q("a[data-action=gmail]").rel, /noopener/);
  assert.ok(q("button[data-action=copy]"));
});

test("typing a name fills its placeholder in both links", opts, () => {
  const { q, type } = setup();
  type(q("[data-field=name]"), "Mosap");
  assert.match(param(q("a[data-action=mailto]").getAttribute("href"), "body"), /الاسم \/ Name: Mosap/);
  assert.match(param(q("a[data-action=gmail]").getAttribute("href"), "body"), /الاسم \/ Name: Mosap/);
});

test("editing the subject and the body changes the links", opts, () => {
  const { q, type } = setup();
  type(q("[data-field=subject]"), "موضوع جديد");
  type(q("[data-field=body]"), "نص جديد\n[الاسم / Name]");
  type(q("[data-field=name]"), "Aya");
  const href = q("a[data-action=mailto]").getAttribute("href");
  assert.equal(param(href, "subject"), "موضوع جديد");
  assert.equal(param(href, "body"), "نص جديد\r\nالاسم / Name: Aya");
});

test("copy sends the subject and the filled body to the clipboard hook", opts, () => {
  const { q, type, copied } = setup();
  type(q("[data-field=nationalId]"), "29801010101010");
  q("button[data-action=copy]").click();
  assert.equal(copied.length, 1);
  assert.match(copied[0], /شكوى HireReady/);
  assert.match(copied[0], /National ID: 29801010101010/);
});

test("without an address there are no send buttons, only copy and the Contact Us link", opts, () => {
  const { q } = setup({ ...DRAFT, to: null });
  assert.equal(q("a[data-action=mailto]"), null);
  assert.equal(q("a[data-action=gmail]"), null);
  assert.ok(q("button[data-action=copy]"));
  assert.equal(q("a[data-action=contact]").href, "https://nti.sci.eg/contact_us.html");
  assert.equal(q("[data-field=to]"), null);
});

test("a link that is not http(s) is not rendered", opts, () => {
  const { q } = setup({ ...DRAFT, to: null, source_url: "javascript:alert(1)" });
  assert.equal(q("a[data-action=contact]"), null);
});

test("a body too long for mailto hides that button but keeps Gmail and copy", opts, () => {
  const { q } = setup({ ...DRAFT, body: "مشكلة ".repeat(150) });
  assert.equal(q("a[data-action=mailto]").hidden, true);
  assert.equal(q("a[data-action=gmail]").hidden, false);
  assert.ok(q("[data-role=too-long]") && !q("[data-role=too-long]").hidden);
});

test("typing makes a long message fit again", opts, () => {
  const { q, type } = setup({ ...DRAFT, body: "مشكلة ".repeat(150) });
  type(q("[data-field=body]"), "قصير");
  assert.equal(q("a[data-action=mailto]").hidden, false);
  assert.ok(q("[data-role=too-long]").hidden);
});

test("personal details stay in memory: no storage, no network", opts, () => {
  const { dom, q, type, state } = setup();
  let fetched = 0;
  dom.window.fetch = () => { fetched++; return Promise.reject(new Error("no")); };
  type(q("[data-field=name]"), "Mosap");
  type(q("[data-field=nationalId]"), "29801010101010");
  type(q("[data-field=phone]"), "01012345678");
  q("button[data-action=copy]").click();
  assert.equal(fetched, 0);
  assert.equal(dom.window.sessionStorage.length, 0);
  assert.equal(dom.window.localStorage.length, 0);
  assert.equal(state.nationalId, "29801010101010");
});

test("rebuilding the card with the same state keeps what the visitor typed", opts, () => {
  const first = setup();
  first.type(first.q("[data-field=name]"), "Mosap");
  first.type(first.q("[data-field=subject]"), "موضوعي");
  const again = setup(DRAFT, { state: first.state });
  assert.equal(again.q("[data-field=name]").value, "Mosap");
  assert.equal(again.q("[data-field=subject]").value, "موضوعي");
  assert.match(param(again.q("a[data-action=mailto]").getAttribute("href"), "body"), /Name: Mosap/);
});

test("the card says the visitor sends it and that details stay in the browser", opts, () => {
  const { card } = setup();
  assert.match(card.textContent, /إيميلك/);
  assert.match(card.textContent, /المتصفح/);
});
