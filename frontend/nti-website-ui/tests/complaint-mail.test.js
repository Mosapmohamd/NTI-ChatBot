"use strict";
// Run: node --test frontend/nti-website-ui/tests/
const test = require("node:test");
const assert = require("node:assert/strict");
const mail = require("../nti-complaint-mail.js");

const BODY = [
  "السلام عليكم فريق HireReady،",
  "أواجه مشكلة: «مش قادر أسجل»",
  "",
  "[الاسم / Name]",
  "[الرقم القومي / National ID]",
  "[رقم التليفون / Phone]",
  "[البرنامج أو التراك / Program or track]: HireReady",
].join("\n");

const DRAFT = {
  to: "D4m@nti.sci.eg",
  subject: "شكوى بخصوص HireReady",
  body: BODY,
  program_id: "hireready",
  source_url: "https://nti.sci.eg/dey/hireready.html",
};

test("fillPlaceholders puts labelled values where the tokens are", () => {
  const out = mail.fillPlaceholders(BODY, { name: "Mosap", nationalId: "29801010101010", phone: "01012345678" });
  assert.match(out, /الاسم \/ Name: Mosap/);
  assert.match(out, /الرقم القومي \/ National ID: 29801010101010/);
  assert.match(out, /رقم التليفون \/ Phone: 01012345678/);
  assert.ok(!out.includes("[الاسم / Name]"));
});

test("fillPlaceholders leaves a token alone when its value is empty or blank", () => {
  const out = mail.fillPlaceholders(BODY, { name: "Mosap", nationalId: "   ", phone: "" });
  assert.match(out, /الاسم \/ Name: Mosap/);
  assert.ok(out.includes("[الرقم القومي / National ID]"));
  assert.ok(out.includes("[رقم التليفون / Phone]"));
});

test("fillPlaceholders never touches the program line", () => {
  const out = mail.fillPlaceholders(BODY, { name: "A", nationalId: "B", phone: "C" });
  assert.ok(out.includes("[البرنامج أو التراك / Program or track]: HireReady"));
});

test("fillPlaceholders keeps '$&' in a value literal", () => {
  const out = mail.fillPlaceholders(BODY, { name: "a$&b", nationalId: "", phone: "" });
  assert.match(out, /Name: a\$&b/);
});

test("mailtoUrl encodes Arabic text and uses CRLF line breaks", () => {
  const url = mail.mailtoUrl({ to: DRAFT.to, subject: DRAFT.subject, body: "سطر 1\nسطر 2" });
  assert.ok(url.startsWith("mailto:D4m@nti.sci.eg?subject="));
  const body = new URLSearchParams(url.split("?")[1]).get("body");
  assert.equal(body, "سطر 1\r\nسطر 2");
  assert.equal(new URLSearchParams(url.split("?")[1]).get("subject"), DRAFT.subject);
});

test("mailtoUrl keeps & # % in the text from splitting the fields", () => {
  const url = mail.mailtoUrl({ to: "a@b.eg", subject: "A&B #1 100%", body: "x=1&cc=evil@x.com" });
  const params = new URLSearchParams(url.split("?")[1]);
  assert.equal(params.get("subject"), "A&B #1 100%");
  assert.equal(params.get("body"), "x=1&cc=evil@x.com");
  assert.equal(params.get("cc"), null);
});

test("mailtoUrl and gmailUrl refuse an address that could add recipients or fields", () => {
  for (const bad of ["a@b.eg,evil@x.com", "a@b.eg?bcc=x@y.com", "a@b.eg;x@y.eg", "<a@b.eg>", "a b@c.eg", "", null, undefined, "no-at-sign"]) {
    assert.equal(mail.mailtoUrl({ to: bad, subject: "s", body: "b" }), null, String(bad));
    assert.equal(mail.gmailUrl({ to: bad, subject: "s", body: "b" }), null, String(bad));
  }
});

test("gmailUrl builds a Gmail compose link with to, subject and body", () => {
  const url = mail.gmailUrl({ to: DRAFT.to, subject: DRAFT.subject, body: "سطر 1\nسطر 2" });
  assert.ok(url.startsWith("https://mail.google.com/mail/?"));
  const params = new URLSearchParams(url.split("?")[1]);
  assert.equal(params.get("view"), "cm");
  assert.equal(params.get("to"), DRAFT.to);
  assert.equal(params.get("su"), DRAFT.subject);
  assert.equal(params.get("body"), "سطر 1\nسطر 2");
});

test("urlFits: a long Arabic body is too long for mailto but a short one fits", () => {
  const short = mail.mailtoUrl({ to: "a@b.eg", subject: "s", body: "مشكلة قصيرة" });
  const long = mail.mailtoUrl({ to: "a@b.eg", subject: "s", body: "مشكلة ".repeat(150) });
  assert.equal(mail.urlFits(short, "mailto"), true);
  assert.equal(mail.urlFits(long, "mailto"), false);
  assert.equal(mail.urlFits(null, "mailto"), false);
});

test("normalizeDraft accepts a backend draft and drops a bad address", () => {
  const ok = mail.normalizeDraft(DRAFT);
  assert.deepEqual(ok, { to: "D4m@nti.sci.eg", subject: DRAFT.subject, body: BODY, sourceUrl: DRAFT.source_url });
  assert.equal(mail.normalizeDraft({ ...DRAFT, to: "not an email" }).to, null);
  assert.equal(mail.normalizeDraft({ ...DRAFT, to: null }).to, null);
});

test("normalizeDraft returns null for anything that is not a draft", () => {
  for (const bad of [null, undefined, "x", 5, [], {}, { subject: "s" }, { body: "b" }, { subject: 1, body: "b" }]) {
    assert.equal(mail.normalizeDraft(bad), null, JSON.stringify(bad));
  }
});
