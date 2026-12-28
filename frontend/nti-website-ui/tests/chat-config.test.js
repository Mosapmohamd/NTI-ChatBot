"use strict";
// Run: node --test frontend/nti-website-ui/tests/
// nti-chat-config.js decides where the widget sends its requests.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "nti-chat-config.js"), "utf8");

function load(url, preset) {
  const { protocol, origin } = new URL(url);
  const window = { location: { protocol, origin } };
  if (preset) window.NTI_CHAT_CONFIG = preset;
  vm.runInNewContext(source, { window });
  return window.NTI_CHAT_CONFIG;
}

test("a deployed page calls the API on its own origin, not localhost", () => {
  assert.equal(load("https://13-48-1-2.sslip.io/").API_BASE_URL, "https://13-48-1-2.sslip.io");
});

test("the local backend keeps working whatever host and port it is opened on", () => {
  assert.equal(load("http://127.0.0.1:8000/").API_BASE_URL, "http://127.0.0.1:8000");
  assert.equal(load("http://localhost:8000/about_nti.html").API_BASE_URL, "http://localhost:8000");
});

test("a page opened as a file falls back to the local backend", () => {
  assert.equal(load("file:///C:/site/index.html").API_BASE_URL, "http://localhost:8000");
});

test("a host page can still point the widget at another backend", () => {
  const cfg = load("https://www.nti.sci.eg/", { API_BASE_URL: "https://api.example.org" });
  assert.equal(cfg.API_BASE_URL, "https://api.example.org");
  assert.equal(cfg.CHAT_ENDPOINT, "/chat");
});
