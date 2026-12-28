/* Feedback card for the Ask NTI widget: a 1-5 star rating, an optional comment, or a skip.
 *
 * The backend asks for it (ChatResponse.ask_feedback, after a thanks). The card posts one rating
 * per chat to POST /feedback and thanks the visitor. It styles itself (one <style> per page), so
 * it needs no change to the widget's CSS file, and the widget works without this file.
 *
 * Pure functions first (tested with `node --test`), then the card builder, which takes the
 * document as an argument so it can be tested without a browser.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.ntiFeedback = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const MAX_COMMENT = 500; // the backend's limit (FeedbackRequest.comment)
  const TEXT = {
    ar: {
      prompt: "قيّم المحادثة", star: n => `${n} من 5`, comment: "تحب تضيف تعليق؟ (اختياري)",
      send: "إرسال", skip: "تخطي", thanks: "شكراً على تقييمك!", error: "تعذّر الإرسال. حاول تاني.",
    },
    en: {
      prompt: "Rate this chat", star: n => `${n} of 5`, comment: "Want to add a comment? (optional)",
      send: "Send", skip: "Skip", thanks: "Thanks for your feedback!", error: "Could not send. Please try again.",
    },
  };
  const STYLE = [
    ".nti-feedback-card{margin-top:.75rem;padding:.75rem;border:1px solid #d6dbe3;border-radius:10px;background:#f8fafc;font-size:.9rem}",
    ".nti-feedback-card p{margin:0 0 .5rem}",
    ".nti-feedback-stars{display:flex;gap:.25rem;margin-bottom:.5rem}",
    ".nti-feedback-stars button{border:0;background:none;font-size:1.5rem;line-height:1;cursor:pointer;color:#b6bdc9;padding:0 .1rem}",
    ".nti-feedback-stars button[aria-pressed=true]{color:#f5a623}",
    ".nti-feedback-card textarea{width:100%;box-sizing:border-box;min-height:3.5rem;margin-bottom:.5rem;font:inherit}",
    ".nti-feedback-actions{display:flex;gap:.5rem}",
    ".nti-feedback-actions button{padding:.35rem .9rem;border-radius:6px;border:1px solid #c3cad6;background:#fff;cursor:pointer;font:inherit}",
    ".nti-feedback-actions button[disabled]{opacity:.5;cursor:default}",
    ".nti-feedback-card [data-role=error]{color:#b42318}",
  ].join("");

  function endpointFor(config) {
    const base = typeof config?.API_BASE_URL === "string" ? config.API_BASE_URL.replace(/\/+$/, "") : "";
    return `${base}/feedback`;
  }

  // The JSON FeedbackRequest the backend expects: a skip has no stars and no comment.
  function buildBody({ sessionId, stars, comment, skipped, trigger }) {
    if (skipped) return { session_id: sessionId, outcome: "skipped", trigger };
    const body = { session_id: sessionId, outcome: "rated", stars };
    const text = typeof comment === "string" ? comment.trim().slice(0, MAX_COMMENT) : "";
    if (text) body.comment = text;
    body.trigger = trigger;
    return body;
  }

  function el(doc, tag, attrs = {}, ...children) {
    const node = doc.createElement(tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (key === "text") node.textContent = value;
      else if (key === "data") for (const [k, v] of Object.entries(value)) node.dataset[k] = v;
      else if (key === "hidden" || key === "disabled") node[key] = Boolean(value);
      else node.setAttribute(key, value);
    }
    node.append(...children);
    return node;
  }

  function injectStyle(doc) {
    if (doc.querySelector("style[data-nti-feedback]")) return;
    const style = el(doc, "style", { "data-nti-feedback": "" });
    style.textContent = STYLE;
    (doc.head || doc.documentElement).append(style);
  }

  function buildCard(doc, { sessionId, endpoint, lang = "ar", trigger = "thanks", fetch: fetchFn, onDone } = {}) {
    injectStyle(doc);
    const t = TEXT[lang === "en" ? "en" : "ar"];
    const post = fetchFn || (doc.defaultView && doc.defaultView.fetch.bind(doc.defaultView));
    let stars = 0;
    let sending = false;

    const card = el(doc, "section", { class: "nti-feedback-card", dir: "auto" });
    const starRow = el(doc, "div", { class: "nti-feedback-stars", role: "group", "aria-label": t.prompt });
    const starButtons = [1, 2, 3, 4, 5].map(n => el(doc, "button", {
      type: "button", "data-star": String(n), "aria-label": t.star(n), "aria-pressed": "false", text: "★",
    }));
    starRow.append(...starButtons);
    const comment = el(doc, "textarea", { "data-role": "comment", maxlength: String(MAX_COMMENT), placeholder: t.comment, hidden: true });
    const error = el(doc, "p", { "data-role": "error", role: "alert", text: t.error, hidden: true });
    const submit = el(doc, "button", { type: "button", "data-role": "submit", text: t.send, disabled: true });
    const skip = el(doc, "button", { type: "button", "data-role": "skip", text: t.skip });
    card.append(
      el(doc, "p", { text: t.prompt }), starRow, comment, error,
      el(doc, "div", { class: "nti-feedback-actions" }, submit, skip),
    );

    function setStars(n) {
      stars = n;
      starButtons.forEach((button, i) => button.setAttribute("aria-pressed", i < n ? "true" : "false"));
      comment.hidden = false;
      submit.disabled = sending;
    }
    starButtons.forEach((button, i) => button.addEventListener("click", () => { if (!sending) setStars(i + 1); }));

    async function send(skipped) {
      if (sending || (!skipped && !stars)) return;
      sending = true;
      submit.disabled = skip.disabled = true;
      error.hidden = true;
      let ok = false;
      try {
        const res = await post(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildBody({ sessionId, stars, comment: comment.value, skipped, trigger })),
        });
        ok = Boolean(res && (res.ok || res.status === 409)); // 409: the chat already has its feedback
      } catch { ok = false; }
      if (!ok) {
        sending = false;
        error.hidden = false;
        skip.disabled = false;
        submit.disabled = !stars;
        return;
      }
      card.replaceChildren(el(doc, "p", { "data-role": "thanks", text: t.thanks }));
      if (typeof onDone === "function") onDone();
    }
    submit.addEventListener("click", () => send(false));
    skip.addEventListener("click", () => send(true));
    return card;
  }

  return { endpointFor, buildBody, buildCard };
});
