/* Complaint email helpers for the Ask NTI widget.
 *
 * The chatbot never sends anything. The backend returns a draft (to, subject, body); the visitor
 * adds their own details here, in the browser, and sends it from their own mail account. Nothing
 * typed into the card is stored or posted anywhere: it only goes into the mailto:/Gmail link.
 *
 * Pure functions first (tested with `node --test`), then the card builder, which takes the
 * document as an argument so it can be tested without a browser.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.ntiComplaintMail = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // The tokens the backend appends to every draft (backend/app/chat/copy.py).
  const TOKENS = {
    name: "[الاسم / Name]",
    nationalId: "[الرقم القومي / National ID]",
    phone: "[رقم التليفون / Phone]",
  };
  const LABELS = {
    name: "الاسم / Name",
    nationalId: "الرقم القومي / National ID",
    phone: "رقم التليفون / Phone",
  };
  // Typical limits: Outlook and Windows shell reject long mailto links; Gmail's address bar is more generous.
  const MAX_URL = { mailto: 1900, gmail: 7500 };
  // One plain address. Anything that could add a recipient or a header field is refused.
  const ADDRESS = /^[^\s@,;:<>()?&=#%"'\\]+@[^\s@,;:<>()?&=#%"'\\]+\.[^\s@,;:<>()?&=#%"'\\]+$/;

  function cleanAddress(value) {
    return typeof value === "string" && ADDRESS.test(value.trim()) ? value.trim() : null;
  }

  function fillPlaceholders(body, values) {
    let out = String(body);
    for (const key of Object.keys(TOKENS)) {
      const value = typeof values?.[key] === "string" ? values[key].trim() : "";
      if (!value) continue;
      // split/join, not String.replace: "$&" and friends in the visitor's text stay literal.
      out = out.split(TOKENS[key]).join(LABELS[key] + ": " + value);
    }
    return out;
  }

  function query(pairs) {
    return pairs.map(([key, value]) => key + "=" + encodeURIComponent(value)).join("&");
  }

  function mailtoUrl({ to, subject, body }) {
    const address = cleanAddress(to);
    if (!address) return null;
    // RFC 6068: line breaks in a mailto body are CRLF.
    const text = String(body).replace(/\r?\n/g, "\r\n");
    return "mailto:" + address + "?" + query([["subject", String(subject)], ["body", text]]);
  }

  function gmailUrl({ to, subject, body }) {
    const address = cleanAddress(to);
    if (!address) return null;
    return (
      "https://mail.google.com/mail/?" +
      query([["view", "cm"], ["fs", "1"], ["to", address], ["su", String(subject)], ["body", String(body)]])
    );
  }

  function urlFits(url, kind) {
    return typeof url === "string" && url.length <= (MAX_URL[kind] ?? 0);
  }

  function normalizeDraft(raw) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    if (typeof raw.subject !== "string" || typeof raw.body !== "string") return null;
    return {
      to: cleanAddress(raw.to),
      subject: raw.subject,
      body: raw.body,
      sourceUrl: typeof raw.source_url === "string" ? raw.source_url : "",
    };
  }

  const TEXT = {
    ar: {
      intro: "الإيميل جاهز. هيتبعت من إيميلك إنت، والشات مش بيبعت حاجة.",
      to: "إلى", subject: "الموضوع", body: "نص الرسالة",
      personal: "بياناتك (اختياري)", name: "الاسم", nationalId: "الرقم القومي", phone: "رقم التليفون",
      privacy: "بياناتك دي بتفضل في المتصفح بس، ومش بتتبعت لـ NTI ولا بتتحفظ. بتدخل في الإيميل نفسه.",
      mailto: "إرسال من إيميلي", gmail: "افتح في Gmail", copy: "انسخ الرسالة", contact: "صفحة اتصل بنا",
      copied: "اتنسخت", copyFailed: "تعذر النسخ، حدد النص وانسخه يدويًا.",
      tooLong: "الرسالة طويلة على زرار الإيميل، استخدم Gmail أو انسخها والصقها في إيميلك.",
      noAddress: "مفيش إيميل مخصص للبرنامج ده. انسخ الرسالة وابعتها من صفحة اتصل بنا.",
    },
    en: {
      intro: "Your email is ready. It is sent from your own mail account; this chat sends nothing.",
      to: "To", subject: "Subject", body: "Message",
      personal: "Your details (optional)", name: "Name", nationalId: "National ID", phone: "Phone",
      privacy: "These details stay in your browser only: they are not sent to NTI or stored. They go into the email itself.",
      mailto: "Send from my email", gmail: "Open in Gmail", copy: "Copy message", contact: "Contact Us page",
      copied: "Copied", copyFailed: "Could not copy; select the text and copy it yourself.",
      tooLong: "The message is too long for the email button. Use Gmail, or copy it and paste it into your email.",
      noAddress: "This program has no dedicated address. Copy the message and send it from the Contact Us page.",
    },
  };

  /* The card. `state` is a plain object the caller keeps in memory between renders, so what the
   * visitor typed survives a re-render. It must never be written to storage or sent anywhere. */
  function buildCard(doc, draft, { safeUrl, copy, state = {} } = {}) {
    const t = TEXT[/[\u0600-\u06FF]/.test(draft.body) ? "ar" : "en"];
    state.subject ??= draft.subject;
    state.body ??= draft.body;
    for (const key of ["name", "nationalId", "phone"]) state[key] ??= "";

    function el(tag, props = {}, ...children) {
      const node = doc.createElement(tag);
      for (const [key, value] of Object.entries(props)) {
        if (key === "text") node.textContent = value;
        else if (key === "data") for (const [d, v] of Object.entries(value)) node.dataset[d] = v;
        else node[key] = value;
      }
      node.append(...children);
      return node;
    }
    function field(key, label, node) {
      node.dataset.field = key;
      return el("label", { className: "nti-chat-complaint-field" }, el("span", { text: label }), node);
    }
    function input(key, value, extra = {}) {
      return el("input", { type: "text", value, dir: "auto", autocomplete: "off", ...extra });
    }

    const card = el("section", { className: "nti-chat-complaint-card", dir: "auto" });
    card.setAttribute("aria-label", t.intro);
    card.append(el("p", { className: "nti-chat-complaint-intro", text: t.intro }));
    if (draft.to) card.append(field("to", t.to, input("to", draft.to, { readOnly: true, dir: "ltr" })));
    const subject = input("subject", state.subject, { maxLength: 200 });
    const body = el("textarea", { value: state.body, rows: 8, dir: "auto" });
    card.append(field("subject", t.subject, subject), field("body", t.body, body));

    const personal = el("fieldset", { className: "nti-chat-complaint-personal" }, el("legend", { text: t.personal }));
    const fields = {
      name: input("name", state.name, { autocomplete: "name" }),
      nationalId: input("nationalId", state.nationalId, { inputMode: "numeric", maxLength: 14 }),
      phone: input("phone", state.phone, { inputMode: "tel", autocomplete: "tel" }),
    };
    for (const key of Object.keys(fields)) personal.append(field(key, t[key], fields[key]));
    personal.append(el("p", { className: "nti-chat-complaint-note", text: t.privacy }));
    card.append(personal);

    const actions = el("div", { className: "nti-chat-complaint-actions" });
    const tooLong = el("p", { className: "nti-chat-complaint-note", text: t.tooLong, hidden: true, data: { role: "too-long" } });
    const status = el("span", { className: "nti-chat-complaint-status", data: { role: "status" } });
    status.setAttribute("role", "status");
    let mailtoLink = null;
    let gmailLink = null;
    if (draft.to) {
      mailtoLink = el("a", { className: "nti-chat-complaint-btn", text: t.mailto, data: { action: "mailto" } });
      gmailLink = el("a", { className: "nti-chat-complaint-btn", text: t.gmail, target: "_blank", rel: "noopener noreferrer", data: { action: "gmail" } });
      actions.append(mailtoLink, gmailLink);
    }
    const copyButton = el("button", { type: "button", className: "nti-chat-complaint-btn", text: t.copy, data: { action: "copy" } });
    actions.append(copyButton);
    const contact = draft.to ? null : safeUrl?.(draft.sourceUrl);
    if (!draft.to) {
      card.append(el("p", { className: "nti-chat-complaint-note", text: t.noAddress }));
      if (contact) actions.append(el("a", { className: "nti-chat-complaint-btn", text: t.contact, href: contact.href, target: "_blank", rel: "noopener noreferrer", data: { action: "contact" } }));
    }
    card.append(actions, tooLong, status);

    const filled = () => fillPlaceholders(state.body, state);
    function refresh() {
      const message = { to: draft.to, subject: state.subject, body: filled() };
      if (!draft.to) return;
      const mailto = mailtoUrl(message);
      const gmail = gmailUrl(message);
      mailtoLink.hidden = !urlFits(mailto, "mailto");
      gmailLink.hidden = !urlFits(gmail, "gmail");
      if (mailto) mailtoLink.setAttribute("href", mailto);
      if (gmail) gmailLink.setAttribute("href", gmail);
      tooLong.hidden = !(mailtoLink.hidden || gmailLink.hidden);
    }
    subject.addEventListener("input", () => { state.subject = subject.value; refresh(); });
    body.addEventListener("input", () => { state.body = body.value; refresh(); });
    for (const [key, node] of Object.entries(fields)) node.addEventListener("input", () => { state[key] = node.value; refresh(); });
    copyButton.addEventListener("click", async () => {
      try {
        await copy(state.subject + "\n\n" + filled());
        status.textContent = t.copied;
      } catch {
        status.textContent = t.copyFailed;
      }
    });
    refresh();
    return card;
  }

  return { buildCard, TOKENS, LABELS, MAX_URL, cleanAddress, fillPlaceholders, mailtoUrl, gmailUrl, urlFits, normalizeDraft };
});
