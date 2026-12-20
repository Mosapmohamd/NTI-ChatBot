(() => {
  "use strict";
  const cfg = window.NTI_CHAT_CONFIG || {};
  const base = String(cfg.API_BASE_URL || "").replace(/\/$/, "");
  const endpoint = String(cfg.CHAT_ENDPOINT || "/chat");
  const timeoutMs = Number(cfg.REQUEST_TIMEOUT_MS) || 60000;
  const messagesEl = document.getElementById("messages");
  const form = document.getElementById("form");
  const input = document.getElementById("message");
  const send = document.getElementById("send");
  const status = document.getElementById("status");
  const sessionKey = "nti-chat-session-v1";
  const newSessionId = () => crypto.randomUUID ? crypto.randomUUID() : "nti-" + Date.now() + "-" + Math.random().toString(16).slice(2);
  let sessionId = sessionStorage.getItem(sessionKey);
  if (!sessionId) {
    sessionId = newSessionId();
    sessionStorage.setItem(sessionKey, sessionId);
  }
  let sessionUsed = false;
  function terminateSession(id, { useBeacon = false } = {}) {
    if (!id || !base) return;
    const encoded = encodeURIComponent(id);
    if (useBeacon && typeof navigator.sendBeacon === "function") {
      try { navigator.sendBeacon(base + "/sessions/" + encoded + "/terminate"); return; } catch {}
    }
    try { fetch(base + "/sessions/" + encoded, { method: "DELETE", keepalive: true }).catch(() => {}); } catch {}
  }
  window.addEventListener("pagehide", event => {
    if (event.persisted || !sessionId || !sessionUsed) return;
    const closingId = sessionId;
    sessionId = "";
    sessionUsed = false;
    sessionStorage.removeItem(sessionKey);
    terminateSession(closingId, { useBeacon: true });
  });
  let controller = null;
  function resolveLocalUrl(rawUrl) {
    if (window.ntiLocalLinks?.resolve) return window.ntiLocalLinks.resolve(rawUrl, true);
    if (typeof rawUrl !== "string" || !rawUrl) return null;
    try {
      const url = new URL(rawUrl, location.origin);
      return ["http:", "https:"].includes(url.protocol) ? url : null;
    } catch { return null; }
  }
  const langOf = text => /[\u0600-\u06FF]/.test(text) ? "ar" : "en";
  function addMessage(role, text, citations = [], cards = []) {
    const bubble = document.createElement("section");
    bubble.className = "msg " + (role === "user" ? "user" : "assistant");
    bubble.dir = "auto";
    bubble.textContent = String(text || "");
    if (Array.isArray(citations) && citations.length) {
      const meta = document.createElement("div"); meta.className = "meta"; meta.textContent = "المصادر:";
      citations.forEach(c => {
        if (!c || typeof c.title !== "string" || typeof c.url !== "string") return;
        const url = resolveLocalUrl(c.url);
        if (!url) return;
        const a = document.createElement("a"); a.href = url.href; a.textContent = c.title;
        if (url.origin !== location.origin) { a.target = "_blank"; a.rel = "noopener noreferrer"; }
        const line = document.createElement("div"); line.append(a); meta.append(line);
      });
      if (meta.children.length > 1) bubble.append(meta);
    }
    if (Array.isArray(cards)) cards.forEach(card => {
      if (!card || typeof card !== "object") return;
      const box = document.createElement("div"); box.className = "card";
      const title = document.createElement("strong"); title.textContent = card.name_ar || card.name_en || "تفاصيل البرنامج"; box.append(title);
      if (card.name_en && card.name_ar) { const en = document.createElement("div"); en.textContent = card.name_en; box.append(en); }
      if (Array.isArray(card.conditions) && card.conditions.length) {
        const conditions = document.createElement("ul");
        card.conditions.forEach(value => { const li = document.createElement("li"); li.textContent = String(value); conditions.append(li); });
        box.append(conditions);
      }
      if (typeof card.apply_url === "string") {
        const u = resolveLocalUrl(card.apply_url);
        if (u) { const a = document.createElement("a"); a.href = u.href; a.textContent = "رابط التقديم"; if (u.origin !== location.origin) { a.target = "_blank"; a.rel = "noopener noreferrer"; } box.append(a); }
      }
      bubble.append(box);
    });
    messagesEl.append(bubble); messagesEl.scrollTop = messagesEl.scrollHeight;
    return bubble;
  }
  function setBusy(value) { send.disabled = value; input.disabled = value; }
  async function submitMessage(raw) {
    const message = String(raw || "").trim();
    if (!message || controller) return;
    addMessage("user", message);
    input.value = ""; setBusy(true); status.textContent = "جاري إرسال السؤال...";
    const pending = addMessage("assistant", "جاري التفكير...");
    pending.classList.add("typing");
    controller = new AbortController();
    const timer = setTimeout(() => controller?.abort(), timeoutMs);
    try {
      if (!base) throw new Error("لم يتم ضبط عنوان FastAPI في nti-chat-config.js");
      if (!sessionId) {
        sessionId = newSessionId();
        sessionStorage.setItem(sessionKey, sessionId);
      }
      sessionUsed = true;
      let response = await fetch(base + endpoint, {
        method: "POST",
        headers: {"Content-Type":"application/json","Accept":"application/json"},
        body: JSON.stringify({session_id: sessionId, message, lang: langOf(message)}),
        signal: controller.signal
      });
      if (response.status === 410) {
        // Session expired or terminated on the backend: rotate to a fresh session_id and retry once.
        sessionId = newSessionId();
        sessionStorage.setItem(sessionKey, sessionId);
        response = await fetch(base + endpoint, {
          method: "POST",
          headers: {"Content-Type":"application/json","Accept":"application/json"},
          body: JSON.stringify({session_id: sessionId, message, lang: langOf(message)}),
          signal: controller.signal
        });
      }
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || payload.message || ("HTTP " + response.status));
      if (typeof payload.answer !== "string") throw new Error("استجابة API لا تطابق ChatResponse: الحقل answer غير موجود.");
      pending.remove();
      addMessage("assistant", payload.answer, payload.citations, payload.cards);
      if (payload.refused) status.textContent = "تم التعامل مع الطلب وفق سياسة المساعد.";
      else if (Array.isArray(payload.profile_missing) && payload.profile_missing.length) status.textContent = "قد نحتاج بعض المعلومات الإضافية لاستكمال المساعدة.";
      else status.textContent = "";
    } catch (error) {
      pending.remove();
      const message = error.name === "AbortError" ? "انتهت مهلة الاتصال أو تم إيقاف الطلب." : error.message;
      addMessage("assistant", "تعذر الاتصال بخدمة المحادثة. " + message + " تأكد أن FastAPI يعمل وأن CORS يسمح بعنوان الموقع.");
      status.textContent = "Connection error";
    } finally {
      clearTimeout(timer); controller = null; setBusy(false); input.focus();
    }
  }
  form.addEventListener("submit", event => { event.preventDefault(); submitMessage(input.value); });
  document.getElementById("reset").addEventListener("click", () => {
    controller?.abort(); controller = null;
    const oldSessionId = sessionId;
    sessionStorage.removeItem(sessionKey);
    sessionId = newSessionId();
    sessionUsed = false;
    sessionStorage.setItem(sessionKey, sessionId);
    terminateSession(oldSessionId, { useBeacon: false });
    messagesEl.replaceChildren(); addMessage("assistant", "بدأنا محادثة جديدة. أقدر أساعدك إزاي؟");
    status.textContent = ""; setBusy(false); input.focus();
  });
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const mic = document.getElementById("mic");
  if (SpeechRecognition) {
    const recognition = new SpeechRecognition(); recognition.lang = "ar-EG"; recognition.interimResults = false;
    recognition.onresult = event => { input.value = event.results[0][0].transcript.slice(0, Number(cfg.MAX_MESSAGE_LENGTH)||2000); input.focus(); };
    recognition.onerror = () => { status.textContent = "تعذر استخدام الميكروفون. يمكنك كتابة سؤالك."; };
    mic.addEventListener("click", () => { try { recognition.start(); } catch {} });
  } else { mic.disabled = true; mic.title = "الإملاء الصوتي غير مدعوم في هذا المتصفح"; }
  input.maxLength = Number(cfg.MAX_MESSAGE_LENGTH) || 2000;
})();