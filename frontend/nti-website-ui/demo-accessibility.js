(() => {
  const host = document.createElement("div");
  host.className = "nti-accessibility";
  const shadow = host.attachShadow({ mode: "open" });
  const controls = [
    ["larger", "Text size", "A+"],
    ["contrast", "High contrast", "◐"],
    ["speech", "Text to Speech", "🔊"],
    ["spacing", "Letter spacing", "↔"],
    ["line", "Line spacing", "↕"],
    ["readable", "Readable font", "Aa"],
    ["cursor", "Large cursor", "➤"],
    ["links", "Highlight links", "↗"],
    ["titles", "Highlight headings", "H"],
  ];
  shadow.innerHTML = `
    <style>
      :host {position:fixed;left:24px;bottom:12px;z-index:99999;font:16px system-ui;color:#172f47}
      button {cursor:pointer;font:inherit;color:inherit}
      button:focus-visible {outline:3px solid #1474c7;outline-offset:2px}
      .toggle {display:grid;place-items:center;width:56px;height:56px;border:3px solid #fff;border-radius:50%;background:#c5d6e7;color:white;box-shadow:0 0 13px #0005}
      .toggle svg {width:28px;height:28px}
      dialog {position:fixed;inset:12px auto 80px 16px;margin:0;max-height:calc(100dvh - 92px);width:min(380px,calc(100vw - 32px));box-sizing:border-box;overflow:auto;padding:0;border:1px solid #cbdce8;border-radius:16px;background:#f2f8fc;box-shadow:0 16px 42px #123e6538}
      header {position:sticky;top:0;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:16px;cursor:grab;touch-action:none;user-select:none;background:#123e65;color:white}
      header.dragging {cursor:grabbing}
      h2 {margin:0;font-size:18px}
      .header-actions {display:flex;gap:6px}
      .close,.reset {width:36px;height:36px;border:1px solid #a9c4da;border-radius:8px;background:transparent;font-size:24px}
      .options {padding:12px 16px;display:grid;gap:6px}
      .option {display:grid;grid-template-columns:38px 1fr auto;align-items:center;text-align:left;gap:10px;width:100%;min-height:52px;padding:6px 10px;border:1px solid #d7e3eb;border-radius:9px;background:white}
      .icon {display:grid;place-items:center;height:32px;border-radius:6px;background:#e5f1fa;color:#123e65;font-weight:700}
      .state {font-size:13px;color:#456279}
      .option[aria-pressed=true] {border-color:#1b75bb;background:#e5f1fa}
      .option:hover {background:#eaf4fc}
      .header-actions button:hover {background:#ffffff24}
      .speech-status {padding:0 16px}
      .speech-status {margin:0 0 8px;font-size:14px}
    </style>
    <dialog aria-labelledby="access-title">
      <header><h2 id="access-title">Accessibility settings</h2><div class="header-actions">
        <button class="reset" type="button" aria-label="Reset settings" title="Reset settings">↻</button>
        <button class="close" type="button" aria-label="Close accessibility settings">×</button>
      </div></header>
      <div class="options">${controls.map(([key, label, icon]) => `
        <button class="option" type="button" data-option="${key}" aria-pressed="false">
          <span class="icon" aria-hidden="true">${icon}</span><span>${label}</span><span class="state" aria-hidden="true">Off</span>
        </button>`).join("")}
      </div>
      <p class="speech-status" role="status" hidden></p>
    </dialog>
    <button type="button" class="toggle" aria-label="Open accessibility settings" aria-haspopup="dialog" aria-expanded="false">
      <svg viewBox="0 0 36 36" aria-hidden="true"><circle cx="18" cy="18" r="16" fill="currentColor"/><circle cx="18" cy="10" r="2.4" fill="#c5d6e7"/><path d="M11 15q7 3 14 0M18 16v6m0 0-3 5m3-5 3 5" stroke="#c5d6e7" stroke-width="2.6" stroke-linecap="round" fill="none"/></svg>
    </button>`;

  const styles = document.createElement("style");
  styles.textContent = `
    html.nti-larger {font-size:120%}
    body.nti-contrast > :not(.nti-accessibility) {filter:contrast(1.55)}
    body.nti-spacing :is(p,li,a,button,h1,h2,h3,h4,h5,h6) {letter-spacing:.09em!important}
    body.nti-line :is(p,li,a,h1,h2,h3,h4,h5,h6) {line-height:1.85!important}
    body.nti-readable :is(p,li,a,button,h1,h2,h3,h4,h5,h6,input,label) {font-family:Arial,sans-serif!important}
    body.nti-cursor, body.nti-cursor :is(a,button,input,select) {cursor:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='32' height='32' viewBox='0 0 32 32'%3E%3Cpath d='M3 2L3 26L10 20L16 30L20 28L14 18L24 17Z' fill='black' stroke='white' stroke-width='2'/%3E%3C/svg%3E") 3 2,auto!important}
    body.nti-links a, body.nti-titles :is(h1,h2,h3,h4,h5,h6) {outline:2px solid #1474c7!important;outline-offset:2px}
    body.nti-links a {text-decoration:underline!important}
  `;
  document.head.append(styles);
  document.body.append(host);

  const dialog = shadow.querySelector("dialog");
  const toggle = shadow.querySelector(".toggle");
  const close = shadow.querySelector(".close");
  const buttons = [...shadow.querySelectorAll('.option:not([data-option="speech"])')];

  const speechButton = shadow.querySelector('[data-option="speech"]');
  const speechStatus = shadow.querySelector(".speech-status");
  const synthesis = window.speechSynthesis;
  let selectedText = "";
  let reading = null;

  function setSpeechStatus(message = "") {
    speechStatus.textContent = message;
    speechStatus.hidden = !message;
  }

  function stopReading(message = "") {
    const active = reading;
    reading = null;
    speechButton.setAttribute("aria-pressed", "false");
    speechButton.querySelector(".state").textContent = "Off";
    setSpeechStatus(speechButton.disabled ? "Text to Speech is unavailable in this browser." : message);
    if (active) synthesis.cancel();
  }

  if (!synthesis || !window.SpeechSynthesisUtterance) {
    speechButton.disabled = true;
    setSpeechStatus("Text to Speech is unavailable in this browser.");
  }

  speechButton.addEventListener("click", () => {
    if (reading) {
      stopReading();
      return;
    }

    const popup = document.querySelector("#popover-filter");
    const content = popup && getComputedStyle(popup).display !== "none"
      ? popup.querySelector("#popover-cont") ?? popup
      : document.querySelector("main, [role=main]") ?? document.body;
    const text = (window.getSelection()?.toString().trim() || selectedText || content.innerText).trim();
    if (!text) {
      setSpeechStatus("There is no text to read.");
      return;
    }

    const chunks = text.match(/\S[^\n.!?؟]{0,199}(?:[.!?؟]+|(?=\s|$))|\S{1,200}/g) ?? [text];
    const language = /[\u0600-\u06ff]/.test(text) ? "ar" : (document.documentElement.lang || "en");
    const current = { index: 0, utterance: null };
    reading = current;
    speechButton.setAttribute("aria-pressed", "true");
    speechButton.querySelector(".state").textContent = "On";
    setSpeechStatus("Reading aloud.");

    function readNext() {
      if (reading !== current) return;
      if (current.index >= chunks.length) {
        stopReading();
        return;
      }
      const utterance = new SpeechSynthesisUtterance(chunks[current.index++].trim());
      current.utterance = utterance;
      utterance.lang = language;
      utterance.onend = readNext;
      utterance.onerror = () => {
        if (reading === current) stopReading("Unable to read aloud.");
      };
      synthesis.speak(utterance);
    }

    readNext();
  });

  const handle = shadow.querySelector("header");
  let drag = null;

  function movePanel(left, top) {
    const { width, height } = dialog.getBoundingClientRect();
    dialog.style.inset = "auto";
    dialog.style.left = Math.max(0, Math.min(left, window.innerWidth - width)) + "px";
    dialog.style.top = Math.max(0, Math.min(top, window.innerHeight - height)) + "px";
  }

  handle.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0 || event.target.closest("button")) return;
    const box = dialog.getBoundingClientRect();
    drag = { id: event.pointerId, x: event.clientX - box.left, y: event.clientY - box.top };
    handle.setPointerCapture(event.pointerId);
    handle.classList.add("dragging");
  });
  handle.addEventListener("pointermove", event => {
    if (event.pointerId === drag?.id) movePanel(event.clientX - drag.x, event.clientY - drag.y);
  });
  handle.addEventListener("lostpointercapture", () => {
    drag = null;
    handle.classList.remove("dragging");
  });
  window.addEventListener("resize", () => {
    if (!dialog.open || !dialog.style.left) return;
    const box = dialog.getBoundingClientRect();
    movePanel(box.left, box.top);
  });

  function setOption(button, enabled) {
    const option = button.dataset.option;
    const target = option === "larger" ? document.documentElement : document.body;
    target.classList.toggle("nti-" + option, enabled);
    button.setAttribute("aria-pressed", String(enabled));
    button.querySelector(".state").textContent = enabled ? "On" : "Off";
    sessionStorage.setItem("nti-accessibility-" + option, String(enabled));
  }

  for (const button of buttons) {
    setOption(button, sessionStorage.getItem("nti-accessibility-" + button.dataset.option) === "true");
    button.addEventListener("click", () => setOption(button, button.getAttribute("aria-pressed") !== "true"));
  }
  shadow.querySelector(".reset").addEventListener("click", () => {
    buttons.forEach(button => setOption(button, false));
    stopReading();
  });
  toggle.addEventListener("pointerdown", () => {
    selectedText = window.getSelection()?.toString().trim() || "";
  });
  toggle.addEventListener("click", () => {
    if (dialog.open) dialog.close();
    else {
      dialog.show();
      if (dialog.style.left) {
        const box = dialog.getBoundingClientRect();
        movePanel(box.left, box.top);
      }
      toggle.setAttribute("aria-expanded", "true");
      close.focus();
    }
  });
  close.addEventListener("click", () => dialog.close());
  shadow.addEventListener("keydown", event => {
    if (event.key === "Escape" && dialog.open) dialog.close();
  });
  dialog.addEventListener("close", () => {
    stopReading();
    selectedText = "";
    toggle.setAttribute("aria-expanded", "false");
    toggle.focus();
  });
})();

// Ensure the Ask NTI launcher is available on every page that loads the shared accessibility script.
// Pages that already include the widget directly are left untouched.
if (!document.querySelector('script[src^="/demo-chatbot.js"]')) {
  const chatbotScript = document.createElement("script");
  chatbotScript.src = "/demo-chatbot.js?v=11";
  chatbotScript.defer = true;
  document.head.appendChild(chatbotScript);
}
