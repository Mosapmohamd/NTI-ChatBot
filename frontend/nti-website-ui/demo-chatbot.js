(() => {
  "use strict";
  if (document.querySelector('script[data-ask-nti-widget]')) return;
  if (document.getElementById("nti-chat-preview")) return;
  const loadWidget = () => {
    if (document.querySelector('script[data-ask-nti-widget]') || document.getElementById("nti-chat-preview")) return;
    const mount = () => {
      if (document.querySelector('script[data-ask-nti-widget]') || document.getElementById("nti-chat-preview")) return;
      const script = document.createElement("script");
      script.src = "/ask-nti-widget.js?v=30";
      script.defer = true;
      script.dataset.askNtiWidget = "true";
      document.head.appendChild(script);
    };
    // Optional helpers load first; the widget still works if either is missing.
    const loadHelper = (src, ready) => new Promise(resolve => {
      if (ready()) return resolve();
      const helper = document.createElement("script");
      helper.src = src;
      helper.onload = helper.onerror = () => resolve();
      document.head.appendChild(helper);
    });
    Promise.all([
      loadHelper("/nti-local-links.js?v=2", () => window.ntiLocalLinks),
      loadHelper("/nti-complaint-mail.js?v=1", () => window.ntiComplaintMail),
      loadHelper("/nti-feedback.js?v=1", () => window.ntiFeedback)
    ]).then(mount);
  };
  if (window.NTI_CHAT_CONFIG) {
    loadWidget();
    return;
  }
  const config = document.createElement("script");
  config.src = "/nti-chat-config.js?v=3";
  config.onload = loadWidget;
  config.onerror = loadWidget;
  document.head.appendChild(config);
})();
