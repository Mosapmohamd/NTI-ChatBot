(() => {
  "use strict";
  if (document.querySelector('script[data-ask-nti-widget]')) return;
  if (document.getElementById("nti-chat-preview")) return;
  const loadWidget = () => {
    if (document.querySelector('script[data-ask-nti-widget]') || document.getElementById("nti-chat-preview")) return;
    const script = document.createElement("script");
    script.src = "/ask-nti-widget.js?v=6";
    script.defer = true;
    script.dataset.askNtiWidget = "true";
    document.head.appendChild(script);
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
