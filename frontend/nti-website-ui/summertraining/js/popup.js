(() => {
  const overlay = document.querySelector('#popover-filter');
  const content = document.querySelector('#popover-cont');
  const close = document.querySelector('#CloseBtn');
  if (!overlay || !content || !close) return;
  const links = new Map([...document.querySelectorAll('.courseLinks a[data-target]')].map(link => [link.dataset.target, link]));
  let current, previousOverflow, previousFocus;
  overlay.setAttribute('role', 'dialog');
  overlay.setAttribute('aria-modal', 'true');
  overlay.setAttribute('aria-label', 'Module details');
  function show(id) {
    const template = document.getElementById('course-' + id);
    if (!links.has(id) || !(template instanceof HTMLTemplateElement)) return false;
    if (!current) {
      previousOverflow = document.body.style.overflow;
      previousFocus = document.activeElement;
    }
    current = id;
    content.replaceChildren(template.content.cloneNode(true));
    content.scrollTop = 0;
    overlay.style.display = 'flex';
    document.body.style.overflow = 'hidden';
    close.focus();
    return true;
  }
  function hide(clearHash) {
    if (!current) return;
    current = undefined;
    overlay.style.display = 'none';
    document.body.style.overflow = previousOverflow;
    previousFocus?.focus();
    if (clearHash && /^#track-\d+$/.test(location.hash)) {
      history.replaceState(history.state, '', location.pathname + location.search);
    }
  }
  for (const [id, link] of links) {
    link.setAttribute('href', '#track-' + id);
    link.addEventListener('click', event => {
      event.preventDefault();
      if (show(id)) history.replaceState(history.state, '', '#track-' + id);
    });
  }
  close.addEventListener('click', event => { event.preventDefault(); hide(true); });
  document.addEventListener('keydown', event => { if (event.key === 'Escape' && current) hide(true); });
  function openFromHash() {
    const id = /^#track-([1-9]\d*)$/.exec(location.hash)?.[1];
    if (!id || !show(id)) hide(false);
  }
  window.addEventListener('hashchange', openFromHash);
  openFromHash();
})();
