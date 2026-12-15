(() => {
  function openLinkedPopup() {
    const track = /^#track-([1-9]\d*)$/.exec(location.hash);
    if (track) {
      document.querySelector('.courseLinks a[data-target="' + track[1] + '"]')?.click();
      return;
    }

    const section = /^#(faq|terms)(?:-([1-9]\d*))?$/.exec(location.hash);
    if (!section || !window.bootstrap?.Modal) return;
    const modal = document.querySelector('.modal[data-nti-section="' + section[1] + '"]');
    if (!modal) return;
    const question = section[2] && modal.querySelector('[data-nti-question="' + section[2] + '"]');
    if (question) {
      if (modal.classList.contains('show')) question.scrollIntoView({block: 'center'});
      else modal.addEventListener('shown.bs.modal', () => question.scrollIntoView({block: 'center'}), {once: true});
    }
    window.bootstrap.Modal.getOrCreateInstance(modal).show();
  }

  openLinkedPopup();
  window.addEventListener('hashchange', openLinkedPopup);
})();
