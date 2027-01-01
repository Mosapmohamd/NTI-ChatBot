(() => {
(() => {
  if (document.getElementById("nti-chat-preview")) return;
  const style = document.createElement("link");
  style.rel = "stylesheet";
  style.href = "/ask-nti-chat-hd.css?v=21";
  if (!document.querySelector('link[href^="/ask-nti-chat-hd.css"]')) document.head.append(style);
  document.body.insertAdjacentHTML("beforeend", "<aside class=\"nti-chat-preview\" id=\"nti-chat-preview\" aria-label=\"Ask NTI\" hidden>\n<header><span class=\"nti-chat-icon\" aria-hidden=\"true\"></span><strong>Ask NTI</strong><button type=\"button\" id=\"nti-chat-reset\" aria-label=\"محادثة جديدة\" title=\"محادثة جديدة\"><span class=\"nti-control-icon\" aria-hidden=\"true\">&#xf2ea;</span></button><button type=\"button\" id=\"nti-chat-close\" aria-label=\"تصغير Ask NTI\" title=\"تصغير\"><span class=\"nti-control-icon\" aria-hidden=\"true\">&#xf068;</span></button></header>\n<div class=\"chat-body\">\n<div class=\"chat-suggestions\"><button type=\"button\" data-nti-control=\"browse\" data-nti-choice=\"browse\">البرامج والمسارات التدريبية المتاحة</button><button type=\"button\">الفرق بين HireReady - Upskilling - Creativa</button><button type=\"button\">شروط التقديم في برامج HireReady</button><button type=\"button\">مقرات المعهد</button></div>\n<div id=\"nti-chat-history\" aria-label=\"Conversation\"></div><p hidden role=\"status\" id=\"nti-chat-status\" dir=\"auto\"></p><ul id=\"nti-chat-sources\" hidden></ul></div>\n<form id=\"nti-chat-form\" data-demo-form><input aria-label=\"اكتب سؤالك\" placeholder=\"اكتب سؤالك هنا\" dir=\"auto\" required maxlength=\"500\"><button type=\"button\" id=\"nti-chat-mic\" aria-label=\"استخدم الميكروفون\" title=\"استخدم الميكروفون\"><span class=\"nti-control-icon\" aria-hidden=\"true\">&#xf130;</span></button><button type=\"submit\" hidden aria-label=\"إرسال\" title=\"إرسال\"><span class=\"nti-control-icon\" aria-hidden=\"true\">&#xf062;</span></button><button type=\"button\" id=\"nti-chat-stop\" aria-label=\"إيقاف الرد\" title=\"إيقاف الرد\" hidden><span class=\"nti-control-icon\" aria-hidden=\"true\">&#xf0c8;</span></button></form>\n</aside>\n<button type=\"button\" class=\"nti-chat-reopen\" id=\"nti-chat-reopen\" aria-controls=\"nti-chat-preview\" aria-expanded=\"false\"><span class=\"nti-chat-icon\" aria-hidden=\"true\"></span>Ask NTI</button>");
})();

  const byId = id => document.getElementById('nti-chat-' + id);
  const panel = document.getElementById('nti-chat-preview');
  const launcher = byId('reopen');
  const form = byId('form');
  const input = form.querySelector('input');
  const send = form.querySelector('[type=submit]');
  const stop = byId('stop');
  const mic = byId('mic');
  const history = byId('history');
  const status = byId('status');
  const scrollArea = panel.querySelector('.chat-body');
  function syncSend() { send.hidden = Boolean(active) || !input.value.trim(); }
  input.addEventListener('input', syncSend);
  const storageKey = 'ask-nti-session-v2';
  const previousStorageKey = 'ask-nti-session-v1';
  let turns = [];
  let selection = '';
  let conversationState = null;
  let active;
  // What the visitor types into a complaint card (name, national ID, phone). Memory only: never
  // saved with the turns and never sent; it goes into the visitor's own mail link.
  const complaintState = new WeakMap();
  // The rating card of a reply, kept so a re-render shows the same card (stars, comment, thanks).
  const feedbackCards = new WeakMap();
  async function copyText(text) {
    if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text);
    const area = document.createElement('textarea');
    area.value = text;
    area.style.position = 'fixed';
    document.body.append(area);
    area.select();
    const ok = document.execCommand('copy');
    area.remove();
    if (!ok) throw new Error('copy failed');
  }
  window.ntiLocalLinks?.ready?.then(() => { if (turns.length) render(); });
  try {
    const saved = JSON.parse(sessionStorage.getItem(storageKey));
    if (saved) {
      turns = Array.isArray(saved.turns) ? saved.turns : [];
      conversationState = saved.conversationState ?? null;
      selection = typeof saved.selection === 'string' ? saved.selection : '';
    } else {
      const previous = JSON.parse(sessionStorage.getItem(previousStorageKey));
      // Keep old messages, but discard controls and context that may have been copied to the wrong reply.
      if (Array.isArray(previous?.turns)) {
        turns = previous.turns.map(({question, answer, sources}) => ({question, answer, sources}));
      }
    }
  } catch {}
  byId('sources').remove();

  function save() {
    try {
      sessionStorage.setItem(storageKey, JSON.stringify({turns: turns.slice(-25), selection, conversationState}));
    } catch {}
  }

  let closingTimer;
  function toggle(open) {
    clearTimeout(closingTimer);
    panel.classList.toggle('nti-chat-closing', !open);
    launcher.hidden = open;
    launcher.setAttribute('aria-expanded', String(open));
    panel.inert = !open;
    if (open) {
      panel.hidden = false;
      scrollArea.scrollTop = scrollArea.scrollHeight;
      const focusTarget = matchMedia('(pointer: coarse)').matches ? byId('close') : input;
      focusTarget.focus({preventScroll: true});
    } else {
      launcher.focus({preventScroll: true});
      if (matchMedia('(prefers-reduced-motion: reduce)').matches) panel.hidden = true;
      else closingTimer = setTimeout(() => { panel.hidden = true; }, 170);
    }
  }

  launcher.onclick = () => toggle(true);
  byId('close').onclick = () => toggle(false);
  panel.addEventListener('keydown', event => { if (event.key === 'Escape') { event.stopPropagation(); toggle(false); } });

  if (new URLSearchParams(location.search).get('ask') === 'open') toggle(true);

  function format(container, text, sources = [], verifiedContacts = []) {
    const used = new Set();
    const emails = new Set((Array.isArray(verifiedContacts) ? verifiedContacts : [])
      .filter(x=>typeof x==='string' && /^[a-z0-9._%+\-]+@nti\.sci\.eg$/i.test(x)).map(x=>x.toLowerCase()));
    function appendText(node, text) {
      // Keep complete URLs and approved NTI email addresses as single LTR tokens.
      const tokens = /https?:\/\/[^\s<>()]+|[a-z0-9._%+-]+@nti\.sci\.eg\b|[A-Za-z][A-Za-z0-9+#._-]*/gi;
      let start = 0;
      for (const match of text.matchAll(tokens)) {
        let value = match[0];
        let trailing = '';
        if (/^https?:\/\//i.test(value)) {
          const punctuation = value.match(/([.,;:!?؟،؛)\]]+)$/);
          if (punctuation) {
            trailing = punctuation[0];
            value = value.slice(0, -trailing.length);
          }
        }
        if (value.includes('@') && !emails.has(value.toLowerCase())) continue;
        node.append(document.createTextNode(text.slice(start, match.index)));
        if (value.startsWith('http://') || value.startsWith('https://')) {
          const url = sourceUrl(value);
          if (url) {
            const link = document.createElement('a');
            link.href = url.href;
            link.dir = 'ltr';
            link.className = 'nti-chat-inline-link nti-chat-ltr';
            link.textContent = url.href;
            node.append(link);
            used.add(sourceKey(url));
          } else node.append(document.createTextNode(value));
          if (trailing) node.append(document.createTextNode(trailing));
        } else if (value.includes('@')) {
          const link = document.createElement('a');
          link.href = 'mailto:' + value;
          link.textContent = value;
          link.dir = 'ltr';
          node.append(link);
        } else {
          const isolated = document.createElement('bdi');
          isolated.dir = 'ltr';
          isolated.className = 'nti-chat-ltr';
          isolated.textContent = value;
          node.append(isolated);
        }
        start = match.index + match[0].length;
      }
      node.append(document.createTextNode(text.slice(start)));
    }
    function appendBidiText(node,text){
      appendText(node,String(text??''));
    }
    const titles = new Map();
    for (const source of sources) {
      const url = sourceUrl(source?.url);
      const title = source?.inline_title;
      if (typeof title !== "string" || !title || !url || !/^#track-[1-9]\d*$/.test(url.hash)) continue;
      const key = title.toLowerCase();
      titles.set(key, titles.has(key) && titles.get(key)?.href !== url.href ? null : url);
    }
    const escape = s => s.replace(/[.*+?^{}()|[\]\\]/g, '\\$&');
    const names = [...titles].filter(([,url])=>url).map(([title])=>title).sort((a,b)=>b.length-a.length);
    const inline = names.length ? new RegExp("(?<![\\p{L}\\p{N}])(?:" + names.map(escape).join("|") + ")(?![\\p{L}\\p{N}])","giu") : null;
    container.replaceChildren();
    const normalizedText = String(text ?? '')
      .replace(/\r\n?/g, '\n')
      .replace(/(^|\n)[ \t]*\*\*(\d+[.)])\*\*[ \t]*\n+[ \t]*/g, '$1$2 ')
      .replace(/(^|\n)[ \t]*\*\*(\d+[.)])[ \t]*\n+[ \t]*/g, '$1$2 **')
      .replace(/(^|\n)[ \t]*\*\*(\d+[.)])\*\*[ \t]+/g, '$1$2 ')
      .replace(/(^|\n)[ \t]*\*\*(\d+[.)])[ \t]+/g, '$1$2 **');
    let list;
    for (const line of normalizedText.split('\n').map(line => line.trim()).filter(Boolean)) {
      const item = /^(?:([-*•])|(\d+)\.)\s+(.+)/.exec(line);
      const tag = item ? (item[2] ? 'OL' : 'UL') : 'P';
      if (item && list?.tagName !== tag) {
        list = document.createElement(tag);
        list.dir = /[\u0590-\u08ff]/u.test(item[3]) ? 'rtl' : 'ltr';
        if (item[2]) list.start = Number(item[2]);
        container.append(list);
      }
      const node = document.createElement(item ? 'li' : 'p');
      node.dir = 'auto';
      const headingMatch = !item ? /^#{1,6}\s+(.+)/.exec(line) : null;
      const rendered = item ? item[3] : (headingMatch ? headingMatch[1] : line);
      function appendPlain(target, value) {
        const clean = value.replace(/\*\*/g, '');
        let offset = 0;
        if (inline) for (const hit of clean.matchAll(inline)) {
          const url = titles.get(hit[0].toLowerCase());
          if (!url) continue;
          appendText(target, clean.slice(offset, hit.index));
          const link = document.createElement('a');
          link.href = url.href;
          link.className = 'nti-chat-inline-track';
          appendText(link, hit[0]);
          target.append(link);
          used.add(sourceKey(url));
          offset = hit.index + hit[0].length;
        }
        appendText(target, clean.slice(offset));
      }
      function appendLinksAndPlain(target, value) {
        const markdownLink = /\[([^\]]+)\]\(([^)\s]+)\)/g;
        let offset = 0;
        for (const hit of value.matchAll(markdownLink)) {
          appendPlain(target, value.slice(offset, hit.index));
          const url = sourceUrl(hit[2]);
          if (url) {
            const link = document.createElement('a');
            link.href = url.href;
            link.className = 'nti-chat-inline-link';
            appendText(link, hit[1].replace(/\*\*/g, ''));
            target.append(link);
            used.add(sourceKey(url));
          } else appendPlain(target, hit[1]);
          offset = hit.index + hit[0].length;
        }
        appendPlain(target, value.slice(offset));
      }
      function appendFormatted(target, value) {
        const boldRe = /\*\*([^*\n]+?)\*\*/g;
        let bOff = 0;
        for (const bHit of value.matchAll(boldRe)) {
          appendLinksAndPlain(target, value.slice(bOff, bHit.index));
          const strong = document.createElement('strong');
          appendLinksAndPlain(strong, bHit[1]);
          target.append(strong);
          bOff = bHit.index + bHit[0].length;
        }
        appendLinksAndPlain(target, value.slice(bOff));
      }
      if (headingMatch) {
        const strong = document.createElement('strong');
        appendLinksAndPlain(strong, rendered.replace(/\*\*/g, ''));
        node.append(strong);
      } else {
        appendFormatted(node, rendered);
      }
      if (item) list.append(node);
      else {
        list = null;
        container.append(node);
      }
    }
    return used;
  }


  function sourceUrl(value) {
    if (window.ntiLocalLinks?.resolve) return window.ntiLocalLinks.resolve(value, false);
    if (typeof value !== 'string' || !value) return null;
    try {
      const url = new URL(value, location.origin);
      if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password) return null;
      return (
        url.origin === location.origin ||
        url.hostname === 'nti.sci.eg' ||
        url.hostname.endsWith('.nti.sci.eg')
      ) ? new URL(url.pathname + url.search + url.hash, location.origin) : null;
    } catch { return null; }
  }

  function sourceKey(url) {
    if (!url) return '';
    const path=url.pathname.replace(/\/index\.html?$/i,'/').replace(/\/+$/,'')||'/';
    return path+url.search+url.hash;
  }

  function appendBidiText(node,text) {
    const value=String(text??'');
    const pattern=/[A-Za-z][A-Za-z0-9+#._-]*/g;
    let start=0;
    for(const match of value.matchAll(pattern)){
      node.append(document.createTextNode(value.slice(start,match.index)));
      const isolated=document.createElement('bdi');
      isolated.dir='ltr'; isolated.className='nti-chat-ltr'; isolated.textContent=match[0];
      node.append(isolated);
      start=match.index+match[0].length;
    }
    node.append(document.createTextNode(value.slice(start)));
  }

  function renderTrackList(container, data) {
    if (typeof data?.intro !== 'string' || typeof data?.note !== 'string' ||
        !Array.isArray(data.groups) || !data.groups.length) return false;
    const children = [];
    function paragraph(line) {
      const p = document.createElement('p');
      p.dir = 'auto';
      appendBidiText(p,line);
      children.push(p);
    }
    paragraph(data.intro);
    for (const group of data.groups) {
      if (typeof group?.name !== 'string' || !Array.isArray(group.tracks) || !group.tracks.length) return false;
      const heading = document.createElement('p');
      heading.className = 'nti-chat-track-group-title';
      heading.dir = 'auto';
      heading.textContent = group.name;
      const list = document.createElement('ul');
      list.className = 'nti-chat-track-list';
      list.setAttribute('aria-label', group.name);
      for (const track of group.tracks) {
        const url = sourceUrl(track?.url);
        if (typeof track?.title !== 'string' || (track.url && (!url || !/^#track-[1-9]\d*$/.test(url.hash)))) return false;
        const item = document.createElement('li');
        item.dir = 'auto';
        if (url) {
          const link = document.createElement('a');
          link.href = url.href;
          appendBidiText(link,track.title);
          item.append(link);
        } else appendBidiText(item,track.title);
        list.append(item);
      }
      children.push(heading, list);
    }
    paragraph(data.note);
    container.replaceChildren(...children);
    return true;
  }

  function renderInterviewQuestionBank(container, data) {
    if (!data || typeof data !== 'object' || !Array.isArray(data.questions)) return false;
    const isAr = /[\u0600-\u06FF]/.test(String(data.disclaimer || ''));
    const wrapper = document.createElement('div');
    wrapper.className = 'nti-iq-wrap';
    wrapper.dir = isAr ? 'rtl' : 'ltr';

    // Compact header: initiative, track, total count, applied filters
    const header = document.createElement('div');
    header.className = 'nti-iq-header';
    const title = document.createElement('div');
    title.className = 'nti-iq-title';
    title.dir = 'auto';
    title.textContent = data.track_name || 'Interview Practice';

    const subtitle = document.createElement('div');
    subtitle.className = 'nti-iq-subtitle';
    subtitle.dir = 'auto';
    const initName = (isAr && data.initiative_name_ar) ? data.initiative_name_ar : (data.initiative_name_en || data.initiative_id || '');
    subtitle.textContent = initName;

    const metaRow = document.createElement('div');
    metaRow.className = 'nti-iq-meta-row';
    const countPill = document.createElement('span');
    countPill.className = 'nti-iq-pill nti-iq-pill--count';
    countPill.textContent = isAr
      ? `${data.total_questions} أسئلة`
      : `${data.total_questions} question${data.total_questions === 1 ? '' : 's'}`;
    metaRow.append(countPill);

    if (data.category_filter) {
      const catPill = document.createElement('span');
      catPill.className = 'nti-iq-pill nti-iq-pill--filter';
      catPill.textContent = data.category_filter;
      metaRow.append(catPill);
    }
    if (data.difficulty_filter) {
      const diffPill = document.createElement('span');
      diffPill.className = 'nti-iq-pill nti-iq-pill--filter';
      diffPill.textContent = data.difficulty_filter;
      metaRow.append(diffPill);
    }

    header.append(title, subtitle, metaRow);
    if (data.disclaimer) {
      const note = document.createElement('p');
      note.className = 'nti-iq-disclaimer';
      note.dir = 'auto';
      note.textContent = data.disclaimer;
      header.append(note);
    }
    wrapper.append(header);

    if (!data.questions.length) {
      const empty = document.createElement('p');
      empty.className = 'nti-iq-empty';
      empty.dir = 'auto';
      empty.textContent = isAr
        ? 'لا توجد أسئلة معتمدة مطابقة لهذا الفلتر حالياً.'
        : 'No approved practice questions match this filter right now.';
      wrapper.append(empty);
      container.replaceChildren(wrapper);
      return true;
    }

    const list = document.createElement('div');
    list.className = 'nti-iq-list';
    for (const [idx, item] of data.questions.entries()) {
      const card = document.createElement('article');
      card.className = 'nti-iq-card';
      const qDir = /[\u0600-\u06FF]/.test(String(item.question || '')) ? 'rtl' : 'ltr';
      card.dir = qDir;

      const cardTop = document.createElement('div');
      cardTop.className = 'nti-iq-card-top';
      const qNum = document.createElement('span');
      qNum.className = 'nti-iq-qnum';
      const numVal = item.number || (idx + 1);
      qNum.textContent = qDir === 'rtl' ? `سؤال ${numVal}` : `Question ${numVal}`;

      const badges = document.createElement('div');
      badges.className = 'nti-iq-badges';
      const diffKey = String(item.difficulty || 'Beginner').toLowerCase();
      const diffBadge = document.createElement('span');
      diffBadge.className = `nti-iq-badge nti-iq-diff--${diffKey}`;
      diffBadge.textContent = item.difficulty || 'Beginner';
      const catBadge = document.createElement('span');
      catBadge.className = 'nti-iq-badge nti-iq-cat';
      catBadge.textContent = item.category || 'Fundamentals';
      badges.append(diffBadge, catBadge);
      cardTop.append(qNum, badges);

      const qText = document.createElement('p');
      qText.className = 'nti-iq-qtext';
      qText.dir = qDir;
      qText.textContent = item.question || '';

      const toggleBtn = document.createElement('button');
      toggleBtn.type = 'button';
      toggleBtn.className = 'nti-iq-toggle';
      toggleBtn.setAttribute('aria-expanded', 'false');
      const showLabel = isAr ? 'إظهار الإجابة المتوقعة' : 'Show Expected Answer';
      const hideLabel = isAr ? 'إخفاء الإجابة المتوقعة' : 'Hide Expected Answer';
      toggleBtn.textContent = showLabel;

      const answerBox = document.createElement('div');
      answerBox.className = 'nti-iq-answer';
      answerBox.hidden = true;
      answerBox.dir = /[\u0600-\u06FF]/.test(String(item.expected_answer || '')) ? 'rtl' : 'ltr';
      const answerText = document.createElement('p');
      answerText.textContent = item.expected_answer || '';
      answerBox.append(answerText);

      toggleBtn.onclick = () => {
        const willOpen = answerBox.hidden;
        answerBox.hidden = !willOpen;
        toggleBtn.setAttribute('aria-expanded', String(willOpen));
        toggleBtn.textContent = willOpen ? hideLabel : showLabel;
      };

      card.append(cardTop, qText, toggleBtn, answerBox);
      list.append(card);
    }

    wrapper.append(list);
    container.replaceChildren(wrapper);
    return true;
  }

  window.__NTI_WIDGET_IQ__ = { renderInterviewQuestionBank };

  function render() {
    history.replaceChildren();
    for (const [index, turn] of turns.entries()) {
      const question = document.createElement('p');
      question.className = 'nti-chat-user-message';
      question.dir = 'auto';
      question.textContent = turn.question;
      const reply = document.createElement('div');
      reply.className = 'nti-chat-reply';
      reply.dir = 'auto';
      const inlineTrackLinks = renderTrackList(reply, turn.trackList);
      const renderedInterviewCards = !inlineTrackLinks && renderInterviewQuestionBank(reply, turn.interviewQuestions);
      const usedLinks = (inlineTrackLinks || renderedInterviewCards)
        ? new Set()
        : format(reply, turn.answer || '', turn.sources, turn.contacts);
      if (active && index === turns.length - 1 && !turn.answer) {
        reply.classList.add('nti-chat-typing');
        reply.setAttribute('aria-label', 'NTI Assistant is typing');
        for (let dot = 0; dot < 3; dot++) {
          const indicator = document.createElement('span');
          indicator.setAttribute('aria-hidden', 'true');
          reply.append(indicator);
        }
      }
      const inlineUrls=inlineTrackLinks?new Set(turn.trackList.groups.flatMap(g=>g.tracks.map(t=>{const url=sourceUrl(t.url);return url?sourceKey(url):null;})).filter(Boolean)):usedLinks;
      if (turn.sources?.length) {
        const links = document.createElement('ul');
        links.className = 'nti-chat-source-links';
        links.setAttribute('aria-label', 'Sources');
        for (const source of turn.sources) {
          const link = document.createElement('a');
          const url = sourceUrl(source?.url);
          if (!url || inlineUrls.has(sourceKey(url))) continue;
          link.href = url.href;
          link.textContent = source.title;
          const item = document.createElement('li');
          item.append(link);
          links.append(item);
        }
        if (links.childElementCount) reply.append(links);
      }
      if (Array.isArray(turn.cards) && turn.cards.length) {
        const cards = document.createElement('div');
        cards.className = 'nti-chat-program-cards';
        for (const card of turn.cards) {
          if (!card || typeof card !== 'object') continue;
          const article = document.createElement('article');
          article.className = 'nti-chat-program-card';
          const heading = document.createElement('strong');
          heading.textContent = card.name_ar || card.name_en || 'تفاصيل البرنامج';
          article.append(heading);
          if (card.name_en && card.name_ar) {
            const englishName = document.createElement('p');
            englishName.className = 'nti-chat-program-en';
            englishName.textContent = card.name_en;
            article.append(englishName);
          }
          if (Array.isArray(card.conditions) && card.conditions.length) {
            const conditions = document.createElement('ul');
            for (const condition of card.conditions) {
              const item = document.createElement('li');
              item.textContent = String(condition);
              conditions.append(item);
            }
            article.append(conditions);
          }
          const applyUrl = sourceUrl(card.apply_url);
          if (applyUrl) {
            const link = document.createElement('a');
            link.href = applyUrl.href;
            link.textContent = 'رابط التقديم';
            article.append(link);
          }
          cards.append(article);
        }
        if (cards.childElementCount) reply.append(cards);
      }
      if (turn.complaint && window.ntiComplaintMail) {
        if (!complaintState.has(turn)) complaintState.set(turn, {});
        reply.append(window.ntiComplaintMail.buildCard(document, turn.complaint, {
          state: complaintState.get(turn),
          copy: copyText,
          safeUrl: value => { const url = sourceUrl(value); return url || null; }
        }));
      }
      if (turn.askFeedback && window.ntiFeedback && (!turn.feedbackDone || feedbackCards.has(turn))) {
        if (!feedbackCards.has(turn)) feedbackCards.set(turn, window.ntiFeedback.buildCard(document, {
          sessionId,
          endpoint: window.ntiFeedback.endpointFor(window.NTI_CHAT_CONFIG),
          lang: /[\u0600-\u06FF]/.test(turn.answer ?? '') ? 'ar' : 'en',
          trigger: turn.feedbackTrigger || 'thanks',
          onDone: () => feedbackFinished(turn)
        }));
        reply.append(feedbackCards.get(turn));
      }
      const visibleChoices = (turn.choices ?? []).filter(choice => turn.browseTracks === true || choice?.kind === 'clarification' || choice?.id?.startsWith('account-'));
      if (index === turns.length - 1 && visibleChoices.length) {
        const options = document.createElement('div');
        options.className = 'nti-chat-choices';
        for (const choice of visibleChoices) {
          const button = document.createElement('button');
          button.type = 'button';
          button.textContent = choice.title;
          button.disabled = Boolean(active);
          button.onclick = () => ask(choice.question ?? '', choice.title, choice.id, turn.browseTracks === true || choice.control === 'browse', choice.control || '');
          options.append(button);
        }
        reply.append(options);
      }
      if (turn.sessionExpired && index === turns.length - 1) {
        const options = document.createElement('div');
        options.className = 'nti-chat-choices';
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'nti-chat-new-chat';
        button.textContent = /[\u0600-\u06FF]/.test(turn.question ?? '') ? 'ابدأ محادثة جديدة' : 'Start a new chat';
        button.disabled = Boolean(active);
        button.onclick = () => resetChat();
        options.append(button);
        reply.append(options);
      }
      history.append(question, reply);
      const followupText = renderedInterviewCards ? turn.answer : turn.followup;
      if (followupText) {
        const followupReply = document.createElement('div');
        followupReply.className = 'nti-chat-reply nti-iq-followup-bubble';
        followupReply.dir = /[\u0600-\u06FF]/.test(String(followupText)) ? 'rtl' : 'ltr';
        const followup = document.createElement('p');
        followup.className = 'nti-iq-followup';
        followup.textContent = followupText;
        followupReply.append(followup);
        history.append(followupReply);
      }
    }
  }

  function scrollToTurn() {
    scrollArea.scrollTop = scrollArea.scrollHeight;
  }

  async function readStream(response, turn) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let replySelection = '';
    while (true) {
      const {done, value} = await reader.read();
      buffer += done ? decoder.decode() + '\n' : decoder.decode(value, {stream: true});
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        const event = JSON.parse(payload);
        if (event.error) throw new Error('Stream failed');
        if (event.sources) turn.sources = event.sources;
        if (typeof event.selection === 'string') replySelection = event.selection;
        if (Array.isArray(event.choices) && event.choices.every(item => typeof item?.title === 'string' && typeof item?.id === 'string')) turn.choices = event.choices;
        const delta = event.response ?? event.choices?.[0]?.delta?.content;
        if (typeof delta === 'string') turn.answer += delta;
      }
      const nearBottom = scrollArea.scrollHeight - scrollArea.scrollTop - scrollArea.clientHeight < 48;
      render();
      if (nearBottom) scrollToTurn();
      if (done) break;
    }
    if (!turn.answer.trim()) throw new Error('Empty stream');
    return replySelection;
  }

  const cfg = window.NTI_CHAT_CONFIG || {};
  const apiBase = String(cfg.API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");
  const apiEndpoint = String(cfg.CHAT_ENDPOINT || "/chat");
  const requestTimeout = Number(cfg.REQUEST_TIMEOUT_MS) || 60000;
  // Technical error logs are for developers only: on a local backend or with NTI_CHAT_CONFIG.DEBUG = true.
  // Visitors on the live site get nothing in the console, only the friendly text in the chat.
  const debugLogs = cfg.DEBUG === true || /^(localhost|127\.0\.0\.1|\[::1\])$/.test(window.location?.hostname || '');
  const debugLog = (...args) => { if (debugLogs) console.error(...args); };
  // What the visitor reads when the backend answers 429. A long wait (a daily cap) is not counted out.
  function limitedMessage(response, arabic, voice) {
    const seconds = Number(response.headers?.get('retry-after'));
    const soon = seconds > 0 && seconds <= 90;
    if (arabic) {
      const what = voice ? 'رسايل صوتية كتير' : 'رسائل كتير';
      return 'بعتّ ' + what + ' ورا بعض. ' + (soon ? 'استنى ' + seconds + ' ثانية وجرّب تاني.' : 'جرّب تاني بعدين.');
    }
    const what = voice ? 'voice messages' : 'messages';
    return 'You sent too many ' + what + '. ' + (soon ? 'Please try again in ' + seconds + ' seconds.' : 'Please try again later.');
  }
  // Friendly user-facing chat error copy; technical details are logged to console only.
  // 410 is the one status whose backend detail is shown: it is our own "start a new chat" text.
  function friendlyChatError(arabic, { timedOut = false, aborted = false, status = 0, detail = '' } = {}) {
    if (status === 410) {
      if (typeof detail === 'string' && detail.trim()) return detail.trim();
      return arabic
        ? 'انتهت صلاحية هذه المحادثة. يرجى بدء محادثة جديدة.'
        : 'This chat session has expired. Please start a new conversation.';
    }
    if (timedOut) {
      return arabic
        ? 'استغرق الرد وقتًا أطول من المعتاد. يرجى المحاولة مرة أخرى.'
        : 'The request took too long. Please try again.';
    }
    if (aborted) {
      return arabic ? 'تم إيقاف الرد.' : 'Response stopped.';
    }
    if (status === 422) {
      return arabic
        ? 'يرجى التحقق من رسالتك والمحاولة مرة أخرى.'
        : 'Please check your message and try again.';
    }
    if (status === 503) {
      return arabic
        ? 'الخدمة مشغولة حاليًا. يرجى المحاولة مرة أخرى بعد قليل.'
        : 'The service is temporarily busy. Please try again shortly.';
    }
    return arabic
      ? 'عذرًا، حدث خطأ مؤقت أثناء معالجة طلبك. يرجى المحاولة مرة أخرى بعد قليل.'
      : 'Sorry, something went wrong while processing your request. Please try again shortly.';
  }
  const sessionKey = "nti-fastapi-session-id";
  const createSessionId = () => window.crypto?.randomUUID?.() || ("nti-" + Date.now() + "-" + Math.random().toString(16).slice(2));
  let sessionId = sessionStorage.getItem(sessionKey);
  if (!sessionId) {
    sessionId = createSessionId();
    sessionStorage.setItem(sessionKey, sessionId);
  }
  let sessionUsed = turns.length > 0;

  function terminateSession(id, { useBeacon = false } = {}) {
    if (!id || !apiBase) return;
    const encoded = encodeURIComponent(id);
    if (useBeacon && typeof navigator.sendBeacon === "function") {
      try { navigator.sendBeacon(apiBase + "/sessions/" + encoded + "/terminate"); return; } catch {}
    }
    try { fetch(apiBase + "/sessions/" + encoded, { method: "DELETE", keepalive: true }).catch(() => {}); } catch {}
  }

  window.addEventListener("pagehide", event => {
    if (event.persisted || !sessionId || !sessionUsed) return;
    const closingId = sessionId;
    sessionId = "";
    sessionUsed = false;
    try {
      sessionStorage.removeItem(sessionKey);
      sessionStorage.removeItem(storageKey);
    } catch {}
    terminateSession(closingId, { useBeacon: true });
  });

  async function ask(question, label = question, choice, browseTracks = false, control = '') {
    if (active || !label) return;
    const request = new AbortController();
    active = request;
    const turn = {question: label, answer: '', controlInput:Boolean(control || choice)};
    turns.push(turn);
    if (turns.length > 25) turns.shift();
    send.disabled = true;
    syncSend();
    stop.hidden = false;
    status.hidden = false;
    status.classList.add('nti-chat-processing');
    status.textContent = 'Waiting for reply…';
    render();
    scrollToTurn();
    let timedOut = false;
    let failedStatus = 0;
    let failedDetail = '';
    const isArabic = /[\u0600-\u06ff]/u.test(question);
    const timeoutId = setTimeout(() => {
      timedOut = true;
      request.abort();
    }, requestTimeout);
    try {
      if (!apiBase) throw new Error('Chat API base URL is not configured.');
      if (!sessionId) {
        sessionId = createSessionId();
        sessionStorage.setItem(sessionKey, sessionId);
      }
      sessionUsed = true;
      const endpoint = apiEndpoint.startsWith('/') ? apiEndpoint : '/' + apiEndpoint;
      const sendChat = () => fetch(apiBase + endpoint, {
        method: 'POST',
        signal: request.signal,
        headers: {'Content-Type':'application/json','Accept':'application/json'},
        body: JSON.stringify({
          session_id: sessionId,
          message: question,
          lang: isArabic ? 'ar' : 'en'
        })
      });
      let response = await sendChat();
      if (response.status === 410) {
        // Session expired or terminated on the backend: rotate to a fresh session_id and retry once.
        sessionId = createSessionId();
        sessionStorage.setItem(sessionKey, sessionId);
        response = await sendChat();
      }
      if (response.status === 429) {
        turn.answer = limitedMessage(response, isArabic, false);
        return;
      }
      const result = await response.json().catch(() => ({}));
      if (!response.ok) {
        failedStatus = response.status;
        const detail = result.detail ?? result.message ?? result.error;
        if (typeof detail === 'string') failedDetail = detail;
        throw new Error(typeof detail === 'string' ? detail : ('HTTP ' + response.status));
      }
      // The team backend's current test endpoint wraps ChatResponse in { response: ... }.
      // Keep compatibility with the future/public endpoint that returns ChatResponse directly.
      const chatResult = result.response && typeof result.response === 'object'
        ? result.response
        : result;
      if (typeof chatResult.answer !== 'string') {
        throw new Error('Malformed chat response: missing answer field.');
      }
      turn.answer = chatResult.answer;
      turn.sources = Array.isArray(chatResult.citations) ? chatResult.citations : [];
      turn.cards = Array.isArray(chatResult.cards) ? chatResult.cards : [];
      turn.interviewQuestions = (chatResult.interview_questions && typeof chatResult.interview_questions === 'object')
        ? chatResult.interview_questions
        : null;
      turn.followup = (typeof chatResult.followup === 'string' && chatResult.followup.trim())
        ? chatResult.followup.trim()
        : null;
      turn.refused = Boolean(chatResult.refused);
      turn.complaint = window.ntiComplaintMail?.normalizeDraft(chatResult.complaint) ?? null;
      turn.askFeedback = chatResult.ask_feedback === true;
      turn.profileMissing = Array.isArray(chatResult.profile_missing) ? chatResult.profile_missing : [];
      turn.replyKind = typeof chatResult.reply_kind === 'string' ? chatResult.reply_kind : null;
      // Backend clarification options use {label, value}; adapt them to widget buttons.
      turn.choices = Array.isArray(chatResult.options)
        ? chatResult.options
            .filter(option => typeof option?.label === 'string' && typeof option?.value === 'string')
            .map((option, index) => ({
              title: option.label,
              question: option.value,
              id: 'clarification-' + index,
              kind: 'clarification'
            }))
        : [];
    } catch (error) {
      if (!timedOut && !request.signal.aborted) {
        debugLog('[Ask NTI] Chat request failed:', error);
      }
      turn.answer = friendlyChatError(isArabic, {
        timedOut,
        aborted: request.signal.aborted,
        status: failedStatus,
        detail: failedDetail
      });
      // Still 410 after the automatic retry with a fresh session: offer a new chat instead of "try again".
      turn.sessionExpired = !timedOut && !request.signal.aborted && failedStatus === 410;
      turn.sources = [];
      turn.cards = [];
    } finally {
      clearTimeout(timeoutId);
      if (active === request) {
        active = undefined;
        send.disabled = false;
        syncSend();
        stop.hidden = true;
        status.hidden = true;
        save();
        render();
        scrollToTurn();
        armIdle();
      }
    }
  }

  stop.onclick = () => active?.abort();
  // The rating card comes before a new chat and after five quiet minutes; the visitor never loses
  // the conversation to it (a second click on "new chat" always starts the new chat).
  const idleMs = Number(cfg.FEEDBACK_IDLE_MS) || 300000;
  const resetDelayMs = Number(cfg.FEEDBACK_RESET_DELAY_MS) || 1200;
  let pendingReset = false;
  let idleTimer;
  const feedbackDone = () => turns.some(item => item.feedbackDone);
  function showFeedbackCard(trigger) {
    const last = turns[turns.length - 1];
    if (!window.ntiFeedback || active || !last?.answer || feedbackDone()) return false;
    if (!turns.some(item => item.askFeedback)) {
      last.askFeedback = true;
      last.feedbackTrigger = trigger;
      save();
      render();
    }
    scrollArea.scrollTop = scrollArea.scrollHeight;
    return true;
  }
  function armIdle() {
    clearTimeout(idleTimer);
    if (feedbackDone()) return;
    idleTimer = setTimeout(() => showFeedbackCard('idle'), idleMs);
  }
  function feedbackFinished(turn) {
    turn.feedbackDone = true;
    save();
    clearTimeout(idleTimer);
    if (pendingReset) setTimeout(() => { if (pendingReset) resetChat(); }, resetDelayMs);
  }
  byId('reset').onclick = () => {
    if (!pendingReset && showFeedbackCard('new_chat')) { pendingReset = true; return; }
    resetChat();
  };
  function resetChat() {
    pendingReset = false;
    clearTimeout(idleTimer);
    active?.abort();
    active = undefined;
    const oldSessionId = sessionId;
    turns = [];
    sessionStorage.removeItem(sessionKey);
    sessionId = createSessionId();
    sessionUsed = false;
    sessionStorage.setItem(sessionKey, sessionId);
    terminateSession(oldSessionId, { useBeacon: false });
    selection = '';
    conversationState = null;
    send.disabled = false;
    stop.hidden = true;
    status.hidden = true;
    input.value = '';
    syncSend();
    save();
    render();
    input.focus();
  }

  panel.querySelectorAll('.chat-suggestions button').forEach(button => {
    const control=button.dataset?.ntiControl??''; const id=button.dataset?.ntiChoice??'';
    button.onclick=()=>ask(button.textContent,button.textContent,id,control==='browse',control);
  });
  form.onsubmit = event => {
    event.preventDefault();
    if (active || !input.value.trim()) return;
    const question = input.value.trim();
    input.value = '';
    ask(question);
  };

  const sttEndpoint = String(cfg.STT_ENDPOINT || "/transcribe");
  const canRecordAudio = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (canRecordAudio) {
    let mediaRecorder = null;
    let mediaStream = null;
    let chunks = [];
    let recording = false;

    const resetMicUI = () => {
      recording = false;
      mic.setAttribute('aria-pressed', 'false');
      mic.setAttribute('aria-label', 'Use microphone');
      if (mediaStream) {
        mediaStream.getTracks().forEach(t => t.stop());
        mediaStream = null;
      }
    };

    const encodeWav16kMono = async blob => {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return null;
      const ctx = new AudioCtx();
      try {
        const arr = await blob.arrayBuffer();
        const decoded = await ctx.decodeAudioData(arr);
        const targetSr = 16000;
        const frameCount = Math.max(1, Math.ceil(decoded.duration * targetSr));
        const offline = new OfflineAudioContext(1, frameCount, targetSr);
        const src = offline.createBufferSource();
        src.buffer = decoded;
        src.connect(offline.destination);
        src.start(0);
        const rendered = await offline.startRendering();
        const pcm = rendered.getChannelData(0);
        const buffer = new ArrayBuffer(44 + pcm.length * 2);
        const view = new DataView(buffer);
        const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
        writeStr(0, 'RIFF');
        view.setUint32(4, 36 + pcm.length * 2, true);
        writeStr(8, 'WAVE');
        writeStr(12, 'fmt ');
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true);
        view.setUint16(22, 1, true);
        view.setUint32(24, targetSr, true);
        view.setUint32(28, targetSr * 2, true);
        view.setUint16(32, 2, true);
        view.setUint16(34, 16, true);
        writeStr(36, 'data');
        view.setUint32(40, pcm.length * 2, true);
        let offset = 44;
        for (let i = 0; i < pcm.length; i++, offset += 2) {
          const s = Math.max(-1, Math.min(1, pcm[i]));
          view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
        }
        return new Blob([view], { type: 'audio/wav' });
      } finally {
        try { await ctx.close(); } catch {}
      }
    };

    const uploadAudioForTranscription = async blob => {
      if (!blob || !blob.size) return;
      status.hidden = false;
      status.classList.add('nti-chat-processing');
      status.textContent = 'Transcribing voice input...';
      try {
        // Convert browser WebM/Opus to 16 kHz mono WAV so the backend decodes it without ffmpeg.
        let uploadBlob = blob;
        let filename = 'voice_input.wav';
        try {
          const wavBlob = await encodeWav16kMono(blob);
          if (wavBlob && wavBlob.size > 44) {
            uploadBlob = wavBlob;
          } else {
            const mime = blob.type || 'audio/webm';
            const ext = mime.includes('ogg') ? '.ogg' : (mime.includes('mp4') ? '.m4a' : (mime.includes('wav') ? '.wav' : '.webm'));
            filename = 'voice_input' + ext;
          }
        } catch {
          const mime = blob.type || 'audio/webm';
          const ext = mime.includes('ogg') ? '.ogg' : (mime.includes('mp4') ? '.m4a' : (mime.includes('wav') ? '.wav' : '.webm'));
          filename = 'voice_input' + ext;
        }
        const formData = new FormData();
        formData.append('file', uploadBlob, filename);
        formData.append('language', 'auto');
        const resp = await fetch(apiBase + sttEndpoint, { method: 'POST', body: formData });
        if (resp.status === 429) {
          // The spoken language is unknown before transcription: say it in both.
          status.hidden = false;
          status.classList.remove('nti-chat-processing');
          status.textContent = limitedMessage(resp, true, true) + ' / ' + limitedMessage(resp, false, true);
          return;
        }
        const data = await resp.json().catch(() => ({}));
        if (resp.status === 422) {
          // 422 detail is our own validation text (silent recording, too long, unreadable): show it.
          status.hidden = false;
          status.classList.remove('nti-chat-processing');
          status.textContent = (typeof data.detail === 'string' && data.detail.trim())
            ? data.detail.trim()
            : 'تعذّرت قراءة التسجيل. حاول التسجيل مرة أخرى. / Could not read the recording. Please record again.';
          return;
        }
        if (!resp.ok || !data.success) {
          throw new Error(data.detail || data.error || 'Transcription failed');
        }
        const text = String(data.transcription || '').trim();
        status.hidden = true;
        status.classList.remove('nti-chat-processing');
        if (text) {
          input.value = text.slice(0, 500);
          syncSend();
          input.focus();
        } else {
          status.hidden = false;
          status.textContent = 'لم يتم التقاط صوت واضح. حاول مرة أخرى. / No speech detected. Please try again.';
        }
      } catch (err) {
        debugLog('[Ask NTI] Voice transcription failed:', err);
        status.hidden = false;
        status.classList.remove('nti-chat-processing');
        status.textContent = 'تعذّر تحويل الصوت إلى نص حاليًا. حاول مرة أخرى أو اكتب سؤالك. / Could not transcribe audio right now. Please try again or type your question.';
      }
    };

    mic.onclick = async () => {
      if (recording && mediaRecorder) {
        try { mediaRecorder.stop(); } catch {}
        return;
      }
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        chunks = [];
        mediaRecorder = new MediaRecorder(mediaStream);
        mediaRecorder.ondataavailable = e => { if (e.data && e.data.size > 0) chunks.push(e.data); };
        mediaRecorder.onstop = () => {
          const blob = new Blob(chunks, { type: mediaRecorder?.mimeType || 'audio/webm' });
          resetMicUI();
          uploadAudioForTranscription(blob);
        };
        mediaRecorder.start();
        recording = true;
        mic.setAttribute('aria-pressed', 'true');
        mic.setAttribute('aria-label', 'Stop listening');
        status.hidden = false;
        status.classList.add('nti-chat-processing');
        status.textContent = 'Listening... click microphone again to stop.';
      } catch {
        resetMicUI();
        status.hidden = false;
        status.classList.remove('nti-chat-processing');
        status.textContent = 'Microphone unavailable. You can type your question.';
      }
    };
  } else if (SpeechRecognition) {
    const recognition = new SpeechRecognition();
    let listening = false;
    recognition.lang = /^ar\b/.test(navigator.language) ? 'ar-EG' : 'en-US';
    recognition.onstart = () => {
      listening = true;
      mic.setAttribute('aria-pressed', 'true');
      mic.setAttribute('aria-label', 'Stop listening');
    };
    recognition.onend = () => {
      listening = false;
      mic.setAttribute('aria-pressed', 'false');
      mic.setAttribute('aria-label', 'Use microphone');
    };
    recognition.onresult = event => {
      input.value = event.results[0][0].transcript.slice(0, 500);
      syncSend();
      input.focus();
    };
    recognition.onerror = () => {
      if (active) return;
      status.hidden = false;
      status.classList.remove('nti-chat-processing');
      status.textContent = 'Microphone unavailable. You can type your question.';
    };
    mic.onclick = () => {
      try { if (listening) recognition.stop(); else recognition.start(); } catch {}
    };
  } else {
    mic.disabled = true;
    mic.title = 'Voice input is unavailable in this browser';
    mic.setAttribute('aria-label', mic.title);
  }
  history.addEventListener('click', event => {
    const anchor = event.target.closest('a[href]');
    if (!anchor || anchor.getAttribute('href')?.startsWith('mailto:')) return;
    const resolved = sourceUrl(anchor.href);
    if (!resolved) return;
    if (resolved.href !== anchor.href) anchor.href = resolved.href;
    const track = /^#track-([1-9]\d*)$/.exec(resolved.hash);
    if (track && resolved.pathname === location.pathname && resolved.search === location.search) {
      if (location.hash === resolved.hash) {
        event.preventDefault();
        document.querySelector('.courseLinks a[data-target="' + track[1] + '"]')?.click();
      }
      return;
    }
    const modalHash = /^#modal-([A-Za-z0-9_-]+)$/.exec(resolved.hash);
    if (modalHash && resolved.pathname === location.pathname && resolved.search === location.search) {
      if (location.hash === resolved.hash && window.bootstrap?.Modal) {
        const modal = document.getElementById(modalHash[1]);
        if (modal && modal.classList.contains('modal')) {
          event.preventDefault();
          window.bootstrap.Modal.getOrCreateInstance(modal).show();
        }
      }
    }
  });

  syncSend();
  save();
  render();
})();

