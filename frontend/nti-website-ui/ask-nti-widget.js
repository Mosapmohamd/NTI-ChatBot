(() => {
(() => {
  if (document.getElementById("nti-chat-preview")) return;
  const style = document.createElement("link");
  style.rel = "stylesheet";
  style.href = "/ask-nti-chat-hd.css?v=8";
  if (!document.querySelector('link[href^="/ask-nti-chat-hd.css"]')) document.head.append(style);
  document.body.insertAdjacentHTML("beforeend", "<aside class=\"nti-chat-preview\" id=\"nti-chat-preview\" aria-label=\"Ask NTI\" hidden>\n<header><span class=\"nti-chat-icon\" aria-hidden=\"true\"></span><strong>Ask NTI</strong><button type=\"button\" id=\"nti-chat-reset\" aria-label=\"محادثة جديدة\" title=\"محادثة جديدة\"><span class=\"nti-control-icon\" aria-hidden=\"true\">&#xf2ea;</span></button><button type=\"button\" id=\"nti-chat-close\" aria-label=\"تصغير Ask NTI\" title=\"تصغير\"><span class=\"nti-control-icon\" aria-hidden=\"true\">&#xf068;</span></button></header>\n<div class=\"chat-body\"><p>أقدر أساعدك إزاي؟</p>\n<div class=\"chat-suggestions\"><button type=\"button\" data-nti-control=\"browse\" data-nti-choice=\"browse\">إيه البرامج والمسارات التدريبية المتاحة؟</button><button type=\"button\">إيه الفرق بين HireReady - Upskilling - Creativa؟</button><button type=\"button\">إيه شروط التقديم في برامج HireReady؟</button><button type=\"button\">مقرات المعهد</button></div>\n<div id=\"nti-chat-history\" aria-label=\"Conversation\"></div><p hidden role=\"status\" id=\"nti-chat-status\" dir=\"auto\"></p><ul id=\"nti-chat-sources\" hidden></ul></div>\n<form id=\"nti-chat-form\" data-demo-form><input aria-label=\"اكتب سؤالك\" placeholder=\"اكتب سؤالك هنا\" dir=\"auto\" required maxlength=\"500\"><button type=\"button\" id=\"nti-chat-mic\" aria-label=\"استخدم الميكروفون\" title=\"استخدم الميكروفون\"><span class=\"nti-control-icon\" aria-hidden=\"true\">&#xf130;</span></button><button type=\"submit\" hidden aria-label=\"إرسال\" title=\"إرسال\"><span class=\"nti-control-icon\" aria-hidden=\"true\">&#xf062;</span></button><button type=\"button\" id=\"nti-chat-stop\" aria-label=\"إيقاف الرد\" title=\"إيقاف الرد\" hidden><span class=\"nti-control-icon\" aria-hidden=\"true\">&#xf0c8;</span></button></form>\n</aside>\n<button type=\"button\" class=\"nti-chat-reopen\" id=\"nti-chat-reopen\" aria-controls=\"nti-chat-preview\" aria-expanded=\"false\"><span class=\"nti-chat-icon\" aria-hidden=\"true\"></span>Ask NTI</button>");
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
    let list;
    for (const line of text.split('\n').map(line => line.trim()).filter(Boolean)) {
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
      const rendered = (item ? item[3] : line.replace(/^#{1,6}\s+/, '')).replace(/\*\*([^*]+)\*\*/g, '$1');
      function appendPlain(value) {
        let offset = 0;
        if (inline) for (const hit of value.matchAll(inline)) {
          const url = titles.get(hit[0].toLowerCase());
          if (!url) continue;
          appendText(node, value.slice(offset,hit.index));
          const link = document.createElement('a');
          link.href = url.href;
          link.className = 'nti-chat-inline-track';
          appendText(link,hit[0]);
          node.append(link);
          used.add(sourceKey(url));
          offset = hit.index + hit[0].length;
        }
        appendText(node, value.slice(offset));
      }
      const markdownLink = /\[([^\]]+)\]\(([^)\s]+)\)/g;
      let offset = 0;
      for (const hit of rendered.matchAll(markdownLink)) {
        appendPlain(rendered.slice(offset,hit.index));
        const url = sourceUrl(hit[2]);
        if (url) {
          const link = document.createElement('a');
          link.href = url.href;
          link.className = 'nti-chat-inline-link';
          appendText(link,hit[1]);
          node.append(link);
          used.add(sourceKey(url));
        } else appendText(node,hit[1]);
        offset = hit.index + hit[0].length;
      }
      appendPlain(rendered.slice(offset));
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

  function safeExternalUrl(value) {
    if (typeof value !== 'string') return null;
    const trimmed = value.trim();
    if (!trimmed || /[\s\x00-\x1f\x7f]/.test(trimmed)) return null;
    try {
      const url = new URL(trimmed);
      if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password) return null;
      const host = (url.hostname || '').toLowerCase().replace(/\.$/, '');
      if (!host || !host.includes('.')) return null;
      if (
        host === 'localhost' ||
        host.endsWith('.localhost') ||
        host.endsWith('.local') ||
        host.endsWith('.internal') ||
        /^(?:127\.|10\.|192\.168\.|169\.254\.|0\.|172\.(?:1[6-9]|2\d|3[01])\.)/.test(host)
      ) {
        if (typeof location !== 'undefined' && url.origin === location.origin) {
          return { url, isExternal: false };
        }
        return null;
      }
      const isNti =
        (typeof location !== 'undefined' && url.origin === location.origin) ||
        host === 'nti.sci.eg' ||
        host.endsWith('.nti.sci.eg');
      if (isNti) {
        const resolved = sourceUrl(trimmed);
        return resolved ? { url: resolved, isExternal: false } : { url, isExternal: false };
      }
      return { url, isExternal: true };
    } catch {
      return null;
    }
  }

  const INTERVIEW_PLATFORM_LABELS = {
    'verticalinstitute.com': 'Vertical Institute',
    'linkedin.com': 'LinkedIn',
    'lnkd.in': 'LinkedIn',
    'reddit.com': 'Reddit',
    'redd.it': 'Reddit',
    'facebook.com': 'Facebook',
    'fb.com': 'Facebook',
    'glassdoor.com': 'Glassdoor',
    'glassdoor.co.uk': 'Glassdoor',
    'medium.com': 'Medium',
    'quora.com': 'Quora',
    'youtube.com': 'YouTube',
    'youtu.be': 'YouTube',
    'github.com': 'GitHub',
    'stackoverflow.com': 'Stack Overflow',
    'stackexchange.com': 'Stack Exchange',
    'refontelearning.com': 'Refonte Learning',
    'futurense.com': 'Futurense',
    'geeksforgeeks.org': 'GeeksforGeeks',
    'interviewbit.com': 'InterviewBit',
    'simplilearn.com': 'Simplilearn',
    'coursera.org': 'Coursera',
    'kaggle.com': 'Kaggle',
    'wuzzuf.net': 'Wuzzuf',
    'indeed.com': 'Indeed',
    'x.com': 'X',
    'twitter.com': 'X',
    't.me': 'Telegram',
    'nti.sci.eg': 'NTI Official',
  };

  function formatSourceLabel(rawName, urlObj) {
    const cleaned = String(rawName || '').trim();
    const host = (urlObj?.hostname || '').toLowerCase().replace(/^www\./, '');
    if (host) {
      for (const [suffix, label] of Object.entries(INTERVIEW_PLATFORM_LABELS)) {
        if (host === suffix || host.endsWith('.' + suffix)) return label;
      }
    }
    if (cleaned && !cleaned.includes('.') && !/^https?:\/\//i.test(cleaned)) {
      return cleaned;
    }
    const domain = (cleaned || host).toLowerCase().replace(/^https?:\/\//i, '').replace(/^www\./, '').split('/')[0];
    if (domain) {
      for (const [suffix, label] of Object.entries(INTERVIEW_PLATFORM_LABELS)) {
        if (domain === suffix || domain.endsWith('.' + suffix)) return label;
      }
      const core = domain.split('.')[0] || domain;
      return core
        .split(/[-_]+/)
        .filter(Boolean)
        .map(part => part.charAt(0).toUpperCase() + part.slice(1))
        .join(' ') || domain;
    }
    return 'Source';
  }

  function createSvgIcon(kind) {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 16 16');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('aria-hidden', 'true');
    if (kind === 'arrow') {
      svg.setAttribute('class', 'nti-iv-svg-arrow');
      const path = document.createElementNS(ns, 'path');
      path.setAttribute('d', 'M5 11L11 5M6.5 5H11V9.5');
      path.setAttribute('stroke', 'currentColor');
      path.setAttribute('stroke-width', '1.7');
      path.setAttribute('stroke-linecap', 'round');
      path.setAttribute('stroke-linejoin', 'round');
      svg.append(path);
    } else {
      svg.setAttribute('class', 'nti-iv-svg-globe');
      const circle = document.createElementNS(ns, 'circle');
      circle.setAttribute('cx', '8');
      circle.setAttribute('cy', '8');
      circle.setAttribute('r', '6');
      circle.setAttribute('stroke', 'currentColor');
      circle.setAttribute('stroke-width', '1.35');
      const path = document.createElementNS(ns, 'path');
      path.setAttribute('d', 'M2.3 8H13.7M8 2C9.7 3.7 10.5 5.8 10.5 8C10.5 10.2 9.7 12.3 8 14C6.3 12.3 5.5 10.2 5.5 8C5.5 5.8 6.3 3.7 8 2Z');
      path.setAttribute('stroke', 'currentColor');
      path.setAttribute('stroke-width', '1.2');
      svg.append(circle, path);
    }
    return svg;
  }

  function detectTextDir(text) {
    return /[\u0600-\u06FF\u0590-\u05FF]/.test(String(text || '')) ? 'rtl' : 'ltr';
  }

  function parseInterviewResponse(answer, citations = []) {
    if (typeof answer !== 'string' || !answer.trim()) return null;
    const isInterview =
      /\*\*(?:أسئلة من تجارب مقابلات فعلية|أسئلة من تجارب مقابلات مرتبطة بـ NTI|أسئلة شائعة مرتبطة بالتراك|Actual Interview Questions|Common Track-Specific Interview Questions)/i.test(answer);
    if (!isInterview) return null;

    const lines = answer.split(/\r?\n/);
    const sections = [];
    let partialNote = null;
    let currentSection = null;
    let lastItem = null;

    const headerRe = /^\*\*([^*]+)\*\*(?:\s*\((.+)\))?\s*:?\s*$/;
    const linkedQRe = /^(\d+)\.\s+\[((?:\\.|[^\]])+)\]\(([^)\s]+)\)(?:\s+\[↗\]\(([^)\s]+)\))?\s*$/;
    const plainQRe = /^(\d+)\.\s+(.+)$/;
    const metaRe = /^(?:المصدر|Source(?:\s*\/\s*المصدر)?)\s*:\s*(.+)$/i;

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;

      if (!currentSection && /^(?:ملاحظة:|Note:)/i.test(line)) {
        partialNote = line;
        continue;
      }

      const headerMatch = headerRe.exec(line);
      if (headerMatch) {
        const rawHeader = headerMatch[1].trim();
        const targetLabel = (headerMatch[2] || '').trim();
        const isCommon = /شائعة|Common Track-Specific/i.test(rawHeader);
        const parts = rawHeader.split(/\s*\/\s*/).map(p => p.trim()).filter(Boolean);
        let titleEn = '';
        let titleAr = '';
        for (const p of parts) {
          if (/[\u0600-\u06FF]/.test(p)) titleAr = titleAr || p;
          else titleEn = titleEn || p;
        }
        currentSection = {
          kind: isCommon ? 'common' : 'actual',
          rawHeader,
          titleAr,
          titleEn,
          targetLabel,
          note: null,
          items: [],
        };
        sections.push(currentSection);
        lastItem = null;
        continue;
      }

      if (currentSection && !currentSection.items.length && /^_.*_$/.test(line)) {
        currentSection.note = line.slice(1, -1).trim();
        continue;
      }

      if (currentSection) {
        const linkedMatch = linkedQRe.exec(line);
        if (linkedMatch) {
          const number = Number(linkedMatch[1]);
          const qText = linkedMatch[2].replace(/\\(\[|\])/g, '$1').trim();
          const rawUrl = linkedMatch[4] || linkedMatch[3];
          const resolved = safeExternalUrl(rawUrl);
          lastItem = {
            number,
            text: qText,
            url: resolved ? resolved.url : null,
            isExternal: resolved ? resolved.isExternal : false,
            sources: [],
            badge: null,
          };
          currentSection.items.push(lastItem);
          continue;
        }

        const metaMatch = metaRe.exec(line);
        if (metaMatch && lastItem) {
          const body = metaMatch[1].trim();
          const segments = body.split(/\s*·\s*/).map(s => s.trim()).filter(Boolean);
          const sourceSeg = segments[0] || '';
          const badgeSeg = segments.slice(1).join(' · ');

          // Parse explicit markdown source links if multiple sources are listed on the meta line.
          const mdLinks = [...sourceSeg.matchAll(/\[([^\]]+)\]\(([^)\s]+)\)/g)];
          if (mdLinks.length) {
            for (const m of mdLinks) {
              const res = safeExternalUrl(m[2]);
              if (res) {
                lastItem.sources.push({
                  label: formatSourceLabel(m[1], res.url),
                  url: res.url,
                  isExternal: res.isExternal,
                  domain: res.url.hostname.replace(/^www\./, ''),
                });
              }
            }
          } else if (lastItem.url) {
            lastItem.sources.push({
              label: formatSourceLabel(sourceSeg, lastItem.url),
              url: lastItem.url,
              isExternal: lastItem.isExternal,
              domain: lastItem.url.hostname.replace(/^www\./, ''),
            });
          } else if (sourceSeg) {
            lastItem.sources.push({
              label: formatSourceLabel(sourceSeg, null),
              url: null,
              isExternal: false,
              domain: sourceSeg,
            });
          }

          if (badgeSeg) {
            const isVerified = /Page Verified|تم التحقق من الصفحة/i.test(badgeSeg);
            const isSnippet = /Snippet Only|مقتطف فقط/i.test(badgeSeg);
            lastItem.badge = {
              text: badgeSeg,
              status: isVerified ? 'verified' : isSnippet ? 'snippet' : 'partial',
            };
          }
          continue;
        }

        const plainMatch = plainQRe.exec(line);
        if (plainMatch) {
          lastItem = {
            number: Number(plainMatch[1]),
            text: plainMatch[2].trim(),
            url: null,
            isExternal: false,
            sources: [],
            badge: null,
          };
          currentSection.items.push(lastItem);
          continue;
        }
      }
    }

    if (!sections.length || !sections.some(s => s.items.length > 0)) return null;

    // Ensure every question with a URL has at least one source chip even if meta line was absent.
    for (const sec of sections) {
      for (const item of sec.items) {
        if (!item.sources.length && item.url) {
          item.sources.push({
            label: formatSourceLabel('', item.url),
            url: item.url,
            isExternal: item.isExternal,
            domain: item.url.hostname.replace(/^www\./, ''),
          });
        }
      }
    }

    // Deduplicate all response-level sources from citations (preserving exact URLs).
    const responseSources = [];
    const seenUrls = new Set();
    for (const cite of Array.isArray(citations) ? citations : []) {
      const res = safeExternalUrl(cite?.url);
      if (!res) continue;
      const key = res.url.href;
      if (seenUrls.has(key)) continue;
      seenUrls.add(key);
      responseSources.push({
        label: formatSourceLabel('', res.url),
        title: typeof cite?.title === 'string' && cite.title.trim() ? cite.title.trim() : formatSourceLabel('', res.url),
        url: res.url,
        isExternal: res.isExternal,
        domain: res.url.hostname.replace(/^www\./, ''),
      });
    }

    return { partialNote, sections, responseSources };
  }

  function createSourceChip(src, isArabic) {
    if (!src.url) {
      const span = document.createElement('span');
      span.className = 'nti-iv-chip nti-iv-chip-static';
      span.dir = 'ltr';
      span.textContent = src.label;
      return span;
    }
    const chip = document.createElement('a');
    chip.className = 'nti-iv-chip';
    chip.href = src.url.href;
    chip.dir = 'ltr';
    if (src.isExternal) {
      chip.target = '_blank';
      chip.rel = 'noopener noreferrer';
    }
    chip.title = src.title || src.url.href;
    chip.setAttribute('aria-label', (isArabic ? 'فتح المصدر: ' : 'Open source: ') + src.label);
    chip.append(createSvgIcon('globe'));
    const label = document.createElement('span');
    label.className = 'nti-iv-chip-label';
    label.textContent = src.label;
    chip.append(label);
    return chip;
  }

  function createSourceChipGroup(sources, isArabic) {
    const wrap = document.createElement('div');
    wrap.className = 'nti-iv-chip-group';
    if (!sources.length) return wrap;

    const primaryRow = document.createElement('div');
    primaryRow.className = 'nti-iv-chip-row';
    primaryRow.append(createSourceChip(sources[0], isArabic));

    if (sources.length > 1) {
      const extraCount = sources.length - 1;
      const moreBtn = document.createElement('button');
      moreBtn.type = 'button';
      moreBtn.className = 'nti-iv-chip-more';
      moreBtn.dir = 'ltr';
      moreBtn.textContent = '+' + extraCount;
      moreBtn.setAttribute('aria-expanded', 'false');
      moreBtn.setAttribute(
        'aria-label',
        isArabic ? `عرض ${extraCount} مصادر إضافية` : `Show ${extraCount} more sources`
      );

      const drawer = document.createElement('div');
      drawer.className = 'nti-iv-chip-drawer';
      drawer.hidden = true;
      for (const extra of sources.slice(1)) {
        drawer.append(createSourceChip(extra, isArabic));
      }

      moreBtn.addEventListener('click', event => {
        event.stopPropagation();
        const expanded = drawer.hidden;
        drawer.hidden = !expanded;
        moreBtn.setAttribute('aria-expanded', String(expanded));
        moreBtn.classList.toggle('is-open', expanded);
      });

      primaryRow.append(moreBtn);
      wrap.append(primaryRow, drawer);
    } else {
      wrap.append(primaryRow);
    }
    return wrap;
  }

  function renderInterviewResponse(container, parsed, userQuestion = '') {
    const isArabic = detectTextDir(userQuestion) === 'rtl' || parsed.sections.some(s => Boolean(s.titleAr));
    container.replaceChildren();
    container.classList.add('nti-iv-reply');
    container.dir = isArabic ? 'rtl' : 'ltr';

    if (parsed.partialNote) {
      const alert = document.createElement('p');
      alert.className = 'nti-iv-partial-note';
      alert.dir = detectTextDir(parsed.partialNote);
      alert.textContent = parsed.partialNote;
      container.append(alert);
    }

    for (const section of parsed.sections) {
      const secEl = document.createElement('section');
      secEl.className = 'nti-iv-section nti-iv-section-' + section.kind;

      const header = document.createElement('div');
      header.className = 'nti-iv-header';

      const titleRow = document.createElement('div');
      titleRow.className = 'nti-iv-title-row';

      const kindPill = document.createElement('span');
      kindPill.className = 'nti-iv-kind-pill nti-iv-kind-' + section.kind;
      kindPill.textContent =
        section.kind === 'actual'
          ? (isArabic ? 'تجارب فعلية' : 'Actual Interviews')
          : (isArabic ? 'أسئلة شائعة' : 'Common Questions');
      titleRow.append(kindPill);

      if (section.targetLabel) {
        const targetPill = document.createElement('span');
        targetPill.className = 'nti-iv-target-pill';
        targetPill.dir = 'ltr';
        targetPill.textContent = section.targetLabel;
        titleRow.append(targetPill);
      }
      header.append(titleRow);

      const mainTitle = document.createElement('h4');
      mainTitle.className = 'nti-iv-title';
      const chosenTitle = isArabic
        ? (section.titleAr || section.titleEn || section.rawHeader)
        : (section.titleEn || section.titleAr || section.rawHeader);
      mainTitle.dir = detectTextDir(chosenTitle);
      mainTitle.textContent = chosenTitle;
      header.append(mainTitle);

      if (section.note) {
        const noteParts = section.note.split(/\s*\/\s*/).map(p => p.trim()).filter(Boolean);
        let chosenNote = section.note;
        if (noteParts.length > 1) {
          const arPart = noteParts.find(p => /[\u0600-\u06FF]/.test(p));
          const enPart = noteParts.find(p => !/[\u0600-\u06FF]/.test(p));
          chosenNote = isArabic ? (arPart || noteParts[0]) : (enPart || noteParts[0]);
        }
        const noteEl = document.createElement('p');
        noteEl.className = 'nti-iv-disclaimer';
        noteEl.dir = detectTextDir(chosenNote);
        noteEl.textContent = chosenNote;
        header.append(noteEl);
      }

      secEl.append(header);

      const listEl = document.createElement('ol');
      listEl.className = 'nti-iv-list';

      for (const item of section.items) {
        const card = document.createElement('li');
        card.className = 'nti-iv-card';

        const qRow = document.createElement('div');
        qRow.className = 'nti-iv-q-row';
        const qDir = detectTextDir(item.text);
        qRow.dir = qDir;

        const num = document.createElement('span');
        num.className = 'nti-iv-num';
        num.textContent = String(item.number);

        const qText = document.createElement('div');
        qText.className = 'nti-iv-q-text';
        qText.dir = qDir;
        qText.textContent = item.text;

        qRow.append(num, qText);

        if (item.url) {
          const arrow = document.createElement('a');
          arrow.className = 'nti-iv-arrow';
          arrow.href = item.url.href;
          if (item.isExternal) {
            arrow.target = '_blank';
            arrow.rel = 'noopener noreferrer';
          }
          const primaryLabel = item.sources[0]?.label || formatSourceLabel('', item.url);
          arrow.title = (isArabic ? 'فتح المصدر: ' : 'Open source: ') + primaryLabel;
          arrow.setAttribute('aria-label', arrow.title);
          arrow.append(createSvgIcon('arrow'));
          qRow.append(arrow);
        }

        card.append(qRow);

        const metaRow = document.createElement('div');
        metaRow.className = 'nti-iv-meta';
        metaRow.dir = isArabic ? 'rtl' : 'ltr';

        if (item.sources.length) {
          metaRow.append(createSourceChipGroup(item.sources, isArabic));
        }

        if (item.badge) {
          const badge = document.createElement('span');
          badge.className = 'nti-iv-badge nti-iv-badge-' + item.badge.status;
          let badgeText = item.badge.text;
          const badgeParts = badgeText.split(/\s*\/\s*/).map(p => p.trim()).filter(Boolean);
          if (badgeParts.length > 1) {
            const arB = badgeParts.find(p => /[\u0600-\u06FF]/.test(p));
            const enB = badgeParts.find(p => !/[\u0600-\u06FF]/.test(p));
            badgeText = isArabic ? (arB || badgeParts[0]) : (enB || badgeParts[0]);
          }
          badge.dir = detectTextDir(badgeText);
          badge.textContent = badgeText;
          metaRow.append(badge);
        }

        if (metaRow.childElementCount) card.append(metaRow);
        listEl.append(card);
      }

      secEl.append(listEl);
      container.append(secEl);
    }

    if (parsed.responseSources.length > 1) {
      const footer = document.createElement('div');
      footer.className = 'nti-iv-sources-footer';
      footer.dir = isArabic ? 'rtl' : 'ltr';
      const label = document.createElement('span');
      label.className = 'nti-iv-sources-label';
      label.textContent = isArabic ? 'المصادر:' : 'Sources:';
      footer.append(label, createSourceChipGroup(parsed.responseSources, isArabic));
      container.append(footer);
    }

    return true;
  }

  if (typeof window !== 'undefined') {
    window.__NTI_WIDGET_INTERVIEW__ = {
      safeExternalUrl,
      formatSourceLabel,
      detectTextDir,
      parseInterviewResponse,
      renderInterviewResponse,
      createSourceChipGroup,
    };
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
      const parsedInterview = inlineTrackLinks ? null : parseInterviewResponse(turn.answer || '', turn.sources);
      const renderedInterview = parsedInterview ? renderInterviewResponse(reply, parsedInterview, turn.question) : false;
      if (parsedInterview && typeof console !== 'undefined' && console.debug) {
        const parsedQuestions = parsedInterview.sections.reduce((acc, s) => acc + s.items.length, 0);
        const validUrls = parsedInterview.sections.reduce((acc, s) => acc + s.items.filter(i => Boolean(i.url)).length, 0);
        console.debug('[AskNTI:InterviewUI]', {
          detected: true,
          renderer: renderedInterview ? 'interview' : 'markdown',
          parseSucceeded: Boolean(parsedInterview),
          questionsParsed: parsedQuestions,
          validSourceUrls: validUrls,
          insertedIntoReply: renderedInterview && reply.classList.contains('nti-iv-reply'),
          markdownBypassed: renderedInterview,
        });
      }
      const usedLinks = (inlineTrackLinks || renderedInterview) ? new Set() : format(reply, turn.answer || '', turn.sources, turn.contacts);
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
      if (!renderedInterview && turn.sources?.length) {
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
      history.append(question, reply);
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
    const timeoutId = setTimeout(() => {
      timedOut = true;
      request.abort();
    }, requestTimeout);
    try {
      if (!apiBase) throw new Error('لم يتم ضبط عنوان FastAPI في إعدادات الشات.');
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
          lang: /[\u0600-\u06ff]/u.test(question) ? 'ar' : 'en'
        })
      });
      let response = await sendChat();
      if (response.status === 410) {
        // Session expired or terminated on the backend: rotate to a fresh session_id and retry once.
        sessionId = createSessionId();
        sessionStorage.setItem(sessionKey, sessionId);
        response = await sendChat();
      }
      const result = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = result.detail ?? result.message ?? result.error;
        throw new Error(typeof detail === 'string' ? detail : ('HTTP ' + response.status));
      }
      // The team backend's current test endpoint wraps ChatResponse in { response: ... }.
      // Keep compatibility with the future/public endpoint that returns ChatResponse directly.
      const chatResult = result.response && typeof result.response === 'object'
        ? result.response
        : result;
      if (typeof chatResult.answer !== 'string') {
        throw new Error('استجابة FastAPI لا تحتوي على answer داخل ChatResponse.');
      }
      turn.answer = chatResult.answer;
      turn.sources = Array.isArray(chatResult.citations) ? chatResult.citations : [];
      turn.cards = Array.isArray(chatResult.cards) ? chatResult.cards : [];
      turn.refused = Boolean(chatResult.refused);
      turn.complaint = window.ntiComplaintMail?.normalizeDraft(chatResult.complaint) ?? null;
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
      turn.answer = timedOut
        ? 'انتهت مهلة الاتصال. حاول مرة أخرى.'
        : request.signal.aborted
          ? 'تم إيقاف الرد.'
          : ('تعذر الاتصال بخدمة المحادثة: ' + (error?.message || 'خطأ غير معروف') + '. تأكد أن FastAPI يعمل وأن CORS يسمح بعنوان الموقع.');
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
      }
    }
  }

  stop.onclick = () => active?.abort();
  byId('reset').onclick = () => {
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
  };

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

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRecognition) {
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
    if (anchor.target === '_blank' || anchor.classList.contains('nti-iv-chip') || anchor.classList.contains('nti-iv-arrow')) return;
    const resolved = sourceUrl(anchor.href);
    if (!resolved) return;
    if (resolved.href !== anchor.href) anchor.href = resolved.href;
    const track = /^#track-([1-9]\d*)$/.exec(resolved.hash);
    if (track && resolved.pathname === location.pathname && resolved.search === location.search) {
      if (location.hash === resolved.hash) {
        event.preventDefault();
        document.querySelector('.courseLinks a[data-target="' + track[1] + '"]')?.click();
      }
    }
  });

  syncSend();
  save();
  render();
})();

