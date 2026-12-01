#!/usr/bin/env python3
"""markdown_converter.py - clean NTI Markdown -> JSONL (one fixed schema).

Rules do the structure. An LLM is NOT used here: every field is extracted
deterministically, so the same input always gives the same output.
Outputs (in --out):
  nti_records.jsonl  full snapshot of current records
  nti_delta.jsonl    upserts + tombstones since the last manifest
  manifest.json      id -> section_hash (drives incremental re-ingestion)
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urljoin

import yaml

SCHEMA_VERSION = 1
HEAD = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
PART_RE = re.compile(r"^##\s+Part\s*\d", re.I)
BIZ_TAIL = re.compile(r"^###\s+Module Name:\s*Business Skills", re.I)
SOFT_RE = re.compile(
    r"Career development|Professional Skills|Landing Your Freelance|"
    r"Business Skills|English Language and Soft Skills|Soft Skills", re.I)
NOISE = [
    r"^Terms\s*\nand Conditions\s*$", r"^Terms and Conditions\s*$",
    r"^Industry Partners\s*$", r"^\*\(See details above\)\*\s*$",
    r"^### Key:\s*$", r"^\* Green: Official Contents\s*$",
]
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}
EXAM = re.compile(
    r"\b(?:H\d{2}-\d{3}|EX\d{3}|\d{3}-\d{3}|(?:CLF|SAA|SCS)-C\d{2}|"
    r"2V0-\d{2}\.\d{2}|71200X|77200X)\b")
VENDORS = {
    "Cisco": "Cisco", "Huawei": "Huawei", "AWS": "AWS", "Amazon": "AWS",
    "Red Hat": "Red Hat", "RedHat": "Red Hat", "Fortinet": "Fortinet",
    "FortiGate": "Fortinet", "VMware": "VMware", "Microsoft": "Microsoft",
    "Sophos": "Sophos", "IBM": "IBM", "Avaya": "Avaya", "Adobe": "Adobe",
    "Splunk": "Splunk", "EC-Council": "EC-Council", "HashiCorp": "HashiCorp",
}


def sha(s, n=16):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


# ---------------------------------------------------------------- parsing
def parse_doc(path):
    raw = path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", raw, re.S)
    meta = yaml.safe_load(m.group(1)) if m else {}
    body = raw[m.end():] if m else raw
    for p in NOISE:
        body = re.sub(p, "", body, flags=re.M)
    body = re.sub(r"\n{3,}", "\n\n", body)
    meta = {k: str(v) for k, v in meta.items()}
    return {"id": path.stem, "meta": meta, "lines": body.splitlines()}


def split_regions(lines):
    t = next((i for i, l in enumerate(lines)
              if re.match(r"^##\s+Available Tracks", l)), None)
    b = next((i for i, l in enumerate(lines)
              if re.match(r"^##\s+By Location", l)), None)
    pre_end = t if t is not None else (b if b is not None else len(lines))
    tracks = lines[t + 1: b if b is not None else len(lines)] if t is not None else []
    locs = lines[b + 1:] if b is not None else []
    return lines[:pre_end], tracks, locs


def split_sections(lines):
    sections, stack, buf, path = [], [], [], []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append({"path": list(path), "body": body})

    for ln in lines:
        m = HEAD.match(ln)
        if m:
            flush()
            buf = []
            lvl = len(m[1])
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, m[2]))
            path = [t for _, t in stack]
        else:
            buf.append(ln)
    flush()
    return sections


def parse_tracks(lines):
    heads = [(i, len(m[1]), m[2]) for i, l in enumerate(lines)
             if (m := HEAD.match(l))]
    cats = set()
    for k, (i, lvl, t) in enumerate(heads):
        nxt = heads[k + 1][1] if k + 1 < len(heads) else None
        if lvl == 3 and nxt == 4 and not t.endswith(":"):
            cats.add(i)
    tracks, cur, category = [], None, None
    for i, l in enumerate(lines):
        m = HEAD.match(l)
        if m and i in cats:
            if cur:
                tracks.append(cur)
                cur = None
            category = m[2]
        elif m and len(m[1]) == 4:
            if cur:
                tracks.append(cur)
            cur = {"category": category, "title": m[2], "lines": []}
        elif cur is not None:
            cur["lines"].append(l)
    if cur:
        tracks.append(cur)
    return tracks


def parse_locations(lines):
    loc, city = defaultdict(list), None
    for l in lines:
        m = HEAD.match(l)
        if not m:
            continue
        if len(m[1]) == 3:
            city = m[2]
        elif len(m[1]) == 4 and city:
            loc[norm(m[2])].append(city)
    return loc


def split_parts(lines):
    parts = [{"title": None, "lines": []}]
    for l in lines:
        if PART_RE.match(l):
            parts.append({"title": re.sub(r"^#+\s*", "", l).strip(), "lines": []})
        else:
            parts[-1]["lines"].append(l)
    if len(parts) > 1 and parts[0]["title"] is None:
        pre = parts.pop(0)
        parts[0]["lines"] = pre["lines"] + parts[0]["lines"]
    out = []
    for p in parts:
        idx = next((i for i, l in enumerate(p["lines"]) if BIZ_TAIL.match(l)), None)
        if idx is not None:
            out.append({"title": p["title"], "lines": p["lines"][:idx]})
            out.append({"title": "Business Skills", "lines": p["lines"][idx:]})
        else:
            out.append(p)
    res = []
    for p in out:
        p["body"] = "\n".join(p["lines"]).strip()
        p["soft"] = bool(p["title"] and SOFT_RE.search(p["title"]))
        if p["body"]:
            res.append(p)
    return res


def parse_faq(body):
    pairs, q, a, state = [], [], [], None

    def fin():
        if q and a:
            qq = re.sub(r"^(Q\s*\d+\s*[:\-]\s*|\d+\.\s*)", "", " ".join(q)).strip()
            aa = re.sub(r"^A\s*\d+\s*[:\-]\s*", "", "\n".join(a)).strip()
            pairs.append((qq, aa))

    for ln in body.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            s = s.lstrip("> ").strip()
            if s:
                a.append(s)
                state = "a"
        else:
            if state == "a":
                fin()
                q, a = [], []
            if re.match(r"^(Q\s*\d+|\d+\.)\s*[:\-]?\s", s):
                q = []
            q.append(s)
            state = "q"
    fin()
    return pairs


# -------------------------------------------------------------- metadata
def section_lines(text, label_re):
    out, on = [], False
    for l in text.splitlines():
        m = HEAD.match(l)
        if m:
            if on:
                break
            on = bool(re.search(label_re, m[2], re.I))
            continue
        if on:
            out.append(l)
    return out


def top_bullets(lines):
    res = []
    for l in lines:
        m = re.match(r"^[*\-]\s+(.*\S)", l)
        if m:
            res.append(re.sub(r"\*\*", "", m[1]).strip())
    return res


def clean_job(j):
    j = re.sub(r"^Job Title:\s*", "", j).rstrip(":. ")
    if len(j) > 60 and " (" in j:
        j = j.split(" (")[0]
    return j


def parse_years(intro):
    for line in intro:
        if re.search(r"year", line, re.I) or re.search(r"\bThird Students\b", line):
            ys = sorted({ORD[w.lower()] for w in
                         re.findall(r"\b(First|Second|Third|Fourth)\b", line, re.I)})
            if ys:
                return ys, bool(re.search(r"\bONLY\b", line))
    return None, None


def hours_in(title, body):
    for s, pat in ((title or "", r"(\d+)\s*Hours?"),
                   (body, r"Duration:\s*\**\s*(\d+)\s*Hours?")):
        m = re.search(pat, s)
        if m:
            return int(m[1])
    return None


def extract_meta(title, body, track_title):
    md = {}
    head = body[:400]
    m = re.search(r"Code:\s*([A-Z]\d{3})", head)
    md["track_code"] = m[1] if m else None
    md["duration_hours"] = hours_in(title, body)
    d = re.search(r"Duration:\s*(\d+)\s*Days", body)
    md["duration_days"] = int(d[1]) if d else None
    tot = None
    for l in body.splitlines():
        h = HEAD.match(l)
        if h:
            t = re.search(r"\((\d+)\s*Hours?\)", h[2])
            if t:
                tot = int(t[1])
            break_after = True
            if t:
                break
    md["total_hours"] = tot
    lv = re.search(r"Module Level:\s*(\d+)", body)
    md["level"] = int(lv[1]) if lv else None

    prereq = top_bullets(section_lines(body, r"prerequisite"))
    md["prerequisites"] = prereq
    md["requires_ccna"] = bool(re.search(r"\bCCNA\b", " ".join(prereq)))

    aud = section_lines(body, r"target audience|who may apply")
    intro = [l.strip() for l in aud if l.strip() and not re.match(r"^\s*[*+\-]", l)]
    bullets = top_bullets(aud)
    ys, only = parse_years(intro)
    md["student_years_allowed"] = ys
    md["student_years_only"] = only if ys else None
    md["faculties_allowed"] = [b.rstrip(".") for b in bullets
                               if re.match(r"^(Faculty of|Computer Science|BIS)", b)]
    md["audience_raw"] = bullets[:10]

    jobs = []
    for b in top_bullets(section_lines(body, r"job profile|job title")):
        for part in b.split(" / "):
            j = clean_job(part)
            if j and j not in jobs:
                jobs.append(j)
    md["job_profiles"] = jobs[:12]
    md["certifications"] = top_bullets(section_lines(body, r"^certificat"))[:12]
    md["exam_codes"] = sorted(set(EXAM.findall(body)))
    vend = []
    for k, v in VENDORS.items():
        if re.search(r"\b" + re.escape(k) + r"\b", body) and v not in vend:
            vend.append(v)
    md["vendors"] = vend
    return md


def links_emails(text, base):
    links = [{"text": t, "url": urljoin(base, u)}
             for t, u in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", text)
             if not u.startswith("mailto:")]
    emails = sorted(set(re.findall(r"[\w.\-]+@[\w.\-]+\.\w+", text)))
    return links, emails


def merge(defaults, extracted):
    out = dict(defaults)
    for k, v in extracted.items():
        if v not in (None, [], ""):
            out[k] = v
    return out


# ---------------------------------------------------------------- build
def classify(path):
    h = " ".join(path).lower()
    if "frequently asked" in h:
        return "faq"
    if "terms" in h and "regulation" in h:
        return "terms"
    if re.search(r"contact|social media", h):
        return "contact"
    if re.search(r"about|overview|objective|initiative|message|sites", h):
        return "overview"
    return "info"


MAX_CHARS = 3500   # records longer than this are split into sub-records


def _blocks(body):
    """Split a body on ### headings -> [(label, text)]; text keeps its heading."""
    out, cur, label = [], [], "Overview"
    for ln in body.splitlines():
        m = re.match(r"^###\s+(.*?):?\s*$", ln)
        if m and cur:
            out.append((label, "\n".join(cur).strip()))
            cur = []
        if m:
            label = m.group(1)
        cur.append(ln)
    if cur:
        out.append((label, "\n".join(cur).strip()))
    return [(l, t) for l, t in out if t]


def _split_big(label, text, limit):
    """Split an oversized block at top-level bullets, then '+' bullets, then lines.
    Repeats the section heading and the current top-level bullet as context."""
    lines = text.splitlines()
    head = lines[0] if lines and lines[0].startswith("###") else ""
    chunks, cur, ctx = [], [], ""
    def flush():
        if cur:
            chunks.append("\n".join(cur).strip())
    for ln in lines:
        top = re.match(r"^\* ", ln)
        sub = re.match(r"^\s{2}\+ ", ln)
        size = sum(len(x) + 1 for x in cur)
        if top:
            ctx = ln
        if cur and size + len(ln) > limit and (top or sub or size > limit * 1.3):
            flush()
            cur = ([head] if head else []) + ([ctx] if ctx and not top else [])
        cur.append(ln)
    flush()
    return [(f"{label} ({i+1}/{len(chunks)})" if len(chunks) > 1 else label, c)
            for i, c in enumerate(chunks)]


def _lbl(labels):
    seen = []
    for l in labels:
        if l not in seen:
            seen.append(l)
    return " + ".join(seen)


def split_long(rec, limit=MAX_CHARS):
    crumb, _, body = rec["text"].partition("\n\n")
    if len(rec["text"]) <= limit or rec["section_type"] == "faq":
        return [rec]
    parts, cur_l, cur_t = [], [], ""
    for label, t in _blocks(body):
        pieces = _split_big(label, t, limit) if len(t) > limit else [(label, t)]
        for lb, tx in pieces:
            if cur_t and len(cur_t) + len(tx) > limit:
                parts.append((_lbl(cur_l), cur_t)); cur_l, cur_t = [], ""
            cur_l.append(lb); cur_t = (cur_t + "\n\n" + tx).strip()
    if cur_t:
        parts.append((_lbl(cur_l), cur_t))
    if len(parts) <= 1:
        return [rec]
    out = []
    for i, (lb, tx) in enumerate(parts):
        r = dict(rec)
        text = f"{crumb} > {lb}\n\n{tx}"
        r.update({
            "id": sha(f"{rec['id']}|{i}"), "heading_path": rec["heading_path"] + [lb],
            "text": text, "section_hash": sha(text),
            "metadata": {**rec["metadata"], "parent_id": rec["id"],
                         "part_index": i + 1, "part_total": len(parts),
                         "section_label": lb},
        })
        out.append(r)
    return out


# ============================================================ LLM (optional)
# Gemini fills ONLY a few eligibility fields, never touches `text`.
# Every value must come with a verbatim evidence quote found in the source,
# otherwise it is dropped. Regex / yaml values always win over the LLM.
LLM_MODEL = "gemini-2.5-flash-lite"
LLM_VERSION = 1            # bump to invalidate the cache when prompt/schema change
LLM_SLEEP = 4.5            # seconds between calls (free-tier rate limit)
AUD_ENUM = {"students", "graduates", "employees"}
SNIP_RE = re.compile(
    r"###\s*(?:Target Audiences?|Audience|Prerequisites?|Eligibility|Who Can Apply)[^\n]*\n"
    r"(.*?)(?=\n###|\Z)", re.S | re.I)
PROMPT = """You extract eligibility facts from ONE short text about a training track.
Return ONLY JSON with these keys. Use null when the text does not say it explicitly.
Never guess. Every non-null value needs a short verbatim quote copied from the text
in the matching *_evidence key.
{
 "audience_type": ["students"|"graduates"|"employees", ...] or null,
 "audience_type_evidence": string or null,
 "student_years_allowed": [integers 1-5] or null,
 "student_years_evidence": string or null,
 "student_years_only": true if the text says ONLY those years can apply, else null,
 "max_years_since_graduation": integer or null,
 "graduation_evidence": string or null,
 "employees_allowed": true/false or null,
 "employees_evidence": string or null
}
TEXT:
"""


def eligibility_snippet(rec):
    md = rec["metadata"]
    parts = [m.group(1).strip() for m in SNIP_RE.finditer(rec["text"])]
    if not parts and md.get("audience_raw"):
        parts = list(md["audience_raw"])
    return re.sub(r"[ \t]+", " ", "\n".join(parts)).strip()[:2000]


def _norm_q(x):
    return re.sub(r"\W+", " ", x or "").lower().strip()


def gemini_call(prompt):
    """One Gemini call -> parsed dict. Needs: pip install google-genai ; env GEMINI_API_KEY."""
    import os, time
    from google import genai
    from google.genai import types
    global _client
    if "_client" not in globals():
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    for attempt in range(5):
        try:
            resp = _client.models.generate_content(
                model=LLM_MODEL, contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0, response_mime_type="application/json"))
            return json.loads(resp.text)
        except Exception as e:                      # 429 / transient / bad JSON
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))


def validate_llm(raw, snippet):
    """Keep only values that are well-typed AND backed by a quote present in snippet."""
    if not isinstance(raw, dict):
        return {}
    src = _norm_q(snippet)
    ok = lambda ev: isinstance(ev, str) and len(_norm_q(ev)) >= 4 and _norm_q(ev) in src
    out = {}
    a = raw.get("audience_type")
    if isinstance(a, list) and a and set(a) <= AUD_ENUM and ok(raw.get("audience_type_evidence")):
        out["audience_type"] = sorted(set(a))
    y = raw.get("student_years_allowed")
    if (isinstance(y, list) and y and all(isinstance(i, int) and 1 <= i <= 5 for i in y)
            and ok(raw.get("student_years_evidence"))):
        out["student_years_allowed"] = sorted(set(y))
        if raw.get("student_years_only") is True:
            out["student_years_only"] = True
    g = raw.get("max_years_since_graduation")
    if isinstance(g, int) and not isinstance(g, bool) and 0 < g <= 30 and ok(raw.get("graduation_evidence")):
        out["max_years_since_graduation"] = g
    e = raw.get("employees_allowed")
    if isinstance(e, bool) and ok(raw.get("employees_evidence")):
        out["employees_allowed"] = e
    return out


def apply_llm(records, out_dir, warnings, call=None):
    import time
    call = call or gemini_call
    cpath = Path(out_dir) / "llm_cache.json"
    cache = json.loads(cpath.read_text()) if cpath.exists() else {}
    calls = filled = 0
    for r in records:
        if r["section_type"] not in ("course", "course_part"):
            continue
        snip = eligibility_snippet(r)
        if len(snip) < 15:
            continue
        key = sha(f"{LLM_VERSION}|{LLM_MODEL}|{snip}", 16)
        if key not in cache:
            try:
                cache[key] = validate_llm(call(PROMPT + snip), snip)
            except Exception as e:
                warnings.append(f"LLM failed for {r['heading_path']}: {e}")
                continue
            calls += 1
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
            time.sleep(LLM_SLEEP)
        md, used = r["metadata"], []
        for k, v in cache[key].items():
            if k not in md:                       # regex / yaml win
                md[k] = v
                used.append(k)
            elif md[k] != v and k in ("student_years_allowed", "max_years_since_graduation"):
                md["needs_review"] = True         # conflict -> flag, keep regex value
                md.setdefault("llm_conflicts", {})[k] = v
        if used:
            md["llm_extracted"] = used
            filled += 1
    return calls, filled


def build(input_dir, init_path, out_dir, use_llm=False, llm_call=None):
    cfg = yaml.safe_load(Path(init_path).read_text(encoding="utf-8"))
    docs = [parse_doc(p) for p in sorted(Path(input_dir).glob("*.md"))]
    warnings = []

    soft_count = Counter()
    for d in docs:
        pre, trk, loc = split_regions(d["lines"])
        d["pre"], d["locmap"] = pre, parse_locations(loc)
        d["tracks"] = parse_tracks(trk)
        for t in d["tracks"]:
            t["parts"] = split_parts(t["lines"])
            for p in t["parts"]:
                hb = "\n".join(l for l in p["body"].splitlines()
                               if not (HEAD.match(l) and "Business Skills" in l))
                p["hash"] = sha(norm(hb))
                if p["soft"]:
                    soft_count[p["hash"]] += 1

    records, shared, used_by = [], {}, defaultdict(set)
    seen_ids = set()

    def make(d, init_id, path, stype, title, body, md, rid=None):
        crumb = " > ".join([d["meta"].get("initiative", "")] + [p for p in path if p])
        text = f"{crumb}\n\n{body}"
        rid = rid or sha(f"{init_id}|{d['id']}|{'/'.join(path)}")
        if rid in seen_ids:
            warnings.append(f"duplicate id {rid} for {path}")
            rid = rid + "-" + sha(text, 4)
        seen_ids.add(rid)
        links, emails = links_emails(body, d["meta"].get("source_url", ""))
        md = dict(md)
        if links:
            md["links"] = links
        if emails:
            md["emails"] = emails
        return {
            "id": rid, "schema_version": SCHEMA_VERSION, "doc_id": d["id"],
            "initiative_id": init_id, "initiative": d["meta"].get("initiative"),
            "source_url": d["meta"].get("source_url"),
            "language": d["meta"].get("language"),
            "scraped_at": d["meta"].get("scraped_at"),
            "content_hash": d["meta"].get("content_hash"),
            "heading_path": [p for p in path if p], "section_type": stype,
            "title": title, "text": text, "section_hash": sha(text),
            "metadata": md,
        }

    for d in docs:
        c = cfg.get(d["id"], {})
        init_id = c.get("initiative_id", slug(d["id"]))
        defaults = {k: v for k, v in c.items()
                    if k != "initiative_id" and not k.startswith("_")}
        if d["id"] not in cfg:
            warnings.append(f"{d['id']}: no entry in initiatives.yaml")

        # --- narrative sections (overview / terms / contact / FAQ / info)
        for sec in split_sections(d["pre"]):
            path = sec["path"] or [d["meta"].get("initiative", d["id"])]
            stype = classify(path)
            if stype == "faq":
                for q, a in parse_faq(sec["body"]):
                    records.append(make(
                        d, init_id, path + [sha(norm(q), 8)], "faq", q,
                        f"Q: {q}\nA: {a}", {**defaults, "question": q}))
                continue
            records.append(make(d, init_id, path, stype, path[-1],
                                sec["body"], dict(defaults)))

        # --- tracks
        used_locs = set()
        for t in d["tracks"]:
            locs = d["locmap"].get(norm(t["title"]))
            if locs:
                used_locs.add(norm(t["title"]))
            shared_refs, soft_hours = [], 0
            tech = [p for p in t["parts"] if not p["soft"]]
            for p in t["parts"]:
                if p["soft"] and soft_count[p["hash"]] >= 2:
                    sid = "shared-" + p["hash"]
                    used_by[sid].add(f"{init_id}:{t['title']}")
                    hrs = hours_in(p["title"], p["body"])
                    ttl = re.sub(r"^Part\s*\d\s*:?\s*", "", p["title"] or "").rstrip(". ")
                    if sid not in shared:
                        shared[sid] = {"d": d, "title": ttl, "body": p["body"], "hours": hrs}
                    shared_refs.append({"id": sid, "title": ttl, "hours": hrs})
                    soft_hours += hrs or 0
            for p in t["parts"]:
                if p["soft"] and soft_count[p["hash"]] >= 2:
                    continue
                ex = extract_meta(p["title"], p["body"], t["title"])
                if p["soft"]:
                    ptitle = re.sub(r"^Part\s*\d\s*:?\s*", "", p["title"] or "").rstrip(". ")
                    soft_hours += ex["duration_hours"] or 0
                    ex = {"duration_hours": ex["duration_hours"]}
                    stype, plabel = "course_part", ptitle
                else:
                    stype, plabel = "course", "Technical Program"
                md = merge(defaults, ex)
                md.update({"track_name": t["title"], "track_category": t["category"]})
                if stype == "course":
                    md["locations"] = locs or []
                    if shared_refs:
                        md["shared_modules"] = shared_refs
                    if soft_hours:
                        md["soft_skills_hours"] = soft_hours
                    if not ex.get("duration_hours") and len(tech) >= 1:
                        warnings.append(f"{d['id']}: '{t['title']}' has no duration_hours")
                records.append(make(d, init_id, [t["category"], t["title"], plabel],
                                    stype, t["title"], p["body"], md))
        for k in d["locmap"]:
            if k not in used_locs:
                warnings.append(f"{d['id']}: location track '{k}' matched no track")

    for sid, s in shared.items():
        d = s["d"]
        md = {"hours": s["hours"], "used_by_count": len(used_by[sid]),
              "used_by": sorted(used_by[sid])[:50]}
        r = make(d, "shared", ["Shared modules", s["title"] or sid], "shared_module",
                 s["title"] or sid, s["body"], md, rid=sid)
        r["doc_id"], r["initiative"] = "shared", "NTI (shared across tracks)"
        records.append(r)

    if use_llm:
        calls, filled = apply_llm(records, out_dir, warnings, llm_call)
        print(f"LLM: new_calls={calls} records_enriched={filled}")
    records = [x for r in records for x in split_long(r)]
    for r in records:   # hash covers text + metadata, so metadata changes also re-ingest
        r["section_hash"] = sha(r["text"] + json.dumps(r["metadata"], sort_keys=True, ensure_ascii=False))

    # ----- validate
    for r in records:
        md = r["metadata"]
        if len(r["text"]) > 8000:
            warnings.append(f"long record ({len(r['text'])} chars): {r['heading_path']}")
        if md.get("duration_hours") and md.get("total_hours") and \
                md["duration_hours"] > md["total_hours"]:
            warnings.append(f"duration>total: {r['heading_path']}")
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids)), "ids not unique"

    # ----- write + delta
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "manifest.json"
    old = json.loads(mpath.read_text()) if mpath.exists() else {}
    new = {r["id"]: r["section_hash"] for r in records}
    with open(out / "nti_records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    delta = [dict(r, op="upsert") for r in records if old.get(r["id"]) != r["section_hash"]]
    delta += [{"id": i, "op": "delete", "deleted": True} for i in old if i not in new]
    with open(out / "nti_delta.jsonl", "w", encoding="utf-8") as f:
        for r in delta:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    mpath.write_text(json.dumps(new, indent=1))
    return records, delta, warnings


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed")
    ap.add_argument("--initiatives", default=Path(__file__).with_name("initiatives.yaml"))
    ap.add_argument("--out", default="data/converted_markdown")
    ap.add_argument("--llm", action="store_true", help="enrich eligibility with Gemini (needs GEMINI_API_KEY)")
    a = ap.parse_args()
    recs, delta, warns = build(a.input, a.initiatives, a.out, use_llm=a.llm)
    ups = sum(1 for x in delta if x["op"] == "upsert")
    dels = sum(1 for x in delta if x["op"] == "delete")
    print(f"records={len(recs)} upserts={ups} deletes={dels} warnings={len(warns)}")
    for w in warns:
        print("WARN", w)