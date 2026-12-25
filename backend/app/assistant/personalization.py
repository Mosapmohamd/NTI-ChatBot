"""Recommend NTI tracks from the current Qdrant index.

The visitor profile is extracted and checked with the shared profile helpers. Track names,
registration status and source links come from indexed NTI records; this tool does not use the
packaged program or track catalogs as a source of current facts.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal, Protocol, TypedDict

from app.catalog.program_resolver import ProgramMatch, resolve_program as shared_resolve_program
from app.chat import copy
from app.chat.llm_support import LLMError
from app.chat.profile import extract_profile, missing_for_recommendation
from app.config import ALLOWED_SOURCE_DOMAIN, CONTACT_URL
from app.contract import ChatRequest, ChatResponse, Citation, LLMClient, Message, Profile
from app.privacy.scrub import scrub
from app.retrieval.normalize import normalize
from app.urls import host_allowed

MAX_ASKS = 2
MAX_ROWS = 3
SEMANTIC_TOP_K = 100
MIN_RELEVANCE = float(os.environ.get("PERSONALIZATION_MIN_SCORE", "0.45"))

_FIELD_QUERY = {
    "engineering": "engineering",
    "computer_science": "computer science software",
    "science": "science",
    "commerce": "business",
}

_SKILLS_QUESTION = {
    "ar": "إيه المهارات أو الأدوات اللي عندك خلفية عنها؟ (مثلاً: Python، شبكات، Linux، تحليل بيانات — أو قولي لو مبتدئ)",
    "en": "What skills or tools do you have experience with? (e.g., Python, networking, Linux, data analysis — or let me know if you're a beginner)",
}

# Phrases indicating the user explicitly has no prior skills / is a beginner.
_NO_SKILLS_CUES = (
    "معنديش مهارات",
    "مفيش مهارات",
    "ما عنديش مهارات",
    "لا يوجد مهارات",
    "لا توجد مهارات",
    "معنديش خبره",
    "مفيش خبره",
    "بدون خبره",
    "مبتدئ",
    "مبتدئه",
    "لسه ببدأ",
    "لسه بادئ",
    "لسه ببدا",
    "من الصفر",
    "no skills",
    "no prior skills",
    "no experience",
    "beginner",
    "starting from scratch",
    "from scratch",
    "nothing yet",
    "none",
)

# Canonical skill patterns for deterministic fallback extraction (display_name, match_terms).
# Order puts longer/more specific names first where helpful.
_KNOWN_SKILLS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Machine Learning", ("machine learning", "تعلم الي", "تعلم الاله")),
    ("Deep Learning", ("deep learning", "تعلم عميق")),
    ("Data Analysis", ("data analysis", "data analytics", "تحليل بيانات", "تحليل البيانات")),
    ("Data Science", ("data science", "علوم بيانات", "علم البيانات")),
    ("Artificial Intelligence", ("artificial intelligence", "ذكاء اصطناعي", "الذكاء الاصطناعي", "ai")),
    ("Cybersecurity", ("cybersecurity", "cyber security", "امن سيبراني", "الامن السيبراني", "امن المعلومات")),
    ("Embedded Systems", ("embedded systems", "embedded c", "embedded", "انظمه مدمجه", "الانظمه المدمجه")),
    ("Software Testing", ("software testing", "testing", "qa", "selenium", "اختبار برمجيات", "اختبار البرمجيات")),
    ("Web Development", ("web development", "full stack", "frontend", "backend", "تطوير ويب", "تطوير مواقع")),
    ("Mobile Development", ("mobile development", "تطوير تطبيقات")),
    ("Digital Marketing", ("digital marketing", "تسويق رقمي", "التسويق الرقمي")),
    ("UI/UX", ("ui/ux", "ui ux", "ux", "ui", "figma", "تصميم واجهات")),
    ("Networking", ("networking", "network", "شبكات", "الشبكات")),
    ("Cloud", ("cloud", "cloud computing", "سحابه", "الحوسبه السحابيه")),
    ("Databases", ("databases", "database", "قواعد بيانات", "قواعد البيانات")),
    ("Electronics", ("electronics", "الكترونيات", "الالكترونيات")),
    ("Power BI", ("power bi", "powerbi")),
    ("Node.js", ("node.js", "nodejs")),
    ("C++", ("c++", "سي بلس بلس")),
    ("C#", ("c#", "سي شارب")),
    (".NET", (".net", "dotnet")),
    ("Python", ("python", "بايثون")),
    ("JavaScript", ("javascript", "جافاسكريبت")),
    ("TypeScript", ("typescript",)),
    ("Java", ("java", "جافا")),
    ("SQL", ("sql", "mysql", "postgresql", "oracle")),
    ("Linux", ("linux", "rhcsa", "لينكس")),
    ("CCNA", ("ccna",)),
    ("CCNP", ("ccnp",)),
    ("Docker", ("docker",)),
    ("Kubernetes", ("kubernetes", "k8s")),
    ("DevOps", ("devops",)),
    ("AWS", ("aws",)),
    ("Azure", ("azure",)),
    ("NLP", ("nlp",)),
    ("LLM", ("llm", "llms")),
    ("RAG", ("rag",)),
    ("SOC", ("soc",)),
    ("PCB", ("pcb",)),
    ("RTOS", ("rtos",)),
    ("FPGA", ("fpga",)),
    ("VHDL", ("vhdl",)),
    ("Verilog", ("verilog",)),
    ("5G", ("5g",)),
    ("RF", ("rf",)),
    ("React", ("react",)),
    ("Angular", ("angular",)),
    ("PHP", ("php",)),
    ("Laravel", ("laravel",)),
    ("Flutter", ("flutter",)),
    ("Android", ("android",)),
    ("iOS", ("ios",)),
    ("Kotlin", ("kotlin",)),
    ("Swift", ("swift",)),
    ("SAP", ("sap",)),
    ("ERP", ("erp",)),
    ("Excel", ("excel", "اكسيل")),
    ("AutoCAD", ("autocad",)),
    ("BIM", ("bim",)),
    ("WordPress", ("wordpress",)),
    ("SEO", ("seo",)),
    ("Ansible", ("ansible",)),
    ("VMware", ("vmware",)),
    ("Fortinet", ("fortinet",)),
    ("HTML", ("html",)),
    ("CSS", ("css",)),
    ("Git", ("git",)),
)

# Arabic/canonical skill term expansions used to match English NTI prerequisites & course contents.
# Keep expansions strictly to direct translations/synonyms of that skill (not unrelated skills).
_SKILL_MATCH_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "بايثون": ("python",),
    "جافا": ("java",),
    "جافاسكريبت": ("javascript",),
    "سي بلس بلس": ("c++",),
    "سي شارب": ("c#",),
    "لينكس": ("linux", "rhcsa"),
    "شبكات": ("network", "networking", "routing", "switching"),
    "الشبكات": ("network", "networking", "routing", "switching"),
    "networking": ("network", "networking", "routing", "switching"),
    "ccna": ("ccna", "network fundamentals"),
    "امن سيبراني": ("cybersecurity", "cyber security", "information security", "soc"),
    "الامن السيبراني": ("cybersecurity", "cyber security", "information security", "soc"),
    "cybersecurity": ("cybersecurity", "cyber security", "information security"),
    "تحليل بيانات": ("data analysis", "data analytics", "data analyst"),
    "تحليل البيانات": ("data analysis", "data analytics", "data analyst"),
    "data analysis": ("data analysis", "data analytics", "data analyst"),
    "علوم بيانات": ("data science", "data scientist"),
    "علم البيانات": ("data science", "data scientist"),
    "ذكاء اصطناعي": ("ai", "artificial intelligence"),
    "الذكاء الاصطناعي": ("ai", "artificial intelligence"),
    "artificial intelligence": ("ai", "artificial intelligence"),
    "تعلم الي": ("machine learning", "ml"),
    "تعلم الاله": ("machine learning", "ml"),
    "machine learning": ("machine learning", "ml"),
    "تعلم عميق": ("deep learning", "neural networks"),
    "انظمه مدمجه": ("embedded", "embedded systems", "microcontroller"),
    "الانظمه المدمجه": ("embedded", "embedded systems", "microcontroller"),
    "embedded systems": ("embedded", "embedded systems", "microcontroller"),
    "الكترونيات": ("electronics", "electronic circuits"),
    "الالكترونيات": ("electronics", "electronic circuits"),
    "قواعد بيانات": ("database", "databases", "dbms"),
    "قواعد البيانات": ("database", "databases", "dbms"),
    "سحابه": ("cloud", "cloud computing"),
    "الحوسبه السحابيه": ("cloud", "cloud computing"),
    "cloud": ("cloud", "cloud computing", "virtualization"),
    "تطوير ويب": ("web development", "frontend", "backend", "full stack"),
    "تطوير مواقع": ("web development", "frontend", "backend", "full stack"),
    "web development": ("web development", "frontend", "backend", "full stack"),
    "تطوير تطبيقات": ("mobile development", "mobile application", "mobile apps"),
    "mobile development": ("mobile development", "mobile application", "mobile apps"),
    "اختبار برمجيات": ("software testing", "qa", "quality assurance"),
    "اختبار البرمجيات": ("software testing", "qa", "quality assurance"),
    "software testing": ("software testing", "qa", "quality assurance"),
    "تصميم واجهات": ("ui/ux", "user interface", "user experience"),
    "تسويق رقمي": ("digital marketing", "e-marketing"),
    "التسويق الرقمي": ("digital marketing", "e-marketing"),
    "اكسيل": ("excel",),
}

_PREREQ_HEADING_RE = re.compile(
    r"(?im)^#{2,4}\s*(?:module\s+)?prerequisites?\b.*$"
)
_ANY_HEADING_RE = re.compile(r"(?m)^#{2,4}\s+")
_INLINE_PREREQ_RE = re.compile(r"(?im)^\s*(?:module\s+)?prerequisites?\s*:\s*(.+)$")

_PREREQ_SKILL_WEIGHT = 0.18
_PREREQ_SKILL_CAP = 0.45
_CONTENT_SKILL_WEIGHT = 0.12
_CONTENT_SKILL_CAP = 0.36
_BOTH_SKILL_BONUS = 0.04
_INTEREST_WEIGHT = 0.06
_INTEREST_CAP = 0.12

_COPY = {
    "unavailable": {
        "ar": "مش قادر أوصل لبيانات البرامج الحالية دلوقتي، فمش هقدر أأكد حالة التقديم. راجعي المصادر الرسمية: {url}",
        "en": "I can't access the current program index right now, so I can't verify application status. Check NTI's official sources: {url}",
    },
    "no_match": {
        "ar": "ملقتش تراكات مناسبة في نتائج الفهرس الحالية. ده مش تأكيد إن مفيش تقديم؛ راجعي المصادر الرسمية أو تواصلي مع المعهد: {url}",
        "en": "I couldn't find suitable tracks in the current index. That doesn't confirm that applications are closed; check NTI's official sources or contact the institute: {url}",
    },
    "recommendations": {
        "ar": "دي تراكات قريبة من بياناتك ومهاراتك في صفحات المعهد المفهرسة:",
        "en": "These tracks best match your profile and skills in the indexed NTI pages:",
    },
    "open": {"ar": "التسجيل ظاهر كمفتوح", "en": "registration is listed as open"},
    "unknown": {
        "ar": "حالة التسجيل غير مؤكدة في البيانات الحالية",
        "en": "registration status is not confirmed in the current data",
    },
    "closed": {"ar": "التسجيل ظاهر كمغلق", "en": "registration is listed as closed"},
    "match_both": {
        "ar": "يطابق مهاراتك في المتطلبات والمحتوى: {skills}",
        "en": "matches your skills in prerequisites & content: {skills}",
    },
    "match_prereq": {
        "ar": "يطابق المتطلبات المسبقة بمهاراتك: {skills}",
        "en": "matches prerequisites with your skills: {skills}",
    },
    "match_content": {
        "ar": "يطابق محتوى المسار بمهاراتك: {skills}",
        "en": "matches course content with your skills: {skills}",
    },
    "eligibility": {
        "ar": "راجعي شروط كل صفحة قبل التقديم؛ الترشيح لا يؤكد الأهلية أو القبول.",
        "en": "Check each page's conditions before applying; a recommendation does not confirm eligibility or admission.",
    },
    "incomplete": {
        "ar": "ملاحظة: بياناتك لسه ناقصة، فراجعي الشروط بنفسك قبل التقديم.",
        "en": "Note: your profile is incomplete, so check the conditions yourself before applying.",
    },
    "snapshot": {"ar": "آخر تحديث للمصدر: {date}", "en": "Source last indexed: {date}"},
}


@dataclass(frozen=True)
class RecommendationCandidate:
    """A track candidate assembled only from a retrieved Qdrant payload."""

    id: str
    name: str
    initiative: str
    url: str
    status: Literal["open", "closed", "unknown"]
    score: float
    apply_url: str | None = None
    scraped_at: str | None = None
    matched_prereq_skills: tuple[str, ...] = ()
    matched_content_skills: tuple[str, ...] = ()
    combined_score: float | None = None

    @property
    def effective_score(self) -> float:
        return self.combined_score if self.combined_score is not None else self.score


def _term_in_text(term: str, raw_text: str, norm_text: str) -> bool:
    """Whole-word/phrase match, preserving tech symbols like C++, C#, .NET, UI/UX."""
    cleaned = term.strip()
    if not cleaned:
        return False
    if any(ch in cleaned for ch in "+#./"):
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(cleaned)}(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        return pattern.search(raw_text) is not None
    norm_term = normalize(cleaned)
    if not norm_term:
        return False
    pattern = re.compile(rf"(?<!\w){re.escape(norm_term)}(?!\w)")
    return pattern.search(norm_text) is not None


def _states_no_skills(message: str) -> bool:
    """Return True when the visitor explicitly indicates they have no skills or are a beginner."""
    norm = f" {normalize(message)} "
    return any(
        re.search(rf"(?<!\w){re.escape(normalize(cue))}(?!\w)", norm) is not None
        for cue in _NO_SKILLS_CUES
    )


def extract_known_skills(message: str) -> list[str]:
    """Deterministic fallback extractor for explicit technical skills in Arabic or English."""
    raw = message or ""
    norm = f" {normalize(raw)} "
    found: list[str] = []
    seen: set[str] = set()
    for display_name, terms in _KNOWN_SKILLS:
        if any(_term_in_text(term, raw, norm) for term in terms):
            key = normalize(display_name)
            if key not in seen:
                seen.add(key)
                found.append(display_name)
    return found


def _expand_skill_terms(skill: str) -> tuple[str, ...]:
    """Return the skill itself plus English/canonical equivalents for syllabus matching."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        cleaned = item.strip()
        if not cleaned:
            return
        key = cleaned.casefold() if any(ch in cleaned for ch in "+#./") else normalize(cleaned)
        if key and key not in seen:
            seen.add(key)
            terms.append(cleaned)

    _add(skill)
    norm_skill = normalize(skill)
    for alias in _SKILL_MATCH_EXPANSIONS.get(norm_skill, ()):
        _add(alias)
    return tuple(terms)


def _extract_track_sections(records: Sequence[dict]) -> tuple[str, str]:
    """Split a track's retrieved chunks into (prerequisites_text, content_text)."""
    prereq_parts: list[str] = []
    content_parts: list[str] = []
    for hit in records:
        name = str(hit.get("track_name") or "").strip()
        category = str(hit.get("category") or "").strip()
        if name:
            content_parts.append(name)
        if category:
            content_parts.append(category)
        text = str(hit.get("text") or "")
        if not text:
            continue
        remaining = text
        for match in _PREREQ_HEADING_RE.finditer(text):
            start = match.end()
            next_heading = _ANY_HEADING_RE.search(text, start)
            end = next_heading.start() if next_heading else len(text)
            section_body = text[start:end].strip()
            if section_body:
                prereq_parts.append(section_body)
            remaining = remaining.replace(text[match.start():end], " ", 1)
        for inline in _INLINE_PREREQ_RE.finditer(remaining):
            prereq_parts.append(inline.group(1).strip())
        content_parts.append(remaining)
    return "\n".join(prereq_parts), "\n".join(content_parts)


def _score_skill_match(
    profile: Profile | None,
    prereq_text: str,
    content_text: str,
    base_score: float,
) -> tuple[tuple[str, ...], tuple[str, ...], float]:
    """Score how well a track's prerequisites and content match the user's skills & interests."""
    if profile is None:
        return (), (), base_score

    prereq_norm = f" {normalize(prereq_text)} "
    content_norm = f" {normalize(content_text)} "
    prereq_matched: list[str] = []
    content_matched: list[str] = []

    for skill in profile.skills:
        terms = _expand_skill_terms(skill)
        in_prereq = any(_term_in_text(t, prereq_text, prereq_norm) for t in terms)
        in_content = any(_term_in_text(t, content_text, content_norm) for t in terms)
        if in_prereq:
            prereq_matched.append(skill)
        if in_content:
            content_matched.append(skill)

    prereq_set = {normalize(s) for s in prereq_matched}
    content_only = [s for s in content_matched if normalize(s) not in prereq_set]
    both_count = sum(1 for s in content_matched if normalize(s) in prereq_set)

    bonus = min(_PREREQ_SKILL_CAP, _PREREQ_SKILL_WEIGHT * len(prereq_matched))
    bonus += min(_CONTENT_SKILL_CAP, _CONTENT_SKILL_WEIGHT * len(content_only))
    bonus += min(0.12, _BOTH_SKILL_BONUS * both_count)

    # Secondary boost for interests / goal terms matching track content or prerequisites.
    secondary_terms = [
        item for item in (*profile.interests, profile.goal or "") if item and item.strip()
    ]
    if secondary_terms:
        combined_raw = f"{prereq_text}\n{content_text}"
        combined_norm = f"{prereq_norm} {content_norm}"
        sec_hits = 0
        for item in secondary_terms:
            terms = _expand_skill_terms(item)
            if any(_term_in_text(t, combined_raw, combined_norm) for t in terms):
                sec_hits += 1
        bonus += min(_INTEREST_CAP, _INTEREST_WEIGHT * sec_hits)

    return tuple(prereq_matched), tuple(content_matched), base_score + bonus


class CandidateRanker(Protocol):
    def candidates(self, profile: Profile, message: str) -> list[RecommendationCandidate]: ...


class CallableLLMClient:
    """`LLMClient` over the project's chat callable, which returns plain text."""

    def __init__(self, llm: Callable[[list[dict]], str], *, scrub_text: bool = True) -> None:
        self._llm = llm
        self._scrub = scrub if scrub_text else (lambda text: text)

    def complete(
        self, system: str, messages: list[Message], json_schema: dict | None = None
    ) -> str:
        if json_schema is not None:
            system = (
                f"{system}\n\nReply with ONLY one JSON object (no code fences, no other text) "
                f"that matches this JSON schema:\n{json.dumps(json_schema, ensure_ascii=False)}"
            )
        wire = [{"role": "system", "content": system}]
        wire += [{"role": m.role, "content": self._scrub(m.content)} for m in messages]
        try:
            raw = self._llm(wire)
        except Exception as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        if json_schema is None:
            return raw
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE).strip()
        start, end = text.find("{"), text.rfind("}")
        return text[start : end + 1] if 0 <= start < end else text


def build_query(profile: Profile, message: str) -> str:
    """Embed the visitor's skills, interests, and goal; fall back to field or message."""
    skill_terms: list[str] = []
    seen: set[str] = set()
    for item in (*profile.skills, *profile.interests, profile.goal or ""):
        cleaned = item.strip()
        if not cleaned:
            continue
        for term in _expand_skill_terms(cleaned):
            key = term.casefold() if any(ch in term for ch in "+#./") else normalize(term)
            if key and key not in seen:
                seen.add(key)
                skill_terms.append(term)
    if skill_terms:
        return " ".join(skill_terms)
    field = _FIELD_QUERY.get(profile.field_of_study or "")
    if field:
        return field
    return message.strip()


def candidates_from_hits(
    hits: Sequence[dict],
    *,
    profile: Profile | None = None,
    allowed_domain: str = ALLOWED_SOURCE_DOMAIN,
) -> list[RecommendationCandidate]:
    """Deduplicate track chunks, retain latest status, and score skill fit against prerequisites/content."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for hit in hits:
        if hit.get("record_type") != "track":
            continue
        name = str(hit.get("track_name") or "").strip()
        initiative = str(hit.get("initiative") or hit.get("initiative_id") or "").strip()
        if not name or not initiative:
            continue
        identity = hit.get("track_code") or normalize(name)
        key = f"{hit.get('initiative_id') or initiative}|{identity}"
        grouped[key].append(hit)

    candidates: list[RecommendationCandidate] = []
    for key, records in grouped.items():
        latest_date = max((str(hit.get("scraped_at") or "") for hit in records), default="")
        latest = [hit for hit in records if str(hit.get("scraped_at") or "") == latest_date]
        latest_statuses = {
            hit.get("registration_status")
            or (hit.get("metadata") or {}).get("registration_status")
            for hit in latest
        }
        latest_status = next(iter(latest_statuses), None)
        status = (
            latest_status
            if len(latest_statuses) == 1 and latest_status in {"open", "closed", "unknown"}
            else "unknown"
        )
        best_hit = max(records, key=lambda hit: float(hit.get("score") or 0.0))
        current_hit = max(latest, key=lambda hit: float(hit.get("score") or 0.0))

        def official_url(hit: dict, *fields: str) -> str | None:
            for field in fields:
                url = hit.get(field)
                if isinstance(url, str) and host_allowed(url, allowed_domain):
                    return url
            return None

        source_url = (
            official_url(current_hit, "source_page_url", "recommendation_url", "page_url", "url", "source_url")
            or official_url(best_hit, "source_page_url", "recommendation_url", "page_url", "url", "source_url")
        )
        if source_url is None:
            continue
        apply_url = official_url(current_hit, "apply_url") or official_url(best_hit, "apply_url")
        base_score = max(float(hit.get("score") or 0.0) for hit in records)
        prereq_text, content_text = _extract_track_sections(records)
        prereq_skills, content_skills, combined = _score_skill_match(
            profile, prereq_text, content_text, base_score
        )
        candidates.append(
            RecommendationCandidate(
                id=key,
                name=str(current_hit.get("track_name") or best_hit.get("track_name")).strip(),
                initiative=str(current_hit.get("initiative") or best_hit.get("initiative") or "").strip(),
                url=source_url,
                status=status,
                score=base_score,
                apply_url=apply_url,
                scraped_at=latest_date or None,
                matched_prereq_skills=prereq_skills,
                matched_content_skills=content_skills,
                combined_score=combined,
            )
        )
    return sorted(
        candidates,
        key=lambda candidate: (-candidate.effective_score, -candidate.score, candidate.name.casefold()),
    )


class QdrantCandidateRanker:
    """Retrieves track records directly; no catalog is used to define candidate availability."""

    def __init__(
        self,
        get_embedder: Callable[[], Any],
        get_store: Callable[[], Any],
        top_k: int = SEMANTIC_TOP_K,
    ) -> None:
        self._get_embedder = get_embedder
        self._get_store = get_store
        self._top_k = top_k

    def candidates(self, profile: Profile, message: str) -> list[RecommendationCandidate]:
        query = build_query(profile, message)
        if not query:
            return []
        audience = (
            "students" if profile.qualification == "undergraduate"
            else "graduates" if profile.qualification in {"bachelor", "master", "phd"}
            else None
        )
        vector = self._get_embedder().embed_query(query)
        hits = self._get_store().search(
            vector, top_k=self._top_k, record_type="track", audience=audience
        )
        return candidates_from_hits(hits, profile=profile)


class RecommendationProgress(TypedDict, total=False):
    """What the recommendation keeps between turns in graph state."""

    profile: dict
    asks: int
    no_skills: bool


def _merge_skills(existing: Sequence[str], extracted: Sequence[str]) -> list[str]:
    merged = list(existing)
    seen = {
        s.casefold() if any(ch in s for ch in "+#./") else normalize(s)
        for s in existing
        if s.strip()
    }
    for item in extracted:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.casefold() if any(ch in cleaned for ch in "+#./") else normalize(cleaned)
        if key and key not in seen:
            seen.add(key)
            merged.append(cleaned)
    return merged


def _ask_for_profile(
    lang: str, required: Sequence[str], optional: Sequence[str], *, first: bool
) -> str:
    """Build the clarifying prompt, using a direct skills question instead of optional copy."""
    header = copy._ASK_FIRST[lang] if first else copy._ASK_AGAIN[lang]
    fields = [*required, *optional] if first else list(required)
    bullets = [
        f"- {_SKILLS_QUESTION[lang]}" if field == "skills" else f"- {copy._QUESTIONS[lang][field]}"
        for field in fields
    ]
    return "\n".join([header, *bullets])


def _format_skill_match_note(candidate: RecommendationCandidate, lang: str) -> str | None:
    """Format a grounded note listing skills that matched prerequisites and/or course content."""
    prereq = list(candidate.matched_prereq_skills)
    content = list(candidate.matched_content_skills)
    if not prereq and not content:
        return None
    sep = "، " if lang == "ar" else ", "
    all_skills = _merge_skills(prereq, content)
    joined = sep.join(all_skills[:4])
    if prereq and content:
        return _COPY["match_both"][lang].format(skills=joined)
    if prereq:
        return _COPY["match_prereq"][lang].format(skills=joined)
    return _COPY["match_content"][lang].format(skills=joined)


def detect_requested_program(message: str) -> ProgramMatch | None:
    """Resolve an explicitly named NTI program in a personalization request via the Shared Program Resolver."""
    res = shared_resolve_program(message)
    if res.status == "resolved" and res.match is not None:
        return res.match
    return None


def _candidate_matches_program(candidate: RecommendationCandidate, target: ProgramMatch) -> bool:
    """Return True when ``candidate.initiative`` belongs to the resolved ``target`` program."""
    init_text = (candidate.initiative or "").strip()
    if not init_text:
        return False
    cand_res = shared_resolve_program(init_text)
    if cand_res.status == "resolved" and cand_res.program_id == target.program_id:
        return True
    init_norm = normalize(init_text)
    return (
        normalize(target.canonical_name_en) in init_norm
        or normalize(target.short_name) in init_norm
        or normalize(target.initiative_id) == init_norm
    )


class PersonalizationService:
    def __init__(
        self,
        llm: LLMClient,
        *,
        ranker: CandidateRanker | None,
        contact_url: str = CONTACT_URL,
        max_asks: int = MAX_ASKS,
    ) -> None:
        self._llm = llm
        self._ranker = ranker
        self._contact_url = contact_url
        self._max_asks = max_asks

    def handle(self, request: ChatRequest) -> ChatResponse:
        """One turn with no conversation state."""
        return self.run(request, None)[0]

    def run(
        self, request: ChatRequest, held: RecommendationProgress | None
    ) -> tuple[ChatResponse, RecommendationProgress]:
        """Merge the user's profile, ask for essential details including skills, then recommend."""
        prev_profile = Profile.model_validate(held["profile"]) if held else Profile()
        asks = held.get("asks", 0) if held else 0
        no_skills = bool(held.get("no_skills", False)) if held else False

        fresh = extract_profile(request.message, Profile(), self._llm)
        fallback_skills = extract_known_skills(request.message)
        if fallback_skills:
            fresh = fresh.model_copy(
                update={"skills": _merge_skills(fresh.skills, fallback_skills)}
            )

        # If a previous recommendation already finished (asks == 0) and the visitor asks about a
        # different field_of_study or qualification, start fresh so old skills (e.g., CS+Python)
        # do not leak into the new background (e.g., Engineering).
        switched_background = bool(
            held
            and asks == 0
            and (
                (
                    fresh.field_of_study
                    and prev_profile.field_of_study
                    and fresh.field_of_study != prev_profile.field_of_study
                )
                or (
                    fresh.qualification
                    and prev_profile.qualification
                    and fresh.qualification != prev_profile.qualification
                )
            )
        )
        if switched_background:
            profile = fresh
            no_skills = False
        else:
            profile = prev_profile.model_copy(
                update={
                    **{
                        key: value
                        for key, value in (
                            ("qualification", fresh.qualification),
                            ("age", fresh.age),
                            ("field_of_study", fresh.field_of_study),
                            ("goal", fresh.goal),
                        )
                        if value is not None
                    },
                    "skills": _merge_skills(prev_profile.skills, fresh.skills),
                    "interests": _merge_skills(prev_profile.interests, fresh.interests),
                }
            )

        if profile.skills:
            no_skills = False
        elif _states_no_skills(request.message):
            no_skills = True

        # Ask only for profile details; availability and eligibility are read from indexed sources.
        gaps = missing_for_recommendation(profile, [], date.today())
        required = list(gaps.required)
        if not profile.skills and not no_skills:
            required.append("skills")
        optional = [field for field in gaps.optional if field != "skills"]

        if required and asks < self._max_asks:
            text = _ask_for_profile(request.lang, required, optional, first=(asks == 0))
            response = self._reply(
                text, reply_kind="clarify", profile_missing=list(required)
            )
            return response, {
                "profile": profile.model_dump(mode="json"),
                "asks": asks + 1,
                "no_skills": no_skills,
            }

        response = self._recommend(request, profile, incomplete=bool(gaps.required))
        return response, {
            "profile": profile.model_dump(mode="json"),
            "asks": 0,
            "no_skills": no_skills,
        }

    def _recommend(
        self, request: ChatRequest, profile: Profile, *, incomplete: bool
    ) -> ChatResponse:
        if self._ranker is None:
            return self._unavailable(request.lang)
        candidates = self._ranker.candidates(profile, request.message)

        target_program = detect_requested_program(request.message)
        if target_program is not None:
            scoped = [c for c in candidates if _candidate_matches_program(c, target_program)]
            if scoped:
                candidates = scoped

        wanted = " ".join((profile.goal or "", *profile.interests, *profile.skills))
        if wanted.strip():
            wanted_words = normalize(wanted).split()
            candidates = [
                candidate
                for candidate in candidates
                if candidate.matched_prereq_skills
                or candidate.matched_content_skills
                or candidate.score >= MIN_RELEVANCE
                or any(word in normalize(candidate.name) for word in wanted_words if len(word) > 2)
            ]
        if not candidates:
            return self._reply(
                _COPY["no_match"][request.lang].format(url=self._contact_url),
                reply_kind="not_found",
            )

        selected = [
            candidate for candidate in candidates if candidate.status == "open"
        ] + [candidate for candidate in candidates if candidate.status == "unknown"]
        selected = selected[:MAX_ROWS]
        if not selected:
            selected = [candidate for candidate in candidates if candidate.status == "closed"][:MAX_ROWS]

        lines: list[str] = []
        citations: list[Citation] = []
        if selected and all(candidate.status == "closed" for candidate in selected):
            lines.append(
                "التراكات الأقرب لبياناتك ومهاراتك، لكن التسجيل ظاهر كمغلق:"
                if request.lang == "ar"
                else "The closest tracks to your profile and skills, but registration is listed as closed:"
            )
        else:
            lines.append(_COPY["recommendations"][request.lang])
        for candidate in selected:
            status = _COPY[candidate.status][request.lang]
            line = f"- [{candidate.name}]({candidate.url}) — {candidate.initiative}; {status}"
            match_note = _format_skill_match_note(candidate, request.lang)
            if match_note:
                line += f" — {match_note}"
            snapshot = _snapshot_date(candidate.scraped_at)
            if snapshot:
                line += f" ({_COPY['snapshot'][request.lang].format(date=snapshot)})"
            lines.append(line)
            citations.append(Citation(title=candidate.name, url=candidate.url))
            if candidate.status == "open" and candidate.apply_url:
                citations.append(Citation(title=f"Apply: {candidate.name}", url=candidate.apply_url))

        answer = "\n".join([*lines, "", _COPY["eligibility"][request.lang]])
        if incomplete:
            answer += "\n" + _COPY["incomplete"][request.lang]
        return self._reply(
            answer,
            reply_kind="answer",
            citations=_unique_citations(citations),
        )

    def _unavailable(self, lang: str) -> ChatResponse:
        return self._reply(
            _COPY["unavailable"][lang].format(url=self._contact_url),
            reply_kind="partial",
            citations=[Citation(title="NTI", url=self._contact_url)],
        )

    @staticmethod
    def _reply(
        answer: str,
        *,
        reply_kind: str,
        citations: list[Citation] | None = None,
        profile_missing: list[str] | None = None,
    ) -> ChatResponse:
        return ChatResponse(
            message_id=str(uuid.uuid4()),
            answer=answer,
            citations=citations or [],
            refused=False,
            profile_missing=profile_missing or [],
            reply_kind=reply_kind,  # type: ignore[arg-type]
        )


def _snapshot_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except ValueError:
        return None


def _unique_citations(citations: Sequence[Citation]) -> list[Citation]:
    seen: set[str] = set()
    result: list[Citation] = []
    for citation in citations:
        if citation.url not in seen:
            seen.add(citation.url)
            result.append(citation)
    return result


def build_personalization_service(pipeline: Any) -> PersonalizationService:
    """Wire profile extraction to the pipeline's existing Qdrant and embedding providers."""
    pipeline_llm = getattr(pipeline, "llm", None)
    if pipeline_llm is None:
        def unavailable_llm(_messages: list[dict]) -> str:
            raise LLMError("LLM is unavailable")

        pipeline_llm = unavailable_llm
    client = CallableLLMClient(pipeline_llm)

    ranker: QdrantCandidateRanker | None = None
    inner = getattr(getattr(pipeline, "retriever", None), "retriever", None)
    if inner is not None and hasattr(inner, "get_embedder") and hasattr(inner, "get_vector_store"):
        ranker = QdrantCandidateRanker(inner.get_embedder, inner.get_vector_store)
    return PersonalizationService(client, ranker=ranker, contact_url=CONTACT_URL)


__all__ = [
    "CallableLLMClient",
    "CandidateRanker",
    "PersonalizationService",
    "QdrantCandidateRanker",
    "RecommendationCandidate",
    "RecommendationProgress",
    "build_personalization_service",
    "build_query",
    "candidates_from_hits",
    "extract_known_skills",
]
