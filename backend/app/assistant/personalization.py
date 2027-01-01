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
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from typing import Any, Literal, Protocol, TypedDict

from app.catalog.loader import load_programs
from app.catalog.rules import CORE_FIELDS, evaluate_eligibility
from app.chat import copy
from app.chat.llm_support import LLMError
from app.chat.profile import extract_profile, missing_for_recommendation
from app.config import ALLOWED_SOURCE_DOMAIN, CONTACT_URL
from app.contract import ChatRequest, ChatResponse, Citation, LLMClient, Message, Profile
from app.privacy.scrub import scrub
from app.retrieval.normalize import normalize
from app.urls import host_allowed

MAX_ASKS = 2
SAFETY_MAX_ASKS = 4
MAX_ROWS = 3
SEMANTIC_TOP_K = 100
MIN_RELEVANCE = float(os.environ.get("PERSONALIZATION_MIN_SCORE", "0.45"))

ExperienceLevel = Literal[
    "none",
    "beginner_skills",
    "studied_basics",
    "practical",
    "project_work",
]
EligibilityStatus = Literal[
    "documented_rules_met",
    "not_eligible",
    "unknown",
]
EligibilityReason = Literal[
    "all_documented_rules_met",
    "unmet_documented_rule",
    "missing_user_info",
    "no_rules_documented",
    "program_not_in_catalog",
]
EvidenceTier = Literal[
    "full_prereq",
    "partial_prereq",
    "interest_guided",
    "weak_content_only",
    "insufficient",
]

_TIER_RANK: dict[str, int] = {
    "full_prereq": 4,
    "partial_prereq": 3,
    "interest_guided": 2,
    "weak_content_only": 1,
    "insufficient": 0,
}

_SKILL_NEGATION_RE = re.compile(
    r"(?:معنديش|ما\s*عنديش|مش\s*عارف|مش\s*بعرف|ما\s*بعرفش|مفيش|لا\s*اعرف|لا\s*اتقن|بدون"
    r"|\bdon\s*'?\s*t\s+know\b|\bdo\s+not\s+know\b|\bhaven\s*'?\s*t\s+used\b|\bhave\s+not\s+used\b"
    r"|\bno\s+experience\b|\bnever\s+used\b|\bwithout\b|\bnot\s+familiar\b)",
    re.IGNORECASE,
)
_SKILL_QUESTION_RE = re.compile(
    r"(?:[?؟]|\b(?:is|are|do|does|should|would)\b.+\b(?:required|needed|prerequisite|necessary)\b"
    r"|\bهل\b|\bمطلوب\b|\bمطلوبه\b|\bلازم\b|\bبيحتاج\b)",
    re.IGNORECASE,
)
_SKILL_INTEREST_RE = re.compile(
    r"(?:نفسي\s+اتعلم|عايز\s+اتعلم|عايزه\s+اتعلم|عاوز\s+اتعلم|عاوزه\s+اتعلم|حابب\s+اتعلم|حابه\s+اتعلم"
    r"|مهتم\s+ب|مهتمه\s+ب|حابه\s+ادخل|عايز\s+ادخل|محتاجه\s+اتعلم|محتاج\s+اتعلم"
    r"|\bwant\s+to\s+learn\b|\bwould\s+like\s+to\s+learn\b|\blooking\s+to\s+learn\b|\binterested\s+in\b)",
    re.IGNORECASE,
)
_BEGINNER_CUE_RE = re.compile(
    r"(?:مبتدئ|مبتدئه|لسه\s+ببدا|لسه\s+بادئ|من\s+الصفر|\bbeginner\b|\bfrom\s+scratch\b|\bstarting\s+out\b)",
    re.IGNORECASE,
)
_PROJECT_WORK_RE = re.compile(
    r"(?:مشروع|مشاريع|عملت\s+مشروع|نفذت\s+مشروع|بنيت|اشتغلت|خبره\s+عمليه"
    r"|\bprojects?\b|\bbuilt\b|\bcompleted\s+a?\s*project\b|\bworked\s+on\b|\bwork\s+experience\b|\bproduction\b)",
    re.IGNORECASE,
)
_PRACTICAL_CUE_RE = re.compile(
    r"(?:طبقت|تطبيق\s+عملي|تدريب\s+عملي|\bعملي\b|\bhands[\s-]*on\b|\bapplied\b|\bpracticed\b|\blabs?\b)",
    re.IGNORECASE,
)
_STUDIED_BASICS_RE = re.compile(
    r"(?:درست|اساسيات|أساسيات|كورس|خلفيه\s+بسيطه|مقدمه"
    r"|\bstudied\b|\bbasics?\b|\bfundamentals?\b|\bcourse\b|\btutorial\b)",
    re.IGNORECASE,
)
_DEGREE_PREREQ_RE = re.compile(
    r"(?:\bgraduate(?:s|d)?\b|\bbachelor\b|\bdegree\b|\bdepartment\b|\bdiploma\b|\bstudents?\b|\bengineers?\b"
    r"|خريج|خريجه|بكالوريوس|ليسانس|طلاب|طالب|تخرج)",
    re.IGNORECASE,
)
_NO_EXPLICIT_SKILLS_ONLY_CUES = (
    "معنديش مهارات",
    "مفيش مهارات",
    "ما عنديش مهارات",
    "لا يوجد مهارات",
    "لا توجد مهارات",
    "معنديش خبره",
    "مفيش خبره",
    "بدون خبره",
    "no skills",
    "no prior skills",
    "no experience",
    "nothing yet",
    "none",
)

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
        "ar": "يطابق مهاراتك في المتطلبات ({matched}/{total}) والمحتوى: {skills}",
        "en": "matches prerequisites ({matched}/{total}) & content: {skills}",
    },
    "match_prereq": {
        "ar": "يطابق المتطلبات المسبقة ({matched}/{total}): {skills}",
        "en": "matches prerequisites ({matched}/{total}): {skills}",
    },
    "match_content": {
        "ar": "تداخل في محتوى المسار فقط (المتطلبات غير مؤكدة): {skills}",
        "en": "curriculum content overlap only (prerequisites unverified): {skills}",
    },
    "match_interest": {
        "ar": "يتوافق مع اهتمامك/هدفك: {interests}",
        "en": "aligns with your interest/goal: {interests}",
    },
    "preliminary_header": {
        "ar": "ترشيح مبدئي مبني على الأدلة المتاحة حالياً (لسه في بيانات محتاجة تأكيد):",
        "en": "Preliminary matches based on available evidence (some details still need confirmation):",
    },
    "no_strong_match": {
        "ar": "ملقتش تراكات بأدلة كافية ومباشرة تطابق بياناتك في الفهرس الحالي. تقدر توضح مجال اهتمامك أو تتواصل مع المعهد: {url}",
        "en": "I couldn't find tracks with sufficient direct evidence matching your profile in the current index. You can clarify your preferred direction or contact NTI: {url}",
    },
    "elig_met": {
        "ar": "الأهلية: الشروط الموثقة في الكتالوج مستوفاة، وقد تُطبَّق شروط إضافية؛ القبول النهائي يقرره المعهد.",
        "en": "Eligibility: satisfies the rules currently documented in our catalog; additional requirements may apply, and final admission is determined by NTI.",
    },
    "elig_no_rules": {
        "ar": "الأهلية: غير مؤكدة لأن الشروط الرسمية غير موثقة في الكتالوج الحالي.",
        "en": "Eligibility: unknown (official requirements are not documented in the current catalog).",
    },
    "elig_missing": {
        "ar": "الأهلية: غير مؤكدة (بيانات ناقصة للتحقق: {fields}).",
        "en": "Eligibility: unknown (missing details to verify: {fields}).",
    },
    "elig_unmapped": {
        "ar": "الأهلية: غير مؤكدة في البيانات الحالية — راجعي الصفحة الرسمية.",
        "en": "Eligibility: unknown in the current data — check the official page.",
    },
    "readiness_ready": {
        "ar": "الجاهزية: مناسبة مبدئياً بناءً على خبرتك العملية/مشاريعك.",
        "en": "Readiness: provisionally ready based on your hands-on/project experience.",
    },
    "readiness_basics": {
        "ar": "الجاهزية: خلفية أساسيات فقط — يُنصح بمراجعة المتطلبات العملية للمسار.",
        "en": "Readiness: studied basics only — verify practical project expectations.",
    },
    "readiness_unknown": {
        "ar": "الجاهزية: غير مؤكدة (المتطلبات غير موثقة أو مستوى الخبرة غير محدد).",
        "en": "Readiness: not confirmed (prerequisites undocumented or experience level unspecified).",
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
    # Explicit namespace-separated identity fields preserved from the Qdrant payload.
    qdrant_initiative_id: str | None = None
    qdrant_track_id: str | None = None
    track_code: str | None = None
    source_page_url: str | None = None
    prereq_total_count: int = 0
    prereq_matched_unit_count: int = 0
    prereq_uncertain: bool = False
    matched_interest_terms: tuple[str, ...] = ()
    practical_evidence: bool = False
    evidence_tier: EvidenceTier = "insufficient"
    eligibility_status: EligibilityStatus = "unknown"
    eligibility_reason: EligibilityReason = "program_not_in_catalog"
    eligibility_missing: tuple[str, ...] = ()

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


def _split_clauses(message: str) -> list[str]:
    raw = (message or "").strip()
    if not raw:
        return []
    parts = re.split(
        r"(?:[.،,;؛\n]+|(?<=[?؟])\s+|\s+(?:but|however|though|لكن|بس|ولكن)\s+)",
        raw,
        flags=re.IGNORECASE,
    )
    return [p.strip() for p in parts if p and p.strip()]


_NEGATED_SKILL_AFTER_RE = re.compile(
    r"^\s*(?:مش\s*عارف(?:ها|ه)?|مش\s*بعرف(?:ها|ه)?|ما\s*بعرف(?:ها|ه)?ش|معنديش\s+فيها|مفيش\s+فيها"
    r"|not\s+(?:known|used|familiar)|i\s+don\s*'?\s*t\s+know)\b",
    re.IGNORECASE,
)
_NEGATED_OTHER_NOUN_RE = re.compile(
    r"(?:بدون|مفيش|معنديش|ما\s*عنديش|بلا|no|without)\s+(?:أي\s+|اي\s+)?(?:مشاريع|مشروع|خبر[ةه]|تدريب|شهادات|projects?|experience|work)\b",
    re.IGNORECASE,
)
_NEGATED_EXP_RE = re.compile(
    r"(?:معنديش|ما\s*عنديش|مفيش|بدون|بلا|لا\s*يوجد|لا\s*توجد|لا\s*أملك|لا\s*املك)\s+(?:أي\s+|اي\s+)?"
    r"(?:خبر[ةه](?:\s+عملي[ةه])?|شغل\s+عملي|تطبيق\s+عملي)"
    r"|\b(?:no|without|zero|little|not\s+much)\s+(?:practical\s+|work\s+|hands[\s-]*on\s+)?experience\b"
    r"|\bdon\s*'?\s*t\s+have\s+(?:any\s+)?(?:practical\s+|work\s+)?experience\b",
    re.IGNORECASE,
)
_NEGATED_PROJ_RE = re.compile(
    r"(?:بدون|بلا|مفيش|معنديش|ما\s*عنديش|لا\s*يوجد|لا\s*توجد)\s+(?:أي\s+|اي\s+)?(?:مشاريع|مشروع)"
    r"|\b(?:no|without|haven\s*'?\s*t\s+built|don\s*'?\s*t\s+have)\s+(?:any\s+)?projects?\b",
    re.IGNORECASE,
)
_ACTUAL_PROJECT_RE = re.compile(
    r"(?:عملت\s+مشروع|نفذت\s+مشروع|بنيت\s+مشروع|عندي\s+مشروع|مشاريع\s+عملي[ةه]|مشاريع|مشروع|بنيت|اشتغلت"
    r"|\bprojects?\b|\bbuilt\b|\bcompleted\s+a?\s*project\b|\bworked\s+on\b|\bproduction\b)",
    re.IGNORECASE,
)


def _skill_span_in_clause(skill: str, clause: str) -> tuple[int, int] | None:
    cleaned = skill.strip()
    if not cleaned:
        return None
    if any(ch in cleaned for ch in "+#./"):
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(cleaned)}(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        m = pattern.search(clause)
        return m.span() if m else None
    pattern = re.compile(rf"(?<!\w){re.escape(cleaned)}(?!\w)", re.IGNORECASE)
    m = pattern.search(clause)
    if m:
        return m.span()
    norm_c = normalize(clause)
    norm_s = normalize(cleaned)
    if norm_s:
        m2 = re.search(rf"(?<!\w){re.escape(norm_s)}(?!\w)", norm_c)
        if m2:
            # Approximate span back into clause for local window checks
            return m2.span()
    return None


def _is_skill_negated_locally(clause: str, span: tuple[int, int]) -> bool:
    """Scope-aware negation check bound to the skill's own position in ``clause``.

    - Catches negation immediately BEFORE the skill ("معنديش Python", "معنديش خبرة في PyTorch",
      "I don't know Golang", "I haven't used PyTorch").
    - Catches direct negation AFTER the skill ("Python مش بعرفها", "Python not familiar").
    - Does NOT let negation of a different noun (e.g. "بدون مشاريع", "no projects",
      "without experience") poison an unrelated positive skill like "درست أساسيات Python بدون مشاريع".
    """
    start, end = span
    before = clause[max(0, start - 36) : start]
    after = clause[end : min(len(clause), end + 36)]

    # Remove negations that explicitly belong to another noun (projects / experience).
    before_clean = _NEGATED_OTHER_NOUN_RE.sub(" ", before)
    # Keep "معنديش خبرة في" / "no experience in" before the skill because that DOES negate the skill!
    if re.search(
        r"(?:معنديش|ما\s*عنديش|مفيش|بدون|لا\s*يوجد)\s+خبر[ةه]\s+(?:في|بـ?|عن)\s*$"
        r"|\bno\s+experience\s+(?:in|with)\s*$"
        r"|\bhaven\s*'?\s*t\s+used\s*$"
        r"|\bdon\s*'?\s*t\s+know\s*$"
        r"|\bdo\s+not\s+know\s*$"
        r"|\bnot\s+familiar\s+with\s*$"
        r"|\bnever\s+used\s*$",
        before,
        re.IGNORECASE,
    ):
        return True
    if _SKILL_NEGATION_RE.search(before_clean) is not None or _SKILL_NEGATION_RE.search(normalize(before_clean)) is not None:
        return True
    if _NEGATED_SKILL_AFTER_RE.search(after) is not None or _NEGATED_SKILL_AFTER_RE.search(normalize(after)) is not None:
        return True
    return False


def _is_skill_interest_locally(clause: str, span: tuple[int, int]) -> bool:
    """Return True only when a learning/interest cue precedes the skill in ``clause``."""
    start, _end = span
    before = clause[max(0, start - 36) : start]
    return (
        _SKILL_INTEREST_RE.search(before) is not None
        or _SKILL_INTEREST_RE.search(normalize(before)) is not None
    )


def _extract_skills_by_intent(message: str) -> tuple[list[str], list[str], list[str]]:
    """Classify mentioned known skills into (confirmed_skills, interest_skills, excluded_skills)."""
    confirmed: list[str] = []
    interests: list[str] = []
    excluded: list[str] = []
    seen_c: set[str] = set()
    seen_i: set[str] = set()
    seen_e: set[str] = set()

    for clause in _split_clauses(message):
        norm_c = f" {normalize(clause)} "
        is_question = _SKILL_QUESTION_RE.search(clause) is not None or _SKILL_QUESTION_RE.search(norm_c) is not None

        for display_name, terms in _KNOWN_SKILLS:
            matched_span: tuple[int, int] | None = None
            for term in terms:
                if _term_in_text(term, clause, norm_c):
                    matched_span = _skill_span_in_clause(term, clause) or (0, len(clause))
                    break
            if matched_span is None:
                continue
            key = normalize(display_name)
            is_negated = _is_skill_negated_locally(clause, matched_span)
            is_interest = _is_skill_interest_locally(clause, matched_span)
            if is_negated or is_question:
                if key not in seen_e:
                    seen_e.add(key)
                    excluded.append(display_name)
            elif is_interest:
                if key not in seen_i:
                    seen_i.add(key)
                    interests.append(display_name)
            else:
                if key not in seen_c:
                    seen_c.add(key)
                    confirmed.append(display_name)

    excluded_keys = {normalize(s) for s in excluded}
    confirmed = [s for s in confirmed if normalize(s) not in excluded_keys]
    return confirmed, interests, excluded


def _filter_llm_skills_by_intent(
    message: str, llm_skills: Sequence[str]
) -> tuple[list[str], list[str]]:
    """Validate arbitrary LLM-extracted skill names against local scope-aware ownership/intent.

    Works for ANY skill name (even outside ``_KNOWN_SKILLS``, e.g., Golang, PyTorch, Rust):
    - Locally negated (before or after the skill) or questioned -> dropped from ``skills``.
    - Negation of a different noun (e.g., "بدون مشاريع") does NOT block an unrelated skill.
    - Learning-intent clause -> moved to ``interest_skills``.
    - Positive ownership clause -> kept in ``confirmed_skills``.
    """
    clauses = _split_clauses(message)
    confirmed: list[str] = []
    routed_interests: list[str] = []
    for skill in llm_skills:
        cleaned = (skill or "").strip()
        if not cleaned:
            continue
        matched_any = False
        blocked = False
        as_interest = False
        for clause in clauses:
            norm_c = f" {normalize(clause)} "
            if not _term_in_text(cleaned, clause, norm_c):
                continue
            matched_any = True
            span = _skill_span_in_clause(cleaned, clause) or (0, len(clause))
            if (
                _is_skill_negated_locally(clause, span)
                or _SKILL_QUESTION_RE.search(clause) is not None
                or _SKILL_QUESTION_RE.search(norm_c) is not None
            ):
                blocked = True
            elif _is_skill_interest_locally(clause, span):
                as_interest = True
        if blocked:
            continue
        if as_interest:
            routed_interests.append(cleaned)
        elif matched_any or not clauses:
            confirmed.append(cleaned)
        else:
            confirmed.append(cleaned)
    return confirmed, routed_interests


def _states_no_skills(message: str) -> bool:
    """Return True only when the visitor explicitly states they have NO technical skills yet."""
    norm = f" {normalize(message)} "
    return any(
        re.search(rf"(?<!\w)و?{re.escape(normalize(cue))}(?!\w)", norm) is not None
        for cue in _NO_EXPLICIT_SKILLS_ONLY_CUES
    )


def _extract_experience_signals(
    message: str,
    *,
    has_skills: bool,
    explicitly_no_skills: bool,
) -> tuple[ExperienceLevel | None, bool | None]:
    """Infer (experience_level, has_projects) from explicit user statements only.

    Treats negated practical/work experience independently from negated projects:
    - "معنديش خبرة عملية ولسه مبتدئ" -> ("none", False) (never project_work or practical).
    - "معنديش خبرة عملية بس عملت مشروع" -> ("project_work", True) (separate positive project evidence preserved).
    - "درست أساسيات Python بدون مشاريع" -> ("studied_basics", False).
    """
    raw = message or ""
    norm = f" {normalize(raw)} "

    no_proj = _NEGATED_PROJ_RE.search(raw) is not None or _NEGATED_PROJ_RE.search(norm) is not None
    no_exp = _NEGATED_EXP_RE.search(raw) is not None or _NEGATED_EXP_RE.search(norm) is not None

    # Remove negated experience/project spans before checking positive cues so
    # "معنديش خبرة عملية" or "بدون مشاريع" never trigger positive project/practical signals.
    positive_raw = _NEGATED_EXP_RE.sub(" ", raw)
    positive_raw = _NEGATED_PROJ_RE.sub(" ", positive_raw)
    positive_norm = f" {normalize(positive_raw)} "

    has_actual_project = (
        _ACTUAL_PROJECT_RE.search(positive_raw) is not None
        or _ACTUAL_PROJECT_RE.search(positive_norm) is not None
    )
    has_exp_cue = (
        re.search(r"خبر[ةه]\s+عملي[ةه]|\bwork\s+experience\b|\bpractical\s+experience\b", positive_raw, re.IGNORECASE) is not None
        or re.search(r"خبره\s+عمليه|\bwork\s+experience\b|\bpractical\s+experience\b", positive_norm, re.IGNORECASE) is not None
    )
    has_prac_cue = (
        _PRACTICAL_CUE_RE.search(positive_raw) is not None
        or _PRACTICAL_CUE_RE.search(positive_norm) is not None
    )
    has_studied_cue = (
        _STUDIED_BASICS_RE.search(positive_raw) is not None
        or _STUDIED_BASICS_RE.search(positive_norm) is not None
    )
    has_beginner_cue = (
        _BEGINNER_CUE_RE.search(raw) is not None
        or _BEGINNER_CUE_RE.search(norm) is not None
    )

    if has_actual_project:
        return "project_work", True
    if has_exp_cue and not no_exp:
        return "project_work", (False if no_proj else True)
    if has_prac_cue and not no_exp:
        return "practical", (False if no_proj else None)
    if has_studied_cue:
        return "studied_basics", (False if no_proj else None)
    if has_beginner_cue:
        if has_skills:
            return "beginner_skills", (False if no_proj else None)
        if explicitly_no_skills or no_exp:
            return "none", False
        return "none", (False if no_proj else None)
    if no_exp or (explicitly_no_skills and not has_skills):
        return "none", False
    return None, (False if no_proj else None)


def extract_known_skills(message: str) -> list[str]:
    """Deterministic fallback extractor returning ONLY positively confirmed user skills."""
    confirmed, _interests, _excluded = _extract_skills_by_intent(message)
    return confirmed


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


def _split_top_level_commas(text: str) -> list[str]:
    """Split on commas outside parentheses so 'Network Fundamentals (CCNA)' stays one unit."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        if ch in (",", "،") and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_prereq_units(prereq_text: str) -> tuple[str, ...]:
    """Extract normalized technical prerequisite units (1 unit per distinct requirement)."""
    if not (prereq_text or "").strip():
        return ()
    units: list[str] = []
    seen: set[str] = set()
    for raw_line in prereq_text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", raw_line).strip()
        if not line:
            continue
        segments = _split_top_level_commas(line) if len(line) <= 160 else [line]
        for seg in segments:
            cleaned = seg.strip().rstrip(".")
            if len(cleaned) < 2:
                continue
            if _DEGREE_PREREQ_RE.search(cleaned):
                continue
            key = normalize(cleaned)
            if key and key not in seen:
                seen.add(key)
                units.append(cleaned)
    return tuple(units)


_GRADUATE_QUALIFICATIONS = frozenset({"bachelor", "master", "phd", "technical_diploma"})

_AUX_TOOL_LINE_RE = re.compile(
    r"\b(?:using|with|via|through|leveraging|utilizing|harnessing|employing|applying|use\s+of)\s+"
    r"(?:(?:the|an|a|modern|latest|new)\s+)*"
    r"(?:ai|artificial\s+intelligence|machine\s+learning|ml|generative\s+ai|genai)\b"
    r"(?:\s+(?:tools?|technology|technologies|features?|capabilities|assistance|techniques?|applications?))?"
    r"(?:\s+(?:in|for|to)\s+\S+)?"
    r"|\b(?:ai|artificial\s+intelligence|generative\s+ai|genai)\s*[-–]\s*(?:powered|assisted|driven|enabled|based)\b"
    r"|\b(?:ai|artificial\s+intelligence|generative\s+ai|genai)\s+(?:tools?|applications?)\s+"
    r"(?:and|for|to)\s+(?:enhanced?\s+|enhancing\s+|improv(?:e|ing)\s+)?(?:productivity|efficiency|editing|workflow)\b"
    r"|(?:باستخدام|عن\s+طريق|من\s+خلال|الاستفادة\s+من)\s+(?:أدوات\s+|تقنيات\s+)?الذكاء\s+الاصطناعي",
    re.IGNORECASE,
)
_BREADCRUMB_LINE_RE = re.compile(r"^[^>\n]{2,}>\s*[^>\n]{2,}>")
_CLAUSE_SPLIT_RE = re.compile(r"[.;\n]+")
_CORE_OBJECTIVE_RE = re.compile(
    r"\b(?:machine\s+learning|deep\s+learning|neural\s+networks?|nlp|natural\s+language|"
    r"computer\s+vision|llm|large\s+language|data\s+science|predictive|analytics|"
    r"mlops|agentic|rag|fine[- ]?tuning|transformers?|prompt\s+engineering|"
    r"model\s+(?:training|building|deployment|evaluation)|"
    r"build(?:ing)?|develop(?:ing)?|train(?:ing)?|deploy(?:ing)?|implement(?:ing)?|architect(?:ing)?|"
    r"تعلم\s+الآلة|التعلم\s+العميق|الشبكات\s+العصبية|تحليل\s+البيانات|النماذج\s+التنبؤية)\b",
    re.IGNORECASE,
)


def _question_for_field(
    field: str,
    lang: str,
    qualification: str | None,
    *,
    is_retry: bool = False,
) -> str:
    """Return discovery question text, adapting field_of_study by qualification and retry."""
    if field == "skills":
        return _SKILLS_QUESTION[lang]
    if field == "field_of_study":
        if is_retry:
            return copy._FIELD_OF_STUDY_BY_QUAL[lang]["retry"]
        if qualification == "undergraduate":
            return copy._FIELD_OF_STUDY_BY_QUAL[lang]["undergraduate"]
        if qualification in _GRADUATE_QUALIFICATIONS:
            return copy._FIELD_OF_STUDY_BY_QUAL[lang]["graduate"]
    return copy._QUESTIONS[lang][field]


def _is_auxiliary_tool_clause(clause: str) -> bool:
    """True when a clause frames the domain as an auxiliary productivity/editing tool, not a core objective."""
    return bool(_AUX_TOOL_LINE_RE.search(clause) and not _CORE_OBJECTIVE_RE.search(clause))


def _interest_match_kind(
    item: str,
    track_name: str,
    category: str,
    prereq_text: str,
    content_text: str,
) -> Literal["direct", "incidental"] | None:
    """Classify an interest match as direct (core program identity/objective) or incidental (auxiliary/breadcrumb).

    Category names alone never establish direct relevance because compound categories
    (e.g. 'Embedded Systems, AI and IoT') group unrelated tracks together.
    """
    terms = _expand_skill_terms(item)
    if not terms:
        return None
    identity_raw = "\n".join(part for part in (track_name, prereq_text) if part)
    if identity_raw:
        identity_norm = f" {normalize(identity_raw)} "
        if any(_term_in_text(t, identity_raw, identity_norm) for t in terms):
            return "direct"

    cat_stripped = category.strip()
    saw_incidental = False
    for raw_line in content_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip category-only echoes and compound page breadcrumbs.
        if cat_stripped and line == cat_stripped:
            continue
        if _BREADCRUMB_LINE_RE.search(line):
            continue
        line_norm = f" {normalize(line)} "
        if not any(_term_in_text(t, line, line_norm) for t in terms):
            continue
        for clause in _CLAUSE_SPLIT_RE.split(line):
            c_clean = clause.strip()
            if not c_clean:
                continue
            c_norm = f" {normalize(c_clean)} "
            if not any(_term_in_text(t, c_clean, c_norm) for t in terms):
                continue
            if _is_auxiliary_tool_clause(c_clean):
                saw_incidental = True
                continue
            return "direct"
    return "incidental" if saw_incidental else None


def _evaluate_candidate_evidence(
    profile: Profile | None,
    prereq_text: str,
    content_text: str,
    base_score: float,
    *,
    practical_evidence: bool = False,
    track_name: str = "",
    category: str = "",
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    int,
    int,
    bool,
    EvidenceTier,
    float,
]:
    """Evaluate all 5 evidence signals separately.

    Practical experience never promotes partial prerequisite coverage into full_prereq,
    and semantic similarity alone never compensates for missing explicit evidence.
    """
    prereq_units = _extract_prereq_units(prereq_text)
    prereq_total = len(prereq_units)
    prereq_uncertain = prereq_total == 0

    if profile is None:
        return (), (), (), prereq_total, 0, prereq_uncertain, "insufficient", base_score

    content_norm = f" {normalize(content_text)} "
    prereq_matched: list[str] = []
    content_matched: list[str] = []
    matched_unit_indices: set[int] = set()

    for skill in profile.skills:
        terms = _expand_skill_terms(skill)
        skill_hit_prereq = False
        for u_idx, unit in enumerate(prereq_units):
            unit_norm = f" {normalize(unit)} "
            if any(_term_in_text(t, unit, unit_norm) for t in terms):
                skill_hit_prereq = True
                matched_unit_indices.add(u_idx)
        if skill_hit_prereq:
            prereq_matched.append(skill)
        if any(_term_in_text(t, content_text, content_norm) for t in terms):
            content_matched.append(skill)

    prereq_matched_unit_count = len(matched_unit_indices)
    prereq_set = {normalize(s) for s in prereq_matched}
    content_only = [s for s in content_matched if normalize(s) not in prereq_set]
    both_count = sum(1 for s in content_matched if normalize(s) in prereq_set)

    bonus = min(_PREREQ_SKILL_CAP, _PREREQ_SKILL_WEIGHT * prereq_matched_unit_count)
    bonus += min(_CONTENT_SKILL_CAP, _CONTENT_SKILL_WEIGHT * len(content_only))
    bonus += min(0.12, _BOTH_SKILL_BONUS * both_count)

    interest_hits: list[str] = []
    seen_int: set[str] = set()
    secondary_terms = [
        item for item in (*profile.interests, profile.goal or "") if item and item.strip()
    ]
    if secondary_terms:
        for item in secondary_terms:
            kind = _interest_match_kind(item, track_name, category, prereq_text, content_text)
            if kind == "direct":
                key = normalize(item)
                if key not in seen_int:
                    seen_int.add(key)
                    interest_hits.append(item.strip())
        bonus += min(_INTEREST_CAP, _INTEREST_WEIGHT * len(interest_hits))

    if prereq_total > 0 and prereq_matched_unit_count == prereq_total:
        tier: EvidenceTier = "full_prereq"
    elif prereq_matched_unit_count > 0:
        tier = "partial_prereq"
    elif interest_hits:
        tier = "interest_guided"
    elif content_matched:
        tier = "weak_content_only"
    else:
        tier = "insufficient"

    if practical_evidence and tier in ("full_prereq", "partial_prereq"):
        bonus += 0.05

    return (
        tuple(prereq_matched),
        tuple(content_matched),
        tuple(interest_hits),
        prereq_total,
        prereq_matched_unit_count,
        prereq_uncertain,
        tier,
        base_score + bonus,
    )


def _score_skill_match(
    profile: Profile | None,
    prereq_text: str,
    content_text: str,
    base_score: float,
) -> tuple[tuple[str, ...], tuple[str, ...], float]:
    pm, cm, _ih, _pt, _pmu, _pu, _tier, combined = _evaluate_candidate_evidence(
        profile, prereq_text, content_text, base_score
    )
    return pm, cm, combined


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
        track_name = str(current_hit.get("track_name") or best_hit.get("track_name") or "").strip()
        track_category = str(current_hit.get("category") or best_hit.get("category") or "").strip()
        (
            prereq_skills,
            content_skills,
            interest_terms,
            prereq_total,
            prereq_matched_units,
            prereq_uncertain,
            evidence_tier,
            combined,
        ) = _evaluate_candidate_evidence(
            profile,
            prereq_text,
            content_text,
            base_score,
            track_name=track_name,
            category=track_category,
        )
        qdrant_initiative_id = (
            str(current_hit.get("initiative_id") or best_hit.get("initiative_id") or "").strip() or None
        )
        qdrant_track_id = (
            str(current_hit.get("track_id") or best_hit.get("track_id") or "").strip() or None
        )
        track_code = (
            str(current_hit.get("track_code") or best_hit.get("track_code") or "").strip() or None
        )
        raw_source_page_url = (
            official_url(current_hit, "source_page_url")
            or official_url(best_hit, "source_page_url")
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
                qdrant_initiative_id=qdrant_initiative_id,
                qdrant_track_id=qdrant_track_id,
                track_code=track_code,
                source_page_url=raw_source_page_url,
                prereq_total_count=prereq_total,
                prereq_matched_unit_count=prereq_matched_units,
                prereq_uncertain=prereq_uncertain,
                matched_interest_terms=interest_terms,
                evidence_tier=evidence_tier,
            )
        )
    return sorted(
        candidates,
        key=lambda candidate: (
            -_TIER_RANK.get(candidate.evidence_tier, 0),
            -candidate.effective_score,
            -candidate.score,
            candidate.name.casefold(),
        ),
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


class RecommendedTrackRef(TypedDict, total=False):
    """Namespace-separated identity of one recommended training opportunity."""

    candidate_id: str
    name: str
    initiative: str
    qdrant_initiative_id: str | None
    qdrant_track_id: str | None
    track_code: str | None
    catalog_track_id: str | None
    catalog_program: str | None
    source_page_url: str | None
    url: str


@lru_cache(maxsize=1)
def _catalog_lookup_by_url() -> dict[str, tuple[str, str]]:
    """Map exact tracks.yaml track.url -> (catalog_track_id, catalog_program)."""
    try:
        from app.catalog.tracks import load_tracks

        return {
            t.url.strip().rstrip("/"): (t.id, t.program)
            for t in load_tracks(approved_only=True)
            if t.url
        }
    except Exception:
        return {}


def _candidate_to_ref(candidate: RecommendationCandidate) -> RecommendedTrackRef:
    """Convert a RecommendationCandidate to a namespace-separated RecommendedTrackRef."""
    catalog_track_id: str | None = None
    catalog_program: str | None = None
    if candidate.source_page_url:
        hit = _catalog_lookup_by_url().get(candidate.source_page_url.strip().rstrip("/"))
        if hit is not None:
            catalog_track_id, catalog_program = hit
    return {
        "candidate_id": candidate.id,
        "name": candidate.name,
        "initiative": candidate.initiative,
        "qdrant_initiative_id": candidate.qdrant_initiative_id,
        "qdrant_track_id": candidate.qdrant_track_id,
        "track_code": candidate.track_code,
        "catalog_track_id": catalog_track_id,
        "catalog_program": catalog_program,
        "source_page_url": candidate.source_page_url,
        "url": candidate.url,
    }


class RecommendationProgress(TypedDict, total=False):
    """What the recommendation keeps between turns in graph state."""

    # Confirmed user facts (preserved across resets unless explicitly contradicted)
    profile: dict
    no_skills: bool
    experience_level: str | None
    has_projects: bool | None
    confirmed_fields: list[str]
    # Discovery / derived recommendation state (reset on background shift)
    asks: int
    asked_fields: list[str]
    clarification_attempts: dict[str, int]
    recommended_tracks: list[RecommendedTrackRef]


def _safe_load_programs() -> list[Any]:
    try:
        return list(load_programs())
    except Exception:
        return []


def _program_has_any_rule(program: Any) -> bool:
    return bool(
        program.min_qualification is not None
        or program.max_qualification is not None
        or program.max_age is not None
        or program.allowed_fields
    )


def _evaluate_candidate_eligibility(
    profile: Profile,
    candidate: RecommendationCandidate,
    programs_by_id: dict[str, Any],
    today: date,
) -> tuple[EligibilityStatus, EligibilityReason, tuple[str, ...]]:
    """Evaluate documented eligibility strictly via Phase 1 URL -> catalog_program join.

    Never converts missing/empty rules into 'eligible'.
    """
    catalog_program: str | None = None
    if candidate.source_page_url:
        hit = _catalog_lookup_by_url().get(candidate.source_page_url.strip().rstrip("/"))
        if hit is not None:
            _tid, catalog_program = hit
    if not catalog_program or catalog_program not in programs_by_id:
        return "unknown", "program_not_in_catalog", ()

    program = programs_by_id[catalog_program]
    if not _program_has_any_rule(program):
        return "unknown", "no_rules_documented", ()

    elig = evaluate_eligibility(profile, program, today)
    if elig.unmet:
        return "not_eligible", "unmet_documented_rule", tuple(elig.unmet)
    if elig.missing:
        return "unknown", "missing_user_info", tuple(elig.missing)
    if elig.met:
        return "documented_rules_met", "all_documented_rules_met", ()
    return "unknown", "no_rules_documented", ()


def _format_evidence_notes(
    candidate: RecommendationCandidate,
    experience_level: str | None,
    has_projects: bool | None,
    lang: str,
) -> list[str]:
    """Render Skill/Interest Match, Readiness, and Documented Eligibility separately."""
    sep = "، " if lang == "ar" else ", "
    notes: list[str] = []

    if candidate.evidence_tier in ("full_prereq", "partial_prereq"):
        all_skills = _merge_skills(candidate.matched_prereq_skills, candidate.matched_content_skills)
        joined = sep.join(all_skills[:4])
        if candidate.matched_content_skills:
            notes.append(
                _COPY["match_both"][lang].format(
                    matched=candidate.prereq_matched_unit_count,
                    total=candidate.prereq_total_count,
                    skills=joined,
                )
            )
        else:
            notes.append(
                _COPY["match_prereq"][lang].format(
                    matched=candidate.prereq_matched_unit_count,
                    total=candidate.prereq_total_count,
                    skills=joined,
                )
            )
    elif candidate.evidence_tier == "interest_guided":
        notes.append(
            _COPY["match_interest"][lang].format(
                interests=sep.join(candidate.matched_interest_terms[:3])
            )
        )
    elif candidate.evidence_tier == "weak_content_only":
        notes.append(
            _COPY["match_content"][lang].format(
                skills=sep.join(candidate.matched_content_skills[:4])
            )
        )

    # Independent Readiness note (never inferred from formal eligibility or missing prereqs)
    if candidate.prereq_uncertain:
        notes.append(_COPY["readiness_unknown"][lang])
    elif experience_level in ("practical", "project_work") or has_projects is True:
        notes.append(_COPY["readiness_ready"][lang])
    elif experience_level in ("studied_basics", "beginner_skills", "none"):
        notes.append(_COPY["readiness_basics"][lang])
    else:
        notes.append(_COPY["readiness_unknown"][lang])

    # Independent Documented Eligibility note
    if candidate.eligibility_status == "documented_rules_met":
        notes.append(_COPY["elig_met"][lang])
    elif candidate.eligibility_reason == "no_rules_documented":
        notes.append(_COPY["elig_no_rules"][lang])
    elif candidate.eligibility_reason == "missing_user_info":
        notes.append(_COPY["elig_missing"][lang].format(fields=sep.join(candidate.eligibility_missing)))
    else:
        notes.append(_COPY["elig_unmapped"][lang])

    return notes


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


class PersonalizationService:
    def __init__(
        self,
        llm: LLMClient,
        *,
        ranker: CandidateRanker | None,
        contact_url: str = CONTACT_URL,
        max_asks: int = SAFETY_MAX_ASKS,
        programs: Sequence[Any] | None = None,
    ) -> None:
        self._llm = llm
        self._ranker = ranker
        self._contact_url = contact_url
        self._max_asks = max_asks
        self._programs_override = list(programs) if programs is not None else None

    def _programs(self) -> list[Any]:
        return self._programs_override if self._programs_override is not None else _safe_load_programs()

    def handle(self, request: ChatRequest) -> ChatResponse:
        """One turn with no conversation state."""
        return self.run(request, None)[0]

    def _select_next_question(
        self,
        profile: Profile,
        *,
        required_by_rules: Sequence[str],
        no_skills: bool,
        experience_level: str | None,
        asked_fields: Sequence[str],
        clarification_attempts: dict[str, int],
    ) -> str | None:
        """Select the single most informative missing discovery field."""
        candidates: list[str] = []
        for f in required_by_rules:
            if f not in candidates:
                candidates.append(f)
        if not profile.skills and not no_skills:
            candidates.append("skills")
        elif profile.skills and experience_level is None:
            candidates.append("experience_level")
        if (no_skills or experience_level in ("none", "beginner_skills")) and not profile.interests:
            candidates.append("interests")

        # Allow one immediate distinct retry for field_of_study before moving to the next field.
        if (
            asked_fields
            and asked_fields[-1] == "field_of_study"
            and "field_of_study" in candidates
            and clarification_attempts.get("field_of_study", 0) < 2
        ):
            return "field_of_study"

        # Prefer unasked fields first; allow at most 1 targeted retry per field.
        for field in candidates:
            if field not in asked_fields:
                return field
        for field in candidates:
            if clarification_attempts.get(field, 0) < 2:
                return field
        return None

    def run(
        self, request: ChatRequest, held: RecommendationProgress | None
    ) -> tuple[ChatResponse, RecommendationProgress]:
        """Adaptive discovery + readiness gate, preserving confirmed facts across resets."""
        prev_profile = Profile.model_validate(held["profile"]) if (held and held.get("profile")) else Profile()
        asks = held.get("asks", 0) if held else 0
        no_skills = bool(held.get("no_skills", False)) if held else False
        experience_level: str | None = held.get("experience_level") if held else None
        has_projects: bool | None = held.get("has_projects") if held else None
        asked_fields: list[str] = list(held.get("asked_fields") or []) if held else []
        confirmed_fields: list[str] = list(held.get("confirmed_fields") or []) if held else []
        clarification_attempts: dict[str, int] = dict(held.get("clarification_attempts") or {}) if held else {}

        # Extract profile via LLM, then enforce Guardrail 2 for BOTH canonical and arbitrary skills.
        fresh = extract_profile(request.message, Profile(), self._llm)
        confirmed_skills, intent_interests, excluded_skills = _extract_skills_by_intent(request.message)
        excluded_keys = {normalize(s) for s in excluded_skills}
        intent_interest_keys = {normalize(s) for s in intent_interests}
        llm_kept_skills, llm_routed_interests = _filter_llm_skills_by_intent(
            request.message, fresh.skills
        )
        filtered_llm_skills = [
            s
            for s in llm_kept_skills
            if normalize(s) not in excluded_keys and normalize(s) not in intent_interest_keys
        ]
        fresh_skills = _merge_skills(filtered_llm_skills, confirmed_skills)
        fresh_interests = _merge_skills(
            _merge_skills(fresh.interests, intent_interests), llm_routed_interests
        )

        # Preserve unrelated confirmed user facts when qualification/field_of_study changes;
        # reset ONLY discovery/derived recommendation state.
        switched_background = bool(
            held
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
            asks = 0
            asked_fields = []
            clarification_attempts = {}

        merged_skills = _merge_skills(prev_profile.skills, fresh_skills)
        merged_interests = _merge_skills(prev_profile.interests, fresh_interests)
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
                "skills": merged_skills,
                "interests": merged_interests,
            }
        )

        # Update confirmed_fields from positively extracted facts only (asked != answered).
        for fld, val in (
            ("qualification", fresh.qualification),
            ("age", fresh.age),
            ("field_of_study", fresh.field_of_study),
            ("goal", fresh.goal),
        ):
            if val is not None and fld not in confirmed_fields:
                confirmed_fields.append(fld)
        if fresh_skills and "skills" not in confirmed_fields:
            confirmed_fields.append("skills")
        if fresh_interests and "interests" not in confirmed_fields:
            confirmed_fields.append("interests")

        # Update no_skills & experience_level independently (never wipe confirmed skills).
        explicit_no_skills = _states_no_skills(request.message)
        if profile.skills:
            no_skills = False
        elif explicit_no_skills:
            no_skills = True
            if "skills" not in confirmed_fields:
                confirmed_fields.append("skills")

        exp_level, proj_flag = _extract_experience_signals(
            request.message,
            has_skills=bool(profile.skills),
            explicitly_no_skills=no_skills,
        )
        if exp_level is not None:
            experience_level = exp_level
            if "experience_level" not in confirmed_fields:
                confirmed_fields.append("experience_level")
        if proj_flag is not None:
            has_projects = proj_flag

        # Treat a beginner reply immediately following the skills prompt (with no skills
        # provided) as an explicit answer confirming no current technical skills.
        if (
            not profile.skills
            and exp_level == "none"
            and asked_fields
            and asked_fields[-1] == "skills"
            and not no_skills
        ):
            no_skills = True
            if "skills" not in confirmed_fields:
                confirmed_fields.append("skills")

        # Read approved catalog metadata (pure local read, NOT Qdrant retrieval).
        programs = self._programs()
        gaps = missing_for_recommendation(profile, programs, date.today())

        # Determine next single discovery question (0 Qdrant calls during needs_discovery).
        next_q = self._select_next_question(
            profile,
            required_by_rules=gaps.required,
            no_skills=no_skills,
            experience_level=experience_level,
            asked_fields=asked_fields,
            clarification_attempts=clarification_attempts,
        )
        if next_q is not None and asks < self._max_asks:
            if next_q not in asked_fields:
                asked_fields.append(next_q)
            clarification_attempts[next_q] = clarification_attempts.get(next_q, 0) + 1
            q_text = _question_for_field(
                next_q,
                request.lang,
                profile.qualification,
                is_retry=(clarification_attempts[next_q] >= 2),
            )
            response = self._reply(
                q_text,
                reply_kind="clarify",
                profile_missing=[next_q],
            )
            return response, {
                "profile": profile.model_dump(mode="json"),
                "asks": asks + 1,
                "no_skills": no_skills,
                "experience_level": experience_level,
                "has_projects": has_projects,
                "asked_fields": asked_fields,
                "confirmed_fields": confirmed_fields,
                "clarification_attempts": clarification_attempts,
                "recommended_tracks": [],
            }

        is_preliminary = bool(gaps.required) or (next_q is not None)
        response, recommended_refs = self._recommend_with_refs(
            request,
            profile,
            incomplete=is_preliminary,
            experience_level=experience_level,
            has_projects=has_projects,
            programs=programs,
        )
        return response, {
            "profile": profile.model_dump(mode="json"),
            "asks": 0,
            "no_skills": no_skills,
            "experience_level": experience_level,
            "has_projects": has_projects,
            "asked_fields": asked_fields,
            "confirmed_fields": confirmed_fields,
            "clarification_attempts": clarification_attempts,
            "recommended_tracks": recommended_refs,
        }

    def _recommend(
        self, request: ChatRequest, profile: Profile, *, incomplete: bool
    ) -> ChatResponse:
        return self._recommend_with_refs(
            request, profile, incomplete=incomplete, programs=self._programs()
        )[0]

    def _recommend_with_refs(
        self,
        request: ChatRequest,
        profile: Profile,
        *,
        incomplete: bool,
        experience_level: str | None = None,
        has_projects: bool | None = None,
        programs: Sequence[Any] | None = None,
    ) -> tuple[ChatResponse, list[RecommendedTrackRef]]:
        if self._ranker is None:
            return self._unavailable(request.lang), []

        raw_candidates = self._ranker.candidates(profile, request.message)
        programs_list = list(programs) if programs is not None else self._programs()
        programs_by_id = {p.id: p for p in programs_list}
        today = date.today()
        practical_evidence = (
            experience_level in ("practical", "project_work") or has_projects is True
        )

        evaluated: list[RecommendationCandidate] = []
        for candidate in raw_candidates:
            # Never display semantic-similarity-only candidates (even in preliminary mode).
            if candidate.evidence_tier == "insufficient":
                continue
            elig_status, elig_reason, elig_missing = _evaluate_candidate_eligibility(
                profile, candidate, programs_by_id, today
            )
            # Confirmed ineligible tracks are never presented as suitable recommendations.
            if elig_status == "not_eligible":
                continue
            bonus = candidate.combined_score or candidate.score
            if practical_evidence and candidate.evidence_tier in ("full_prereq", "partial_prereq"):
                bonus += 0.05
            evaluated.append(
                replace(
                    candidate,
                    practical_evidence=practical_evidence,
                    combined_score=bonus,
                    eligibility_status=elig_status,
                    eligibility_reason=elig_reason,
                    eligibility_missing=elig_missing,
                )
            )

        evaluated.sort(
            key=lambda c: (
                -_TIER_RANK.get(c.evidence_tier, 0),
                -c.effective_score,
                -c.score,
                c.name.casefold(),
            )
        )
        if not evaluated:
            return (
                self._reply(
                    _COPY["no_strong_match"][request.lang].format(url=self._contact_url),
                    reply_kind="not_found",
                ),
                [],
            )

        selected = [c for c in evaluated if c.status == "open"] + [
            c for c in evaluated if c.status == "unknown"
        ]
        selected = selected[:MAX_ROWS]
        if not selected:
            selected = [c for c in evaluated if c.status == "closed"][:MAX_ROWS]

        lines: list[str] = []
        citations: list[Citation] = []
        if selected and all(c.status == "closed" for c in selected):
            lines.append(
                "التراكات الأقرب لبياناتك ومهاراتك، لكن التسجيل ظاهر كمغلق:"
                if request.lang == "ar"
                else "The closest tracks to your profile and skills, but registration is listed as closed:"
            )
        elif incomplete:
            lines.append(_COPY["preliminary_header"][request.lang])
        else:
            lines.append(_COPY["recommendations"][request.lang])

        for candidate in selected:
            status = _COPY[candidate.status][request.lang]
            line = f"- [{candidate.name}]({candidate.url}) — {candidate.initiative}; {status}"
            evidence_notes = _format_evidence_notes(
                candidate, experience_level, has_projects, request.lang
            )
            if evidence_notes:
                line += "\n  " + "\n  ".join(evidence_notes)
            snapshot = _snapshot_date(candidate.scraped_at)
            if snapshot:
                line += f" ({_COPY['snapshot'][request.lang].format(date=snapshot)})"
            lines.append(line)
            citations.append(Citation(title=candidate.name, url=candidate.url))
            if candidate.status == "open" and candidate.apply_url:
                citations.append(Citation(title=f"Apply: {candidate.name}", url=candidate.apply_url))

        answer = "\n".join(lines)
        if incomplete:
            answer += "\n\n" + _COPY["incomplete"][request.lang]
        recommended_refs = [_candidate_to_ref(c) for c in selected]
        return (
            self._reply(
                answer,
                reply_kind="answer",
                citations=_unique_citations(citations),
            ),
            recommended_refs,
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
    "RecommendedTrackRef",
    "RecommendationProgress",
    "build_personalization_service",
    "build_query",
    "candidates_from_hits",
    "extract_known_skills",
]
