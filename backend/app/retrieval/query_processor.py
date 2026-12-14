"""Query processing for NTI ChatBot (Arabic, Egyptian Arabic, English, mixed).

Prepares incoming user queries for dense, sparse, and hybrid retrieval while:
- preserving the exact original query, numbers, dates, percentages, URLs, emails,
  track codes, and technical acronyms;
- performing lightweight, deterministic language & dialect detection;
- applying conservative Arabic/English normalization;
- supporting optional, non-hallucinatory contextual query rewriting;
- applying configurable, controlled bilingual query expansion; and
- extracting conservative, schema-verified metadata filters.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal, Protocol, Sequence

from pydantic import BaseModel, Field

try:
    from app import config
except ImportError:  # pragma: no cover - standalone import fallback
    from backend.app import config  # type: ignore

LanguageCode = Literal["ar", "en", "mixed", "unknown"]
DialectCode = Literal["ar-EG", "ar-MSA", "none", "unknown"]
AudienceType = Literal["students", "graduates", "employees"]

# ---------------------------------------------------------------------------
# Unicode & pattern constants
# ---------------------------------------------------------------------------
_ARABIC_CHAR_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3\u06FA-\u06FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_ARABIC_TOKEN_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3\u06FA-\u06FF]+")
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._+-]*")

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
_ARABIC_TATWEEL_RE = re.compile(r"\u0640")
_ALEF_TRANS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
_LEXICAL_AR_TRANS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
_ARABIC_DIGIT_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

_URL_RE = re.compile(r"https?://[^\s<>\]\)]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_TRACK_CODE_RE = re.compile(r"\b([DEINSW]\d{3})\b", re.IGNORECASE)
_PROTECTED_TOKEN_RE = re.compile(
    r"https?://[^\s<>\]\)]+"
    r"|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|\b[DEINSW]\d{3}\b"
    r"|\b[A-Za-z]+[-./][A-Za-z0-9.-]+\b",
    re.IGNORECASE,
)

# Verified track codes from data/chunked/chunks.jsonl.
KNOWN_TRACK_CODES: frozenset[str] = frozenset({
    "D001", "D004", "E005", "E009",
    "I005", "I009", "I010", "I011", "I016", "I017", "I019", "I020", "I021", "I024",
    "N002", "N004", "N006",
    "S006", "S009", "S012", "S013", "S014", "S015",
    "W003", "W004", "W005",
})

# Technical terms and acronyms whose casing should be preserved during normalization.
PRESERVED_ACRONYMS: frozenset[str] = frozenset({
    "NTI", "MCIT", "DEY", "ETA", "AI", "ML", "IT", "ICT", "RAG", "LLM", "NLP",
    "CV", "GPA", "ERP", "SAP", "CCNA", "CCIE", "SOC", "GRC", "IOT", "VOIP",
    "NOC", "PCB", "ISDT", "API", "UI", "UX", "ID", "PDF", "BGE-M3", "PYTHON",
    "DEVOPS", "DEVSECOPS", "AIOPS", "DATAOPS", "SOA", "AWS", "GCP", "SQL",
})

# Egyptian colloquial markers (normalized Alef forms included for robust matching).
_EGYPTIAN_MARKERS: frozenset[str] = frozenset({
    "ايه", "إيه", "ازاي", "إزاي", "امتى", "إمتى", "فين", "مين", "كام",
    "عشان", "علشان", "ينفع", "اقدر", "أقدر", "عايز", "عايزة", "محتاج",
    "بتاع", "بتاعة", "بتوع", "دلوقتي", "كده", "برضو", "بس", "مش",
    "لازم", "هعرف", "هاخد", "هتعلم", "هتفتح", "اتقبلت", "بيقول",
    "بيبلغوني", "بيعلنوا", "بيشرح", "بتاخد", "بتشمل", "بتديني",
    "تلات", "اتنين", "اكتر", "أكتر", "اسيب", "أسيب", "اللي",
    "ده", "دي", "دول", "طب", "طيب", "ليه", "احنا", "إحنا",
    "اروح", "أروح", "اجيب", "أجيب", "اصلح", "أصلح", "اغير", "أغير",
    "ابدل", "أبدل", "اسلم", "أسلم", "اعتذر", "أعتذر", "اأجل", "أأجل",
    "الاقي", "ألاقي", "مفيش", "مافيش", "عندي", "معايا", "بيا",
    "تانية", "تالتة", "رابعة", "اولى", "أولى", "غلط", "باسورد",
    "انترفيو", "إنترفيو", "لابتوب", "مواعيد", "ميعاد", "تراكات", "تراك",
})

# Verified NTI initiatives mapped from unambiguous aliases -> initiative_id.
INITIATIVE_ALIASES: dict[str, tuple[str, str]] = {
    "hireready": ("dey-hireready", "HireReady"),
    "hire ready": ("dey-hireready", "HireReady"),
    "هاير ريدي": ("dey-hireready", "HireReady"),
    "career launch": ("dey-career-launch", "Career Launch"),
    "كارير لانش": ("dey-career-launch", "Career Launch"),
    "evening upskilling": ("dey-upskilling-evening", "Evening Upskilling"),
    "upskilling programs": ("dey-upskilling-evening", "Evening Upskilling"),
    "التدريب المسائي": ("dey-upskilling-evening", "Evening Upskilling"),
    "البرنامج المسائي": ("dey-upskilling-evening", "Evening Upskilling"),
    "النسخة المسائية": ("dey-upskilling-evening", "Evening Upskilling"),
    "creativa": ("dey-creativa", "Creativa"),
    "كريتيفا": ("dey-creativa", "Creativa"),
    "huawei eta": ("nti-huawei-eta", "Huawei ETA"),
    "هواوي": ("nti-huawei-eta", "Huawei ETA"),
    "egyptian talents academy": ("nti-huawei-eta", "Huawei ETA"),
    "summer training": ("nti-summer-training", "Summer Training"),
    "التدريب الصيفي": ("nti-summer-training", "Summer Training"),
    "progig": ("nti-progig", "ProGIG"),
    "الحاسب المحمول": ("nti-progig", "ProGIG"),
    "الحاسب الالي المحمول": ("nti-progig", "ProGIG"),
    "wazeefa-tech": ("wazeefa-tech", "Wazeefa-Tech"),
    "wazeefa tech": ("wazeefa-tech", "Wazeefa-Tech"),
    "وظيفة تك": ("wazeefa-tech", "Wazeefa-Tech"),
    "postgraduate diploma": ("nti-postgraduate-diploma", "Postgraduate Diploma"),
    "الدبلومة": ("nti-postgraduate-diploma", "Postgraduate Diploma"),
    "ccie mobile lab": ("nti-ccie-mobile-lab", "CCIE Mobile Lab"),
    "mobile lab": ("nti-ccie-mobile-lab", "CCIE Mobile Lab"),
    "nti erp courses": ("nti-erp-courses", "NTI ERP Courses"),
}

# Controlled bilingual expansion dictionary grounded in NTI's actual corpus.
# Keys are matched on normalized Arabic (Alef-normalized) or lowercased English.
DEFAULT_EXPANSION_LEXICON: dict[str, tuple[str, ...]] = {
    "التقديم": ("apply", "application", "registration", "eligible"),
    "تقديم": ("apply", "application", "registration"),
    "اقدم": ("apply", "eligible", "registration"),
    "ينفع اقدم": ("eligible", "apply"),
    "مؤهل": ("eligible", "eligibility", "qualification"),
    "التسجيل": ("registration", "register", "enrollment"),
    "تسجيل": ("registration", "register", "enrollment"),
    "اسجل": ("register", "enrollment"),
    "سجل": ("register", "enrollment"),
    "شروط": ("eligibility", "requirements", "conditions", "prerequisites"),
    "الشروط": ("eligibility", "requirements", "conditions"),
    "متطلبات": ("requirements", "prerequisites"),
    "الخريجين": ("graduates", "alumni"),
    "للخريجين": ("graduates", "alumni"),
    "خريجين": ("graduates",),
    "خريج": ("graduate", "graduates"),
    "التخرج": ("graduation", "certificate"),
    "طالب": ("student", "students"),
    "طلاب": ("students",),
    "للطلاب": ("students",),
    "طلبة": ("students",),
    "للطلبة": ("students",),
    "موظف": ("employed", "employees", "working"),
    "للموظفين": ("employees", "employed"),
    "بشتغل": ("employed", "working", "employees"),
    "شغال": ("employed", "working"),
    "منحة": ("scholarship", "initiative"),
    "المنحة": ("scholarship", "initiative"),
    "التخصص": ("track", "specialization"),
    "تخصص": ("track", "specialization"),
    "تراك": ("track", "course"),
    "مسار": ("track", "path"),
    "المسار": ("track", "path"),
    "مدة": ("duration", "months", "hours", "days"),
    "مدتها": ("duration", "months", "hours"),
    "مدته": ("duration", "months", "hours"),
    "ساعة": ("hours",),
    "ساعات": ("hours",),
    "يوم": ("days",),
    "شهر": ("months",),
    "شهور": ("months",),
    "حضور": ("attendance", "premises", "onsite"),
    "احضر": ("attendance", "premises", "onsite"),
    "حضوري": ("attendance", "onsite", "premises"),
    "اونلاين": ("online", "remote", "attendance"),
    "المقر": ("premises", "locations", "campus"),
    "عملي": ("practical", "hands-on"),
    "تطبيق": ("practical", "hands-on"),
    "نظري": ("theoretical",),
    "مكافاة": ("allowance", "monthly"),
    "شهادة": ("certificate", "certificates"),
    "شهادات": ("certificates", "certificate"),
    "تقدير": ("GPA", "grade"),
    "مقابلة": ("interview", "acceptance"),
    "انترفيو": ("interview", "acceptance"),
    "نتيجة": ("results", "announced"),
    "اتقبلت": ("accepted", "acceptance"),
    "مقبول": ("accepted", "acceptance"),
    "قبول": ("acceptance", "admission"),
    "انسحب": ("withdraw", "withdrawal"),
    "انسحاب": ("withdraw", "withdrawal"),
    "اعتذر": ("withdraw", "deferral"),
    "تاجيل": ("defer", "deferral"),
    "ااجل": ("defer", "deferral"),
    "اعدل": ("correction", "modify", "email"),
    "اصلح": ("correction", "modify", "email"),
    "غلط": ("incorrect", "wrong", "email"),
    "بيانات": ("data", "information"),
    "رغباتي": ("preferences",),
    "اولوياتي": ("preferences",),
    "ترتيب": ("order", "sequence", "preferences"),
    "كمبيوتر": ("computer", "laptop"),
    "لابتوب": ("laptop", "computer"),
    "جهاز": ("computer", "laptop"),
    "غير مصري": ("Egyptians", "nationality"),
    "مصري": ("Egyptians", "nationality"),
    "جنسيات": ("nationality", "Egyptians"),
    "محتوى": ("content", "curriculum"),
    "التواصل": ("contact", "email", "locations"),
    "معاد": ("date", "schedule", "time"),
    "ميعاد": ("date", "deadline", "time"),
    "اخر ميعاد": ("deadline", "closing"),
    "باسورد": ("password", "account"),
    "حساب": ("account", "profile"),
    "وحدة": ("unit", "training"),
    "وحدات": ("units", "training"),
    "امتحان": ("test", "exam", "admission"),
    "تاهيل": ("career", "development", "soft"),
    "التقنية": ("technical",),
    "تقني": ("technical",),
    "المعهد القومي للاتصالات": ("NTI", "National", "Telecommunication", "Institute"),
    "المعهد": ("institute", "NTI"),
    "مفتوح": ("open", "closed", "registration"),
    "الدبلومة": ("postgraduate", "diploma"),
    "موقع": ("website", "url", "page"),
    "صفحة": ("page", "url"),
    "لينك": ("url", "link"),
    "الصيفي": ("summer", "training", "internship"),
    "المسائي": ("evening", "upskilling"),
    "المسائية": ("evening", "upskilling"),
    # Where-questions: the branch/address chunks are English, so add the words they contain.
    "فين": ("location", "address"),
    "مقر": ("address", "location", "contact"),
    "عنوان": ("address", "location"),
    "فرع": ("branch", "address", "location"),
    "فروع": ("branches", "address", "location"),
    # Arabic place names -> the English names used in the branch/address chunks.
    "مدينة نصر": ("Nasr", "City", "Cairo"),
    "القرية الذكية": ("Smart", "Village"),
    "العاصمة الادارية": ("New", "Capital", "Knowledge", "City"),
    "القاهرة": ("Cairo",),
    "الجيزة": ("Giza",),
    "الاسكندرية": ("Alexandria",),
    "اسكندرية": ("Alexandria",),
    "المنصورة": ("Mansoura", "Dakahlia"),
    "الدقهلية": ("Mansoura", "Dakahlia"),
    "المنوفية": ("Monufia",),
    "شبين الكوم": ("Monufia",),
    "بني سويف": ("Bani", "sweif"),
    "المنيا": ("Minya",),
    "اسيوط": ("Asyut",),
    "سوهاج": ("Sohag",),
    "قنا": ("Qena",),
    "اسوان": ("Aswan",),
    "الوادي الجديد": ("New", "Valley"),
    "بنها": ("Banha", "Qalyubia"),
    "القليوبية": ("Banha", "Qalyubia"),
    "بورسعيد": ("Port", "Said"),
    "الفيوم": ("Fayoum",),
    "الزقازيق": ("Sharqia", "Zagazig"),
    "طنطا": ("Gharbia", "Tanta"),
    # Reverse English -> Arabic for Arabic-only PDFs (ProGIG & Wazeefa-Tech)
    "laptop financing": ("تمويل", "حاسب", "محمول"),
    "wazeefa": ("وظيفة", "تك"),
    "progig": ("تمويل", "حاسب", "محمول"),
}

_KNOWN_LOCATIONS: dict[str, str] = {
    "القاهرة": "Cairo",
    "cairo": "Cairo",
    "الجيزة": "Giza",
    "giza": "Giza",
    "الاسكندرية": "Alexandria",
    "alexandria": "Alexandria",
    "القرية الذكية": "Smart Village",
    "smart village": "Smart Village",
    "مدينة نصر": "Nasr City",
    "nasr city": "Nasr City",
    "العاصمة الادارية": "New Capital",
    "new capital": "New Capital",
}

_FOLLOWUP_PREFIX_RE = re.compile(
    r"^(?:طب|طيب|وبالنسبة|امال|أمال|و\s*(?:كم|كام|ايه|امتى|فين|مين|هل|الشروط|المواعيد|التفاصيل|الساعات)|what about|how about|and)\b",
    re.IGNORECASE,
)
_DEICTIC_REF_RE = re.compile(
    r"(?:البرنامج ده|المنحة دي|التراك ده|المبادرة دي|المسار ده|الدورة دي|"
    r"\b(?:بتاعه|بتاعته|بتاعها|بتاعتها|شروطه|شروطها|مدته|مدتها|تفاصيله|تفاصيلها|مواعيده|مواعيدها)\b|"
    r"\bthis program\b|\bthis track\b|\bthis scholarship\b|\bthis initiative\b|\bit\b)",
    re.IGNORECASE,
)
_ACCOUNT_HELP_RE = re.compile(
    r"(?:انشاء حساب|حساب مستخدم|صفحه التاكيد|رفع المستندات|تسجيل الدخول|خطوات التسجيل|"
    r"\buser profile\b|\bcreate account\b|\bconfirmation page\b|\bdocument upload\b|\bsign in\b|\badd course\b)",
    re.IGNORECASE,
)


class QueryRewriter(Protocol):
    """Optional external/LLM query rewriter interface."""

    def rewrite(
        self,
        query: str,
        conversation_context: Sequence[dict[str, str]] | None = None,
    ) -> str | None: ...


class MetadataFilters(BaseModel):
    """Structured retrieval filters separating hard VectorStore constraints from preferences."""

    language: str | None = None
    initiative_id: str | None = None
    record_type: str | None = None
    section_type: str | None = None
    category_id: str | None = None
    track_code: str | None = None
    audience: AudienceType | None = None
    student_year: int | None = None
    years_since_graduation: int | None = None
    soft_preferences: dict[str, Any] = Field(default_factory=dict)

    def to_vector_store_kwargs(self) -> dict[str, Any]:
        """Return only hard filter arguments accepted by VectorStore.search()."""
        out: dict[str, Any] = {}
        for field_name in (
            "language",
            "initiative_id",
            "record_type",
            "section_type",
            "category_id",
            "track_code",
            "audience",
            "student_year",
            "years_since_graduation",
        ):
            val = getattr(self, field_name)
            if val is not None and val != "":
                out[field_name] = val
        return out

    def merge_explicit(self, explicit: MetadataFilters | dict[str, Any] | None) -> MetadataFilters:
        """Merge caller-provided explicit filters on top of auto-extracted filters."""
        if explicit is None:
            return self.model_copy(deep=True)
        if isinstance(explicit, MetadataFilters):
            data = explicit.model_dump(exclude_unset=True)
        else:
            data = dict(explicit)

        merged = self.model_dump()
        merged_soft = dict(self.soft_preferences)
        if "soft_preferences" in data and isinstance(data["soft_preferences"], dict):
            merged_soft.update(data["soft_preferences"])
        for k, v in data.items():
            if k == "soft_preferences":
                continue
            if v is not None and v != "":
                merged[k] = v
        merged["soft_preferences"] = merged_soft
        return MetadataFilters(**merged)


class ProcessedQuery(BaseModel):
    """Structured output of QueryProcessor used by dense, sparse, and hybrid retrieval."""

    original_query: str
    normalized_query: str
    rewritten_query: str | None = None
    effective_query: str
    dense_query: str
    sparse_query: str
    retrieval_queries: list[str] = Field(default_factory=list)
    language: LanguageCode = "unknown"
    dialect: DialectCode = "unknown"
    expanded_terms: list[str] = Field(default_factory=list)
    filters: MetadataFilters = Field(default_factory=MetadataFilters)
    is_empty: bool = False
    needs_clarification: bool = False
    rewrite_applied: bool = False
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Normalization & tokenization helpers
# ---------------------------------------------------------------------------
def normalize_arabic_for_lexical(text: str) -> str:
    """Normalize Arabic text for lexical indexing/matching (BM25)."""
    text = unicodedata.normalize("NFKC", text)
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    text = _ARABIC_TATWEEL_RE.sub("", text)
    text = text.translate(_LEXICAL_AR_TRANS)
    text = text.translate(_ARABIC_DIGIT_TRANS)
    return text


def tokenize_for_lexical(text: str) -> list[str]:
    """Tokenize Arabic, English, numbers, and technical codes for BM25."""
    if not text or not text.strip():
        return []
    # Preserve URLs/emails/hyphenated technical terms as whole tokens AND sub-tokens.
    extra_tokens: list[str] = []
    for m in _PROTECTED_TOKEN_RE.finditer(text):
        tok = m.group(0).casefold()
        if any(sep in tok for sep in ("-", ".", "/", "@")):
            extra_tokens.append(tok)
    cleaned = normalize_arabic_for_lexical(text).casefold()
    # Keep Unicode word tokens (excludes Arabic punctuation like ؟ ، ؛);
    # split attached Arabic/Latin boundaries (e.g. لHireReady).
    cleaned = re.sub(r"([\u0621-\u064A\u066E-\u06D3])([a-z0-9])", r"\1 \2", cleaned)
    cleaned = re.sub(r"([a-z0-9])([\u0621-\u064A\u066E-\u06D3])", r"\1 \2", cleaned)
    tokens = re.findall(r"\w+", cleaned)
    return tokens + extra_tokens


def detect_language(text: str) -> tuple[LanguageCode, DialectCode]:
    """Detect query language ('ar', 'en', 'mixed', 'unknown') and Arabic dialect."""
    if not text or not text.strip():
        return "unknown", "unknown"

    # Ignore URLs, emails, and pure numbers when measuring script presence.
    stripped = _URL_RE.sub(" ", text)
    stripped = _EMAIL_RE.sub(" ", stripped)

    ar_tokens = _ARABIC_TOKEN_RE.findall(stripped)
    en_tokens = _LATIN_TOKEN_RE.findall(stripped)

    has_ar = bool(ar_tokens)
    has_en = bool(en_tokens)

    if not has_ar and not has_en:
        return "unknown", "unknown"

    dialect: DialectCode = "none"
    if has_ar:
        norm_ar = [
            _ARABIC_DIACRITICS_RE.sub("", _ARABIC_TATWEEL_RE.sub("", t)).translate(_ALEF_TRANS)
            for t in ar_tokens
        ]
        # Check single tokens and common Egyptian bigrams (e.g. "قد ايه", "اعمل ايه").
        joined = " ".join(norm_ar)
        is_egy = any(t in _EGYPTIAN_MARKERS for t in norm_ar) or any(
            phrase in joined for phrase in ("قد ايه", "اعمل ايه", "من غير", "قبل كده", "على كده")
        )
        dialect = "ar-EG" if is_egy else "ar-MSA"

    if has_ar and has_en:
        return "mixed", dialect
    if has_ar:
        return "ar", dialect
    return "en", "none"


def normalize_query(text: str) -> str:
    """Apply conservative Arabic/English normalization while preserving key entities."""
    if not text:
        return ""
    # Protect URLs, emails, track codes, and hyphenated/dotted technical tokens.
    protected: list[str] = []

    def _mask(match: re.Match[str]) -> str:
        idx = len(protected)
        protected.append(match.group(0))
        return f" __PROT_{idx}__ "

    masked = _PROTECTED_TOKEN_RE.sub(_mask, text)
    masked = unicodedata.normalize("NFKC", masked)
    masked = _ARABIC_DIACRITICS_RE.sub("", masked)
    masked = _ARABIC_TATWEEL_RE.sub("", masked)
    masked = masked.translate(_ALEF_TRANS)

    # Collapse repeated punctuation conservatively (??? -> ?, !! -> !).
    masked = re.sub(r"([?!؟])\1+", r"\1", masked)
    masked = re.sub(r"\.{3,}", "...", masked)

    # Normalize ALL-CAPS English shouting while keeping acronyms intact.
    latin_words = [w for w in re.findall(r"[A-Za-z]+", masked) if not w.startswith("__PROT_")]
    if len(latin_words) > 1 and all(w.isupper() for w in latin_words):
        def _fix_upper(m: re.Match[str]) -> str:
            w = m.group(0)
            if w.startswith("__PROT_"):
                return w
            return w if w.upper() in PRESERVED_ACRONYMS else w.lower()

        masked = re.sub(r"\b[A-Za-z]{2,}\b", _fix_upper, masked)

    # Restore protected tokens cleanly without introducing spurious spacing inside words.
    for idx, original_tok in enumerate(protected):
        token_out = original_tok.upper() if _TRACK_CODE_RE.fullmatch(original_tok) else original_tok
        masked = masked.replace(f"__PROT_{idx}__", token_out)

    # Collapse excessive whitespace.
    normalized = re.sub(r"\s+", " ", masked).strip()
    return normalized


# ---------------------------------------------------------------------------
# Query Processor
# ---------------------------------------------------------------------------
class QueryProcessor:
    """Reusable multilingual Query Processor for the NTI RAG retrieval pipeline."""

    def __init__(
        self,
        *,
        expansion_lexicon: dict[str, tuple[str, ...]] | None = None,
        initiative_aliases: dict[str, tuple[str, str]] | None = None,
        known_track_codes: frozenset[str] | set[str] | None = None,
        enable_expansion: bool | None = None,
        enable_rewriting: bool | None = None,
        enable_auto_filters: bool | None = None,
        max_expansion_terms: int = 14,
        llm_rewriter: QueryRewriter | None = None,
    ) -> None:
        self.expansion_lexicon = (
            DEFAULT_EXPANSION_LEXICON if expansion_lexicon is None else expansion_lexicon
        )
        self.initiative_aliases = (
            INITIATIVE_ALIASES if initiative_aliases is None else initiative_aliases
        )
        self.known_track_codes = (
            KNOWN_TRACK_CODES if known_track_codes is None else frozenset(known_track_codes)
        )
        self.enable_expansion = (
            config.ENABLE_QUERY_EXPANSION if enable_expansion is None else enable_expansion
        )
        self.enable_rewriting = (
            config.ENABLE_QUERY_REWRITING if enable_rewriting is None else enable_rewriting
        )
        self.enable_auto_filters = (
            config.ENABLE_AUTO_FILTERS if enable_auto_filters is None else enable_auto_filters
        )
        self.max_expansion_terms = max_expansion_terms
        self.llm_rewriter = llm_rewriter

    def process(
        self,
        query: str,
        *,
        conversation_context: Sequence[dict[str, str]] | None = None,
        explicit_filters: MetadataFilters | dict[str, Any] | None = None,
        enable_expansion: bool | None = None,
        enable_rewriting: bool | None = None,
        enable_auto_filters: bool | None = None,
    ) -> ProcessedQuery:
        """Process raw user query into normalized, rewritten, expanded, and filtered form."""
        raw_query = "" if query is None else str(query)
        if not raw_query.strip():
            merged_empty = MetadataFilters().merge_explicit(explicit_filters)
            return ProcessedQuery(
                original_query=raw_query,
                normalized_query="",
                rewritten_query=None,
                effective_query="",
                dense_query="",
                sparse_query="",
                retrieval_queries=[],
                language="unknown",
                dialect="unknown",
                filters=merged_empty,
                is_empty=True,
                warnings=["empty_query"],
            )

        language, dialect = detect_language(raw_query)
        normalized = normalize_query(raw_query)

        use_rewriting = self.enable_rewriting if enable_rewriting is None else enable_rewriting
        use_expansion = self.enable_expansion if enable_expansion is None else enable_expansion
        use_auto_filters = (
            self.enable_auto_filters if enable_auto_filters is None else enable_auto_filters
        )

        warnings: list[str] = []
        rewritten: str | None = None
        rewrite_applied = False
        needs_clarification = False

        if use_rewriting:
            rewritten, rewrite_applied, needs_clarification, rw_warn = self._maybe_rewrite(
                normalized, conversation_context
            )
            warnings.extend(rw_warn)

        effective_query = rewritten if (rewrite_applied and rewritten) else normalized

        if use_auto_filters:
            auto_filters = self.extract_metadata_filters(effective_query, language=language)
        else:
            auto_filters = MetadataFilters(soft_preferences={"query_language": language})

        final_filters = auto_filters.merge_explicit(explicit_filters)

        expanded_terms: list[str] = []
        if use_expansion:
            expanded_terms = self._controlled_expand(effective_query)

        dense_query = effective_query
        sparse_query = (
            f"{effective_query} {' '.join(expanded_terms)}".strip()
            if expanded_terms
            else effective_query
        )

        retrieval_queries = [effective_query]
        if normalized and normalized not in retrieval_queries:
            retrieval_queries.append(normalized)
        if sparse_query and sparse_query not in retrieval_queries:
            retrieval_queries.append(sparse_query)

        return ProcessedQuery(
            original_query=raw_query,
            normalized_query=normalized,
            rewritten_query=rewritten,
            effective_query=effective_query,
            dense_query=dense_query,
            sparse_query=sparse_query,
            retrieval_queries=retrieval_queries,
            language=language,
            dialect=dialect,
            expanded_terms=expanded_terms,
            filters=final_filters,
            is_empty=False,
            needs_clarification=needs_clarification,
            rewrite_applied=rewrite_applied,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # A.3 Controlled query rewriting
    # ------------------------------------------------------------------
    def _is_ambiguous_followup(self, normalized: str) -> bool:
        """Return True when the query looks like a context-dependent follow-up."""
        if self._find_initiative_mentions(normalized) or self._find_track_codes(normalized):
            return False
        if _DEICTIC_REF_RE.search(normalized):
            return True
        words = normalized.split()
        if len(words) <= 6 and _FOLLOWUP_PREFIX_RE.search(normalized):
            return True
        return False

    def _extract_context_entity(
        self, conversation_context: Sequence[dict[str, str]] | None
    ) -> str | None:
        """Extract the most recently mentioned verified track code and/or initiative from context."""
        if not conversation_context:
            return None
        for turn in reversed(conversation_context):
            content = str(turn.get("content") or "")
            if not content.strip():
                continue
            norm_turn = normalize_query(content)
            inits = self._find_initiative_mentions(norm_turn)
            codes = self._find_track_codes(norm_turn)
            if codes and inits:
                return f"{codes[-1]} {inits[-1][1]}"
            if codes:
                return codes[-1]
            if inits:
                return inits[-1][1]
        return None

    def _maybe_rewrite(
        self,
        normalized: str,
        conversation_context: Sequence[dict[str, str]] | None,
    ) -> tuple[str | None, bool, bool, list[str]]:
        warnings: list[str] = []
        ambiguous = self._is_ambiguous_followup(normalized)
        if not ambiguous:
            return None, False, False, warnings

        if self.llm_rewriter is not None:
            try:
                candidate = self.llm_rewriter.rewrite(normalized, conversation_context)
                if candidate and candidate.strip():
                    cleaned = normalize_query(candidate)
                    if cleaned and cleaned != normalized:
                        return cleaned, True, False, warnings
            except Exception as exc:  # pragma: no cover - defensive fallback
                warnings.append(f"rewriter_error:{type(exc).__name__}")

        entity_label = self._extract_context_entity(conversation_context)
        if entity_label:
            rewritten = f"{normalized} ({entity_label})"
            return rewritten, True, False, warnings

        # Do not hallucinate resolution when context is missing.
        warnings.append("unresolved_followup_without_context")
        return None, False, True, warnings

    # ------------------------------------------------------------------
    # A.4 Controlled bilingual query expansion
    # ------------------------------------------------------------------
    def _controlled_expand(self, text: str) -> list[str]:
        """Match curated lexicon keys against normalized text without duplicate/noisy terms."""
        norm_lex = normalize_arabic_for_lexical(text).casefold()
        norm_lex = re.sub(r"([\u0600-\u06FF])([a-z0-9])", r"\1 \2", norm_lex)
        norm_lex = re.sub(r"([a-z0-9])([\u0600-\u06FF])", r"\1 \2", norm_lex)
        existing_tokens = set(tokenize_for_lexical(text))
        padded = f" {norm_lex} "

        # Match longer phrases first, then single words.
        ordered_keys = sorted(self.expansion_lexicon.keys(), key=lambda k: (-len(k), k))
        added: list[str] = []
        seen_added: set[str] = set()

        for key in ordered_keys:
            norm_key = normalize_arabic_for_lexical(key).casefold()
            if " " in norm_key:
                matched = f" {norm_key} " in padded
            else:
                matched = norm_key in existing_tokens
            if not matched:
                continue
            for term in self.expansion_lexicon[key]:
                low = term.casefold()
                if low in existing_tokens or low in seen_added:
                    continue
                added.append(term)
                seen_added.add(low)
                if len(added) >= self.max_expansion_terms:
                    return added
        return added

    # ------------------------------------------------------------------
    # A.5 Conservative metadata filter extraction
    # ------------------------------------------------------------------
    def _find_initiative_mentions(self, text: str) -> list[tuple[str, str]]:
        """Return deduplicated list of (initiative_id, display_label) mentioned in text."""
        norm = normalize_arabic_for_lexical(text).casefold()
        norm = re.sub(r"([\u0621-\u064a\u066e-\u06d3])([a-z0-9])", r"\1 \2", norm)
        norm = re.sub(r"([a-z0-9])([\u0621-\u064a\u066e-\u06d3])", r"\1 \2", norm)
        cleaned_norm = re.sub(r"[^a-z0-9\u0621-\u064a\u066e-\u06d3-]+", " ", norm)
        # Strip attached Arabic clitic prepositions before "ال" (e.g. بالنسخة -> النسخة, للتدريب -> التدريب)
        cleaned_norm = re.sub(r"(?:^|\s)[وبفك](?=ال)", " ", cleaned_norm)
        cleaned_norm = re.sub(r"(?:^|\s)لل(?=[\u0621-\u064a])", " ال", cleaned_norm)
        cleaned_norm = re.sub(r"\s+", " ", cleaned_norm).strip()
        padded = f" {cleaned_norm} "
        found: list[tuple[str, str]] = []
        seen_ids: set[str] = set()
        for alias in sorted(self.initiative_aliases.keys(), key=len, reverse=True):
            norm_alias = normalize_arabic_for_lexical(alias).casefold()
            if f" {norm_alias} " in padded:
                init_id, label = self.initiative_aliases[alias]
                if init_id not in seen_ids:
                    found.append((init_id, label))
                    seen_ids.add(init_id)
        return found

    def _find_track_codes(self, text: str) -> list[str]:
        codes: list[str] = []
        for m in _TRACK_CODE_RE.finditer(text):
            code = m.group(1).upper()
            if code in self.known_track_codes and code not in codes:
                codes.append(code)
        return codes

    def extract_metadata_filters(
        self,
        text: str,
        *,
        language: LanguageCode | None = None,
    ) -> MetadataFilters:
        """Conservatively extract schema-verified filters; keep uncertain cues soft."""
        soft: dict[str, Any] = {}
        if language:
            soft["query_language"] = language

        # 1. Initiative ID: only set hard filter when exactly ONE initiative is mentioned
        #    and the query is not a cross-program comparison.
        norm_for_cmp = normalize_arabic_for_lexical(text).casefold()
        is_comparison = bool(
            re.search(
                r"(?:مقارنه|قارن|الفرق بين|\bcompare\b|\bcomparison\b|\bvs\.?\b|\bversus\b)",
                norm_for_cmp,
            )
        )
        is_account_help = bool(_ACCOUNT_HELP_RE.search(norm_for_cmp))
        inits = self._find_initiative_mentions(text)
        initiative_id: str | None = None
        if len(inits) == 1 and not is_comparison and not is_account_help:
            initiative_id = inits[0][0]
        elif inits:
            soft["mentioned_initiatives"] = [iid for iid, _ in inits]
            if is_account_help:
                soft["account_help_cue"] = True

        # 2. Track code: only set hard filter when exactly ONE verified track code is mentioned.
        codes = self._find_track_codes(text)
        track_code: str | None = None
        if len(codes) == 1:
            track_code = codes[0]
        elif len(codes) > 1:
            soft["mentioned_track_codes"] = codes

        # 3. Audience: only extract hard filter on explicit program-target phrasing
        #    (e.g., "برامج للخريجين", "tracks for students"), NOT personal questions like
        #    "أنا موظف، ينفع أقدم؟".
        norm_lex = normalize_arabic_for_lexical(text).casefold()
        audience: AudienceType | None = None
        if re.search(
            r"(?:برامج|منح|منحه|مسارات|تراكات|كورسات|تدريب|programs?|tracks?|courses?|scholarships?)"
            r"\s+(?:ل|لل)?(?:خريجين|graduates)\b|\bfor\s+(?:fresh\s+)?graduates\b",
            norm_lex,
        ):
            audience = "graduates"
        elif re.search(
            r"(?:برامج|منح|منحه|مسارات|تراكات|كورسات|تدريب|programs?|tracks?|courses?|scholarships?)"
            r"\s+(?:ل|لل)?(?:طلاب|طلبه|students)\b|\bfor\s+(?:university\s+)?students\b",
            norm_lex,
        ):
            audience = "students"
        elif re.search(
            r"(?:برامج|منح|منحه|مسارات|تراكات|كورسات|تدريب|programs?|tracks?|courses?|scholarships?)"
            r"\s+(?:ل|لل)?(?:موظفين|employees)\b|\bfor\s+employees\b",
            norm_lex,
        ):
            audience = "employees"

        # Capture soft audience mentions without restricting retrieval.
        for kw, aud_val in (
            ("خريجين", "graduates"), ("خريج", "graduates"), ("graduates", "graduates"),
            ("طلاب", "students"), ("طالب", "students"), ("students", "students"),
            ("موظف", "employees"), ("موظفين", "employees"), ("employees", "employees"),
        ):
            if re.search(rf"\b{kw}\b", norm_lex) and audience != aud_val:
                soft.setdefault("mentioned_audience", [])
                if aud_val not in soft["mentioned_audience"]:
                    soft["mentioned_audience"].append(aud_val)

        # 4. Student study year (1-5) when explicitly specified.
        student_year: int | None = None
        year_match = (
            re.search(r"(?:سنه|الفرقه|السنه)\s*(?:رقم\s*)?([1-5])\b", norm_lex)
            or re.search(r"\byear\s*([1-5])\b", norm_lex)
            or re.search(r"\b([1-5])(?:st|nd|rd|th)\s+year\b", norm_lex)
        )
        if year_match:
            student_year = int(year_match.group(1))
        else:
            ordinal_map = {
                "اولي": 1, "تانيه": 2, "ثانيه": 2, "تالته": 3, "ثالثه": 3,
                "رابعه": 4, "خامسه": 5,
            }
            ord_match = re.search(
                r"(?:سنه|الفرقه)\s+(اولي|تانيه|ثانيه|تالته|ثالثه|رابعه|خامسه)\b",
                norm_lex,
            )
            if ord_match:
                student_year = ordinal_map[ord_match.group(1)]

        # 5. Years since graduation when user explicitly states how long ago they graduated.
        years_since_graduation: int | None = None
        grad_match = (
            re.search(
                r"(?:متخرج|اتخرجت|تخرجت)\s+(?:من|بقالي|منذ)?\s*(\d{1,2})\s*(?:سنين|سنه|اعوام|عام)",
                norm_lex,
            )
            or re.search(r"\bgraduated\s+(\d{1,2})\s+years?\s+ago\b", norm_lex)
        )
        if grad_match:
            years_since_graduation = int(grad_match.group(1))

        # 6. Non-indexed cues (location / delivery mode) go strictly to soft_preferences.
        for loc_key, loc_label in _KNOWN_LOCATIONS.items():
            if normalize_arabic_for_lexical(loc_key) in norm_lex:
                soft.setdefault("locations", [])
                if loc_label not in soft["locations"]:
                    soft["locations"].append(loc_label)

        # Note: Do NOT auto-set `language` as a hard filter because 1093/1128 NTI chunks
        # are in English even when queried in Arabic.
        return MetadataFilters(
            initiative_id=initiative_id,
            track_code=track_code,
            audience=audience,
            student_year=student_year,
            years_since_graduation=years_since_graduation,
            soft_preferences=soft,
        )