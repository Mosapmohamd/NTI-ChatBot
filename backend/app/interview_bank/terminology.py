"""Reusable, catalog-agnostic bilingual (Arabic/English) technical terminology layer.

Design principles:
- Contains ONLY generic technical domain terms, abbreviations, and Arabic transliterations /
  semantic equivalents — NEVER individual NTI Track names or Initiative-specific aliases.
- Preserves symbol-sensitive technical tokens (``C#``, ``C++``, ``.NET``, ``ASP.NET``,
  ``Node.js``, ``React.js``, ``UI/UX``) before delegating to ``app.retrieval.normalize.normalize``
  (read-only reuse; RAG is never modified).
- Deterministic, zero-LLM, zero-network, and automatically applies to any new Track inserted
  into SQLite without modifying Python code.
"""

from __future__ import annotations

import re

from app.retrieval.normalize import normalize as _base_normalize

_EXTRA_TRANSLIT_TRANS = str.maketrans({"ڤ": "ف", "پ": "ب", "گ": "ج", "چ": "ج"})
_AR_TO_LATIN_RE = re.compile(r"([\u0621-\u064A\u066E-\u06D3])([A-Za-z0-9])")
_LATIN_TO_AR_RE = re.compile(r"([A-Za-z0-9])([\u0621-\u064A\u066E-\u06D3])")
_AR_CHAR_RE = re.compile(r"[\u0621-\u064A]")
_AR_CLITIC_PREFIXES: tuple[str, ...] = ("وال", "بال", "فال", "كال", "لل", "ال", "و", "ب", "ف", "ل", "ك")

# Preserve meaningful technical tokens whose punctuation would otherwise be stripped by _base_normalize.
_TECH_TOKEN_PRESERVE: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![A-Za-z0-9])c\+\+(?![A-Za-z0-9])", re.IGNORECASE), " cpp "),
    (re.compile(r"(?<![A-Za-z0-9])c#(?![A-Za-z0-9])", re.IGNORECASE), " csharp "),
    (re.compile(r"(?<![A-Za-z0-9])asp\.net(?![A-Za-z0-9])", re.IGNORECASE), " aspnet "),
    (re.compile(r"(?<![A-Za-z0-9])\.net(?![A-Za-z0-9])", re.IGNORECASE), " dotnet "),
    (re.compile(r"(?<![A-Za-z0-9])node\.js(?![A-Za-z0-9])", re.IGNORECASE), " nodejs "),
    (re.compile(r"(?<![A-Za-z0-9])react\.js(?![A-Za-z0-9])", re.IGNORECASE), " reactjs "),
    (re.compile(r"(?<![A-Za-z0-9])next\.js(?![A-Za-z0-9])", re.IGNORECASE), " nextjs "),
    (re.compile(r"(?<![A-Za-z0-9])vue\.js(?![A-Za-z0-9])", re.IGNORECASE), " vuejs "),
    (re.compile(r"(?<![A-Za-z0-9])ui\s*/\s*ux(?![A-Za-z0-9])", re.IGNORECASE), " ui ux "),
)


def normalize_tech_text(text: str) -> str:
    """Normalize Arabic/English text while preserving technical tokens like C#, C++, .NET, UI/UX."""
    if not text:
        return ""
    pre = str(text).translate(_EXTRA_TRANSLIT_TRANS)
    for pat, repl in _TECH_TOKEN_PRESERVE:
        pre = pat.sub(repl, pre)
    pre = _AR_TO_LATIN_RE.sub(r"\1 \2", pre)
    pre = _LATIN_TO_AR_RE.sub(r"\1 \2", pre)
    return _base_normalize(pre)


def arabic_token_variants(token: str) -> tuple[str, ...]:
    """Generate clitic-stripped variants for an Arabic token (e.g. ``بالماشين`` -> ``ماشين``)."""
    if not token or not _AR_CHAR_RE.search(token):
        return (token,)
    out: list[str] = [token]
    for pref in _AR_CLITIC_PREFIXES:
        if token.startswith(pref) and len(token) - len(pref) >= 3:
            stripped = token[len(pref):]
            if stripped not in out:
                out.append(stripped)
            if pref == "لل":
                with_al = f"ال{stripped}"
                if with_al not in out:
                    out.append(with_al)
    return tuple(out)


def phrase_in_tokens(
    alias_toks: tuple[str, ...],
    text_toks: list[str],
    var_sets: list[tuple[str, ...]],
) -> bool:
    """Whole-token phrase match supporting Arabic clitic prefixes."""
    n, m = len(alias_toks), len(text_toks)
    if n == 0 or n > m:
        return False
    for i in range(m - n + 1):
        if alias_toks[0] not in var_sets[i]:
            continue
        if all(alias_toks[j] == text_toks[i + j] or alias_toks[j] in var_sets[i + j] for j in range(1, n)):
            return True
    return False


# Generic reusable technical terminology: canonical English concept -> common abbreviations,
# English variants, Arabic transliterations, and Arabic semantic equivalents.
# Strictly catalog-agnostic (NO Track IDs or Initiative-specific rules).
GENERIC_TECH_TERMINOLOGY: dict[str, tuple[str, ...]] = {
    # AI / ML / Data
    "artificial intelligence": (
        "ai", "artificial intelligence", "ارتيفيشال انتليجنس", "ارتيفيشيال انتليجنس",
        "الذكاء الاصطناعي", "ذكاء اصطناعي",
    ),
    "machine learning": (
        "ml", "machine learning", "ماشين ليرنينج", "ماشين لرنينج", "ماشين لرينج",
        "ماشين ليرننج", "ماشين ليرننق", "ماشين لرننج", "تعلم الالة", "تعلم الي",
        "التعلم الالي",
    ),
    "deep learning": (
        "dl", "deep learning", "ديب ليرنينج", "ديب لرنينج", "ديب لرينج", "ديب ليرننج",
        "التعلم العميق", "تعلم عميق",
    ),
    "computer vision": (
        "cv", "computer vision", "كمبيوتر فيجن", "كمبيوتر فيجين", "كمبيوتر فيشن",
        "رؤية حاسوبية", "الرؤية الحاسوبية",
    ),
    "natural language processing": (
        "nlp", "natural language processing", "معالجة اللغات الطبيعية", "معالجة اللغة الطبيعية",
    ),
    "generative ai": (
        "genai", "gen ai", "generative ai", "الذكاء الاصطناعي التوليدي", "ذكاء اصطناعي توليدي",
    ),
    "agentic ai": (
        "agentic ai", "agentic", "اجنتك", "اجينتك", "اجنتيك", "اجينتيك",
    ),
    "large language models": (
        "llm", "llms", "large language model", "large language models",
    ),
    "data analysis": (
        "data analysis", "data analytics", "داتا اناليسس", "داتا اناليسيز", "داتا اناليتكس",
        "تحليل البيانات", "تحليل بيانات",
    ),
    "data science": (
        "data science", "داتا ساينس", "علوم البيانات", "علم البيانات",
    ),
    "big data": (
        "big data", "بيج داتا", "البيانات الضخمة", "بيانات ضخمة",
    ),
    "business intelligence": (
        "business intelligence", "بيزنس انتليجنس", "ذكاء الاعمال",
    ),
    "power bi": (
        "power bi", "powerbi", "باور بي اي",
    ),
    "sql": (
        "sql", "اس كيو ال", "سيكوال",
    ),
    "database": (
        "database", "databases", "داتا بيز", "قواعد البيانات", "قواعد بيانات",
    ),
    "dataops": (
        "dataops", "data ops", "داتا اوبس",
    ),
    # Cybersecurity & Security
    "cybersecurity": (
        "cybersecurity", "cyber security", "سايبر سيكيوريتي", "سايبر سكيورتي", "سايبر سكيوريتي",
        "الامن السيبراني", "امن سيبراني", "امن المعلومات",
    ),
    "security": (
        "security", "سيكيوريتي", "سكيورتي",
    ),
    "security operations": (
        "soc", "secops", "security operations", "سوك", "عمليات الامن",
    ),
    "penetration testing": (
        "pentest", "pentesting", "penetration testing", "اختبار الاختراق", "اختبار اختراق",
    ),
    "ethical hacking": (
        "ethical hacking", "الاختراق الاخلاقي", "اختراق اخلاقي", "ايثيكال هاكينج", "ايثكال هاكنج",
    ),
    "network security": (
        "network security", "امن الشبكات", "حماية الشبكات",
    ),
    "firewall": (
        "firewall", "firewalls", "فايروول", "جدار الحماية", "جدران الحماية",
    ),
    "fortinet": (
        "fortinet", "فورتينت", "فورتي نت",
    ),
    "fortigate": (
        "fortigate", "فورتي جيت", "فورتيجيت",
    ),
    "sophos": (
        "sophos", "سوفوس",
    ),
    "grc": (
        "grc", "governance risk compliance", "الحوكمة والمخاطر", "حوكمة ومخاطر",
        "حوكمة", "جي ار سي",
    ),
    # Networking & Telecom
    "networking": (
        "network", "networks", "networking", "نتورك", "نتوركنج", "الشبكات", "شبكات",
    ),
    "datacom": (
        "datacom", "داتاكوم",
    ),
    "5g": (
        "5g", "فايف جي", "الجيل الخامس",
    ),
    "open ran": (
        "open ran", "o ran", "اوبن ران",
    ),
    "routing and switching": (
        "routing", "switching", "routing and switching", "راوتنج", "سويتشنج", "توجيه وتبديل",
    ),
    "ccna": (
        "ccna", "سي سي ان ايه",
    ),
    "ccnp": (
        "ccnp", "سي سي ان بي",
    ),
    "telecommunications": (
        "telecom", "telecommunications", "تيليكوم", "تليكوم", "الاتصالات", "اتصالات",
    ),
    "wireless": (
        "wireless", "وايرلس", "شبكات لاسلكية", "لاسلكي",
    ),
    "mobile networks": (
        "mobile networks", "شبكات المحمول", "شبكات الموبايل",
    ),
    "fiber optics": (
        "fiber", "fiber optics", "optical", "فايبر", "الالياف الضوئية", "الياف ضوئية",
    ),
    "voip": (
        "voip", "فويب",
    ),
    "cctv": (
        "cctv", "كاميرات المراقبة", "كاميرات مراقبة",
    ),
    # Cloud & DevOps
    "cloud": (
        "cloud", "cloud computing", "كلاود", "الحوسبة السحابية", "حوسبة سحابية", "سحابة",
    ),
    "devops": (
        "devops", "dev ops", "ديف اوبس", "ديفوبس",
    ),
    "devsecops": (
        "devsecops", "ديف سيك اوبس",
    ),
    "aws": (
        "aws", "amazon web services", "ايه دبليو اس",
    ),
    "azure": (
        "azure", "ازور", "اجور",
    ),
    "linux": (
        "linux", "لينكس", "لينوكس",
    ),
    "red hat": (
        "red hat", "redhat", "ريد هات",
    ),
    "system administration": (
        "system administration", "sysadmin", "سيستم ادمن", "ادارة الانظمة",
    ),
    "windows server": (
        "windows server", "ويندوز سيرفر",
    ),
    "datacenter": (
        "datacenter", "datacenters", "data center", "data centers",
        "داتا سنتر", "مراكز البيانات", "مركز البيانات",
    ),
    "virtualization": (
        "virtualization", "vmware", "المحاكاة الافتراضية", "في ام وير",
    ),
    # Software / Web / Mobile
    "software development": (
        "software development", "software engineering", "سوفت وير ديفيلوبمنت", "سوفتوير",
        "سوفت وير", "تطوير البرمجيات", "هندسة البرمجيات", "برمجيات",
    ),
    "application development": (
        "application development", "تطوير التطبيقات",
    ),
    "web development": (
        "web development", "ويب ديفيلوبمنت", "تطوير الويب", "تطوير مواقع", "ويب",
    ),
    "web design": (
        "web design", "web designer", "تصميم مواقع", "تصميم الويب",
    ),
    "frontend": (
        "frontend", "front end", "فرونت اند", "الواجهات الامامية",
    ),
    "backend": (
        "backend", "back end", "باك اند", "الواجهات الخلفية",
    ),
    "full stack": (
        "full stack", "fullstack", "فول ستاك",
    ),
    "mobile app": (
        "mobile app", "mobile app development", "mobile application",
        "تطبيقات الموبايل", "تطوير تطبيقات الموبايل",
    ),
    "mobile": (
        "mobile", "موبايل",
    ),
    "flutter": (
        "flutter", "فلاتر",
    ),
    "android": (
        "android", "اندرويد",
    ),
    "ios": (
        "ios", "اي او اس",
    ),
    "reactjs": (
        "react", "reactjs", "رياكت",
    ),
    "angular": (
        "angular", "انجولار",
    ),
    "nodejs": (
        "node", "nodejs", "نود جي اس",
    ),
    "mean stack": (
        "mean", "mean stack", "مين ستاك",
    ),
    "mern stack": (
        "mern", "mern stack", "ميرن ستاك",
    ),
    "python": (
        "python", "بايثون",
    ),
    "java": (
        "java", "جافا",
    ),
    "php": (
        "php", "بي اتش بي",
    ),
    "dotnet": (
        "dotnet", "دوت نت",
    ),
    "aspnet": (
        "aspnet", "ايه اس بي دوت نت",
    ),
    "csharp": (
        "csharp", "سي شارب",
    ),
    "cpp": (
        "cpp", "سي بلس بلس",
    ),
    "software testing": (
        "software testing", "testing", "qa", "تيستنج", "تستنج", "اختبار البرمجيات",
    ),
    # Embedded & Hardware
    "embedded systems": (
        "embedded", "embedded systems", "امبيدد", "امبدد", "الانظمة المدمجة", "انظمة مدمجة",
    ),
    "microcontroller": (
        "microcontroller", "microcontrollers", "ميكروكنترولر", "المتحكمات الدقيقة",
    ),
    "avr": (
        "avr", "ايه في ار",
    ),
    "arm cortex": (
        "arm cortex", "ارم كورتكس",
    ),
    "rtos": (
        "rtos", "ار توس",
    ),
    "automotive": (
        "automotive", "اوتوموتيف",
    ),
    "digital twin": (
        "digital twin", "التوأم الرقمي", "توأم رقمي",
    ),
    "iot": (
        "iot", "internet of things", "انترنت الاشياء",
    ),
    "fpga": (
        "fpga", "اف بي جي ايه",
    ),
    "vlsi": (
        "vlsi", "في ال اس اي",
    ),
    "pcb": (
        "pcb", "بي سي بي", "تصميم الدوائر",
    ),
    "ic design": (
        "ic design", "تصميم الدوائر المتكاملة",
    ),
    "autosar": (
        "autosar", "اوتوسار",
    ),
    "electronics": (
        "electronics", "الكترونيات", "الالكترونيات",
    ),
    "robotics": (
        "robotics", "روبوتكس", "روبوتات",
    ),
    # Creative & Design
    "ui ux": (
        "ui ux", "ui ux design", "ux", "ui", "يو اي يو اكس", "يو اي", "يو اكس",
        "تجربة المستخدم", "تصميم واجهات", "تصميم واجهة المستخدم",
    ),
    "graphic design": (
        "graphic design", "graphics", "جرافيك ديزاين", "جرافيك", "تصميم جرافيك",
    ),
    "motion graphics": (
        "motion graphics", "motion graphic", "موشن جرافيك", "موشن",
    ),
    "video editing": (
        "video editing", "video production", "مونتاج", "تعديل الفيديو", "فيديو ايديتنج",
    ),
    "multimedia": (
        "multimedia", "مالتي ميديا", "وسائط متعددة",
    ),
    # ERP & Business
    "erp": (
        "erp", "اي ار بي",
    ),
    "odoo": (
        "odoo", "اودو",
    ),
    "sap": (
        "sap", "ساب",
    ),
    "digital marketing": (
        "digital marketing", "marketing", "ديجيتال ماركتنج", "التسويق الرقمي", "تسويق رقمي", "ماركتنج",
    ),
    "e commerce": (
        "e commerce", "ecommerce", "التجارة الالكترونية", "تجارة الكترونية",
    ),
    "project management": (
        "project management", "ادارة المشاريع",
    ),
    "career development": (
        "career development", "التطوير المهني", "تطوير المسار المهني", "كارير ديفيلوبمنت",
    ),
    "technical support": (
        "technical support", "it support", "الدعم الفني", "دعم فني",
    ),
}

# Precompiled normalized lookup: (variant_tokens, canonical_english) sorted longest-first.
_COMPILED_TERMS: tuple[tuple[tuple[str, ...], str], ...] = tuple(
    sorted(
        (
            (tuple(normalize_tech_text(v).split()), normalize_tech_text(canon))
            for canon, variants in GENERIC_TECH_TERMINOLOGY.items()
            for v in variants
            if normalize_tech_text(v)
        ),
        key=lambda item: (len(item[0]), sum(len(t) for t in item[0])),
        reverse=True,
    )
)


def extract_canonical_tech_terms(norm_text: str, *, arabic_only: bool = False) -> tuple[str, ...]:
    """Return canonical English technical terms detected in ``norm_text`` (longest non-overlapping match wins)."""
    if not norm_text:
        return ()
    toks = norm_text.split()
    vsets = [arabic_token_variants(t) for t in toks]
    consumed: set[int] = set()
    found: list[str] = []
    for vtoks, canon in _COMPILED_TERMS:
        if arabic_only and all(t.isascii() for t in vtoks):
            continue
        n = len(vtoks)
        if n == 0 or n > len(toks):
            continue
        matched_span: range | None = None
        for i in range(len(toks) - n + 1):
            if any(pos in consumed for pos in range(i, i + n)):
                continue
            if vtoks[0] in vsets[i] and all(
                vtoks[j] == toks[i + j] or vtoks[j] in vsets[i + j] for j in range(1, n)
            ):
                matched_span = range(i, i + n)
                break
        if matched_span is not None:
            consumed.update(matched_span)
            if canon not in found:
                found.append(canon)
    return tuple(found)


def expand_bilingual_query(norm_text: str, *, arabic_only: bool = False) -> str:
    """Append canonical English technical equivalents for Arabic transliterations / abbreviations.

    Preserves the original normalized text and appends only detected canonical terms not already present.
    """
    if not norm_text:
        return ""
    terms = extract_canonical_tech_terms(norm_text, arabic_only=arabic_only)
    if not terms:
        return norm_text
    padded = f" {norm_text} "
    additions = [t for t in terms if f" {t} " not in padded]
    if not additions:
        return norm_text
    return f"{norm_text} {' '.join(additions)}"
