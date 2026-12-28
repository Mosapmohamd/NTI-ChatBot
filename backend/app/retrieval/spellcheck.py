"""Conservative, deterministic Arabic/English typo correction for NTI queries.

Designed to fix common 1-character typos (e.g., Arabic dot-confusion like
"جاسبات" -> "حاسبات", "حريج" -> "خريج", "سروط" -> "شروط"; repeated letters like
"شرووط" -> "شروط"; missing/swapped letters like "تراكت" -> "تراكات",
"pyhton" -> "python", "hireready" typos) WITHOUT using an LLM and WITHOUT
corrupting valid words, URLs, emails, track codes, numbers, or place names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ARABIC_CHAR_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3\u06FA-\u06FF]")
_PROTECTED_SPAN_RE = re.compile(
    r"https?://[^\s<>\]\)]+"
    r"|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    r"|\b[DEINSW]\d{3}\b"
    r"|\b\d+(?:[.,:/-]\d+)*\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3\u06FA-\u06FF]+|[A-Za-z][A-Za-z0-9+#._-]*")

_AR_NORM_TRANS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
_AR_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")

# Arabic prefixes (longest first) that may attach to a domain word ("والحاسبات", "بالتقديم").
_AR_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال", "و", "ب", "ف", "ل")

# Visually / phonetically confusable Arabic letter pairs (dot confusion & Egyptian phonetic pairs).
_AR_CONFUSABLE_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset(pair)
    for pair in (
        ("ح", "ج"), ("ح", "خ"), ("ج", "خ"),
        ("د", "ذ"), ("ر", "ز"),
        ("س", "ش"), ("س", "ص"), ("س", "ث"),
        ("ص", "ض"), ("ط", "ظ"), ("ط", "ت"),
        ("ع", "غ"), ("ف", "ق"),
        ("ت", "ث"), ("ت", "ن"), ("ت", "ب"), ("ب", "ن"), ("ب", "ي"), ("ن", "ي"),
        ("ذ", "ز"), ("ذ", "ظ"), ("ز", "ظ"), ("ض", "ظ"),
        ("ه", "ت"), ("ك", "ق"), ("ا", "ع"),
    )
)

# Canonical NTI domain vocabulary (Arabic & English).
# Only words in this vocabulary are valid correction targets.
_AR_VOCAB: tuple[str, ...] = (
    # Qualifications & faculties
    "خريج", "خريجة", "خريجين", "خريجات", "اتخرجت", "تخرج",
    "طالب", "طالبة", "طلاب", "طلبة", "بكالوريوس", "ليسانس",
    "ماجستير", "دكتوراه", "دبلوم", "دبلومة", "ثانوية", "موظف", "موظفين",
    "حاسبات", "حاسب", "هندسة", "مهندس", "مهندسين", "علوم", "تجارة",
    "محاسبة", "آداب", "حقوق", "ألسن", "لغات", "إعلام", "تربية",
    "صيدلة", "أسنان", "تمريض", "زراعة", "بيطري", "سياحة", "فنون",
    "كلية", "جامعة", "تخصص", "معلومات", "مبتدئ", "مبتدئة",
    # Initiatives & programs
    "مبادرة", "مبادرات", "برنامج", "برامج", "مسار", "مسارات",
    "تراك", "تراكات", "كورس", "كورسات", "تدريب", "منحة", "منح",
    "هاير", "ريدي", "كرياتيفا", "كريتيفا", "ابسكيلينج", "ابسكيلنج",
    "كارير", "لانش", "هواوي", "وظيفة", "مسائي", "مسائية", "صيفي",
    # Core NTI topics & questions
    "شروط", "متطلبات", "أوراق", "مستندات", "مطلوبة", "تقديم", "تسجيل",
    "قبول", "انترفيو", "مقابلة", "امتحان", "اختبار", "مكافأة", "مكافآت",
    "مصروفات", "مصاريف", "مجاني", "مجانية", "مواعيد", "ميعاد", "مدة",
    "ساعات", "حضور", "أونلاين", "أوفلاين", "مقر", "مقرات", "فرع", "فروع",
    "عنوان", "عناوين", "أماكن", "محافظة", "محافظات", "تواصل", "شكوى",
    "شكاوى", "شهادة", "شهادات", "مشروع", "مشاريع", "توظيف", "تأهيل",
    "ترشيح", "رشحلي", "مناسب", "مناسبة", "مهارات", "مهارة", "خبرة",
    "محتوى", "لابتوب", "رقم", "قومي", "بطاقة", "إقرار", "باسورد",
    # Technical skills in Arabic
    "بايثون", "جافا", "جافاسكريبت", "لينكس", "شبكات", "سيبراني",
    "برمجة", "تطوير", "تطبيقات", "مواقع", "تحليل", "بيانات",
    "ذكاء", "اصطناعي", "تعلم", "آلي", "عميق", "أنظمة", "مدمجة",
    "إلكترونيات", "قواعد", "سحابة", "حوسبة", "سحابية", "تصميم",
    "واجهات", "تسويق", "رقمي", "اكسيل", "إكسل", "محمول",
)

_EN_VOCAB: tuple[str, ...] = (
    # Initiatives & NTI terms
    "HireReady", "Creativa", "Upskilling", "career", "launch", "Huawei",
    "ProGIG", "Wazeefa", "diploma", "summer", "training", "program", "programs",
    "initiative", "initiatives", "track", "tracks", "course", "courses",
    "eligibility", "requirements", "prerequisites", "prerequisite", "documents",
    "application", "apply", "registration", "register", "admission", "interview",
    "allowance", "stipend", "schedule", "duration", "hours", "location",
    "locations", "campus", "campuses", "branch", "branches", "address",
    "complaint", "complaints", "recommend", "recommendation", "graduate",
    "graduates", "undergraduate", "student", "students", "bachelor", "master",
    "engineering", "computer", "science", "commerce", "accounting", "business",
    "beginner", "skills", "experience", "certificate", "freelance", "online",
    "offline", "hybrid", "closed", "contact",
    # Technical skills
    "python", "javascript", "typescript", "linux", "networking", "network",
    "cybersecurity", "security", "machine", "learning", "artificial",
    "intelligence", "analytics", "analysis", "database", "databases",
    "embedded", "electronics", "microcontroller", "docker", "kubernetes",
    "devops", "devsecops", "aiops", "cloud", "virtualization", "vmware",
    "ansible", "fortinet", "testing", "selenium", "flutter", "android",
    "kotlin", "swift", "react", "angular", "laravel", "wordpress", "figma",
    "autocad", "excel", "marketing", "frontend", "backend", "fullstack",
)

# Common valid Arabic & English words / Egyptian places that must NEVER be rewritten
# even if they are 1 edit away from a domain term.
_PROTECTED_WORDS: frozenset[str] = frozenset(
    {
        # Egyptian places / cities
        "الشروق", "شروق", "العبور", "عبور", "المعادي", "الجيزة", "الجيزه",
        "القاهرة", "القاهره", "الاسكندرية", "الاسكندريه", "المنصورة", "المنصوره",
        "اسيوط", "سوهاج", "طنطا", "قنا", "اسوان", "المنيا", "الزقازيق",
        "بنها", "دمياط", "بورسعيد", "الاسماعيلية", "السويس", "الفيوم",
        "دمنهور", "مطروح", "العريش", "حلوان", "اكتوبر", "الشيخ", "زايد",
        "التجمع", "الرحاب", "مدينتي", "مصر", "الذكية", "الذكيه", "نصر",
        # Everyday Arabic words close to domain words
        "خروج", "طلب", "طول", "شريط", "شرب", "حساب", "حسابي", "حسابات",
        "عام", "عمل", "علم", "علام", "علامة", "عالم", "مكان", "ممكن",
        "محتاج", "محتاجة", "عايز", "عايزة", "عاوز", "عاوزة", "عندك", "عندي",
        "معايا", "معاك", "معاهم", "عليك", "عليه", "عليها", "فيها", "فيهم",
        "منها", "منهم", "عنها", "عنهم", "تاني", "تانية", "تالتة", "رابعة",
        "اولى", "أولى", "مفيش", "مافيش", "موجود", "موجودة", "متاح", "متاحة",
        "مفتوح", "مفتوحة", "مقفول", "مقفولة", "مغلق", "مغلقة", "جديد", "جديدة",
        "قديم", "قديمة", "كبير", "صغير", "كتير", "قليل", "كويس", "كويسة",
        "تمام", "شكرا", "أهلا", "اهلا", "سلام", "السلام", "عليكم", "صباح",
        "مساء", "الخير", "ازيك", "عامل", "عاملة", "حاجة", "حاجه", "مشكلة",
        "مشكله", "سؤال", "اسئلة", "إجابة", "اجابة", "معلومة", "معلومات",
        "صفحة", "صفحه", "لينك", "رابط", "موقع", "فترة", "فتره", "شهور",
        "أشهر", "اشهر", "أسابيع", "اسابيع", "أيام", "ايام", "سنة", "سنه",
        "سنين", "عمر", "عمري", "تاريخ", "بداية", "نهاية", "مجان", "فلوس",
        "جنيه", "دولار", "بشاميل", "مكرونة", "مكرونه", "فرنسا", "رئيس",
        # Everyday English words close to domain words
        "house", "horse", "mouse", "mouth", "month", "months", "south",
        "north", "world", "words", "works", "worker", "water", "later",
        "after", "about", "above", "below", "first", "third", "where",
        "there", "their", "these", "those", "which", "while", "whose",
        "hello", "thanks", "thank", "please", "sorry", "goodbye", "great",
        "pasta", "pizza", "cook", "cooking", "france", "president", "weather",
        "track", "truck", "trick", "trace", "train", "cloud", "could", "would",
        "should", "sound", "found", "round", "ground", "brand", "grand",
        "launch", "lunch", "branch", "brunch", "count", "court", "short",
        "shirt", "share", "chair", "learn", "clean", "clear", "close", "class",
        "price", "place", "space", "stage", "state", "start", "smart",
        "react", "reach", "ready", "study", "still", "skill", "level",
    }
)


def _norm_ar(word: str) -> str:
    cleaned = _AR_DIACRITICS_RE.sub("", word)
    return cleaned.translate(_AR_NORM_TRANS)


# Normalized lookup maps: norm_form -> preferred display spelling
_AR_NORM_MAP: dict[str, str] = {}
for _w in _AR_VOCAB:
    _AR_NORM_MAP.setdefault(_norm_ar(_w), _w)

_EN_NORM_MAP: dict[str, str] = {_w.lower(): _w for _w in _EN_VOCAB}
_PROTECTED_NORM: frozenset[str] = frozenset(
    _norm_ar(w) if _ARABIC_CHAR_RE.search(w) else w.lower() for w in _PROTECTED_WORDS
)


def _damerau_levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    """Bounded Damerau-Levenshtein distance (OSA) returning max_dist + 1 if exceeded."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    prev2: list[int] | None = None
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(
                prev1[j] + 1,      # deletion
                curr[j - 1] + 1,   # insertion
                prev1[j - 1] + cost,  # substitution
            )
            if (
                prev2 is not None
                and i > 1
                and j > 1
                and ai == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                val = min(val, prev2[j - 2] + 1)  # transposition
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev1
        prev1 = curr
    return prev1[lb]


def _collapse_repeats(word: str) -> str:
    """Collapse accidental duplicate letters ("شرووط" -> "شروط", "التقدييم" -> "التقديم")."""
    return re.sub(r"(.)\1+", r"\1", word)


def _is_single_ar_confusable_sub(a: str, b: str) -> bool:
    """True if `a` and `b` have equal length and differ in 1 confusable Arabic letter pair."""
    if len(a) != len(b):
        return False
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    if len(diffs) != 1:
        return False
    return frozenset(diffs[0]) in _AR_CONFUSABLE_PAIRS


def _correct_arabic_stem(stem: str, *, allow_dist2: bool = True) -> str | None:
    norm = _norm_ar(stem)
    if len(norm) < 4 or norm in _AR_NORM_MAP or norm in _PROTECTED_NORM:
        return None

    # 1. Accidental repeated letters ("شرووط" -> "شروط", "حاسباات" -> "حاسبات")
    collapsed = _collapse_repeats(norm)
    if collapsed != norm and collapsed in _AR_NORM_MAP:
        return _AR_NORM_MAP[collapsed]

    # 2. Bounded edit distance against domain vocabulary
    max_dist = 2 if (allow_dist2 and len(norm) >= 8) else 1
    best_dist = max_dist + 1
    candidates: list[tuple[str, bool]] = []  # (target_norm, is_confusable_sub)

    for target_norm in _AR_NORM_MAP:
        # Never fuzzily snap to very short (<4-letter) Arabic roots ("مدة", "آلي", "مقر", ...).
        if len(target_norm) < 4:
            continue
        if abs(len(target_norm) - len(norm)) > max_dist:
            continue
        dist = _damerau_levenshtein(norm, target_norm, max_dist)
        if dist > max_dist:
            continue
        # For short Arabic words (4-5 letters), Arabic morphology frequently adds 1-letter
        # prefixes/suffixes ("متخرج", "مدته", "مالي"). Only allow same-length confusable-letter
        # substitutions or adjacent transpositions — never 1-char insertions/deletions.
        if len(norm) <= 5:
            if len(target_norm) != len(norm):
                continue
            if not _is_single_ar_confusable_sub(norm, target_norm) and sorted(norm) != sorted(target_norm):
                continue
        if dist < best_dist:
            best_dist = dist
            candidates = [(target_norm, _is_single_ar_confusable_sub(norm, target_norm))]
        elif dist == best_dist:
            candidates.append((target_norm, _is_single_ar_confusable_sub(norm, target_norm)))

    if not candidates:
        return None
    if len(candidates) == 1:
        return _AR_NORM_MAP[candidates[0][0]]
    # Tie-break: prefer a single confusable-letter match if unique
    confusable = [t for t, is_conf in candidates if is_conf]
    if len(confusable) == 1:
        return _AR_NORM_MAP[confusable[0]]
    return None


# Unambiguous, high-frequency Egyptian shortened/typo forms that cannot be safely
# handled by generic 1-char deletion on short words (exact normalized match only).
_EXACT_AR_TYPOS: dict[str, str] = {
    "تركات": "تراكات",
    "التركات": "التراكات",
    "تراكت": "تراكات",
    "التراكت": "التراكات",
    "كرسات": "كورسات",
    "الكرسات": "الكورسات",
    "مبادرت": "مبادرات",
    "المبادرت": "المبادرات",
    "مسارت": "مسارات",
    "المسارت": "المسارات",
    "مهارت": "مهارات",
    "المهارت": "المهارات",
    "انترفو": "انترفيو",
    "الانترفو": "الانترفيو",
    "كريتفا": "كريتيفا",
    "هايريدي": "هاير ريدي",
    "هايرريدى": "هاير ريدي",
    "هايرريدي": "هاير ريدي",
}


def _correct_arabic_word(word: str) -> str:
    norm = _norm_ar(word)
    if norm in _EXACT_AR_TYPOS:
        return _EXACT_AR_TYPOS[norm]
    if norm in _AR_NORM_MAP or norm in _PROTECTED_NORM:
        return word
    # Prefer exact dist-1 match on whole word first
    direct1 = _correct_arabic_stem(word, allow_dist2=False)
    if direct1 is not None:
        return direct1
    # Next try stripping an Arabic prefix ("و", "ال", "بال", ...) with dist-1
    for prefix in _AR_PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= 4:
            stem = word[len(prefix):]
            stem_norm = _norm_ar(stem)
            if stem_norm in _AR_NORM_MAP or stem_norm in _PROTECTED_NORM:
                return word
            fixed = _correct_arabic_stem(stem, allow_dist2=False)
            if fixed is not None:
                return prefix + fixed
    # Finally allow dist-2 on long words (length >= 8)
    direct2 = _correct_arabic_stem(word, allow_dist2=True)
    if direct2 is not None:
        return direct2
    return word


def _correct_english_word(word: str) -> str:
    if any(ch in word for ch in "+#./0123456789"):
        return word
    low = word.lower()
    if len(low) < 5 or low in _EN_NORM_MAP or low in _PROTECTED_NORM:
        return word

    collapsed = _collapse_repeats(low)
    if collapsed != low and collapsed in _EN_NORM_MAP:
        return _match_case(word, _EN_NORM_MAP[collapsed])

    max_dist = 2 if len(low) >= 8 else 1
    best_dist = max_dist + 1
    candidates: list[str] = []

    for target in _EN_NORM_MAP:
        if abs(len(target) - len(low)) > max_dist:
            continue
        dist = _damerau_levenshtein(low, target, max_dist)
        if dist > max_dist:
            continue
        if dist < best_dist:
            best_dist = dist
            candidates = [target]
        elif dist == best_dist:
            candidates.append(target)

    if len(candidates) == 1:
        return _match_case(word, _EN_NORM_MAP[candidates[0]])
    return word


def _match_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original.islower():
        return replacement.lower()
    if any(ch.isupper() for ch in replacement[1:]):
        return replacement
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


@dataclass(frozen=True)
class SpellcheckResult:
    original: str
    corrected: str
    changes: tuple[tuple[str, str], ...]

    @property
    def changed(self) -> bool:
        return bool(self.changes)


def correct_typos(text: str) -> SpellcheckResult:
    """Correct unambiguous 1-2 char typos in NTI domain terms while preserving protected spans."""
    if not text or not text.strip():
        return SpellcheckResult(original=text, corrected=text, changes=())

    # Identify protected spans (URLs, emails, track codes, numbers) so they are never altered.
    protected_ranges = [m.span() for m in _PROTECTED_SPAN_RE.finditer(text)]

    def _in_protected(start: int, end: int) -> bool:
        return any(ps <= start and end <= pe for ps, pe in protected_ranges)

    changes: list[tuple[str, str]] = []
    out_parts: list[str] = []
    cursor = 0

    for match in _WORD_RE.finditer(text):
        start, end = match.span()
        word = match.group(0)
        out_parts.append(text[cursor:start])
        if _in_protected(start, end):
            fixed = word
        elif _ARABIC_CHAR_RE.search(word):
            fixed = _correct_arabic_word(word)
        else:
            fixed = _correct_english_word(word)
        if fixed != word:
            changes.append((word, fixed))
        out_parts.append(fixed)
        cursor = end

    out_parts.append(text[cursor:])
    corrected = "".join(out_parts)
    return SpellcheckResult(original=text, corrected=corrected, changes=tuple(changes))


__all__ = ["SpellcheckResult", "correct_typos"]
