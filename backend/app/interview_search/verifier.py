"""Strict evidence verification, relationship checks, narrative extraction, and track matching.

Core guarantees (Phase 1.1):
- Establishes a meaningful relationship between (1) NTI program, (2) interview experience,
  and (3) extracted question within the same section/local context — NOT unrelated co-occurrence.
- Exposes auditable ``EvidenceAudit`` excerpts (never fabricated).
- Strict track matching: ``exact_track_match``, ``program_level_match``, ``different_track``,
  ``track_not_specified`` (never infers a track from a technical question alone).
- Narrative extraction supports natural prose ("They asked me to explain...", "I was asked about...")
  while distinguishing actual asked questions from mere topic mentions.
- Original question wording is preserved separately from internal normalized text; loose
  token-overlap validation is NOT used to claim a question was verbatim in the source.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import re

from app.interview_search.models import (
    EvidenceAudit,
    EvidenceLevel,
    InterviewType,
    QuestionExtractionType,
    QuestionType,
    SourceAttribution,
    TrackMatchStatus,
    VerificationStatus,
)
from app.interview_search.providers.base import ExtractedPage, SearchHit
from app.interview_search.query_builder import ProgramResolution, _TRACK_SHORT_ALIASES
from app.interview_search.url_utils import (
    detect_platform,
    extract_domain,
    is_search_result_url,
    normalize_url,
    validate_public_url,
)

# Optional LLM helper: callable(messages) -> str. Never treated as source of truth.
ExtractorLLM = Callable[[list[dict[str, str]]], str]

_NTI_MENTION_RE = re.compile(
    r"\bnti\b|national\s+telecommunication\s+institute|المعهد\s+القوم[يـ]\s+للاتصالات",
    re.IGNORECASE,
)

# Strong Egyptian NTI identity anchors (used to prevent brand/acronym collisions).
# NOTE: Never include bare geographic URLs (e.g. reddit.com/r/egypt/) as standalone anchors!
_STRONG_NTI_IDENTITY_RE = re.compile(
    r"national\s+telecommunication\s+institute|"
    r"digital\s+egypt\s+youth|\bdey\b|"
    r"nti\.sci\.eg|nti\s+egypt|"
    r"المعهد\s+القوم[يـ]\s+للاتصالات|شباب\s+مصر\s+الرقمية|"
    r"\bnti\b(?=[^.\n]{0,80}\b(?:egypt|cairo|smart\s+village|nasr\s+city|diploma|scholarship|track|training|telecom|creativa|hireready|upskilling)\b)|"
    r"\b(?:egypt|cairo|smart\s+village|nasr\s+city|diploma|scholarship|track|training|telecom|creativa|hireready|upskilling)\b[^.\n]{0,80}\bnti\b|"
    r"انترفيو\s+nti|مقابلة\s+nti|nti\s+انترفيو|مبادرة\s+nti",
    re.IGNORECASE,
)

# Geographic URL hint (NEVER sufficient alone — requires explicit NTI + training/interview text).
_EGYPT_URL_HINT_RE = re.compile(r"reddit\.com/r/egypt/", re.IGNORECASE)
_NTI_TRAINING_CONTEXT_RE = re.compile(
    r"\b(?:technical\s+interview|english\s+interview|personal\s+interview|acceptance\s+test|"
    r"diploma|scholarship|track|training|internship|creativa|hireready|upskilling|telecom)\b",
    re.IGNORECASE,
)

# Corporate HR / employee-review noise typical of unrelated companies sharing the "NTI" acronym.
_CORPORATE_NOISE_RE = re.compile(
    r"\b(?:vacation\s+policy|ceo\s+of\s+nti|employee\s+benefits|work[\s-]life\s+balance|"
    r"is\s+this\s+your\s+company|claim\s+this\s+company|company\s+culture\s+review|"
    r"sick\s+days|401k|dental\s+insurance|paid\s+time\s+off|how\s+many\s+vacation\s+days)\b",
    re.IGNORECASE,
)

_BOILERPLATE_QUESTION_RE = re.compile(
    r"(?:accept\s+cookies|forgot\s+password|sign\s+in|log\s+in|subscribe|privacy\s+policy|"
    r"terms\s+of\s+service|is\s+this\s+your\s+company|claim\s+this\s+profile|"
    r"really\s+free\?|included\s+in\s+pro|available\s+now\?|voice\s+or\s+resume\s+stored|"
    r"what\s+roles\s+can\s+i\s+practice\s+for|what\s+tips\s+or\s+advice\s+would\s+you\s+give|"
    r"advice\s+would\s+you\s+give\s+the\s+ceo|vacation\s+policy|"
    r"what\s+questions\s+did\s+they\s+ask\s+during\s+your\s+interview\s+at|"
    r"who\s+is\s+eligible\s+to\s+apply|can\s+i\s+withdraw\s+from|"
    r"how\s+do\s+i\s+(?:register|apply)|what\s+documents\s+are\s+required|"
    r"refund\s+policy|pricing\s+plan|free\s+trial|cancel\s+my\s+subscription)",
    re.IGNORECASE,
)

_INTERVIEW_CONTEXT_RE = re.compile(
    r"\b(?:interview|interviewer|asked\s+me|asked\s+us|i\s+was\s+asked|they\s+asked|"
    r"we\s+were\s+asked|questions?\s+(?:asked|were)|technical\s+interview|"
    r"english\s+interview|hr\s+interview|personal\s+interview|"
    r"acceptance\s+test|oral\s+exam|interview\s+experience)\b|"
    r"انترفيو|إنترفيو|مقابلة|سألوني|سألني|طلبوا\s+مني|أسئلة\s+المقابلة|اسئلة\s+الانترفيو",
    re.IGNORECASE,
)

# Narrative extraction patterns (prose without question marks).
_NARRATIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "The interviewer asked me to explain ..." / "They asked us to implement ..."
    re.compile(
        r"\b(?:the\s+interviewer|they|he|she|panel)\s+(?:also\s+)?asked\s+(?:me|us)\s+"
        r"(to\s+(?:explain|describe|implement|compare|write|design|solve|define|discuss|differentiate|walk\s+through|introduce)[^.;!?\n]{6,220})",
        re.IGNORECASE,
    ),
    # "The interviewer wanted me to describe ..."
    re.compile(
        r"\b(?:the\s+interviewer|they)\s+wanted\s+(?:me|us)\s+"
        r"(to\s+(?:explain|describe|implement|compare|write|design|solve|define|discuss|differentiate)[^.;!?\n]{6,220})",
        re.IGNORECASE,
    ),
    # "I was asked about ..." / "I was asked to explain ..."
    re.compile(
        r"\bi\s+was\s+(?:also\s+)?asked\s+(to\s+(?:explain|describe|implement|compare|write|design|solve|define|discuss|differentiate|introduce)[^.;!?\n]{6,220}|"
        r"(?:about|how|what|why|when|where|if|whether)\s+[^.;!?\n]{8,220})",
        re.IGNORECASE,
    ),
    # "One of the technical questions was ..." / "The main question was ..."
    re.compile(
        r"\b(?:one\s+of\s+the\s+(?:technical|english|hr|personal|main)?\s*questions?\s+(?:was|were)|"
        r"another\s+question\s+was|the\s+(?:first|second|third|main)\s+question\s+was)\s*[:\-]?\s*"
        r"([^.;!\n]{10,240})",
        re.IGNORECASE,
    ),
    # "The interview included questions about ..."
    re.compile(
        r"\bthe\s+interview\s+included\s+(?:a\s+)?questions?\s+(?:about|on)\s+([^.;!\n]{8,200})",
        re.IGNORECASE,
    ),
    # Arabic narrative forms: "طلبوا مني أشرح ..." / "سألوني عن ..."
    re.compile(
        r"(?:طلبوا\s+مني|سألوني|سألني)\s+(?:أشرح|اشرح|أوضح|اوضح|عن)\s+([^.؛!\n]{8,200})",
        re.IGNORECASE,
    ),
)

_QUESTION_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*•]|\d+[.)]|q\d*[:.)])?\s*([^\n]{12,320}\?)\s*(?=\n|$)",
    re.IGNORECASE,
)

_ASKED_QUOTE_RE = re.compile(
    r'(?:asked(?:\s+me|\s+us)?|question\s*(?:was|is)?|سألوني|سألني)\s*[:\-]?\s*["“\'«]([^"”\'»]{12,260})["”\'»]',
    re.IGNORECASE,
)

_ARABIC_Q_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])?\s*([^\n]{12,300}؟)\s*(?=\n|$)")

_TECHNICAL_RE = re.compile(
    r"\b(?:technical|python|sql|machine\s+learning|deep\s+learning|supervised|unsupervised|"
    r"neural|transformer|overfitting|underfitting|oop|algorithm|data\s+structure|database|"
    r"docker|linux|network|tcp|udp|http|api|cybersecurity|embedded|devops|cloud|ai|nlp|cv|"
    r"regression|classification|gradient|backprop|java|c\+\+|git|coding|implement|system\s+design|"
    r"bagging|boosting|precision|recall|confusion\s+matrix|regularization|cross\s+validation)\b|"
    r"تقني|برمجة|خوارزميات|شبكات",
    re.IGNORECASE,
)

_ENGLISH_RE = re.compile(
    r"\b(?:english\s+interview|introduce\s+yourself|tell\s+me\s+about\s+yourself|"
    r"speak\s+(?:about|in\s+english)|fluency|grammar|pronunciation|favorite\s+hobby|"
    r"describe\s+yourself|why\s+do\s+you\s+want\s+to\s+learn|english\s+assessment)\b|"
    r"انجليزي|إنجليزي|عرف\s+نفسك\s+بالإنجليزي",
    re.IGNORECASE,
)

_HR_PERSONAL_RE = re.compile(
    r"\b(?:hr\s+interview|personal\s+interview|strengths?\s+and\s+weaknesses?|"
    r"why\s+should\s+we\s+accept|where\s+do\s+you\s+see\s+yourself|teamwork|"
    r"conflict|motivation|commitment|goals?|career\s+plan|soft\s+skills|"
    r"why\s+did\s+you\s+choose\s+this\s+track|why\s+this\s+program)\b|"
    r"شخصي|نقاط\s+القوة|نقاط\s+الضعف|ليه\s+اخترت",
    re.IGNORECASE,
)

# Question-level intent classification to exclude applicant, eligibility, logistics,
# scheduling, program-info, and preparation-request questions from interview results.
_APPLICANT_ELIGIBILITY_RE = re.compile(
    r"\b(?:eligible|eligibility|can\s+students?\s+apply|available\s+for\s+students?|"
    r"open\s+to\s+(?:university\s+)?students?|for\s+fresh\s+graduates?|"
    r"military\s+service|graduation\s+year|final\s+year\s+student|"
    r"minimum\s+gpa|gpa\s+(?:is\s+)?required|required\s+for\s+admission|admission\s+requirements?|"
    r"am\s+i\s+eligible|undergraduate|who\s+can\s+apply|age\s+limit|requirements?\s+to\s+apply)\b|"
    r"ينفع\s+لل?طلب[هة]|للطلاب|للطلب[هة]|السنة\s+الأخيرة|السنه\s+الاخيره|"
    r"مخلص\s+جيش|الجيش|تجنيد|الفئة\s+اللي\s+تقدر\s+تقدم|مين\s+يقدر\s+يقدم|شروط\s+التقديم|شروط\s+القبول|مؤهل|ينفع\s+أقدم|ينفع\s+اقدم",
    re.IGNORECASE,
)

_APPLICATION_PROCESS_RE = re.compile(
    r"\b(?:registration\s+details|correct\s+it|submit\s+(?:the\s+)?(?:form|application)|"
    r"website\s+(?:is\s+)?down|not\s+opening|application\s+(?:status|deadline|form|error)|"
    r"can(?:'|no)t\s+(?:open|register|login|apply)|withdraw\s+from|edit\s+my\s+application)\b|"
    r"مبيفتحش|مش\s+بيفتح|الموقع\s+واقع|تعديل\s+البيانات|الابلكيشن|التسجيل\s+قفل|التقديم\s+قفل|التقديم\s+فتح|مشكلة\s+في\s+التقديم|انسحاب",
    re.IGNORECASE,
)

_PROGRAM_INFO_RE = re.compile(
    r"\b(?:what\s+tracks?\s+are\s+available|available\s+tracks?|list\s+of\s+tracks?|"
    r"is\s+it\s+online\s+or\s+offline|online\s+or\s+offline|how\s+long\s+is\s+the\s+program|"
    r"duration\s+of\s+the\s+program|when\s+does\s+(?:it|the\s+program|registration)\s+start|"
    r"is\s+there\s+an\s+interview\s+or\s+(?:an\s+)?exam|has\s+an\s+interview|"
    r"stipend|allowance|fees|tuition|training\s+unit|what\s+is\s+the\s+difference\s+between\s+.*(?:campus|hub|center|branch))\b|"
    r"التراكات|تراكات\s+بتاعتهم|المسارات\s+المتاحة|متاحة?\s+غير\s+في\s+المحافظات|"
    r"مفيش\s+اوفلاين|اوفلاين|أوفلاين|اونلاين|أونلاين|"
    r"شهور\s+امتي|شهور\s+إمتى|مدة\s+البرنامج|مقرات\s+التدريبيه|مراكز\s+الابداع|"
    r"الفرق\s+ما\s+بين\s+المقرات|بيبقي\s+فيه\s+انترفيو|فيه\s+انترفيو\s+ولا\s+امتحان",
    re.IGNORECASE,
)

_INTERVIEW_LOGISTICS_RE = re.compile(
    r"\b(?:where\s+(?:is|does)\s+the\s+interview|interview\s+location|interview\s+venue|"
    r"when\s+(?:is|will)\s+(?:the|my|an?)\s+interview|when\s+will\s+i\s+(?:receive|get|have)\s+(?:an?|my|the)\s+interview|"
    r"how\s+long\s+after\s+applying|"
    r"receive\s+(?:an?|my|the|your)\s+interview\s+(?:invitation|email|call|link|schedule)|"
    r"interview\s+schedule|interview\s+date|"
    r"time\s+of\s+the\s+interview|how\s+to\s+reschedule)\b|"
    r"مقر\s+الامتحان\s+والانترفيو|مقر\s+الانترفيو|مكان\s+الانترفيو|الانترفيو\s+بيكون\s+فين|"
    r"الانترفيو\s+فين|الانترفيو\s+بيجيل[يى]|بعد\s+قد\s+ايه\s+من\s+التقديم|"
    r"امتى\s+الانترفيو|موعد\s+الانترفيو|ميعاد\s+الانترفيو|الرد\s+بيجي\s+امتى",
    re.IGNORECASE,
)

_INTERVIEW_PREP_REQUEST_RE = re.compile(
    r"\b(?:what\s+are\s+(?:the\s+)?(?:most\s+)?(?:common|top|popular|frequently\s+asked|typical|key|main|essential|standard)?\s*"
    r"(?:[a-z0-9\s\-/+&]{0,35}\s+)?interview\s+questions|"
    r"what\s+(?:are\s+(?:the\s+)?(?:most\s+)?(?:common|top|best)\s+)?(?:interview\s+)?questions\s+"
    r"(?:i\s+should|should\s+i|to)\s+(?:prepare|practice|expect|study)|"
    r"what\s+interview\s+questions\s+(?:should\s+i|do\s+they|are\s+typically|will\s+be)|"
    r"what\s+questions?\s+(?:are|were|have\s+been|will\s+be|do\s+they|did\s+they)\s+ask(?:ed)?|"
    r"did\s+they\s+ask\s+you|during\s+your\s+interview\s*\?|"
    r"can\s+anyone\s+share\s+(?:the\s+)?interview\s+questions|did\s+anyone\s+do\s+the\s+interview|"
    r"what\s+did\s+they\s+ask\s+you|any\s+tips\s+for\s+the\s+interview)\b|"
    r"ما\s+(?:هي\s+)?(?:أشهر|اشهر|أهم|اهم|أبرز|ابرز)?\s*أسئلة\s+(?:مقابلات|مقابلة|المقابلات|المقابلة|الانترفيو|الإنترفيو)|"
    r"ما\s+(?:هي\s+)?الأسئلة\s+التي\s+يجب\s+(?:أن\s+|ان\s+)?(?:أستعد|استعد|أتدرب|اتدرب)\s+لها|"
    r"ايه\s+(?:هي\s+)?أسئلة\s+الانترفيو|إيه\s+(?:هي\s+)?اسئلة\s+الانترفيو|"
    r"ايه\s+الاسئلة\s+اللي\s+اتسالت|إيه\s+الأسئلة\s+اللي\s+اتسألت|"
    r"حد\s+عمل\s+انترفيو|سألوكم\s+في\s+ايه|بيسألوا\s+في\s+ايه|ممكن\s+اسئلة\s+الانترفيو",
    re.IGNORECASE,
)

# First-person / reported interview-event phrasing indicating questions WERE actually asked.
_ASKED_EVENT_RE = re.compile(
    r"\b(?:asked\s+me|asked\s+us|i\s+was\s+asked|we\s+were\s+asked|the\s+interviewer\s+asked|"
    r"they\s+asked|candidates?\s+were\s+asked|questions?\s+(?:asked|were)|"
    r"one\s+of\s+the\s+(?:technical|english|hr|personal|main)?\s*questions?\s+was|"
    r"another\s+question\s+was|the\s+(?:first|second|third|main)\s+question\s+was|"
    r"my\s+.*interview\s+.*asked|the\s+interview\s+included\s+questions?\s+(?:about|on)|"
    r"in\s+my\s+.*interview|during\s+my\s+.*interview|finished\s+my\s+.*interview|had\s+my\s+.*interview|"
    r"candidates?\s+(?:are|were)\s+(?:often|commonly|frequently)\s+asked)\b|"
    r"\b(?:technical|english|hr|personal)\s+interview(?:\s+experience\b|\s*[:\-])|"
    r"سألوني|سألني|طلبوا\s+مني|أسئلة\s+اتسألتها|الأسئلة\s+اللي\s+اتسألت|في\s+الانترفيو\s+بتاعي|خلصت\s+انترفيو",
    re.IGNORECASE,
)

# Explicit framing indicating a published COMMON / FREQUENTLY ASKED interview question (Path B).
_COMMON_INTERVIEW_CTX_RE = re.compile(
    r"\b(?:common|frequently\s+asked|most\s+(?:commonly\s+)?asked|popular|typical|(?:top\s+)?\d+\+?|"
    r"essential|must[\s-]know|standard|sample|frequently\s+encountered)\s+"
    r"(?:[a-z0-9\s\-/+&]{0,45}\s+)?interview\s+questions?\b|"
    r"\binterview\s+questions?\s+(?:and\s+answers\s+)?(?:include|to\s+prepare|for\s+[a-z0-9\s\-/+&]{2,40})\b|"
    r"\bkey\s+technical\s+topics\s+and\s+common\s+questions?\b|"
    r"\bcandidates?\s+are\s+(?:often|commonly|frequently)\s+asked\b|"
    r"أسئلة\s+(?:انترفيو|مقابلات|مقابلة)\s+(?:[^\n:]{0,40}\s+)?(?:شائعة|الشائعة|مشهورة|المشهورة|متكررة|المتكررة)|"
    r"(?:أهم|أشهر|دليل)\s+أسئلة\s+(?:انترفيو|مقابلات|مقابلة|الانترفيو|المقابلة|المقابلات)",
    re.IGNORECASE,
)

# Track-relevance topic terms used to verify Path B common_interview_question relevance.
# Supplements official track names/categories from the catalog; never invents unsupported tracks.
_TRACK_RELEVANCE_TOPICS: dict[str, tuple[str, ...]] = {
    "ai": (
        "ai", "artificial intelligence", "machine learning", "deep learning", "neural network",
        "cnn", "rnn", "transformer", "llm", "nlp", "tokenization", "computer vision",
        "overfitting", "underfitting", "gradient descent", "backpropagation", "supervised",
        "unsupervised", "reinforcement learning", "bias variance", "classification",
        "regression", "clustering", "random forest", "svm", "embedding", "embeddings", "rag",
        "fine-tuning", "genai", "generative ai", "attention mechanism",
    ),
    "data science": (
        "data science", "data analysis", "data analytics", "statistics", "probability",
        "python", "pandas", "numpy", "sql", "machine learning", "regression", "classification",
        "hypothesis testing", "p-value", "a/b testing", "correlation", "feature engineering",
        "cross validation", "confusion matrix", "precision", "recall", "overfitting",
        "data visualization", "etl", "power bi", "tableau",
    ),
    "cybersecurity": (
        "cybersecurity", "cyber security", "security", "firewall", "encryption", "ssl", "tls",
        "owasp", "xss", "sql injection", "ddos", "ids", "ips", "siem", "penetration testing",
        "malware", "zero trust", "authentication", "authorization", "vpn", "packet",
    ),
    "devops": (
        "devops", "docker", "kubernetes", "ci/cd", "jenkins", "terraform", "ansible",
        "linux", "container", "monitoring", "prometheus", "grafana", "git", "deployment",
    ),
    "cloud": (
        "cloud", "aws", "azure", "gcp", "s3", "ec2", "vpc", "iam", "serverless", "lambda",
        "load balancer", "auto scaling", "docker", "kubernetes",
    ),
    "software engineering": (
        "software", "oop", "solid", "design pattern", "data structure", "algorithm",
        "api", "rest", "http", "database", "sql", "complexity", "git", "testing",
        "microservice", "polymorphism", "inheritance", "list and a tuple",
    ),
    "embedded": (
        "embedded", "microcontroller", "rtos", "interrupt", "uart", "spi", "i2c", "can",
        "pointer", "volatile", "memory", "firmware", "gpio", "pwm",
    ),
    "network": (
        "network", "tcp", "udp", "osi", "ip", "dns", "http", "routing", "switching",
        "vlan", "subnet", "bgp", "ospf", "5g", "lte", "telecom", "modulation",
    ),
    "ui/ux": (
        "ui/ux", "ux/ui", "user experience", "user interface", "wireframe", "wireframing",
        "prototype", "prototyping", "usability", "figma", "design system", "user research",
        "user flow", "persona", "accessibility", "information architecture", "ux designer",
        "ui designer", "interaction design",
    ),
}

# Social-media comment line patterns (independently isolated evidence units).
_BULLET_COMMENT_RE = re.compile(r"^\s*[-*•]\s*([A-Za-z0-9\u0600-\u06FF][^\n:]{1,65}):\s+(.+)$")
_TIMESTAMP_COMMENT_RE = re.compile(
    r"^\s*([A-Za-z0-9\u0600-\u06FF][^\n·•]{1,65})\s*[·•]\s*\d{4}-\d{2}-\d{2}[^\s]*\s+(.+)$"
)
# Ambiguous nested reply lines (indented or starting with Reply/Response after a comment).
_NESTED_REPLY_RE = re.compile(r"^(?:\s{2,}|\t+)(?:reply|response|replied)\b[^:]{0,40}:\s+(.+)$", re.IGNORECASE)

# Technical / interview-section bullet labels that are NOT social-media comment authors.
_TOPIC_BULLET_LABEL_RE = re.compile(
    r"^(?:machine\s+learning|deep\s+learning|data\s+science|data\s+analysis|computer\s+vision|"
    r"artificial\s+intelligence|ai|ml|dl|nlp|cv|llm|genai|python|sql|database|databases|"
    r"oop|algorithms?|data\s+structures?|networking|networks?|cybersecurity|security|"
    r"cloud|devops|docker|linux|git|embedded|electronics|telecom|web|frontend|backend|"
    r"software\s+engineering|system\s+design|coding|programming|statistics|math|probability|"
    r"technical|english|hr|personal|behavioral|soft\s+skills|general|part\s*\d+|"
    r"q\s*\d+|question\s*\d+|round\s*\d+|step\s*\d+|topic\s*\d+|"
    r"تقني|انجليزي|إنجليزي|شخصي|شبكات|برمجة|سؤال\s*\d+)$",
    re.IGNORECASE,
)

# Interview lead-in phrasing on the line immediately preceding a bulleted question list.
_INTERVIEW_LEAD_IN_RE = re.compile(
    r"(?:asked\s+(?:me|us)|questions?\s+(?:asked|were)|they\s+asked|the\s+interviewer\s+asked|"
    r"following\s+questions|interview\s+questions|سألوني|سألني|الأسئلة\s+كانت|اسئلة\s+المقابلة)\s*[:\-]?\s*$",
    re.IGNORECASE,
)

# Valid interrogative / imperative starts (for distinguishing complete short questions from fragments).
_COMPLETE_Q_START_RE = re.compile(
    r"^(?:what|how|why|when|where|which|who|whom|whose|can|could|do|does|did|is|are|was|were|"
    r"will|would|should|have|has|had|explain|describe|compare|define|implement|write|design|"
    r"solve|discuss|differentiate|tell|introduce|walk|give|list|state|name|mention|"
    r"ما|ماذا|كيف|لماذا|متى|أين|هل|من|اشرح|وضح|قارن|عرف|"
    r"ايه|إيه|ازاي|إزاي|ليه|امتى|إمتى|فين|مين)\b",
    re.IGNORECASE,
)

# Mid-sentence continuation starts that indicate truncated/fragmented snippets.
_FRAGMENT_START_RE = re.compile(
    r"^(?:of|and|or|but|for|to|from|with|by|in|on|at|as|than|then|that|which\s+is\s+not|"
    r"registration\s+details|into|about)\b",
    re.IGNORECASE,
)

# Section-heading pattern to split unrelated parts of long pages.
_SECTION_SPLIT_RE = re.compile(r"\n\s*(?:#{1,6}\s+|\n+|[-=]{3,}\s*\n+)")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_question_text(text: str) -> str:
    """Internal normalization used ONLY for deduplication and exact substring comparison."""
    cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)]|q\d*[:.)])\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip(" \"'“”«»")
    low = cleaned.lower()
    low = re.sub(r"[?!.,;:؟،؛]+$", "", low).strip()
    return low


def _collapse_for_exact_check(text: str) -> str:
    """Collapse whitespace and trim outer quotes/punctuation for strict literal checking."""
    s = re.sub(r"\s+", " ", (text or "")).strip().lower()
    s = re.sub(r"^[–—\-*•\"'“”«»\s]+|[–—\"'“”«»?!.,;:؟،؛\s]+$", "", s)
    return s


def content_hash_for(normalized_question: str, program_name: str, normalized_url: str = "") -> str:
    raw = f"{program_name.strip().lower()}|{normalized_question}|{normalized_url}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def source_id_for(normalized_url: str) -> str:
    return "src_" + hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()[:16]


def record_id_for(program_name: str, normalized_question: str) -> str:
    raw = f"{program_name.strip().lower()}|{normalized_question}"
    return "exp_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def detect_interview_type(question: str, context_text: str = "") -> InterviewType:
    if _ENGLISH_RE.search(question):
        return "english"
    if _TECHNICAL_RE.search(question):
        return "technical"
    if _HR_PERSONAL_RE.search(question):
        return "hr" if "hr" in question.lower() or "weakness" in question.lower() else "personal"
    ctx_lower = context_text.lower()
    if "english interview" in ctx_lower and "technical interview" not in ctx_lower:
        return "english"
    if "technical interview" in ctx_lower and "english interview" not in ctx_lower:
        return "technical"
    if "hr interview" in ctx_lower:
        return "hr"
    if "personal interview" in ctx_lower:
        return "personal"
    return "other"


def _program_match_terms(resolution: ProgramResolution) -> list[str]:
    if not resolution.canonical_program:
        return []
    short_prog = resolution.canonical_program.removeprefix("NTI ").removeprefix("nti ").strip().lower()
    terms = [
        resolution.canonical_program.lower(),
        short_prog,
        *(a.lower() for a in resolution.alternative_names),
    ]
    return [t.strip() for t in dict.fromkeys(terms) if t.strip() and t.strip() != "nti"]


def matches_program(text: str, resolution: ProgramResolution) -> bool:
    """Return True iff text explicitly names the requested NTI program (not just 'NTI')."""
    if not text or not resolution.canonical_program:
        return False
    low = text.lower()
    for term in _program_match_terms(resolution):
        if len(term) <= 4:
            if re.search(rf"\b{re.escape(term)}\b", low):
                return True
        else:
            if term in low:
                return True
    return False


def has_nti_context_anchor(text: str, *, url: str | None = None) -> bool:
    """Return True iff ``text`` contains genuine Egypt/NTI/DEY institutional context.

    - Prevents unrelated SaaS products (e.g., "HireReady") and unrelated companies
      sharing the "NTI" acronym (e.g., corporate HR reviews) from matching.
    - A geographic URL (e.g., ``reddit.com/r/Egypt/``) NEVER establishes NTI identity
      by itself; ``text`` must ALSO explicitly mention ``NTI`` with training/interview
      context (and no unrelated corporate-review markers).
    """
    if not text:
        return False
    if _STRONG_NTI_IDENTITY_RE.search(text):
        return True
    if (
        url
        and _EGYPT_URL_HINT_RE.search(url)
        and _NTI_MENTION_RE.search(text)
        and _NTI_TRAINING_CONTEXT_RE.search(text)
        and not _CORPORATE_NOISE_RE.search(text)
    ):
        return True
    return False


def mentions_nti(text: str) -> bool:
    return bool(text and _NTI_MENTION_RE.search(text))


def _term_in_text(term: str, text_low: str) -> bool:
    t = term.strip().lower()
    if not t:
        return False
    if len(t) <= 3:
        return bool(re.search(rf"\b{re.escape(t)}\b", text_low))
    return t in text_low


def classify_track_match(
    text: str,
    resolution: ProgramResolution,
) -> tuple[TrackMatchStatus, str | None]:
    """Classify track match strictly against explicit track mentions in ``text``.

    NEVER infers a track from a technical question alone.
    """
    if not resolution.normalized_track:
        return "track_not_specified", None

    low = (text or "").lower()
    req_aliases = resolution.track_aliases or (resolution.normalized_track,)

    # 1. Explicit match for the requested track (or its aliases).
    matched_requested = any(_term_in_text(alias, low) for alias in req_aliases)

    # 2. Check for explicit mentions of OTHER known tracks/categories under this program.
    req_norm_set = {a.strip().lower() for a in req_aliases}
    other_found: list[str] = []

    for cat in resolution.track_categories:
        cat_low = cat.strip().lower()
        if cat_low in req_norm_set:
            continue
        cat_aliases = [cat_low]
        for key_cat, short_list in _TRACK_SHORT_ALIASES.items():
            if cat_low == key_cat or any(s.lower() == cat_low for s in short_list):
                cat_aliases.extend(s.lower() for s in short_list)
        if any(a not in req_norm_set and _term_in_text(a, low) for a in cat_aliases):
            other_found.append(cat)

    # Also check specific official track names from tracks.yaml.
    for kt in resolution.known_tracks:
        kt_low = kt.strip().lower()
        if kt_low in req_norm_set:
            continue
        if _term_in_text(kt_low, low):
            other_found.append(kt)

    if matched_requested:
        return "exact_track_match", resolution.normalized_track

    if other_found:
        return "different_track", other_found[0]

    return "program_level_match", None


_MD_HEADING_LINE_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
_BOLD_Q_LINE_RE = re.compile(
    r"^\s*(?:\*{1,2})?\s*Q\d*\s*[:.]\s*[“\"'«]?\s*([^\n]{12,320}\?)\s*[”\"'»]?\s*(?:\*{1,2})?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _EvidenceUnit:
    """An isolated evidence unit (post body, page section, or individual social comment)."""

    text: str
    section_index: int
    unit_id: str
    author: str | None = None
    is_comment: bool = False
    common_section_heading: str | None = None


def _attach_common_heading_scopes(full_text: str, units: list[_EvidenceUnit]) -> list[_EvidenceUnit]:
    """Attach bounded Markdown Common interview-section heading scopes to child units.

    - A Markdown heading matching ``_COMMON_INTERVIEW_CTX_RE`` (and NOT a meta-FAQ question
      ending in ``?``/``؟``) opens a bounded scope at heading level ``L``.
    - Deeper sub-headings (``level > L``, e.g., ``### 1. What is ...?``) and body blocks
      inside that section inherit ``common_section_heading``.
    - Any heading at ``level <= L`` (e.g., a sibling ``## Generic Python Notes`` section)
      closes the scope immediately so context NEVER leaks across unrelated sections.
    - Social-media comment units NEVER inherit heading scope.
    """
    if not full_text or not units or "#" not in full_text:
        return units

    headings: list[tuple[int, int, str]] = []
    pos = 0
    for ln in full_text.splitlines(keepends=True):
        m = _MD_HEADING_LINE_RE.match(ln.rstrip("\r\n"))
        if m:
            headings.append((pos, len(m.group(1)), m.group(2).strip()))
        pos += len(ln)

    if not headings:
        return units

    # Precompute active bounded Common heading after each heading position.
    scope_events: list[tuple[int, str | None]] = []
    active_level: int | None = None
    active_heading: str | None = None
    for h_pos, level, h_text in headings:
        is_meta_q = h_text.endswith(("?", "؟"))
        if _COMMON_INTERVIEW_CTX_RE.search(h_text) and not is_meta_q:
            active_level = level
            active_heading = h_text
        elif active_level is not None and level <= active_level:
            active_level = None
            active_heading = None
        scope_events.append((h_pos, active_heading))

    updated: list[_EvidenceUnit] = []
    cursor = 0
    for unit in units:
        if unit.is_comment:
            updated.append(unit)
            continue
        snippet = unit.text.splitlines()[0].strip() if unit.text else ""
        found_at = full_text.find(snippet, cursor) if snippet else -1
        if found_at != -1:
            cursor = found_at + len(snippet)
            active_for_unit: str | None = None
            for ev_pos, ev_heading in scope_events:
                if ev_pos <= found_at + 8:
                    active_for_unit = ev_heading
                else:
                    break
            if active_for_unit:
                updated.append(
                    _EvidenceUnit(
                        text=unit.text,
                        section_index=unit.section_index,
                        unit_id=unit.unit_id,
                        author=unit.author,
                        is_comment=unit.is_comment,
                        common_section_heading=active_for_unit,
                    )
                )
                continue
        updated.append(unit)
    return updated


def _split_evidence_units(text: str) -> list[_EvidenceUnit]:
    """Split text into isolated evidence units.

    Treats each independently identifiable social-media comment line as its own unit
    so unrelated applicant comments NEVER inherit interview/program/track evidence
    from the parent post or from other comments.
    """
    if not text:
        return []
    raw_sections = [p.strip() for p in _SECTION_SPLIT_RE.split(text) if p and p.strip()]
    if not raw_sections:
        raw_sections = [text.strip()]

    units: list[_EvidenceUnit] = []
    comment_counter = 0

    for sec_idx, sec in enumerate(raw_sections):
        lines = sec.splitlines()
        # Check if this section contains any identifiable social-media comment lines.
        has_comments = any(
            _BULLET_COMMENT_RE.match(ln) or _TIMESTAMP_COMMENT_RE.match(ln) for ln in lines
        )
        if not has_comments:
            units.append(
                _EvidenceUnit(
                    text=sec,
                    section_index=sec_idx,
                    unit_id=f"sec_{sec_idx}",
                    author=None,
                    is_comment=False,
                )
            )
            continue

        non_comment_buf: list[str] = []
        in_question_list = False
        seen_comment_in_sec = False

        def _flush_buf() -> None:
            if non_comment_buf:
                chunk = "\n".join(non_comment_buf).strip()
                non_comment_buf.clear()
                if chunk:
                    units.append(
                        _EvidenceUnit(
                            text=chunk,
                            section_index=sec_idx,
                            unit_id=f"post_{sec_idx}_{len(units)}",
                            author=None,
                            is_comment=False,
                        )
                    )

        for ln in lines:
            # Ambiguous nested reply following a comment (e.g., "  Reply without dash: ...").
            m_nested = _NESTED_REPLY_RE.match(ln) if seen_comment_in_sec else None
            if m_nested is not None:
                _flush_buf()
                comment_counter += 1
                units.append(
                    _EvidenceUnit(
                        text=m_nested.group(1).strip(),
                        section_index=sec_idx,
                        unit_id=f"comment_{comment_counter}",
                        author=None,
                        is_comment=True,
                    )
                )
                in_question_list = False
                continue

            m_bullet = _BULLET_COMMENT_RE.match(ln)
            m_ts = _TIMESTAMP_COMMENT_RE.match(ln) if m_bullet is None else None
            match = m_bullet or m_ts

            if match is not None:
                label = match.group(1).strip()
                body = match.group(2).strip()
                # Do NOT treat topic-prefixed technical bullets (e.g. "- Machine Learning: What is ...?")
                # or bullets directly under an interview lead-in as social-media comments!
                is_topic_bullet = bool(
                    m_bullet is not None
                    and (_TOPIC_BULLET_LABEL_RE.match(label) or (in_question_list and not seen_comment_in_sec))
                )
                if is_topic_bullet:
                    non_comment_buf.append(ln)
                    continue

                _flush_buf()
                seen_comment_in_sec = True
                in_question_list = False
                comment_counter += 1
                units.append(
                    _EvidenceUnit(
                        text=body,
                        section_index=sec_idx,
                        unit_id=f"comment_{comment_counter}",
                        author=label,
                        is_comment=True,
                    )
                )
            else:
                # Track whether this line opens a bulleted interview-question list.
                if _INTERVIEW_LEAD_IN_RE.search(ln):
                    in_question_list = True
                elif ln.strip() and not ln.lstrip().startswith(("-", "*", "•")):
                    # Indented continuation line directly after a comment without a dash is
                    # treated conservatively as an isolated unattributed reply unit.
                    if seen_comment_in_sec and (ln.startswith("  ") or ln.startswith("\t")):
                        _flush_buf()
                        comment_counter += 1
                        units.append(
                            _EvidenceUnit(
                                text=ln.strip(),
                                section_index=sec_idx,
                                unit_id=f"comment_{comment_counter}",
                                author=None,
                                is_comment=True,
                            )
                        )
                        continue
                    in_question_list = False
                non_comment_buf.append(ln)
        _flush_buf()

    return _attach_common_heading_scopes(text, units)


def _split_sections(text: str) -> list[str]:
    """Return section/unit texts (preserves backward compatibility for helpers)."""
    return [u.text for u in _split_evidence_units(text)]


def classify_question_intent(question: str) -> str:
    """Classify a candidate question into eligible interview question vs non-eligible applicant noise."""
    cleaned = (question or "").strip()
    if _INTERVIEW_LOGISTICS_RE.search(cleaned):
        return "interview_logistics"
    if _INTERVIEW_PREP_REQUEST_RE.search(cleaned):
        return "interview_preparation_request"
    if _APPLICANT_ELIGIBILITY_RE.search(cleaned):
        return "applicant_eligibility"
    if _APPLICATION_PROCESS_RE.search(cleaned):
        return "application_process"
    if _PROGRAM_INFO_RE.search(cleaned):
        return "program_information"
    return "actual_interview_question"


def _find_matching_sentence(text: str, target_re_or_terms: re.Pattern[str] | list[str]) -> str | None:
    """Return the first sentence/line from ``text`` matching a regex or list of terms."""
    for raw_line in re.split(r"(?<=[.!?؟])\s+|\n+", text):
        line = raw_line.strip()
        if not line:
            continue
        if isinstance(target_re_or_terms, re.Pattern):
            if target_re_or_terms.search(line):
                return line[:240].rstrip()
        else:
            low = line.lower()
            for term in target_re_or_terms:
                if _term_in_text(term, low):
                    return line[:240].rstrip()
    return None


def build_excerpt(full_text: str, question: str, max_chars: int = 240) -> str:
    """Extract a short verbatim supporting excerpt around the question from source text."""
    if not full_text:
        return ""
    norm_full = re.sub(r"\s+", " ", full_text).strip()
    norm_q = re.sub(r"\s+", " ", question).strip()
    idx = norm_full.lower().find(norm_q.lower())
    if idx == -1:
        prefix = _collapse_for_exact_check(norm_q)[:40]
        idx = norm_full.lower().find(prefix)
    if idx == -1:
        return norm_full[:max_chars].rstrip()
    start = max(0, idx - 60)
    end = min(len(norm_full), idx + len(norm_q) + 60)
    excerpt = norm_full[start:end].strip()
    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars].rstrip()
    return excerpt


def question_supported_in_text(question: str, source_text: str) -> bool:
    """Strictly verify that ``question`` appears verbatim in ``source_text``
    (allowing only harmless whitespace, outer quote, and trailing punctuation differences).

    Does NOT use loose token-overlap or semantic similarity.
    """
    if not question or not source_text:
        return False
    q_clean = _collapse_for_exact_check(question)
    src_clean = re.sub(r"\s+", " ", source_text).lower()
    if len(q_clean) < 8:
        return False
    return q_clean in src_clean


@dataclass(frozen=True)
class _ExtractedRawQuestion:
    question: str
    supporting_sentence: str
    extraction_type: QuestionExtractionType
    section_index: int


_LIST_ITEM_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)]|q\d*[:.)])\s+", re.IGNORECASE)
_COMMON_HEADING_END_RE = re.compile(r"(?:^#+\s+.+|[:\-]\s*)$")
_IMPERATIVE_PROMPT_START_RE = re.compile(
    r"^(?:explain|describe|compare|define|differentiate|discuss|outline|walk\s+through|"
    r"implement|write|design|solve|list|state|name|give|mention|tell\s+me\s+about|"
    r"اشرح|وضح|قارن|عرف|اذكر|ناقش)\b",
    re.IGNORECASE,
)


def _has_direct_common_question_link(
    question: str,
    supporting_sentence: str,
    section_text: str,
    *,
    page_title: str | None = None,
    is_single_post: bool = False,
) -> bool:
    """Require a direct relationship between a question and explicit common-interview context.

    Accepted:
    1. ``supporting_sentence`` itself carries ``_COMMON_INTERVIEW_CTX_RE`` framing
       (e.g., "Common ML interview questions include: What is overfitting?").
    2. The question is a list item inside a clearly bounded list directly introduced by a
       heading/lead-in line matching ``_COMMON_INTERVIEW_CTX_RE``.
    3. Single-unit posts whose title is an explicit common-interview heading AND whose
       body is a bounded list of questions.

    Rejected:
    - Prose co-occurrence such as "This article discusses common interview questions.\nWhat is overfitting?"
    - Questions appearing after a bounded list has ended.
    """
    if _COMMON_INTERVIEW_CTX_RE.search(supporting_sentence or ""):
        return True

    lines = [ln for ln in section_text.splitlines() if ln.strip()]
    q_clean = _collapse_for_exact_check(question)
    in_common_list = bool(
        is_single_post
        and page_title
        and _COMMON_INTERVIEW_CTX_RE.search(page_title)
        and all(_LIST_ITEM_LINE_RE.match(ln) for ln in lines)
    )

    for ln in lines:
        is_list_item = bool(_LIST_ITEM_LINE_RE.match(ln))
        if is_list_item:
            if in_common_list and q_clean and q_clean in re.sub(r"\s+", " ", ln).lower():
                return True
            continue

        # Non-list line: either opens a new bounded common-interview list, or closes any prior one.
        if _COMMON_INTERVIEW_CTX_RE.search(ln) and (
            _COMMON_HEADING_END_RE.search(ln.strip()) or ln.strip().startswith("#")
        ):
            in_common_list = True
        else:
            in_common_list = False

    return False


def _is_track_relevant_common_question(
    question: str,
    unit_text: str,
    resolution: ProgramResolution,
) -> bool:
    """Verify track relevance for Path B ``common_interview_question`` items.

    - When a track is requested: requires explicit match against the track's aliases or
      relevant technical topics inside the question / unit context. Never broadens into
      unrelated technical domains.
    - When no track is requested: requires explicit program reference in the unit.
    """
    combined_low = f"{question}\n{unit_text}".lower()
    if not resolution.normalized_track:
        return matches_program(combined_low, resolution)

    # Direct match against requested track aliases from the catalog/resolver.
    req_aliases = resolution.track_aliases or (resolution.normalized_track,)
    if any(_term_in_text(alias, combined_low) for alias in req_aliases):
        return True

    # Topic relevance strictly scoped to the selected track's domain.
    req_norm = resolution.normalized_track.strip().lower()
    matched_keys: list[str] = []
    for key in _TRACK_RELEVANCE_TOPICS:
        if req_norm == key or key in req_norm or req_norm in key:
            matched_keys.append(key)
    # Check track_aliases for short keys (e.g., "artificial intelligence" -> "ai").
    for alias in req_aliases:
        al = alias.strip().lower()
        if al in _TRACK_RELEVANCE_TOPICS and al not in matched_keys:
            matched_keys.append(al)

    for key in matched_keys:
        if any(_term_in_text(tok, combined_low) for tok in _TRACK_RELEVANCE_TOPICS[key]):
            return True

    # Generic fallback for ANY official catalog track (e.g., "UI/UX Design", "Digital Marketing",
    # "2D Motion Graphics", "SAP ERP") whose exact full title may not appear verbatim in every
    # question or heading (e.g., pages titled "UX/UI Designer" or "Motion Graphics").
    _GENERIC_TRACK_STOP = frozenset({
        "nti", "dey", "eta", "creativa", "hireready", "upskilling", "summer", "training",
        "program", "track", "course", "module", "engineer", "engineering", "developer",
        "development", "specialist", "analyst", "administrator", "architect", "technician",
        "associate", "professional", "fundamentals", "introduction", "basic", "advanced",
        "level", "part", "design", "system", "systems", "application", "applications",
        "management", "services", "solutions", "technologies", "technology", "business",
        "skills", "and", "for", "with", "the", "of", "in", "to", "on", "by", "using",
    })
    # Also handle reversed slash tokens (e.g., "UI/UX" <-> "UX/UI").
    for m_slash in re.finditer(r"\b([a-z0-9]{2,})/([a-z0-9]{2,})\b", req_norm):
        a_tok, b_tok = m_slash.group(1), m_slash.group(2)
        if _term_in_text(f"{a_tok}/{b_tok}", combined_low) or _term_in_text(f"{b_tok}/{a_tok}", combined_low):
            return True
    distinctive = [
        tok for tok in re.findall(r"[a-z0-9\u0600-\u06FF]+", req_norm)
        if len(tok) >= 4 and tok not in _GENERIC_TRACK_STOP
    ]
    if distinctive and any(_term_in_text(tok, combined_low) for tok in distinctive):
        return True
    return False


def _sentence_containing(section: str, fragment: str) -> str:
    frag_low = _collapse_for_exact_check(fragment)[:50]
    for raw_sent in re.split(r"(?<=[.!?؟])\s+|\n+", section):
        sent = raw_sent.strip()
        if sent and frag_low in re.sub(r"\s+", " ", sent).lower():
            return sent[:320].rstrip()
    return build_excerpt(section, fragment, max_chars=280)


def _is_boilerplate_question(text: str) -> bool:
    return bool(_BOILERPLATE_QUESTION_RE.search(text or ""))


def _is_valid_question_fragment(text: str, extraction_type: QuestionExtractionType) -> bool:
    """Reject tiny broken or mid-sentence fragments while preserving valid short technical questions."""
    stripped = (text or "").strip()
    if not stripped:
        return False
    if extraction_type == "narrative_extraction":
        return len(stripped.split()) >= 3

    words = re.findall(r"[a-zA-Z0-9\u0600-\u06FF]+", stripped)
    # Reject obvious mid-sentence continuations (e.g. "of any training unit?", "registration details and need to correct it?").
    if _FRAGMENT_START_RE.match(stripped) and not _COMPLETE_Q_START_RE.match(stripped):
        return False
    # If the fragment starts lowercase without a clear interrogative/imperative word, reject it.
    first_alpha = stripped[0]
    if first_alpha.isascii() and first_alpha.islower() and not _COMPLETE_Q_START_RE.match(stripped):
        return False
    if len(words) < 3:
        return False
    if len(words) == 3 and not _COMPLETE_Q_START_RE.match(stripped):
        return False
    return True


def _extract_questions_from_sections(sections: list[str]) -> list[_ExtractedRawQuestion]:
    """Extract both explicit questions (`?`/`؟`/quoted) AND narrative prose questions."""
    found: list[_ExtractedRawQuestion] = []
    seen: set[str] = set()

    def _add(
        raw_q: str,
        section: str,
        section_idx: int,
        extraction_type: QuestionExtractionType,
        supporting_override: str | None = None,
    ) -> None:
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)]|q\d*[:.)])\s*", "", raw_q.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" \"'“”«»")
        if len(cleaned) < 12 or len(cleaned) > 320:
            return
        if _is_boilerplate_question(cleaned):
            return
        if not _is_valid_question_fragment(cleaned, extraction_type):
            return
        if not question_supported_in_text(cleaned, section):
            return
        key = normalize_question_text(cleaned)
        if key and key not in seen:
            seen.add(key)
            supporting = supporting_override or _sentence_containing(section, cleaned)
            found.append(
                _ExtractedRawQuestion(
                    question=cleaned,
                    supporting_sentence=supporting,
                    extraction_type=extraction_type,
                    section_index=section_idx,
                )
            )

    for idx, section in enumerate(sections):
        # 1. Explicit quoted asked questions.
        for match in _ASKED_QUOTE_RE.finditer(section):
            _add(match.group(1), section, idx, "verbatim_question", match.group(0).strip())

        # 2. Explicit questions ending with ? or ؟.
        for match in _QUESTION_LINE_RE.finditer(section):
            raw_line = match.group(1).strip()
            # If the line has an explicit lead-in like "... asked: What is X?" or
            # "Common interview questions include: What is X?", keep the actual question
            # text cleanly while preserving the full sentence as supporting_sentence.
            colon_split = re.split(
                r"(?:asked(?:\s+me|\s+us)?|questions?(?:\s+was|\s+were|\s+include|\s+are)?|سألوني|سألني)\s*[:\-]\s*",
                raw_line,
                maxsplit=1,
                flags=re.IGNORECASE,
            )
            if len(colon_split) == 2 and len(colon_split[1].strip()) >= 12:
                _add(colon_split[1].strip(), section, idx, "verbatim_question", raw_line)
            else:
                _add(raw_line, section, idx, "verbatim_question")
        for match in _ARABIC_Q_RE.finditer(section):
            _add(match.group(1), section, idx, "verbatim_question")

        # 2b. Bold/quoted Markdown Q-lines (e.g., **Q: “What is overfitting?”**).
        for raw_ln in section.splitlines():
            m_bq = _BOLD_Q_LINE_RE.match(raw_ln)
            if m_bq:
                _add(m_bq.group(1).strip(), section, idx, "verbatim_question", raw_ln.strip())

        # 3. Narrative interview questions (e.g., "The interviewer asked me to explain ...").
        for pat in _NARRATIVE_PATTERNS:
            for match in pat.finditer(section):
                clause = match.group(1).strip()
                sentence = match.group(0).strip()
                _add(clause, section, idx, "narrative_extraction", sentence)

        # 4. Bounded common-interview list items phrased as imperatives WITHOUT a trailing `?`
        #    (e.g., "1. Explain the bias-variance tradeoff." under "Common ML interview questions:").
        #    Never runs on arbitrary educational prose outside a bounded common-interview list.
        in_common_list = False
        for raw_ln in section.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            if _LIST_ITEM_LINE_RE.match(raw_ln):
                if in_common_list:
                    body = _LIST_ITEM_LINE_RE.sub("", raw_ln).strip()
                    if (
                        body
                        and not body.endswith(("?", "؟"))
                        and _IMPERATIVE_PROMPT_START_RE.match(body)
                    ):
                        _add(body, section, idx, "verbatim_question", ln)
                continue
            if _COMMON_INTERVIEW_CTX_RE.search(ln) and (
                _COMMON_HEADING_END_RE.search(ln) or ln.startswith("#")
            ):
                in_common_list = True
            else:
                in_common_list = False

    return found


def _extract_questions_with_llm(
    sections: list[str],
    extractor_llm: ExtractorLLM,
) -> list[_ExtractedRawQuestion]:
    """Optional structured LLM extraction.

    Every item returned MUST:
    - include a ``supporting_sentence`` present verbatim in the source text, AND
    - have its ``question`` present verbatim in that ``supporting_sentence``.
    Hallucinated details, completions, or unsupported reformulations are rejected.
    """
    full_text = "\n\n".join(sections)
    prompt = [
        {
            "role": "system",
            "content": (
                "Extract ONLY interview questions explicitly stated in the provided text. "
                "Do NOT invent, complete, or reformulate questions using external knowledge. "
                "Do NOT turn a broad topic mention into a question. "
                "Return a JSON array of objects with keys: "
                "'question' (exact verbatim wording from source), "
                "'supporting_sentence' (exact sentence from source), "
                "'extraction_type' ('verbatim_question' or 'narrative_extraction'), "
                "'confidence' (0..1)."
            ),
        },
        {"role": "user", "content": full_text[:4000]},
    ]
    try:
        raw = extractor_llm(prompt)
        parsed = json.loads(raw) if isinstance(raw, str) else []
        if not isinstance(parsed, list):
            return []
    except Exception:
        return []

    accepted: list[_ExtractedRawQuestion] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        q = str(entry.get("question") or "").strip()
        supporting = str(entry.get("supporting_sentence") or "").strip()
        ext_type = str(entry.get("extraction_type") or "verbatim_question").strip()
        if ext_type not in ("verbatim_question", "narrative_extraction"):
            continue
        if not q or not supporting:
            continue
        # Both supporting_sentence AND question must be strictly verbatim in source text!
        if not question_supported_in_text(supporting, full_text):
            continue
        if not question_supported_in_text(q, supporting):
            continue

        sec_idx = 0
        for idx, sec in enumerate(sections):
            if question_supported_in_text(supporting, sec):
                sec_idx = idx
                break

        accepted.append(
            _ExtractedRawQuestion(
                question=q,
                supporting_sentence=supporting[:320].rstrip(),
                extraction_type=ext_type,  # type: ignore[arg-type]
                section_index=sec_idx,
            )
        )
    return accepted


@dataclass(frozen=True)
class VerifiedCandidate:
    """A verified (or clearly downgraded) question extracted from one public source."""

    question: str
    original_question_text: str
    normalized_question: str
    supporting_sentence: str
    extraction_type: QuestionExtractionType
    question_type: QuestionType
    interview_type: InterviewType
    evidence_level: EvidenceLevel
    track_match_status: TrackMatchStatus
    evidence_audit: EvidenceAudit
    verification_status: VerificationStatus
    program_name: str | None
    track_name: str | None
    source: SourceAttribution
    evidence_note: str | None = None
    first_seen_at: str = ""
    last_verified_at: str = ""


def verify_and_extract_with_metrics(
    hit: SearchHit,
    extracted_page: ExtractedPage | None,
    resolution: ProgramResolution,
    *,
    extractor_llm: ExtractorLLM | None = None,
    now_iso: str | None = None,
) -> tuple[list[VerifiedCandidate], list[str], dict[str, int]]:
    """Verify a search hit and return ``(candidates, warnings, rejection_counts)``."""
    warnings: list[str] = []
    rejections: dict[str, int] = {}

    def _reject(reason: str) -> None:
        rejections[reason] = rejections.get(reason, 0) + 1

    ts = now_iso or utc_now_iso()

    # 1. Source URL integrity check: must be a valid public HTTP/HTTPS original page URL.
    if not validate_public_url(hit.url) or is_search_result_url(hit.url):
        warnings.append("Skipped result with invalid or non-original source URL.")
        _reject("invalid_url")
        return [], warnings, rejections

    page_accessible = bool(
        extracted_page is not None and extracted_page.success and extracted_page.raw_content.strip()
    )
    body_text = (
        extracted_page.raw_content.strip()
        if page_accessible and extracted_page
        else (hit.content or "").strip()
    )

    # Title alone is NEVER sufficient evidence.
    if not body_text or len(body_text) < 20:
        warnings.append(f"Insufficient content to verify source: {hit.url}")
        _reject("insufficient_content")
        return [], warnings, rejections

    units = _split_evidence_units(body_text)
    sections = [u.text for u in units]
    full_with_title = f"{hit.title or ''}\n{body_text}"
    has_nti_anchor = has_nti_context_anchor(full_with_title, url=hit.url)
    page_has_program = matches_program(full_with_title, resolution) and has_nti_anchor
    page_has_common_ctx = bool(_COMMON_INTERVIEW_CTX_RE.search(full_with_title))
    page_has_interview = bool(_INTERVIEW_CONTEXT_RE.search(body_text)) or page_has_common_ctx

    # Distinguish brand collisions (e.g., unrelated "HireReady" SaaS) and acronym collisions
    # (e.g., unrelated company named "NTI"). Credible third-party common-question pages
    # (no NTI/HireReady collision) are allowed ONLY into Path B when a track is requested.
    allow_external_common_path = False
    if not has_nti_anchor:
        if matches_program(full_with_title, resolution):
            _reject("brand_collision")
            return [], warnings, rejections
        elif mentions_nti(full_with_title):
            _reject("acronym_collision")
            return [], warnings, rejections
        elif page_has_common_ctx and resolution.normalized_track:
            allow_external_common_path = True
        else:
            _reject("unrelated_source")
            return [], warnings, rejections

    if not page_has_interview:
        _reject("no_interview_context")
        return [], warnings, rejections

    # 2. Extract grounded questions per isolated evidence unit (NO cross-comment leakage).
    raw_items = _extract_questions_from_sections(sections)
    if extractor_llm is not None:
        llm_items = _extract_questions_with_llm(sections, extractor_llm)
        seen_norms = {normalize_question_text(r.question) for r in raw_items}
        for item in llm_items:
            nq = normalize_question_text(item.question)
            if _is_boilerplate_question(item.question) or _CORPORATE_NOISE_RE.search(item.question):
                _reject("boilerplate_or_corporate_noise")
                continue
            if nq and nq not in seen_norms:
                seen_norms.add(nq)
                raw_items.append(item)

    if not raw_items:
        _reject("no_extractable_questions")
        return [], warnings, rejections

    norm_url = normalize_url(hit.url)
    sid = source_id_for(norm_url)
    domain = extract_domain(hit.url)
    platform = detect_platform(hit.url)
    prog_terms = _program_match_terms(resolution)
    title_has_program = bool(hit.title and matches_program(hit.title, resolution) and has_nti_anchor)
    non_comment_units = [u for u in units if not u.is_comment]
    is_single_post = len(non_comment_units) == 1 and len(units) == 1

    candidates: list[VerifiedCandidate] = []
    for item in raw_items:
        unit = units[item.section_index]
        section_text = unit.text

        # Filter corporate HR / UI boilerplate first.
        if _is_boilerplate_question(item.question) or _CORPORATE_NOISE_RE.search(item.question):
            _reject("boilerplate_or_corporate_noise")
            continue

        # Question-level intent check: reject applicant/eligibility/process/program-info/logistics/prep requests.
        q_intent = classify_question_intent(item.question)
        if q_intent != "actual_interview_question":
            _reject(q_intent)
            continue

        # Strict dual-path evidence isolation:
        # - Comments are evaluated strictly on THEIR OWN text (never inheriting program, track,
        #   or interview context from parent post or sibling comments!).
        # - Non-comment single-unit posts may combine with the page title.
        if unit.is_comment:
            unit_nti_anchor = has_nti_context_anchor(section_text, url=hit.url)
            unit_has_program = matches_program(section_text, resolution) and unit_nti_anchor
            unit_has_asked_event = bool(_ASKED_EVENT_RE.search(section_text))
            unit_has_common_ctx = _has_direct_common_question_link(
                item.question,
                item.supporting_sentence,
                section_text,
            )
            unit_has_nti = unit_nti_anchor
            track_context = section_text
        else:
            unit_has_program = (matches_program(section_text, resolution) and has_nti_anchor) or (
                is_single_post and title_has_program
            )
            unit_has_asked_event = bool(_ASKED_EVENT_RE.search(section_text))
            unit_has_common_ctx = _has_direct_common_question_link(
                item.question,
                item.supporting_sentence,
                section_text,
                page_title=hit.title,
                is_single_post=is_single_post,
            ) or bool(unit.common_section_heading)
            unit_has_nti = has_nti_context_anchor(section_text, url=hit.url) or (
                is_single_post and has_nti_context_anchor(hit.title or "", url=hit.url)
            )
            track_context = (
                f"{hit.title}\n{section_text}"
                if (is_single_post and hit.title)
                else (
                    f"{unit.common_section_heading}\n{section_text}"
                    if unit.common_section_heading
                    else section_text
                )
            )

        # Path A (actual_interview): requires explicit real interview-event evidence IN THIS UNIT.
        # Path B (common_interview_question): requires explicit common-interview context AND
        # verified track relevance (never claimed as an NTI actual interview question!).
        if unit_has_asked_event and not allow_external_common_path:
            # Special case: unrelated section on a multi-section NTI page (e.g., "# General Python Interview Questions")
            # keeps program_related_evidence / partially_verified semantics.
            q_type: QuestionType = "actual_interview"
        elif unit_has_common_ctx and _is_track_relevant_common_question(item.question, track_context, resolution):
            q_type = "common_interview_question"
        else:
            _reject("not_an_actual_interview_question")
            continue

        unit_has_interview = unit_has_asked_event if q_type == "actual_interview" else unit_has_common_ctx

        prog_excerpt = (
            _find_matching_sentence(section_text, prog_terms)
            or (hit.title[:200] if (not unit.is_comment and is_single_post and title_has_program and hit.title) else None)
            or (None if unit.is_comment else (_find_matching_sentence(body_text, prog_terms) if page_has_program else None))
        )
        interview_excerpt = (
            _find_matching_sentence(section_text, _ASKED_EVENT_RE if q_type == "actual_interview" else _COMMON_INTERVIEW_CTX_RE)
            or (unit.common_section_heading if (q_type == "common_interview_question" and not unit.is_comment) else None)
            or (None if unit.is_comment else _find_matching_sentence(body_text, _INTERVIEW_CONTEXT_RE))
        )
        audit = EvidenceAudit(
            program_evidence_excerpt=prog_excerpt,
            interview_evidence_excerpt=interview_excerpt,
            question_evidence_excerpt=item.supporting_sentence[:240],
            unit_id=unit.unit_id,
            author=unit.author,
            is_comment=unit.is_comment,
        )

        track_status, matched_track = classify_track_match(track_context, resolution)

        # Determine strict, consistent evidence level & verification status:
        # INVARIANT: verification_status="snippet_only" ONLY when page_verified=False!
        if q_type == "common_interview_question":
            ev_level: EvidenceLevel = "general_practice_question"
            ver_status: VerificationStatus = "verified" if page_accessible else "snippet_only"
            assigned_program: str | None = None
            matched_track = resolution.normalized_track
            track_status = "exact_track_match" if resolution.normalized_track else "program_level_match"
            evidence_note: str | None = (
                "Published as a common track-relevant interview question; "
                "no evidence that it was asked in an actual NTI interview."
            )
        elif unit_has_program or (not unit.is_comment and page_has_program):
            if page_accessible and unit_has_program and unit_has_interview:
                ev_level = "exact_program_evidence"
                ver_status = "verified"
                evidence_note = None
            elif page_accessible:
                ev_level = "program_related_evidence"
                ver_status = "partially_verified"
                if not unit_has_program:
                    evidence_note = (
                        "The program is mentioned elsewhere on the page, but this evidence unit does not explicitly "
                        f"link the question to a {resolution.canonical_program} interview."
                    )
                else:
                    evidence_note = (
                        "The program is mentioned in this section, but the relationship between this question "
                        "and an actual interview is incomplete."
                    )
            else:
                ev_level = "program_related_evidence"
                ver_status = "snippet_only"
                evidence_note = (
                    "Source page could not be fully accessed; evidence comes from the public search snippet only."
                )
            assigned_program = resolution.canonical_program
        else:
            ev_level = "nti_related_evidence"
            if page_accessible:
                ver_status = "verified" if (unit_has_interview and unit_has_nti) else "partially_verified"
            else:
                ver_status = "snippet_only"
            assigned_program = None
            matched_track = None
            track_status = "track_not_specified" if not resolution.normalized_track else "program_level_match"
            evidence_note = (
                "Source discusses an NTI interview but does not explicitly confirm it belongs "
                f"to {resolution.canonical_program}."
            )

        norm_q = normalize_question_text(item.question)
        itype = detect_interview_type(item.question, section_text)

        source_attr = SourceAttribution(
            url=hit.url,
            title=hit.title,
            platform=platform,
            domain=domain,
            published_at=hit.published_at,
            evidence_excerpt=item.supporting_sentence[:240],
            page_verified=page_accessible,
            verification_status=ver_status,
            source_id=sid,
        )

        candidates.append(
            VerifiedCandidate(
                question=item.question,
                original_question_text=item.question,
                normalized_question=norm_q,
                supporting_sentence=item.supporting_sentence,
                extraction_type=item.extraction_type,
                question_type=q_type,
                interview_type=itype,
                evidence_level=ev_level,
                track_match_status=track_status,
                evidence_audit=audit,
                verification_status=ver_status,
                program_name=assigned_program,
                track_name=matched_track,
                source=source_attr,
                evidence_note=evidence_note,
                first_seen_at=ts,
                last_verified_at=ts,
            )
        )

    return candidates, warnings, rejections


def verify_and_extract_from_hit(
    hit: SearchHit,
    extracted_page: ExtractedPage | None,
    resolution: ProgramResolution,
    *,
    extractor_llm: ExtractorLLM | None = None,
    now_iso: str | None = None,
) -> tuple[list[VerifiedCandidate], list[str]]:
    """Backward-compatible wrapper returning ``(candidates, warnings)``."""
    candidates, warnings, _rejections = verify_and_extract_with_metrics(
        hit,
        extracted_page,
        resolution,
        extractor_llm=extractor_llm,
        now_iso=now_iso,
    )
    return candidates, warnings
