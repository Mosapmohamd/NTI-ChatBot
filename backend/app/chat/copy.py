"""Every fixed sentence the bot writes itself, in Arabic and English.

These are the texts for asking, refusing, and for the rule-output templates; no model is involved."""

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.contract import ApplicationPrep, Citation, Eligibility, Lang, Location, Program, Track
from app.retrieval.normalize import normalize

if TYPE_CHECKING:  # the kinds are named in intent.py; copy needs the names only for its types
    from app.chat.intent import ChatKind

# prepare_application() adds this exact string to `missing_info` for a program that is not open.
CLOSED_MARKER = "program is closed"

_SEPARATOR = {"ar": "، ", "en": ", "}
_FIELD_LABELS = {
    "ar": {"qualification": "المؤهل", "age": "السن", "field_of_study": "مجال الدراسة"},
    "en": {"qualification": "qualification", "age": "age", "field_of_study": "field of study"},
}
# The asks before a track recommendation (R1): one bullet per field, the optional ones marked.
_ASK_FIRST = {
    "ar": "عشان أرشّحلك صح، محتاج أعرف:",
    "en": "To recommend the right tracks, I need to know:",
}
_ASK_AGAIN = {
    "ar": "لسه محتاج أعرف عشان الترشيح يبقى مظبوط:",
    "en": "I still need to know this for a good suggestion:",
}
_QUESTIONS = {
    "ar": {
        "qualification": "إنت طالب ولا خريج؟ ولو طالب، في سنة كام؟",
        "field_of_study": "بتدرس إيه أو اتخرجت من إيه؟",
        "age": "عندك كام سنة؟",
        "goal": "عايز توصل لإيه؟ (اختياري)",
        "skills": "إيه المهارات اللي عندك؟ (اختياري)",
        "experience_level": "خبرتك في المهارات دي عبارة عن أساسيات ودراسة بس، ولا طبقت عليها عملي وعملت مشاريع؟",
        "interests": "إيه المجال اللي يهمك أكتر تتخصص فيه؟ (مثلاً: ذكاء اصطناعي، تحليل بيانات، برمجة ويب، شبكات، أمن سيبراني، أو تصميم)",
    },
    "en": {
        "qualification": "Are you a student or a graduate? If a student, which year?",
        "field_of_study": "What do you study, or what did you graduate in?",
        "age": "How old are you?",
        "goal": "What do you want to achieve? (optional)",
        "skills": "What skills do you have? (optional)",
        "experience_level": "Have you only studied the basics of those skills, or have you applied them hands-on / built projects?",
        "interests": "Which direction interests you most? (e.g., AI, Data Analysis, Web Development, Networking, Cybersecurity, or Design)",
    },
}
_FIELD_OF_STUDY_BY_QUAL = {
    "ar": {
        "undergraduate": "بتدرسي في كلية إيه؟",
        "graduate": "اتخرجتي من كلية إيه؟",
        "retry": "أقصد اسم الكلية أو التخصص الأكاديمي (مثلاً: هندسة، حاسبات ومعلومات، علوم، تجارة) — مش اسم مهارة أو مجال تقني.",
    },
    "en": {
        "undergraduate": "What faculty or major are you studying?",
        "graduate": "What faculty or major did you graduate from?",
        "retry": "I mean your faculty or academic major (e.g., Engineering, Computer Science, Science, Commerce) — not a skill or technical topic.",
    },
}
_NO_MATCH = {
    "ar": "مش لاقي برامج متاحة دلوقتي تناسب بياناتك في المصادر الرسمية. تقدر تتواصل مع المعهد: {url}",
    "en": "I couldn't find open programs that match your details in NTI's official sources. "
    "You can contact NTI: {url}",
}
_NOTHING_OPEN = {
    "ar": "مفيش فرص متاحة من النوع ده دلوقتي في المصادر الرسمية. للتواصل مع المعهد: {url}",
    "en": "Nothing of this kind is open right now in NTI's official sources. Contact NTI: {url}",
}
_PREPARE_HEADER = {"ar": "قبل ما تقدّم في {name}:", "en": "Before you apply to {name}:"}
_PREPARE_MISSING = {"ar": "محتاجين نعرف: {fields}", "en": "We still need: {fields}"}
_PREPARE_CLOSED = {"ar": "التقديم مقفول دلوقتي.", "en": "Applications are closed right now."}
_PREPARE_FOOTER = {
    "ar": "التقديم بتعمله إنت من الصفحة الرسمية: [رابط التقديم الرسمي]({apply_url})",
    "en": "You submit the application yourself on the official page: "
    "[Official application page]({apply_url})",
}
_TRACKS_INTRO = {
    "ar": "التراكات المنشورة في صفحات المعهد الرسمية:",
    "en": "Tracks listed on NTI's official pages:",
}
_TRACKS_INTRO_FOR = {
    "ar": "التراكات في موضوع {label} في صفحات المعهد الرسمية:",
    "en": "Tracks related to {label} on NTI's official pages:",
}
_TRACKS_INTRO_PLACE = {
    "ar": "التراكات المنشورة لمركز كرياتيفا في {place} في صفحات المعهد الرسمية:",
    "en": "Tracks listed for the Creativa hub in {place} on NTI's official pages:",
}
_TRACKS_INTRO_PLACE_FOR = {
    "ar": "التراكات في موضوع {label} لمركز كرياتيفا في {place} في صفحات المعهد الرسمية:",
    "en": "Tracks related to {label} for the Creativa hub in {place} on NTI's official pages:",
}
_TRACK_LABELS = {"ai": {"ar": "الذكاء الاصطناعي", "en": "AI"}}
_AS_SEEN = {"ar": "كما ظهر بتاريخ {seen_on}", "en": "as seen on {seen_on}"}
_TRACKS_MORE = {
    "ar": "في {total} تراك مطابقين وعرضت أول {shown}. القايمة الكاملة في: {pages}",
    "en": "{total} tracks match and the first {shown} are listed. The full list is on: {pages}",
}
_NO_TRACKS_PAGE = {
    "ar": "مش لاقي تراكات مطابقة في المصادر الرسمية للمعهد. تقدر تشوف صفحة البرنامج: {url}",
    "en": "I couldn't find matching tracks in NTI's official sources. "
    "You can see the program page: {url}",
}
_NO_TRACKS_CONTACT = {
    "ar": "مش لاقي تراكات مطابقة في المصادر الرسمية للمعهد. تقدر تتواصل مع المعهد: {url}",
    "en": "I couldn't find matching tracks in NTI's official sources. You can contact NTI: {url}",
}
# The reply to a track recommendation (R1): all of it is code, only a pick's reason may be the model's.
_REC_INTRO = {
    "ar": "على حسب كلامك، دي تراكات ممكن تهمك:",
    "en": "Based on what you wrote, these tracks look relevant:",
}
_REC_INCOMPLETE = {
    "ar": "ملحوظة: الترشيح ده مبني على بيانات ناقصة، فراجع الشروط في صفحة كل تراك.",
    "en": "Note: this suggestion rests on incomplete details, so check the conditions on each "
    "track's page.",
}
_REC_CONDITIONS = {"ar": "الشروط:", "en": "Conditions:"}
_REC_APPLY = {
    "ar": "التقديم بتعمله إنت من الصفحة الرسمية:",
    "en": "You submit the application yourself on the official page:",
}
# What a program's conditions say, from `evaluate_eligibility` and nothing else. These sentences
# never claim the visitor qualifies: the rules found no published condition they fail.
_CONDITIONS_MET = {
    "ar": "حسب بياناتك، الشروط المنشورة بتنطبق عليك، والقبول النهائي بيقرره المعهد",
    "en": "Based on your details, the published conditions apply to you, "
    "and NTI makes the final admission decision",
}
_CONDITIONS_CHECK = {"ar": "محتاج تتأكد من: {fields}", "en": "You need to check: {fields}"}
_CONDITIONS_PAGE = {
    "ar": "تأكد من الشروط في صفحة البرنامج",
    "en": "Check the conditions on the program's page",
}
_CONDITION_LABELS = {
    "ar": {
        "qualification": "حالتك الدراسية (طالب أو خريج)",
        "age": "السن",
        "field_of_study": "مجال الدراسة",
    },
    "en": {"qualification": "qualification", "age": "age", "field_of_study": "field of study"},
}
_REASON_MATCHES = {
    "ar": "بيتماشى مع اهتمامك بـ {words}",
    "en": "Fits your interest in {words}",
}
_AND = {"ar": " و ", "en": " and "}
_REASON_PROGRAM = {
    "ar": "من التراكات المنشورة للبرنامج ده",
    "en": "One of the tracks published for this program",
}
_NO_CANDIDATES = {
    "ar": "مفيش تراكات مفتوحة تناسب بياناتك دلوقتي في المصادر الرسمية، دي البرامج المتاحة:",
    "en": "No open track matches your details right now in NTI's official sources; "
    "these are the open programs:",
}
# about: what the bot is and what it can do (the answer to "انت مين" / "بتعمل ايه"). The greeting is
# kept to two sentences that point to that question: in the small chat panel the whole list after
# every "hello" was too long (first online test, 2026-12-07).
_ABOUT = {
    "ar": "أنا مساعد المعهد القومي للاتصالات، وبجاوب من صفحات المعهد الرسمية بس. أقدر:\n"
    "- أجاوبك عن البرامج وشروطها، مع لينك المصدر\n"
    "- أرشحلك تراكات تناسبك\n"
    "- أقولك عناوين الفروع\n"
    "- أجهزلك إيميل شكوى أو بيانات التقديم، وإنت اللي تبعت\n"
    "اكتب أو اتكلم بالمايك، مثلًا: «إيه شروط هاير ريدي؟»",
    "en": "I'm the National Telecommunication Institute (NTI) assistant, and I answer only from "
    "NTI's official pages. I can:\n"
    "- Answer questions about programs and their conditions, with the source link\n"
    "- Suggest tracks that fit you\n"
    "- Give branch addresses\n"
    "- Prepare a complaint email or your application details; you send them yourself\n"
    "Type or use the microphone, for example: \u201cWhat are the HireReady conditions?\u201d",
}
_WELCOME = {
    "ar": "أهلاً بيك! أنا مساعد المعهد القومي للاتصالات. اسألني عن أي برنامج، أو قولي «رشحلي تراك». "
    "ولو عايز تعرف أقدر أعمل إيه، اكتب «بتعمل إيه؟».",
    "en": "Hello! I'm the NTI assistant. Ask me about any program, or say \u201crecommend a track\u201d. "
    "To see what I can do, ask \u201cwhat can you do?\u201d.",
}
_THANKS = {
    "ar": "العفو! لو عندك أي سؤال تاني عن برامج المعهد أنا موجود.",
    "en": "You're welcome! Ask me anything else about NTI's programs.",
}

# Small talk (CV1). Each of these kinds has two texts, picked by the caller (the length of the
# message modulo 2), so the same message always gets the same reply and two different ones do not
# always get the same. Every text but "bye" ends with an example question the bot can answer, so
# the visitor sees what to try next. No text has a link: a chat reply states no fact.
_EXAMPLE = {
    "ar": "«إيه شروط هاير ريدي؟»",
    "en": "\u201cWhat are the HireReady conditions?\u201d",
}
_CHAT = {
    "how_are_you": {
        "ar": (
            f"الحمد لله تمام، شكرًا على سؤالك! أنا مساعد المعهد القومي للاتصالات. اسألني مثلًا: {_EXAMPLE['ar']}",
            "تمام الحمد لله! أقدر أساعدك في أي حاجة عن برامج المعهد. جرّب تقولي «رشحلي تراك».",
        ),
        "en": (
            f"I'm doing well, thanks for asking! I'm the NTI assistant. Ask me, for example: {_EXAMPLE['en']}",
            (
                "All good, thank you! I can help with anything about NTI's programs. "
                "Try saying \u201crecommend a track\u201d."
            ),
        ),
    },
    "name": {
        "ar": (
            f"أنا مساعد المعهد القومي للاتصالات، ومعنديش اسم تاني! اسألني مثلًا: {_EXAMPLE['ar']}",
            "اسمي مساعد المعهد، وبجاوب من صفحات المعهد الرسمية. جرّب «رشحلي تراك».",
        ),
        "en": (
            f"I'm the NTI assistant, and that's all the name I have! Ask me, for example: {_EXAMPLE['en']}",
            (
                "I'm NTI's assistant, and I answer from NTI's official pages. "
                "Try \u201crecommend a track\u201d."
            ),
        ),
    },
    "bye": {
        "ar": (
            "مع السلامة! لو احتجت أي حاجة عن برامج المعهد أنا موجود.",
            "في رعاية الله! ارجع في أي وقت لو عندك سؤال عن المعهد.",
        ),
        "en": (
            "Goodbye! Come back any time you have a question about NTI.",
            "Take care! I'm here whenever you need information about NTI.",
        ),
    },
    # a message that is chat but none of the kinds above
    "other": {
        "ar": (
            f"مش متأكد إني فهمت قصدك. أنا بجاوب عن برامج المعهد القومي للاتصالات، جرّب مثلًا: {_EXAMPLE['ar']}",
            "ممكن توضّح أكتر؟ اسألني عن برامج المعهد أو قولي «رشحلي تراك».",
        ),
        "en": (
            f"I'm not sure I understood. I answer questions about NTI's programs, for example: {_EXAMPLE['en']}",
            (
                "Could you say a bit more? Ask me about NTI's programs, or say "
                "\u201crecommend a track\u201d."
            ),
        ),
    },
}
# A question that is not about the institute (a recipe, a joke, other websites): said politely, with
# no Contact Us link, because NTI cannot help with it either.
_OFF_TOPIC = {
    "ar": "ده برّه اللي أقدر أساعد فيه، أنا بجاوب بس عن المعهد القومي للاتصالات وبرامجه وتراكاته. "
    "جرّب مثلًا: «إيه شروط هاير ريدي؟»",
    "en": "That's outside what I can help with. I only answer questions about NTI, its programs and "
    "tracks. Try, for example: \u201cWhat are the HireReady conditions?\u201d",
}
# A question about NTI that its pages do not answer: say so, point to the nearest page when there
# is one (a link in the text, never a citation: it states no fact), and to Contact Us.
_NOT_FOUND = {
    "ar": "الموضوع ده مش لاقيه في صفحات المعهد الرسمية.",
    "en": "I couldn't find that on NTI's pages.",
}
_NOT_FOUND_NEAREST = {
    "ar": "أقرب صفحة ممكن تفيدك: {link}",
    "en": "The nearest page that may help: {link}",
}
_NOT_FOUND_CONTACT = {
    "ar": "ولو عايز تسأل المعهد مباشرة، تواصل معاهم من صفحة تواصل معنا: {url}",
    "en": "You can also ask NTI directly through the Contact Us page: {url}",
}
# One line after a partial answer: what the page does not say.
_PARTIAL = {
    "ar": "الصفحة مش بتقول {missing}. للتأكد تواصل مع المعهد: {url}",
    "en": "The page doesn't say {missing}. To check, contact NTI: {url}",
}


_ARABIC = re.compile("[؀-ۿ]")
_CONTACT_TITLE = {"ar": "تواصل معنا — موقع المعهد الرسمي", "en": "NTI Contact Us"}
_PLACE_HUB = {
    "ar": "عنوان مركز إبداع مصر الرقمية (كرياتيفا) في {place}",
    "en": "Address of NTI's Creativa Innovation Hub in {place}",
}
_PLACE_HUB_ARABIC = {"ar": "", "en": " (the official page writes it in Arabic)"}
_PLACE_HQ = {"ar": "عنوان المعهد في {place}", "en": "NTI address in {place}"}
_PHONES = {"ar": "التليفون: {numbers}", "en": "Telephone: {numbers}"}
_FAX = {"ar": "الفاكس: {numbers}", "en": "Fax: {numbers}"}
_PLACE_SOURCE = {
    "ar": "المصدر: [صفحة تواصل معنا]({url})",
    "en": "Source: [NTI Contact Us]({url})",
}
_NO_ADDRESS = {
    "ar": "للمعهد مركز كرياتيفا في {place}، بس عنوانه مش منشور في صفحات المعهد الرسمية.",
    "en": "NTI has a Creativa hub in {place}, but its address is not on NTI's official pages.",
}
_NO_ADDRESS_TRACKS = {"ar": "التراكات المنشورة هناك:", "en": "Tracks listed there:"}
_NO_ADDRESS_CONTACT = {
    "ar": "للعنوان تواصل مع المعهد: {url}",
    "en": "For the address, contact NTI: {url}",
}
_UNKNOWN_PLACE = {
    "ar": "مش لاقي في المصادر الرسمية عنوان للمعهد في المكان ده. الأماكن اللي عنوانها منشور:",
    "en": "I couldn't find an NTI address for that place in the official sources. "
    "These places have a published address:",
}
_UNKNOWN_PLACE_CONTACT = {"ar": "للتواصل مع المعهد: {url}", "en": "Contact NTI: {url}"}
_ASK_GOVERNORATE = {
    "ar": "تقصد أنهي محافظة؟ قولي اسمها وأدّيك عنوان المعهد فيها.",
    "en": "Which governorate do you mean? Tell me its name and I'll give you NTI's address there.",
}


def chat_reply(kind: "ChatKind", lang: Lang, variant: int = 0) -> str:
    """The fixed reply to a chat message of this kind. The greeting, thanks and about replies are
    the agreed texts; the other kinds have two texts, and `variant` (any whole number) picks one."""
    if kind == "greeting":
        return welcome(lang)
    if kind == "about":
        return about(lang)
    if kind == "thanks":
        return thanks(lang)
    return _CHAT[kind][lang][variant % 2]


def off_topic(lang: Lang) -> str:
    """The polite reply to a question that has nothing to do with NTI: what the bot covers, an
    example question, and no Contact Us link."""
    return _OFF_TOPIC[lang]


def not_found(lang: Lang, contact_us_url: str, nearest: Citation | None) -> str:
    """The reply to a question about NTI that the pages do not answer: it says so, links the
    nearest page when there is one, and the Contact Us page."""
    lines = [_NOT_FOUND[lang]]
    if nearest is not None:
        lines.append(_NOT_FOUND_NEAREST[lang].format(link=_link(nearest.title, nearest.url)))
    lines.append(_NOT_FOUND_CONTACT[lang].format(url=contact_us_url))
    return "\n".join(lines)


_WHICH_PROGRAM = {
    "ar": "تقصد أنهي برنامج؟",
    "en": "Which program do you mean?",
}


def which_program(lang: Lang) -> str:
    """The question asked when the message needs a program and names none (fixed text, no model)."""
    return _WHICH_PROGRAM[lang]


_WHAT_ABOUT = {
    "ar": "عايز تعرف إيه عن {name}؟ مثلًا الشروط أو المواعيد أو طريقة التقديم.",
    "en": (
        "What would you like to know about {name}? "
        "For example the conditions, the dates or how to apply."
    ),
}


def what_about(lang: Lang, name: str) -> str:
    """The question for a visitor whose message names a program or track and asks for nothing
    clear about it (a bare name, or a model that asked "which program?" when it was named): what
    they want to know, with three examples. `name` is the catalog name in `lang`."""
    return _WHAT_ABOUT[lang].format(name=name)


def partial_line(lang: Lang, missing: str, contact_us_url: str) -> str:
    """The line after a partial answer: what the page does not say, and where to ask."""
    return _PARTIAL[lang].format(missing=missing, url=contact_us_url)


def about(lang: Lang) -> str:
    """Who the bot is and what it can do: fixed text, no model. Plain "-" lines that read fine as
    text and as Markdown."""
    return _ABOUT[lang]


def welcome(lang: Lang) -> str:
    """The reply to a greeting: a hello and the same list, so the visitor sees what to try."""
    return _WELCOME[lang]


def thanks(lang: Lang) -> str:
    return _THANKS[lang]


def field_labels(lang: Lang, fields: Sequence[str]) -> str:
    return _SEPARATOR[lang].join(_FIELD_LABELS[lang][field] for field in fields)


def ask_first(lang: Lang, required: Sequence[str], optional: Sequence[str]) -> str:
    """The first ask of a recommendation: every missing field as a bullet, the required ones first
    and the optional ones marked as such."""
    return "\n".join(
        [_ASK_FIRST[lang], *[f"- {_QUESTIONS[lang][field]}" for field in [*required, *optional]]]
    )


def ask_again(lang: Lang, required: Sequence[str]) -> str:
    """The second ask: only the required fields still missing."""
    return "\n".join([_ASK_AGAIN[lang], *[f"- {_QUESTIONS[lang][field]}" for field in required]])


def no_match(lang: Lang, contact_us_url: str) -> str:
    return _NO_MATCH[lang].format(url=contact_us_url)


def nothing_open(lang: Lang, contact_us_url: str) -> str:
    return _NOTHING_OPEN[lang].format(url=contact_us_url)


def program_name(lang: Lang, program: Program) -> str:
    return program.name_ar if lang == "ar" else program.name_en


def list_lines(lang: Lang, programs: Sequence[Program]) -> str:
    """One `name — apply link` line per program."""
    return "\n".join(f"{program_name(lang, p)} — {p.apply_url}" for p in programs)


def prepare_text(lang: Lang, program: Program, prep: ApplicationPrep) -> str:
    """Header, checklist bullets, what is still missing, whether it is closed, then the official
    link. It ends by saying the visitor submits the application, never the bot."""
    lines = [_PREPARE_HEADER[lang].format(name=program_name(lang, program))]
    lines += [f"- {item}" for item in prep.checklist]
    fields = [item for item in prep.missing_info if item != CLOSED_MARKER]
    if fields:
        lines.append(_PREPARE_MISSING[lang].format(fields=field_labels(lang, fields)))
    if CLOSED_MARKER in prep.missing_info:
        lines.append(_PREPARE_CLOSED[lang])
    lines.append(_PREPARE_FOOTER[lang].format(apply_url=prep.apply_url))
    return "\n".join(lines)


def _label(text: str) -> str:
    """`text` as the label of a Markdown link. The widget reads a label up to the first "]", so the
    square brackets of a name ("... [ICM]") are written as parentheses."""
    return " ".join(text.replace("[", "(").replace("]", ")").split())


def _link(label: str, url: str) -> str:
    """`[label](url)`: the address stays in the text, inside the link."""
    return f"[{_label(label)}]({url})"


def _track_line(lang: Lang, track: Track) -> str:
    """`- [name](url) — first category`, and for a track the crawl saw as closed, the page's words
    and the day they were seen. Any other registration status is not shown."""
    parts = [_link(track.name, track.url), *track.categories[:1]]
    line = "- " + " — ".join(parts)
    words = (track.registration_text or "").strip().strip("()").strip()
    if track.registration == "closed" and words:
        line += f" — {words}, {_AS_SEEN[lang].format(seen_on=track.seen_on.isoformat())}"
    return line


def track_list(
    lang: Lang,
    groups: Sequence[tuple[Program, Sequence[Track]]],
    *,
    keyword: str | None,
    total: int,
    more_pages: Sequence[tuple[str, str]],
    place: str | None = None,
    unlisted: Sequence[str] = (),
) -> str:
    """The tracks, grouped by program (its name in `lang`). `total` is how many matched; when more
    than the listed ones did, `more_pages` (the program pages, each as `(name, url)`) follow as
    links. A program's name is bold. `place` (a hub's name in
    `lang`) says the tracks are that hub's; `unlisted` are names of its page list that the tracks catalog does not have, listed
    as they are written, with no link."""
    if place is not None and keyword is not None:
        label = _TRACK_LABELS[keyword][lang]
        lines = [_TRACKS_INTRO_PLACE_FOR[lang].format(label=label, place=place)]
    elif place is not None:
        lines = [_TRACKS_INTRO_PLACE[lang].format(place=place)]
    elif keyword is None:
        lines = [_TRACKS_INTRO[lang]]
    else:
        lines = [_TRACKS_INTRO_FOR[lang].format(label=_TRACK_LABELS[keyword][lang])]
    shown = 0
    for program, tracks in groups:
        lines += ["", f"**{program_name(lang, program)}**:"]
        lines += [_track_line(lang, track) for track in tracks]
        shown += len(tracks)
    if unlisted:
        lines += ["", *[f"- {name}" for name in unlisted]]
    if total > shown:
        pages = _SEPARATOR[lang].join(_link(name, url) for name, url in more_pages)
        lines += ["", _TRACKS_MORE[lang].format(total=total, shown=shown, pages=pages)]
    return "\n".join(lines)


def no_tracks(lang: Lang, page_url: str | None, contact_us_url: str) -> str:
    """No track matched: the program page when a program was named, else Contact Us."""
    if page_url is not None:
        return _NO_TRACKS_PAGE[lang].format(url=page_url)
    return _NO_TRACKS_CONTACT[lang].format(url=contact_us_url)


def conditions_line(lang: Lang, program: Program, eligibility: Eligibility) -> str:
    """`program: what its published conditions say about the visitor`, written from the rules'
    output only: the conditions apply, or what the visitor still has to check."""
    name = program_name(lang, program)
    if eligibility.status == "eligible":
        return f"{name}: {_CONDITIONS_MET[lang]}"
    if eligibility.missing:
        labels = _CONDITION_LABELS[lang]
        fields = _SEPARATOR[lang].join(labels.get(field, field) for field in eligibility.missing)
        return f"{name}: {_CONDITIONS_CHECK[lang].format(fields=fields)}"
    return f"{name}: {_CONDITIONS_PAGE[lang]}"


def _spelled(lang: Lang, word: str, spellings: dict[str, str]) -> str:
    """`word` (a normalized, lowercase word) as the track writes it, else the fixed label of a
    keyword ("ai"), else as it is."""
    if word in spellings:
        return spellings[word]
    return _TRACK_LABELS.get(word, {}).get(lang, word)


def fallback_reason(lang: Lang, words: Sequence[str], track: Track | None = None) -> str:
    """The reason of a track the code picked: the words of the visitor it matches, written as the
    track's name and categories write them ("AI", not "ai"), joined with the language's "and"; else
    only that it is one of the program's tracks."""
    if not words:
        return _REASON_PROGRAM[lang]
    spellings: dict[str, str] = {}
    for text in [track.name, *track.categories] if track is not None else []:
        for token in text.split():
            spellings.setdefault(normalize(token), token.strip(".,;:!?()[]{}\"'"))
    spelled = [_spelled(lang, word, spellings) for word in words]
    if len(spelled) == 1:
        joined = spelled[0]
    else:
        joined = _SEPARATOR[lang].join(spelled[:-1]) + _AND[lang] + spelled[-1]
    return _REASON_MATCHES[lang].format(words=joined)


def track_recommendation(
    lang: Lang,
    rows: Sequence[tuple[Track, Program, str]],
    statuses: Sequence[tuple[Program, Eligibility]],
    *,
    incomplete: bool,
) -> str:
    """The recommended tracks as bullets (`[track](link) — program — reason`), the note that the
    details were incomplete when they were, one conditions line per program and each program's
    apply link once. The names, conditions and links are code's; only a reason may be the model's."""
    lines = [_REC_INTRO[lang]]
    for track, program, reason in rows:
        lines.append(
            f"- {_link(track.name, track.url)} — {program_name(lang, program)}"
            f" — {' '.join(reason.split())}"
        )
    if incomplete:
        lines += ["", _REC_INCOMPLETE[lang]]
    seen: dict[str, tuple[Program, Eligibility]] = {}
    for program, eligibility in statuses:
        seen.setdefault(program.id, (program, eligibility))
    lines += ["", _REC_CONDITIONS[lang]]
    lines += [
        f"- {conditions_line(lang, program, eligibility)}" for program, eligibility in seen.values()
    ]
    lines += ["", _REC_APPLY[lang]]
    lines += [
        f"- {program_name(lang, program)}: {program.apply_url}" for program, _ in seen.values()
    ]
    return "\n".join(lines)


def no_track_candidates(lang: Lang) -> str:
    """No open track fits the visitor: one line, before the list of the open programs."""
    return _NO_CANDIDATES[lang]


# --- where is it (quality-15): the replies about a place of the locations catalog ---------------------


def contact_title(lang: Lang) -> str:
    """The title of the Contact Us citation."""
    return _CONTACT_TITLE[lang]


def place_name(lang: Lang, place: Location) -> str:
    """The place's name in `lang`: the first Arabic name for Arabic, else the first other one."""
    arabic = [name for name in place.names if _ARABIC.search(name)]
    other = [name for name in place.names if not _ARABIC.search(name)]
    chosen = (arabic if lang == "ar" else other) or place.names
    return chosen[0]


def place_address(lang: Lang, place: Location, contact_us_url: str) -> str:
    """The address as the Contact Us page writes it, the place's name, the phones and fax of a
    headquarters (when the page gives them), and the page as the source. `place.address` is set."""
    name = place_name(lang, place)
    address = place.address or ""
    if place.kind == "headquarters":
        lines = [f"{_PLACE_HQ[lang].format(place=name)}:", address]
        if place.phones:
            lines.append(_PHONES[lang].format(numbers=" - ".join(place.phones)))
        if place.fax:
            lines.append(_FAX[lang].format(numbers=" - ".join(place.fax)))
    else:
        note = _PLACE_HUB_ARABIC[lang] if _ARABIC.search(address) else ""
        lines = [f"{_PLACE_HUB[lang].format(place=name)}{note}:", address]
    return "\n".join([*lines, "", _PLACE_SOURCE[lang].format(url=contact_us_url)])


def place_without_address(
    lang: Lang,
    place: Location,
    tracks: Sequence[Track],
    unlisted: Sequence[str],
    contact_us_url: str,
) -> str:
    """A hub whose address is not on the official pages: that, its Creativa tracks (each with its
    page when the tracks catalog has it) and the Contact Us link. Nothing is invented."""
    lines = [_NO_ADDRESS[lang].format(place=place_name(lang, place))]
    if tracks or unlisted:
        lines += [_NO_ADDRESS_TRACKS[lang]]
        lines += [_track_line(lang, track) for track in tracks]
        lines += [f"- {name}" for name in unlisted]
    return "\n".join([*lines, "", _NO_ADDRESS_CONTACT[lang].format(url=contact_us_url)])


def places_with_address(lang: Lang, names: Sequence[str], contact_us_url: str) -> str:
    """The places that have a published address, by name only, and the Contact Us link."""
    lines = [_UNKNOWN_PLACE[lang], *[f"- {name}" for name in names]]
    return "\n".join([*lines, "", _UNKNOWN_PLACE_CONTACT[lang].format(url=contact_us_url)])


def ask_governorate(lang: Lang) -> str:
    return _ASK_GOVERNORATE[lang]


# --- complaints (C2) ---------------------------------------------------------------------------

_COMPLAINT_ASK_PROBLEM = {
    "ar": "اوصف المشكلة باختصار / Briefly describe the problem",
    "en": "Briefly describe the problem / اوصف المشكلة باختصار",
}
_COMPLAINT_ASK_PROGRAM = {
    "ar": "تشتكي من انهي برنامج؟ البرامج: {names}",
    "en": "Which program is the complaint about? The programs: {names}",
}
_COMPLAINT_CANCELLED = {
    "ar": "تمام، لغيت الشكوى. لو احتجت حاجة تانية أنا موجود.",
    "en": "Okay, I cancelled the complaint. I'm here if you need anything else.",
}
_COMPLAINT_READY = {
    "ar": "جهزتلك إيميل الشكوى. إنت اللي هتبعته بنفسك، الشات مبيبعتش حاجة. املا بياناتك "
    "(الاسم والرقم القومي والتليفون) في الخانات اللي تحت، وهي بتفضل في متصفحك ومش بتتبعت لحد.",
    "en": "Your complaint email is ready. You send it yourself: this chat sends nothing. Fill in your "
    "details (name, national ID, phone) in the fields below; they stay in your browser and are not "
    "sent to anyone.",
}
_COMPLAINT_NO_ADDRESS = {
    "ar": " مفيش إيميل منشور للبرنامج ده في صفحات المعهد الرسمية، فتقدر تتواصل مع المعهد من هنا: {url}",
    "en": " NTI's official pages give no email address for this program; you can contact NTI here: "
    "{url}",
}
_COMPLAINT_NAMED = {
    "ar": "شكوى بخصوص {name}",
    "en": "Complaint about {name}",
}
_COMPLAINT_GENERIC_SUBJECT = {"ar": "شكوى", "en": "Complaint"}
_COMPLAINT_TEMPLATE = {
    "ar": "السادة {team} المحترمين،\n\nتحية طيبة وبعد،\n\nأتقدم إليكم بالشكوى التالية:\n"
    "{quote}\n\nأرجو التكرم بمراجعة الأمر والرد عليّ في أقرب وقت.\n\nوتفضلوا بقبول فائق الاحترام "
    "والتقدير.",
    "en": "Dear {team},\n\nI am writing to raise the following complaint:\n{quote}\n\nI would be "
    "grateful if you could look into this and reply to me.\n\nKind regards,",
}
_COMPLAINT_TEAM = {
    "ar": ("فريق {name}", "المعهد القومي للاتصالات"),
    "en": ("the {name} team", "the National Telecommunication Institute"),
}
_COMPLAINT_QUOTE = {"ar": "«{problem}»", "en": '"{problem}"'}
MAX_QUOTED_PROBLEM = 700  # characters of the visitor's words the template quotes
# Added by code to every draft, whoever wrote the rest: the visitor fills them in.
_PLACEHOLDERS = (
    "[الاسم / Name]",
    "[الرقم القومي / National ID]",
    "[رقم التليفون / Phone]",
)
_PLACEHOLDER_PROGRAM = "[البرنامج أو التراك / Program or track]"


def complaint_ask_problem(lang: Lang) -> str:
    return _COMPLAINT_ASK_PROBLEM[lang]


def complaint_ask_program(lang: Lang, names: Sequence[str]) -> str:
    return _COMPLAINT_ASK_PROGRAM[lang].format(names=_SEPARATOR[lang].join(names))


_COMPLAINT_SOLUTION_FOLLOWUP = {
    "ar": "لو ده حل مشكلتك فبكده خلصنا. ولو لسه عايز تقدم شكوى قولّي وأجهزلك إيميل الشكوى.",
    "en": "If that settles it, we're done. If you still want to file a complaint, tell me and I'll prepare the email.",
}
_COMPLAINT_SOLVED = {
    "ar": "حلو إن ده ساعدك! لو احتجت حاجة تانية أنا موجود.",
    "en": "Glad that helped! I'm here if you need anything else.",
}


def complaint_solution_followup(lang: Lang) -> str:
    return _COMPLAINT_SOLUTION_FOLLOWUP[lang]


def complaint_solved(lang: Lang) -> str:
    return _COMPLAINT_SOLVED[lang]


def complaint_cancelled(lang: Lang) -> str:
    return _COMPLAINT_CANCELLED[lang]


def complaint_ready(lang: Lang, has_address: bool, contact_us_url: str) -> str:
    """The line above the card: the email is ready, the visitor sends it, personal details go in the
    card's own fields (kept in the browser). Without an address for the program it also says so and links Contact Us."""
    text = _COMPLAINT_READY[lang]
    if not has_address:
        text += _COMPLAINT_NO_ADDRESS[lang].format(url=contact_us_url)
    return text


def complaint_template(lang: Lang, program_name: str | None, problem: str) -> tuple[str, str]:
    """(subject, body) of the fixed email: it quotes the visitor's (scrubbed) words and nothing else.
    Used when the model's draft is missing or fails a check. The placeholders are not in it."""
    quoted = problem if len(problem) <= MAX_QUOTED_PROBLEM else problem[:MAX_QUOTED_PROBLEM] + "…"
    named, unnamed = _COMPLAINT_TEAM[lang]
    team = named.format(name=program_name) if program_name else unnamed
    subject = (
        _COMPLAINT_NAMED[lang].format(name=program_name)
        if program_name
        else _COMPLAINT_GENERIC_SUBJECT[lang]
    )
    body = _COMPLAINT_TEMPLATE[lang].format(
        team=team, quote=_COMPLAINT_QUOTE[lang].format(problem=quoted) if quoted else "—"
    )
    return subject, body


def complaint_placeholders(program_name: str | None) -> str:
    """The block code appends to the email; the program line carries the program's name when known."""
    program = (
        _PLACEHOLDER_PROGRAM if program_name is None else f"{_PLACEHOLDER_PROGRAM}: {program_name}"
    )
    return "\n".join((*_PLACEHOLDERS, program))
