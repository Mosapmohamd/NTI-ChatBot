"""scrub(text): email addresses become [email], Egyptian national IDs [national_id], phone numbers
[phone].

Used before anything a visitor wrote (or the bot answered) is stored: the feedback comment, the
message log and the traces. The model, the graph and the reply still see the text as written; only
what is stored is scrubbed. Everything is found by shape, in Latin, Arabic-Indic (٠-٩) and Persian
(۰-۹) digits.

National IDs are checked first, so one never becomes [phone]: 14 digits whose first is 2 or 3 (the
century digit), written together or in groups separated by spaces or dashes. A 14-digit number that
starts with any other digit is not an ID. Phone numbers:

- Egyptian mobiles (010, 011, 012, 015), with or without +20 / 0020, with spaces, dashes or dots;
- landlines with an area code (a leading 0 and 9 or 10 digits, or the same after +20 / 0020);
- any number that starts with + or 00 and has 7 to 15 digits;
- any other 7 to 15 digits written in groups separated by spaces, dashes or dots, unless they
  read as a date (2026-12-05, 05.12.2026), a year range (2024-2025) or a decimal (3.14159265).

Everything else is left alone: a year, "4 months", "75%", "650 جنيه", a track code such as S015, an
unseparated run of digits that is not shaped like a phone number. The scrub is a best effort for
the text a visitor typed, not a guarantee. It is idempotent: scrubbing scrubbed text changes
nothing.

`scrub_value` scrubs every string inside a dict, list or tuple (keys, numbers, booleans and None
stay); `scrub_trace` does it for a stored trace: the message and the input, output and error of
every span, never its ids, names, status or timings."""

import re
from typing import Any

_DIGIT = "0-9٠-٩۰-۹"  # Latin, Arabic-Indic, Persian
_NOT_BEFORE = rf"(?<![A-Za-z{_DIGIT}])"  # not in the middle of a word or a longer number
_NOT_AFTER = rf"(?![A-Za-z{_DIGIT}])"

_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9-])"
)

# A run of digit groups: an optional +, groups of digits (an area code may sit in parentheses)
# joined by one space, tab, dash or dot.
_GROUP = rf"\(?[{_DIGIT}]+\)?"
_CANDIDATE = re.compile(rf"{_NOT_BEFORE}\+?{_GROUP}(?:[ \t.\-]{_GROUP})*{_NOT_AFTER}")

_TO_ASCII = {
    **{ord("٠") + i: str(i) for i in range(10)},
    **{ord("۰") + i: str(i) for i in range(10)},
}
_NOT_A_PHONE = re.compile(
    r"""^(?:
        \d{4}[-.\ ]\d{1,2}[-.\ ]\d{1,2}      # 2026-12-05
      | \d{1,2}[-.\ ]\d{1,2}[-.\ ]\d{4}      # 05.12.2026
      | \d{4}[-.\ ]\d{4}                     # 2024-2025
      | \d+\.\d+                             # 3.14159265
    )$""",
    re.VERBOSE,
)
_MOBILE = re.compile(r"0?1[0125]\d{8}")
_LANDLINE = re.compile(r"0[2-9]\d{7,8}")
_MIN_DIGITS, _MAX_DIGITS = 7, 15
_NATIONAL_ID = re.compile(r"[23]\d{13}")
_GROUP_RE = re.compile(_GROUP)
_SEPARATOR = re.compile(r"[ \t.\-]")


def _digits(span: str) -> str:
    return re.sub(r"\D", "", span.translate(_TO_ASCII))


def _starts_international(run: str) -> bool:
    """A run that begins with + or 00 is an international phone number, never an ID."""
    return run.lstrip().startswith("+") or _digits(run).startswith("00")


def _is_a_national_id(span: str) -> bool:
    """14 digits that start with 2 or 3, together or in groups; never with a leading +."""
    if span.lstrip().startswith("+") or re.search(r"[.\t]", span):
        return False
    return bool(_NATIONAL_ID.fullmatch(_digits(span)))


def _is_shaped_like_a_phone(span: str) -> bool:
    """An international prefix, an Egyptian mobile or a landline with an area code."""
    digits = _digits(span)
    if not _MIN_DIGITS <= len(digits) <= _MAX_DIGITS:
        return False
    if span.lstrip().startswith("+") or digits.startswith("00"):
        return True
    national = digits[2:] if digits.startswith("20") and len(digits) in (12, 13) else digits
    return bool(_MOBILE.fullmatch(national) or _LANDLINE.fullmatch(digits))


def _is_a_written_in_groups_phone(span: str) -> bool:
    """7 to 15 digits in groups, unless they read as a date, a year range or a decimal."""
    if not _MIN_DIGITS <= len(_digits(span)) <= _MAX_DIGITS or not _SEPARATOR.search(span):
        return False
    return _NOT_A_PHONE.fullmatch(span.translate(_TO_ASCII)) is None


def _scrub_run(run: str) -> str:
    """The national IDs and phone numbers inside one run of digit groups, replaced. Windows of
    groups that are a national ID go first (so one never becomes [phone]), then those shaped like a
    phone number (so "2026-12-05 01001234567" keeps the date), then those written in groups; each
    takes the longest window it can (so "+44 20 7946 0958 2025" keeps the year)."""
    groups = [(m.start(), m.end()) for m in _GROUP_RE.finditer(run)]
    free = [True] * len(groups)
    windows: list[tuple[int, int, str]] = []

    def text(i: int, j: int) -> str:
        return run[0 if i == 0 else groups[i][0] : groups[j - 1][1]]

    checks = [
        (_is_shaped_like_a_phone, "[phone]"),
        (_is_a_written_in_groups_phone, "[phone]"),
    ]
    if not _starts_international(
        run
    ):  # "+44 20 7946 0958 2025" ends in 14 digits that start with 2
        checks.insert(0, (_is_a_national_id, "[national_id]"))
    for check, label in checks:
        i = 0
        while i < len(groups):
            if free[i]:
                for j in range(len(groups), i, -1):
                    if all(free[i:j]) and check(text(i, j)):
                        windows.append((i, j, label))
                        free[i:j] = [False] * (j - i)
                        i = j - 1
                        break
            i += 1
    out, at = [], 0
    for i, j, label in sorted(windows):
        start = 0 if i == 0 else groups[i][0]
        out += [run[at:start], label]
        at = groups[j - 1][1]
    return "".join(out) + run[at:]


def scrub(text: str) -> str:
    """`text` with email addresses replaced by [email], Egyptian national IDs by [national_id] and
    phone numbers by [phone]."""
    return _CANDIDATE.sub(lambda match: _scrub_run(match.group(0)), _EMAIL.sub("[email]", text))


def scrub_value(value: Any) -> Any:
    """`value` with `scrub` applied to every string inside it. Dicts, lists and tuples are copied;
    keys, numbers, booleans and None are left alone."""
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, dict):
        return {key: scrub_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(scrub_value(item) for item in value)
    return value


_SPAN_TEXT = ("input", "output", "error")


def scrub_trace(data: dict) -> dict:
    """A stored trace (the dict of `Trace.to_dict`, or a `traces` row's message and spans) with its
    message and the input, output and error of each span scrubbed. Ids, names, status, timings,
    language and the session hash are not text a visitor wrote and stay as they are."""
    out = dict(data)
    if isinstance(out.get("message"), str):
        out["message"] = scrub(out["message"])
    if isinstance(out.get("spans"), list):
        out["spans"] = [
            {key: scrub_value(item) if key in _SPAN_TEXT else item for key, item in span.items()}
            if isinstance(span, dict)
            else span
            for span in out["spans"]
        ]
    return out
