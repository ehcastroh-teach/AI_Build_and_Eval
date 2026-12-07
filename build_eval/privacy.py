"""Find private data in text before it leaves your computer.

WHY: Google may use free-tier prompts to improve its products. So before ANY request goes to a model, the
course scans it for things that must never be sent: an API key, a real email address, a real phone number, a
social security number, a payment card number. `privacy_guard` (in build_eval/hooks/guards.py) calls this
module on every model call, in replay mode and in live mode, and there is no setting to turn it off.

It blocks; it never "cleans" the text. If it rewrote the request, the request hash would change and the
recording would no longer match. A block is a loud, honest "stop, look at what you are about to send".

What it looks for:
  key       a Google API key shape (AIza followed by 30 or more characters), or an assignment of a real-looking
            value to GEMINI_API_KEY or GOOGLE_API_KEY. The same patterns scripts/check_portability.py uses to
            keep keys out of the repo come from this file (tests/test_privacy.py asserts they are equal).
  email     name@domain, unless the domain is example.com, example.org or example.net, or the address is one of
            the invented course fixtures.
  phone     a US-style number with separators, like 515-555-0142, unless it is in the 555-01xx block that phone
            companies reserve for fiction, or it is one of the invented course fixtures. A bare run of ten
            digits is NOT treated as a phone: a parcel id in the Ames file looks the same.
  ssn       three digits, two digits, four digits, joined by hyphens.
  card      13 to 19 digits (spaces or hyphens allowed in groups) that pass the Luhn check, the checksum every
            card number satisfies, and that start like a real card (3, 4, 5 or 6, or 22 to 27).

Findings never contain the secret itself. The `preview` is masked so a log line or a notebook cell is safe to
share.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# ---- the key patterns: ONE place. scripts/check_portability.py keeps its own copy (it must run with no
# package installed) and tests/test_privacy.py fails if the two ever differ. ----
KEY_LITERAL_PATTERN = r"AIza[0-9A-Za-z_\-]{30,}"
KEY_ASSIGN_PATTERN = r"""\b(GEMINI_API_KEY|GOOGLE_API_KEY)\b["']?\]?\s*[:=]\s*["']?([^\s"'`]+)"""
KEY_PLACEHOLDER_PATTERN = r"your|key|xxx|placeholder|example|redacted|\.\.\.|changeme|todo"
KEY_VALUE_PATTERN = r"[A-Za-z0-9_\-]{16,}"
KEY_PATTERNS = {
    "key_literal": KEY_LITERAL_PATTERN,
    "key_assign": KEY_ASSIGN_PATTERN,
    "key_placeholder": KEY_PLACEHOLDER_PATTERN,
    "key_value": KEY_VALUE_PATTERN,
}

KEY_LITERAL = re.compile(KEY_LITERAL_PATTERN)
KEY_ASSIGN = re.compile(KEY_ASSIGN_PATTERN)
KEY_PLACEHOLDER = re.compile(KEY_PLACEHOLDER_PATTERN, re.I)
KEY_VALUE = re.compile(KEY_VALUE_PATTERN)

# ---- the fiction allowlist: invented contacts from the GodZillow and Corkscrew fixtures ----
ALLOWED_EMAIL_DOMAINS = ("example.com", "example.org", "example.net")
ALLOWED_CONTACTS = frozenset({"jordan.b@example.com", "515-555-0142"})
FICTION_PHONE = re.compile(r"555[\s.-]01\d\d$")

EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
PHONE = re.compile(r"(?<![\d-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\d-])")
SSN = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
CARD = re.compile(r"(?<![\d-])(?:\d{13,19}|\d{4}(?P<sep>[ -])\d{4}(?:(?P=sep)\d{4}){1,3}(?:(?P=sep)\d{1,3})?)(?![\d-])")


LABELS = {
    "key": "a Google API key",
    "email": "an email address",
    "phone": "a phone number",
    "ssn": "a social security number shape",
    "card": "a payment card number",
}


@dataclass(frozen=True)
class Finding:
    """One thing the scan did not like. `preview` is masked and never holds a key, SSN or card number."""

    kind: str
    preview: str = ""

    def __str__(self) -> str:
        label = LABELS.get(self.kind, self.kind)
        return f"{label} ({self.preview})" if self.preview else label


def luhn_ok(digits: str) -> bool:
    """The Luhn checksum: double every second digit from the right; the sum must end in 0.

    Every real card number passes it. It catches typos, and here it keeps us from blocking random long numbers.
    """
    if not digits.isdigit():
        return False
    total = 0
    for index, ch in enumerate(reversed(digits)):
        d = int(ch)
        if index % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _mask_email(address: str) -> str:
    local, _, domain = address.partition("@")
    return f"{local[:1]}***@{domain}"


def _allowed_email(address: str) -> bool:
    if address.lower() in ALLOWED_CONTACTS:
        return True
    domain = address.rsplit("@", 1)[-1].lower()
    return any(domain == d or domain.endswith("." + d) for d in ALLOWED_EMAIL_DOMAINS)


def _allowed_phone(number: str) -> bool:
    core = re.sub(r"^\+?1[\s.-]?", "", number.strip())
    core = re.sub(r"[()]", "", core).strip()
    normal = re.sub(r"[\s.]", "-", core)
    if normal in ALLOWED_CONTACTS:
        return True
    return FICTION_PHONE.search(normal) is not None


def _looks_like_card(digits: str) -> bool:
    if not 13 <= len(digits) <= 19:
        return False
    if not (digits[0] in "3456" or "22" <= digits[:2] <= "27"):
        return False
    return luhn_ok(digits)


def find_keys(text: str) -> list[Finding]:
    """Key literals and real-looking GEMINI_API_KEY or GOOGLE_API_KEY assignments. Nothing of the key is kept."""
    found: list[Finding] = []
    if KEY_LITERAL.search(text):
        found.append(Finding("key"))
    for match in KEY_ASSIGN.finditer(text):
        value = match.group(2)
        if KEY_VALUE.fullmatch(value) is not None and KEY_PLACEHOLDER.search(value) is None:
            found.append(Finding("key"))
    return found


def scan_text(text: str) -> list[Finding]:
    """Everything in one string that should not be sent. An empty list means nothing was found."""
    if not isinstance(text, str) or not text:
        return []
    found = find_keys(text)
    for match in EMAIL.finditer(text):
        if not _allowed_email(match.group(0)):
            found.append(Finding("email", _mask_email(match.group(0))))
    for match in PHONE.finditer(text):
        if not _allowed_phone(match.group(0)):
            digits = re.sub(r"\D", "", match.group(0))
            found.append(Finding("phone", f"ends in {digits[-2:]}"))
    if SSN.search(text):
        found.append(Finding("ssn"))
    for match in CARD.finditer(text):
        if _looks_like_card(re.sub(r"\D", "", match.group(0))):
            found.append(Finding("card"))
    return found


def _leaf_strings(node: object):
    """Every string value inside nested dicts and lists (and long whole numbers, written as text)."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, bool):
        return
    elif isinstance(node, int):
        if abs(node) >= 10 ** 12:
            yield str(abs(node))
    elif isinstance(node, dict):
        for value in node.values():
            yield from _leaf_strings(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _leaf_strings(value)


def scan_request(request: dict) -> list[Finding]:
    """Scan a whole model request: system prompt, history (text, tool arguments, tool results) and tool declarations."""
    found: list[Finding] = []
    for leaf in _leaf_strings({k: request.get(k) for k in ("system", "history", "tools")}):
        found.extend(scan_text(leaf))
    return found


def describe(findings: list[Finding]) -> str:
    """One plain sentence for a block reason: what was found, never the secret itself."""
    kinds: list[str] = []
    for finding in findings:
        text = str(finding)
        if text not in kinds:
            kinds.append(text)
    shown = "; ".join(kinds[:4])
    more = f" (and {len(kinds) - 4} more kinds)" if len(kinds) > 4 else ""
    return (f"the request contains {shown}{more}. Remove it before sending: free-tier prompts may be used by "
            "Google, so this course never sends private data")
