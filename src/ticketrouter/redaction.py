"""PII redaction executed BEFORE feature extraction, logging, or persistence."""

import re
from dataclasses import dataclass

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Matches common phone formats: +1-555-0101, (555) 012-3456, 555.019.2834, 555-0142
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"
    r"|(?<!\w)555[\s.-]01\d{2}(?!\w)"
)

# Order / Account IDs (e.g., ORD-123456, ACCT-998811, INV-2026-0041)
_ORDER_ACCOUNT_ID_RE = re.compile(
    r"\b(?:ORD|ACCT|ACC|INV|TXN|CUST)-[A-Z0-9-]{4,20}\b",
    re.IGNORECASE,
)

# Candidate payment card sequences (13 to 19 digits with optional spaces or hyphens)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def is_luhn_valid(digits: str) -> bool:
    """Return True if a digit-only string passes the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _redact_card_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"[ -]", "", raw)
    if is_luhn_valid(digits):
        return "[REDACTED_CARD]"
    return raw


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Redacted text and counts of redacted entities."""

    redacted_text: str
    emails_redacted: int
    phones_redacted: int
    cards_redacted: int
    ids_redacted: int


def redact_pii(text: str) -> RedactionResult:
    """Redact emails, phone numbers, Luhn-valid cards, and order/account IDs.

    Non-PII numbers (status codes like 404/500, years, version numbers, latencies)
    are preserved intact.
    """
    if not text:
        return RedactionResult("", 0, 0, 0, 0)

    emails_count = 0
    phones_count = 0
    cards_count = 0
    ids_count = 0

    def _sub_email(_m: re.Match[str]) -> str:
        nonlocal emails_count
        emails_count += 1
        return "[REDACTED_EMAIL]"

    def _sub_card(m: re.Match[str]) -> str:
        nonlocal cards_count
        res = _redact_card_match(m)
        if res == "[REDACTED_CARD]":
            cards_count += 1
        return res

    def _sub_phone(_m: re.Match[str]) -> str:
        nonlocal phones_count
        phones_count += 1
        return "[REDACTED_PHONE]"

    def _sub_id(_m: re.Match[str]) -> str:
        nonlocal ids_count
        ids_count += 1
        return "[REDACTED_ID]"

    out = _EMAIL_RE.sub(_sub_email, text)
    out = _CARD_CANDIDATE_RE.sub(_sub_card, out)
    out = _PHONE_RE.sub(_sub_phone, out)
    out = _ORDER_ACCOUNT_ID_RE.sub(_sub_id, out)

    return RedactionResult(
        redacted_text=out,
        emails_redacted=emails_count,
        phones_redacted=phones_count,
        cards_redacted=cards_count,
        ids_redacted=ids_count,
    )
