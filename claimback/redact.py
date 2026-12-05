"""Local PHI redaction, applied to text before it leaves the machine.

This is a deliberately conservative, regex-based first pass. It removes identifiers the
model never needs to draft an appeal (SSNs, member IDs, contact details, birth dates,
patient names on labelled lines). Clinical and claim facts are kept because the appeal
depends on them.
"""

from __future__ import annotations

import re
from collections import Counter

_LABEL = r"(?:[ \t]*[:#]?[ \t]*)"

_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL]",
    ),
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}\b"),
        "[PHONE]",
    ),
    (
        "dob",
        re.compile(
            rf"(?im)\b(?:DOB|D\.O\.B\.|Date of Birth|Birth ?date){_LABEL}"
            r"[0-9]{1,2}[/-][0-9]{1,2}[/-][0-9]{2,4}"
        ),
        "Date of Birth: [DOB]",
    ),
    (
        "member_id",
        re.compile(
            r"(?im)\b(Member|Subscriber|Policy|Insured|Patient|Medicaid|Medicare)"
            rf" ?(?:ID|No\.?|Number){_LABEL}[A-Z0-9-]{{5,}}"
        ),
        r"\1 ID: [MEMBER_ID]",
    ),
    (
        # Only "Label: value" lines, so "Member ID: ..." is left to the rule above.
        "name",
        re.compile(
            r"(?im)^([ \t]*(?:Patient Name|Patient|Member|Subscriber|Insured)[ \t]*:[ \t]*)"
            r"(?![ \t]*\[)(.+)$"
        ),
        r"\1[PATIENT_NAME]",
    ),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return redacted text and a count of replacements per identifier type."""
    counts: Counter[str] = Counter()
    for kind, pattern, replacement in _RULES:
        text, n = pattern.subn(replacement, text)
        if n:
            counts[kind] += n
    return text, dict(counts)
