"""Find and parse calendar dates written in denial letters."""

from __future__ import annotations

import re
from datetime import date, datetime

DATE_PATTERN = (
    r"([A-Z][a-z]+\.? \d{1,2}(?:st|nd|rd|th)?, \d{4}|\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})"
)
_FORMATS = ("%B %d, %Y", "%b %d, %Y", "%m/%d/%Y", "%Y-%m-%d")


def parse_date(raw: str) -> date | None:
    raw = re.sub(r"(\d)(st|nd|rd|th),", r"\1,", raw.replace(".", "").strip())
    if raw.startswith("Sept "):
        raw = "Sep " + raw[5:]
    for fmt in _FORMATS:
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def dates_in(text: str) -> set[date]:
    """Every calendar date written in the text, in any supported format."""
    return {d for m in re.finditer(DATE_PATTERN, text) if (d := parse_date(m.group(1)))}
