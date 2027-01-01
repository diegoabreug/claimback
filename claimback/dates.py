"""Find and parse calendar dates written in denial letters."""

from __future__ import annotations

import re
from datetime import date, datetime

from .spanish import MONTHS

DATE_PATTERN = (
    r"([A-Z][a-z]+\.? \d{1,2}(?:st|nd|rd|th)?, \d{4}"
    r"|\d{1,2}/\d{1,2}/\d{4}"
    r"|\d{1,2}/\d{1,2}/\d{2}(?!\d)"  # EOB tables: 08/28/26
    r"|\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}-[A-Za-z]{3}-\d{4}"  # claim systems: 22-SEP-2026
    r"|\d{1,2}(?:\.?º)? de [A-Za-z]+(?:,| de| del) \d{4})"  # 9 de marzo de 2026
)
_SPANISH = re.compile(r"(\d{1,2})º? de ([A-Za-z]+)(?:,| de| del) (\d{4})")
_FORMATS = ("%B %d, %Y", "%b %d, %Y", "%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d", "%d-%b-%Y")


def parse_date(raw: str) -> date | None:
    raw = re.sub(r"(\d)(st|nd|rd|th),", r"\1,", raw.replace(".", "").strip())
    if raw.startswith("Sept "):
        raw = "Sep " + raw[5:]
    if m := _SPANISH.fullmatch(raw):
        try:
            return date(int(m[3]), MONTHS[m[2].lower()], int(m[1]))
        except (KeyError, ValueError):  # not a month, or a day it doesn't have
            return None
    for fmt in _FORMATS:
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def dates_in(text: str) -> set[date]:
    """Every calendar date written in the text, in any supported format."""
    return {d for m in re.finditer(DATE_PATTERN, text) if (d := parse_date(m.group(1)))}
