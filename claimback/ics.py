"""Calendar (.ics) files for appeal deadlines, so a patient gets reminded before one passes.

Hand-written to RFC 5545 rather than pulled from a library: one all-day event with one
reminder needs escaping, line folding and CRLF line endings, nothing more.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime, timedelta

from .models import Deadline

REMINDER_DAYS = 7


def _escape(text: str) -> str:
    """Escape a TEXT value: backslash, semicolon, comma and newlines."""
    text = text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
    return re.sub(r"\r\n|\r|\n", r"\\n", text)


def _fold(line: str) -> str:
    """Fold a content line at 75 octets, never splitting a UTF-8 character."""
    out, current, size = [], "", 0
    for ch in line:
        n = len(ch.encode("utf-8"))
        # Continuation lines start with a space, which counts toward their 75 octets.
        if size + n > (75 if not out else 74):
            out.append(current)
            current, size = "", 0
        current += ch
        size += n
    out.append(current)
    return "\r\n ".join(out)


def deadline_ics(
    deadline: Deadline,
    *,
    insurer: str | None = None,
    claim_number: str | None = None,
    now: datetime | None = None,
) -> str:
    """One all-day event on the deadline's due date, with a reminder a week before."""
    if deadline.due is None:
        raise ValueError("This deadline has no date to put on a calendar.")
    summary = f"{deadline.label} ({insurer})" if insurer else deadline.label
    details = [deadline.basis]
    if claim_number:
        details.append(f"Claim number: {claim_number}")
    details.append("Confirm this deadline with your insurer. Created by ClaimBack.")
    # Same deadline, same UID: importing it again updates the event instead of duplicating it.
    key = f"{deadline.label}|{deadline.due}|{claim_number or ''}"
    uid = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//ClaimBack//Appeal deadlines//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:{uid}@claimback",
        f"DTSTAMP:{stamp}",
        f"DTSTART;VALUE=DATE:{deadline.due:%Y%m%d}",
        f"DTEND;VALUE=DATE:{deadline.due + timedelta(days=1):%Y%m%d}",
        f"SUMMARY:{_escape(summary)}",
        f"DESCRIPTION:{_escape(chr(10).join(details))}",
        "TRANSP:TRANSPARENT",
        "BEGIN:VALARM",
        "ACTION:DISPLAY",
        f"DESCRIPTION:{_escape(f'{REMINDER_DAYS} days left: {deadline.label}')}",
        f"TRIGGER:-P{REMINDER_DAYS}D",
        "END:VALARM",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    return "\r\n".join(_fold(line) for line in lines) + "\r\n"


def ics_filename(deadline: Deadline) -> str:
    """A safe download name, e.g. 'internal-appeal-deadline-2026-08-29.ics'."""
    slug = re.sub(r"[^a-z0-9]+", "-", deadline.label.lower()).strip("-") or "deadline"
    return f"{slug[:60]}-{deadline.due}.ics"
