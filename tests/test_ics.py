from datetime import UTC, date, datetime

import pytest
from fastapi.testclient import TestClient

from claimback.api import app, get_llm
from claimback.demo import HeuristicClient
from claimback.ics import REMINDER_DAYS, deadline_ics, ics_filename
from claimback.models import Deadline

NOW = datetime(2026, 3, 5, 14, 30, tzinfo=UTC)
APPEAL = Deadline(
    label="Internal appeal deadline",
    due=date(2026, 8, 29),
    days_left=177,
    basis="ERISA claims rule, 29 CFR 2560.503-1(h): 180 days; ask; confirm.",
)


def unfold(ics: str) -> list[str]:
    """Content lines with RFC 5545 folding undone."""
    return ics.replace("\r\n ", "").split("\r\n")[:-1]


def props(ics: str) -> dict[str, str]:
    return dict(line.split(":", 1) for line in unfold(ics))


def test_is_a_valid_all_day_event_with_a_week_reminder():
    ics = deadline_ics(APPEAL, insurer="Northwind Health", claim_number="NWH-1", now=NOW)
    lines = unfold(ics)
    assert lines[0] == "BEGIN:VCALENDAR" and lines[-1] == "END:VCALENDAR"
    for block in ("VCALENDAR", "VEVENT", "VALARM"):
        assert lines.count(f"BEGIN:{block}") == lines.count(f"END:{block}") == 1
    p = props(ics)
    assert p["VERSION"] == "2.0" and p["PRODID"]
    assert p["DTSTART;VALUE=DATE"] == "20260829"
    assert p["DTEND;VALUE=DATE"] == "20260830"
    assert p["DTSTAMP"] == "20260305T143000Z"
    assert p["UID"].endswith("@claimback")
    assert p["TRIGGER"] == f"-P{REMINDER_DAYS}D" == "-P7D"
    assert p["SUMMARY"] == "Internal appeal deadline (Northwind Health)"


def test_uses_crlf_and_folds_lines_at_75_octets():
    long = APPEAL.model_copy(update={"basis": "Plan rule é " * 40})
    ics = deadline_ics(long, now=NOW)
    assert ics.endswith("\r\n")
    assert "\n" not in ics.replace("\r\n", "")
    assert all(len(line.encode("utf-8")) <= 75 for line in ics.split("\r\n"))
    assert "Plan rule é " * 40 in "".join(unfold(ics))  # folding loses nothing


def test_escapes_commas_semicolons_backslashes_and_newlines():
    odd = APPEAL.model_copy(update={"label": "Appeal, level 1; see a\\b"})
    ics = deadline_ics(odd, claim_number="C-9", now=NOW)
    assert props(ics)["SUMMARY"] == "Appeal\\, level 1\\; see a\\\\b"
    # The event's own description (the alarm has one too): basis, claim number and the
    # confirm-with-your-insurer note, as escaped separate lines.
    event = next(line for line in unfold(ics) if line.startswith("DESCRIPTION:"))
    assert "\\, 29 CFR" in event and "\\; ask\\; confirm." in event
    assert "\\nClaim number: C-9\\n" in event


def test_same_deadline_keeps_the_same_uid():
    a = props(deadline_ics(APPEAL, claim_number="X", now=NOW))["UID"]
    b = props(deadline_ics(APPEAL, claim_number="X", now=datetime.now(UTC)))["UID"]
    c = props(deadline_ics(APPEAL, claim_number="Y", now=NOW))["UID"]
    assert a == b != c


def test_a_deadline_without_a_date_is_refused():
    with pytest.raises(ValueError):
        deadline_ics(APPEAL.model_copy(update={"due": None}))


def test_filename_is_safe():
    odd = APPEAL.model_copy(update={"label": 'Appeal "1" / ../etc'})
    assert ics_filename(odd) == "appeal-1-etc-2026-08-29.ics"


@pytest.fixture
def client():
    app.dependency_overrides[get_llm] = HeuristicClient
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_every_dated_deadline_from_an_analysis_downloads_as_ics(client):
    sample = client.get("/api/sample").json()["text"]
    result = client.post("/api/analyze", data={"text": sample}).json()
    dated = [d for d in result["deadlines"] if d["due"]]
    assert dated
    for d in dated:
        r = client.post(
            "/api/calendar",
            json={"deadline": d, "claim_number": result["extraction"]["claim_number"]},
        )
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/calendar")
        assert r.headers["content-disposition"].startswith('attachment; filename="')
        assert props(r.text)["DTSTART;VALUE=DATE"] == d["due"].replace("-", "")


def test_calendar_endpoint_refuses_an_undated_deadline(client):
    d = APPEAL.model_copy(update={"due": None}).model_dump(mode="json")
    assert client.post("/api/calendar", json={"deadline": d}).status_code == 422
