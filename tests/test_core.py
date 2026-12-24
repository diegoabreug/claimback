import os
from datetime import date

import pytest

from claimback.config import load_env
from claimback.deadlines import compute_deadlines
from claimback.models import DenialCategory, DenialExtraction, PlanType
from claimback.redact import redact
from claimback.retrieve import Retriever, load_chunks, tokenize


def make(**kw) -> DenialExtraction:
    return DenialExtraction(denial_reason_text="Not medically necessary.", **kw)


# --- redaction ---------------------------------------------------------------


def test_redacts_identifiers_but_keeps_claim_facts():
    text = (
        "Member: Jordan Rivera\n"
        "Member ID: NWH8842210\n"
        "Subscriber ID: EMH-77-120-554\n"
        "Medicaid ID: LCH1029384756\n"
        "Date of Birth: 04/17/1988\n"
        "SSN 123-45-6789, call 1-800-555-0142 or email a.b@example.com\n"
        "Claim Number: NWH-2026-0318842\n"
        "Billed Amount: $2,450.00\n"
    )
    out, counts = redact(text)
    secrets = (
        "Jordan Rivera",
        "NWH8842210",
        "EMH-77-120-554",
        "LCH1029384756",
        "04/17/1988",
        "123-45-6789",
        "555-0142",
        "a.b@example.com",
    )
    for secret in secrets:
        assert secret not in out
    assert "Claim Number: NWH-2026-0318842" in out
    assert "$2,450.00" in out
    assert "Subscriber ID: [MEMBER_ID]" in out
    assert counts["name"] == 1 and counts["member_id"] == 3


def test_redaction_is_idempotent():
    once, _ = redact("Patient: Chris Walker\nMember ID: BCH-4410-9921")
    twice, counts = redact(once)
    assert once == twice
    assert counts == {}


# --- deadlines ---------------------------------------------------------------


def test_employer_plan_gets_180_days_and_external_review():
    ex = make(plan_type=PlanType.EMPLOYER, denial_date=date(2026, 3, 2))
    deadlines = compute_deadlines(ex, today=date(2026, 3, 10))
    first = deadlines[0]
    assert first.due == date(2026, 8, 29)
    assert first.days_left == 172
    assert any("external review" in d.label.lower() for d in deadlines)


def test_medicare_advantage_gets_65_days():
    ex = make(plan_type=PlanType.MEDICARE_ADVANTAGE, denial_date=date(2026, 10, 14))
    assert compute_deadlines(ex, today=date(2026, 10, 14))[0].due == date(2026, 12, 18)


def test_medicaid_gets_60_days():
    ex = make(plan_type=PlanType.MEDICAID, denial_date=date(2026, 11, 3))
    assert compute_deadlines(ex, today=date(2026, 11, 3))[0].due == date(2027, 1, 2)


def test_stated_deadline_wins_when_earlier():
    ex = make(
        plan_type=PlanType.EMPLOYER,
        denial_date=date(2026, 6, 5),
        appeal_deadline_stated=date(2026, 11, 1),
    )
    first = compute_deadlines(ex, today=date(2026, 6, 10))[0]
    assert first.label == "Deadline stated in your letter"


def test_urgent_case_is_due_today_and_unknown_date_sorts_last():
    ex = make(plan_type=PlanType.UNKNOWN, is_urgent=True)
    deadlines = compute_deadlines(ex, today=date(2026, 1, 1))
    assert deadlines[0].label.startswith("Ask for an expedited")
    assert deadlines[0].days_left == 0
    assert deadlines[-1].due is None
    assert deadlines[-1].time_left == ""


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (date(2026, 8, 27), "2 days left"),
        (date(2026, 8, 28), "1 day left"),
        (date(2026, 8, 29), "due today"),
        (date(2026, 8, 30), "passed"),
    ],
)
def test_time_left_reads_naturally_around_the_due_date(today, expected):
    ex = make(plan_type=PlanType.EMPLOYER, denial_date=date(2026, 3, 2))
    first = compute_deadlines(ex, today=today)[0]
    assert first.due == date(2026, 8, 29)
    assert first.time_left == expected


# --- retrieval ---------------------------------------------------------------


def test_knowledge_base_loads_and_chunks_by_heading():
    chunks = load_chunks()
    assert len(chunks) >= 30
    assert all(c.heading and c.text for c in chunks)


def test_tokenize_keeps_codes_and_drops_stopwords():
    assert tokenize("The CO-50 denial is for an MRI") == ["co-50", "denial", "mri"]


def test_retrieval_finds_relevant_guidance():
    r = Retriever()
    top = r.search("out-of-network emergency surprise bill", k=3)
    assert any("No Surprises" in p.heading or "Emergency" in p.heading for p in top)
    assert [p.id for p in top] == ["S1", "S2", "S3"]


def test_for_denial_routes_by_plan_and_category():
    r = Retriever()
    ex = make(
        plan_type=PlanType.MEDICARE_ADVANTAGE,
        denial_category=DenialCategory.PRIOR_AUTHORIZATION,
        denial_reason_code="CO-197",
        is_urgent=True,
    )
    headings = [p.heading for p in r.for_denial(ex)]
    assert "Medicare Advantage reconsideration" in headings
    assert "Prior authorization denials" in headings


# --- .env loading ------------------------------------------------------------


def test_load_env_sets_missing_vars_only(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\nCB_NEW='abc'\nexport CB_EXPORTED=1\nCB_EMPTY=\nCB_SET=from-file\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CB_SET", "from-shell")
    for name in ("CB_NEW", "CB_EXPORTED", "CB_EMPTY"):
        monkeypatch.delenv(name, raising=False)

    loaded = load_env(env)

    assert sorted(loaded) == ["CB_EXPORTED", "CB_NEW"]
    assert os.environ["CB_NEW"] == "abc"
    assert os.environ["CB_SET"] == "from-shell"
    assert "CB_EMPTY" not in os.environ
    for name in loaded:
        monkeypatch.delenv(name)


def test_load_env_missing_file_is_a_no_op(tmp_path):
    assert load_env(tmp_path / "nope.env") == []
