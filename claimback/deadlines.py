"""Deterministic appeal-deadline math.

Deadlines are never left to the model: a wrong date can forfeit a patient's appeal
rights, so they are computed in plain code from the plan type and the denial date.
"""

from __future__ import annotations

from datetime import date, timedelta

from .models import Deadline, DenialExtraction, PlanType

# (days to file the first-level appeal, legal basis)
_FIRST_APPEAL: dict[PlanType, tuple[int, str]] = {
    PlanType.EMPLOYER: (
        180,
        "Job-based plans must allow at least 180 days to file an internal appeal "
        "(29 CFR 2560.503-1(h)(3)(i)).",
    ),
    PlanType.ACA_MARKETPLACE: (
        180,
        "Marketplace and other individual plans must allow at least 180 days to file "
        "an internal appeal (45 CFR 147.136).",
    ),
    PlanType.MEDICARE_ADVANTAGE: (
        65,
        "Medicare Advantage reconsideration requests are due within 65 days of the "
        "denial notice (42 CFR 422.582).",
    ),
    PlanType.MEDICAID: (
        60,
        "Medicaid managed-care appeals are due within 60 days of the adverse benefit "
        "determination notice (42 CFR 438.402(c)(2)(ii)).",
    ),
}

_UNKNOWN_DAYS = 60


def compute_deadlines(extraction: DenialExtraction, today: date | None = None) -> list[Deadline]:
    """Return appeal deadlines, earliest-due first. Undated items sort last."""
    today = today or date.today()
    out: list[Deadline] = []

    def make(label: str, due: date | None, basis: str) -> Deadline:
        return Deadline(
            label=label,
            due=due,
            days_left=(due - today).days if due else None,
            basis=basis,
        )

    if extraction.appeal_deadline_stated:
        out.append(
            make(
                "Deadline stated in your letter",
                extraction.appeal_deadline_stated,
                "Taken from the denial letter itself. When it differs from the legal "
                "minimum, file by the earlier date.",
            )
        )

    if extraction.denial_date:
        if extraction.plan_type in _FIRST_APPEAL:
            days, basis = _FIRST_APPEAL[extraction.plan_type]
        else:
            days = _UNKNOWN_DAYS
            basis = (
                f"Plan type unknown, so ClaimBack assumes the shortest common window "
                f"({_UNKNOWN_DAYS} days). Check your plan documents for the real one."
            )
        out.append(
            make(
                "File your first-level appeal",
                extraction.denial_date + timedelta(days=days),
                basis,
            )
        )
    else:
        out.append(
            make(
                "File your first-level appeal",
                None,
                "No denial date was found, so the deadline can't be computed. Find the "
                "date on the letter or envelope and file as soon as you can.",
            )
        )

    if extraction.is_urgent:
        out.append(
            make(
                "Ask for an expedited (urgent) appeal",
                today,
                "When waiting could seriously jeopardize your health, plans must decide "
                "urgent appeals within 72 hours. You can request external review at the "
                "same time.",
            )
        )

    if extraction.plan_type in (PlanType.EMPLOYER, PlanType.ACA_MARKETPLACE):
        out.append(
            make(
                "Request independent external review (if the appeal is denied)",
                None,
                "Under the federal process you have 4 months after the final internal "
                "denial to request review by an independent reviewer.",
            )
        )

    return sorted(out, key=lambda d: (d.due is None, d.due or date.max))
