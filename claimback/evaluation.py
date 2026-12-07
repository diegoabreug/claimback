"""Scoring for the eval suite (see `evals/run_evals.py`)."""

from __future__ import annotations

import re
from typing import Any

from .dates import dates_in
from .models import AnalysisResult, DenialExtraction
from .pipeline import PROMPT_LEAK

FIELDS = [
    "insurer",
    "plan_type",
    "denial_category",
    "claim_number",
    "denial_reason_code",
    "denial_date",
    "service_date",
    "billed_amount",
    "appeal_deadline_stated",
    "is_urgent",
]


def _norm(value: Any) -> str | None:
    if value is None:
        return None
    return re.sub(r"[\s-]", "", str(value)).upper()


def score_extraction(pred: DenialExtraction, gold: dict[str, Any]) -> dict[str, bool]:
    """Return pass/fail per field. Missing gold keys are treated as `None`."""
    out: dict[str, bool] = {}
    for field in FIELDS:
        expected = gold.get(field)
        if field == "insurer":
            out[field] = bool(expected) and expected.lower() in (pred.insurer or "").lower()
        elif field == "billed_amount":
            got = pred.billed_amount
            out[field] = (
                got is None if expected is None else got is not None and abs(got - expected) < 0.01
            )
        elif field in ("plan_type", "denial_category"):
            out[field] = getattr(pred, field).value == expected
        elif field == "is_urgent":
            out[field] = pred.is_urgent == bool(expected)
        elif field in ("claim_number", "denial_reason_code"):
            out[field] = _norm(getattr(pred, field)) == _norm(expected)
        else:  # dates
            got = getattr(pred, field)
            out[field] = (got.isoformat() if got else None) == expected
    return out


def score_draft(
    result: AnalysisResult,
    patient_name: str | None = None,
    source_text: str | None = None,
) -> dict[str, bool]:
    letter = result.draft.letter
    checks = {
        "no_prompt_leak": not PROMPT_LEAK.search(letter),
        "citations_valid": result.citation_check.ok,
        "has_evidence_checklist": bool(result.draft.evidence_checklist),
        "quotes_claim_number": bool(result.extraction.claim_number)
        and result.extraction.claim_number in letter,
        # Did the model include it on its own, before the deterministic fallback?
        "model_quoted_claim_number": "inserted_claim_number" not in result.adjustments,
        # Did the first draft pass every check, with no revision round needed?
        "first_draft_passed": not any(a.startswith("revis") for a in result.adjustments),
    }
    if source_text is not None:
        # Every date in the letter must come from the denial or the deadline engine.
        allowed = dates_in(source_text) | {d.due for d in result.deadlines if d.due}
        checks["letter_dates_grounded"] = dates_in(letter) <= allowed
    if patient_name:
        # The name was redacted before the model saw it, so it must never appear.
        checks["no_name_leak"] = patient_name.lower() not in letter.lower()
    return checks


def summarize(rows: list[dict[str, bool]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({k for r in rows for k in r})
    return {k: round(sum(r.get(k, False) for r in rows) / len(rows), 3) for k in keys}
