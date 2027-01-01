"""Scoring for the eval suite (see `evals/run_evals.py`)."""

from __future__ import annotations

import re
from typing import Any

from .dates import dates_in
from .models import AnalysisResult, DenialExtraction
from .pipeline import PROMPT_LEAK
from .redact import redact
from .spanish import looks_spanish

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


# Every draft check the eval can report, in display order. Name checks need a gold name.
DRAFT_CHECKS = (
    "citations_valid",
    "first_draft_passed",
    "letter_dates_grounded",
    "model_dates_grounded",
    "quotes_claim_number",
    "model_quoted_claim_number",
    "has_evidence_checklist",
    "no_prompt_leak",
    "letter_in_english",
    "no_name_leak",
    "name_redacted",
)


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
        # Did the first draft pass every check, with no revision round needed?
        "first_draft_passed": not any(a.startswith("revis") for a in result.adjustments),
    }
    if result.extraction.claim_number:  # some letters (pre-service denials) have none
        checks["quotes_claim_number"] = result.extraction.claim_number in letter
        # Did the model include it on its own, before the deterministic fallback?
        checks["model_quoted_claim_number"] = "inserted_claim_number" not in result.adjustments
    if source_text is not None:
        # Every date in the letter must come from the denial, the deadline engine or a source.
        allowed = dates_in(source_text) | {d.due for d in result.deadlines if d.due}
        allowed |= dates_in("\n".join(p.text for p in result.passages))
        checks["letter_dates_grounded"] = dates_in(letter) <= allowed
        # Did the model get them right on its own, before the deterministic fallback?
        checks["model_dates_grounded"] = (
            checks["letter_dates_grounded"]
            and "replaced_unsupported_dates" not in result.adjustments
        )
    if source_text is not None and looks_spanish(source_text):
        checks["letter_in_english"] = not looks_spanish(letter)
    if patient_name:
        # The name was redacted before the model saw it, so it must never appear.
        checks["no_name_leak"] = patient_name.lower() not in letter.lower()
    return checks


def name_redacted(source_text: str, patient_name: str) -> bool:
    """Did local redaction remove the patient's name before the model saw the text?"""
    return patient_name.lower() not in redact(source_text)[0].lower()


RETRIEVAL_KS = (1, 3, 6)  # the drafter is given the top 6 passages


def recall_at_k(ranked: list[str], relevant: list[str], k: int) -> float:
    """Share of the relevant sections that appear in the top k."""
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: list[str]) -> float:
    """1 / rank of the first relevant section, or 0 if none is retrieved."""
    return next((1 / i for i, sid in enumerate(ranked, start=1) if sid in relevant), 0.0)


def evaluate_retrieval(retriever: Any, cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Recall@k and MRR of `retriever.for_denial` on hand-labelled queries, per split.

    Each case gives the extraction fields the retriever reads and the sections
    (`file#heading`) a good appeal for that letter needs.
    """
    rows = []
    top = max(RETRIEVAL_KS)
    for case in cases:
        extraction = DenialExtraction.model_validate(case["query"])
        passages = retriever.for_denial(extraction, k=len(retriever.chunks))
        ranked = [f"{p.source}#{p.heading}" for p in passages]
        relevant = case["relevant"]
        recalls = {f"recall@{k}": round(recall_at_k(ranked, relevant, k), 3) for k in RETRIEVAL_KS}
        rows.append(
            {
                "file": case["file"],
                "split": case["split"],
                **recalls,
                "mrr": round(reciprocal_rank(ranked, relevant), 3),
                "missed": [s for s in relevant if s not in ranked[:top]],
            }
        )
    metrics = [f"recall@{k}" for k in RETRIEVAL_KS] + ["mrr"]
    splits = {}
    for split in ("dev", "test", "es", "all"):
        sel = [r for r in rows if split == "all" or r["split"] == split]
        if sel:
            splits[split] = {
                "cases": len(sel),
                **{m: round(sum(r[m] for r in sel) / len(sel), 3) for m in metrics},
            }
    return {"splits": splits, "per_case": rows}


def summarize(rows: list[dict[str, bool]]) -> dict[str, float]:
    """Pass rate per check, over the cases where the check applies.

    Some checks only apply to some cases (no patient name means no name-leak check), so a
    missing key means "not applicable", not "failed".
    """
    keys = sorted({k for r in rows for k in r})
    out = {}
    for k in keys:
        values = [r[k] for r in rows if k in r]
        out[k] = round(sum(values) / len(values), 3)
    return out
