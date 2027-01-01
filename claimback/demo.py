"""Offline `LLMClient` built from rules and templates.

It lets anyone run the full app with no API key (`CLAIMBACK_DEMO=1`) and gives the test
suite a deterministic stand-in for the model. It is intentionally simple: the Claude
client is the real product, and the eval suite measures how much better it does.
"""

from __future__ import annotations

import re
from datetime import date

from .dates import DATE_PATTERN, parse_date
from .models import (
    AppealDraft,
    Deadline,
    DenialCategory,
    DenialExtraction,
    EvidenceItem,
    Passage,
    PlanType,
)
from .streaming import OnLetter

_PLAN_RULES: list[tuple[PlanType, tuple[str, ...]]] = [
    (PlanType.MEDICARE_ADVANTAGE, ("medicare advantage", "reconsideration")),
    (PlanType.MEDICAID, ("medicaid", "fair hearing")),
    (
        PlanType.ACA_MARKETPLACE,
        ("marketplace", "healthcare.gov", "individual plan", "mercado de seguros"),
    ),
    (
        PlanType.EMPLOYER,
        ("erisa", "employer", "summary plan description", "group plan", "empleador"),
    ),
]

_CATEGORY_RULES: list[tuple[DenialCategory, tuple[str, ...]]] = [
    (
        DenialCategory.PRIOR_AUTHORIZATION,
        ("authorization", "precertification", "co-197", "autorización previa"),
    ),
    (DenialCategory.EXPERIMENTAL, ("experimental", "investigational")),
    (
        DenialCategory.MEDICAL_NECESSITY,
        ("medically necessary", "medical necessity", "co-50", "médicamente necesari"),
    ),
    (
        DenialCategory.OUT_OF_NETWORK,
        ("out-of-network", "out of network", "non-participating", "fuera de la red"),
    ),
    (DenialCategory.TIMELY_FILING, ("timely filing", "time limit for filing", "co-29")),
    (DenialCategory.CODING_ERROR, ("modifier", "inconsistent with", "billing error", "co-16")),
    (
        DenialCategory.NOT_COVERED,
        ("not a covered", "excluded", "exclusion", "non-covered", "no está cubiert"),
    ),
]


def _labelled_date(text: str, *labels: str) -> date | None:
    for label in labels:
        m = re.search(rf"(?i){label}[^\n:]*:?\s*{DATE_PATTERN}", text)
        if m:
            return parse_date(m.group(1))
    return None


class HeuristicClient:
    """Rule-based stand-in for `ClaudeClient`."""

    def extract(
        self,
        *,
        text: str | None = None,
        document: bytes | None = None,
        media_type: str | None = None,
    ) -> DenialExtraction:
        if not text:
            raise ValueError(
                "No text could be read from this file (a scan or photo?). Paste the text, "
                "install OCR, or set ANTHROPIC_API_KEY to send the file to Claude."
            )
        low = text.lower()

        plan = next((p for p, kws in _PLAN_RULES if any(k in low for k in kws)), PlanType.UNKNOWN)
        category = next(
            (c for c, kws in _CATEGORY_RULES if any(k in low for k in kws)), DenialCategory.OTHER
        )
        claim = re.search(
            r"(?i)claim (?:number|no\.?|#|id)\s*[:#]?\s*([A-Z0-9-]{5,})", text
        ) or re.search(r"(?i)reclamaci[óo]n(?: n\.?º)?\s*:\s*([A-Z0-9-]{5,})", text)
        code = re.search(r"\b(CO|PR|OA)[- ]?(\d{1,3})\b", text)
        amount = re.search(
            r"(?i)(?:billed|charge[sd]?|amount|monto|cargo)[^\n$]*\$\s?([\d,]+(?:\.\d{2})?)", text
        )
        reason = re.search(
            r"(?im)^\s*(?:reason(?: for denial)?|denial reason|motivo de la denegación)"
            r"\s*:\s*(.+)$",
            text,
        )
        service = re.search(
            r"(?im)^\s*(?:service|procedure|item|servicio)"
            r"(?: requested| denied| solicitado)?\s*:\s*(.+)$",
            text,
        )
        insurer = next(
            (
                line.strip()
                for line in text.splitlines()[:6]
                if re.search(r"(?i)health|insurance|care|plan|blue|mutual|salud", line)
            ),
            None,
        )

        return DenialExtraction(
            insurer=insurer,
            plan_type=plan,
            claim_number=claim.group(1) if claim else None,
            service_description=service.group(1).strip() if service else None,
            service_date=_labelled_date(
                text, "date of service", "service date", "fecha del servicio"
            ),
            denial_date=_labelled_date(
                text, "date of notice", "notice date", "date:", "fecha del aviso"
            ),
            billed_amount=float(amount.group(1).replace(",", "")) if amount else None,
            denial_reason_code=f"{code.group(1)}-{code.group(2)}" if code else None,
            denial_category=category,
            denial_reason_text=reason.group(1).strip() if reason else "Reason not stated.",
            appeal_deadline_stated=_labelled_date(
                text, "appeal by", "must be received by", "a más tardar el"
            ),
            is_urgent=any(
                k in low for k in ("inpatient", "ongoing treatment", "urgent", "ingresado")
            ),
        )

    def draft(
        self,
        *,
        extraction: DenialExtraction,
        passages: list[Passage],
        deadlines: list[Deadline],
        patient_notes: str | None = None,
        feedback: str | None = None,
        on_letter: OnLetter | None = None,
    ) -> AppealDraft:
        cite = [p.id for p in passages[:3]]
        refs = " ".join(f"[{c}]" for c in cite)
        service = extraction.service_description or "[SERVICE DENIED]"
        claim = extraction.claim_number or "[CLAIM NUMBER]"
        urgent = (
            "Because this concerns ongoing care, I request an expedited appeal. "
            if extraction.is_urgent
            else ""
        )
        criteria_cite = f" [{cite[0]}]" if cite else ""
        letter = (
            f"[TODAY'S DATE]\n\n{extraction.insurer or '[INSURER NAME]'}\n"
            "Attn: Appeals Department\n\n"
            f"Re: Appeal of denied claim {claim}\nMember: [YOUR FULL NAME], ID [MEMBER ID]\n\n"
            f"To whom it may concern,\n\n{urgent}I am writing to appeal your decision to deny "
            f'coverage for {service}. Your notice states: "{extraction.denial_reason_text}"\n\n'
            f"I disagree with this decision and ask for a full and fair review {refs}. "
            "Please send me, free of charge, a copy of my claim file and the clinical criteria "
            f"used to make this decision{criteria_cite}. I am enclosing a letter from my "
            "treating physician and the relevant medical records.\n\n"
            "[ADD WHY THE CARE WAS NEEDED AND WHAT WAS TRIED BEFORE]\n\n"
            "Sincerely,\n[YOUR FULL NAME]\n[PHONE] | [EMAIL]"
        )
        if on_letter is not None:
            on_letter(letter)  # a template is ready at once, so there is nothing to stream
        first_due = next((d.due for d in deadlines if d.due and (d.days_left or 0) >= 0), None)
        return AppealDraft(
            letter=letter,
            cited_ids=cite,
            evidence_checklist=[
                EvidenceItem(
                    item="Letter of medical necessity",
                    why="Directly rebuts the insurer's stated reason with clinical judgment.",
                    who_provides="Treating physician",
                ),
                EvidenceItem(
                    item="Copy of the claim file and clinical criteria used",
                    why="Shows exactly which criteria you need to meet.",
                    who_provides="The insurer (request in writing)",
                ),
            ],
            next_steps=[
                f"Send the appeal before {first_due}"
                if first_due
                else "The standard deadline may have passed: send the appeal now and ask the "
                "insurer whether it accepts late appeals for good cause",
                "Keep copies and send with proof of delivery",
            ],
        )
