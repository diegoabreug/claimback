"""End-to-end pipeline: redact -> extract -> deadlines -> retrieve -> draft -> verify."""

from __future__ import annotations

import re
from datetime import date

from .dates import dates_in
from .deadlines import compute_deadlines
from .llm import LLMClient
from .models import AnalysisResult, AppealDraft, CitationCheck, DenialExtraction, Passage
from .redact import redact
from .retrieve import Retriever

_CITATION = re.compile(r"\[(S\d+)\]")
DATE_FIELDS = ("service_date", "denial_date", "appeal_deadline_stated")


def ground_dates(extraction: DenialExtraction, source_text: str) -> list[str]:
    """Drop any extracted date that is not written in the letter. Returns what was dropped.

    Deadlines drive the patient's next steps, so a date the model computed or invented
    is worse than no date: the deadline engine then falls back to the legal minimum.
    """
    written = dates_in(source_text)
    dropped = []
    for field in DATE_FIELDS:
        value = getattr(extraction, field)
        if value is not None and value not in written:
            setattr(extraction, field, None)
            dropped.append(f"dropped_ungrounded_{field}")
    return dropped


def ensure_claim_number(draft: AppealDraft, claim_number: str | None) -> list[str]:
    """Insurers route appeals by claim number, so the letter must always carry it."""
    if not claim_number or claim_number in draft.letter:
        return []
    lines = draft.letter.splitlines()
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("re:"):
            lines[i] = f"{line.rstrip()} (Claim number: {claim_number})"
            draft.letter = "\n".join(lines)
            break
    else:
        draft.letter = f"Re: Claim number {claim_number}\n\n{draft.letter}"
    return ["inserted_claim_number"]


def check_citations(draft: AppealDraft, passages: list[Passage]) -> CitationCheck:
    """Every [S#] in the letter must point at a passage the model was actually given."""
    found = list(dict.fromkeys(_CITATION.findall(draft.letter)))
    known = {p.id for p in passages}
    return CitationCheck(
        valid=[c for c in found if c in known],
        invalid=[c for c in found if c not in known],
        uncited_letter=not found,
    )


def analyze(
    llm: LLMClient,
    *,
    text: str | None = None,
    document: bytes | None = None,
    media_type: str | None = None,
    patient_notes: str | None = None,
    retriever: Retriever | None = None,
    today: date | None = None,
) -> AnalysisResult:
    if not text and document is None:
        raise ValueError("Provide denial text or a document.")

    redactions: dict[str, int] = {}
    if text:
        text, counts = redact(text)
        redactions.update(counts)
    if patient_notes:
        patient_notes, counts = redact(patient_notes)
        for k, v in counts.items():
            redactions[k] = redactions.get(k, 0) + v

    extraction = llm.extract(text=text, document=document, media_type=media_type)
    adjustments: list[str] = []
    if text and document is None:
        adjustments += ground_dates(extraction, text)
    deadlines = compute_deadlines(extraction, today=today)
    passages = (retriever or Retriever()).for_denial(extraction)
    draft = llm.draft(
        extraction=extraction,
        passages=passages,
        deadlines=deadlines,
        patient_notes=patient_notes,
    )
    adjustments += ensure_claim_number(draft, extraction.claim_number)
    citation_check = check_citations(draft, passages)
    # Trust what the letter actually cites over what the model says it cited.
    draft.cited_ids = citation_check.valid + citation_check.invalid

    return AnalysisResult(
        extraction=extraction,
        deadlines=deadlines,
        passages=passages,
        draft=draft,
        citation_check=citation_check,
        redactions=redactions,
        adjustments=adjustments,
    )
