"""End-to-end pipeline: redact -> extract -> deadlines -> retrieve -> draft -> verify."""

from __future__ import annotations

import re
from datetime import date

from .deadlines import compute_deadlines
from .llm import LLMClient
from .models import AnalysisResult, AppealDraft, CitationCheck, Passage
from .redact import redact
from .retrieve import Retriever

_CITATION = re.compile(r"\[(S\d+)\]")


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
    deadlines = compute_deadlines(extraction, today=today)
    passages = (retriever or Retriever()).for_denial(extraction)
    draft = llm.draft(
        extraction=extraction,
        passages=passages,
        deadlines=deadlines,
        patient_notes=patient_notes,
    )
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
    )
