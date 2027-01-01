"""End-to-end pipeline: redact -> extract -> deadlines -> retrieve -> draft -> verify."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date
from typing import Any

from .clinical import remove_unsupported_claims, unsupported_claims
from .config import make_retriever
from .dates import DATE_PATTERN, dates_in, parse_date
from .deadlines import compute_deadlines
from .documents import extract_text
from .llm import LLMClient
from .metrics import track_analysis
from .models import (
    AnalysisResult,
    AppealDraft,
    CitationCheck,
    Deadline,
    DenialExtraction,
    Passage,
)
from .redact import redact
from .retrieve import BaseRetriever, remark_codes_in
from .spanish import facts_in_english, looks_spanish
from .states import letter_state

# Called as each step finishes or starts, with the step's name and what it produced.
Progress = Callable[[str, dict[str, Any]], None]

_CITATION = re.compile(r"\[(S\d+)\]")
# Internal prompt tags that must never appear in a letter sent to an insurer.
PROMPT_LEAK = re.compile(
    r"\[(?:denial_facts|sources|patient_notes|deadlines|key_dates)\]"
    r"|</?(?:source|sources|denial_facts|key_dates|revision_request|previous_letter)\b"
)
DATE_PLACEHOLDER = "[DATE FROM YOUR RECORDS]"
STEP_DATE_PLACEHOLDER = "[SEE YOUR DEADLINES]"
LETTER_DATE_PLACEHOLDER = "[TODAY'S DATE]"
DATE_FIELDS = ("service_date", "denial_date", "appeal_deadline_stated")
DOCTOR = re.compile(r"\bDr\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")
CLOSING = re.compile(r"^\s*(sincerely|respectfully|thank you|best regards|regards|yours)\b", re.I)
RECORDS_REQUEST = (
    "Please also send me, free of charge, a copy of my claim file and of any internal "
    "rule, guideline or clinical criteria used to deny this claim."
)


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


def ground_deadline(extraction: DenialExtraction) -> list[str]:
    """Drop a stated deadline that isn't after the denial notice: it can't be one.

    A model can pick the notice date itself, which is written in the letter and so passes
    `ground_dates`. The patient would then read that a deadline months away has passed.
    """
    stated, notice = extraction.appeal_deadline_stated, extraction.denial_date
    if stated and notice and stated <= notice:
        extraction.appeal_deadline_stated = None
        return ["dropped_deadline_not_after_notice"]
    return []


def _compact(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def ground_codes(extraction: DenialExtraction, source_text: str) -> list[str]:
    """Drop a reason code that is not written in the letter, ignoring spaces and dashes.

    A made-up code points the appeal at the wrong rule, so no code beats a wrong one.
    """
    code = extraction.denial_reason_code
    if code and _compact(code) not in _compact(source_text):
        extraction.denial_reason_code = None
        return ["dropped_ungrounded_denial_reason_code"]
    return []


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


def asks_for_records(letter: str) -> bool:
    """True if some sentence asks for a copy of the claim file and the letter names criteria."""
    low = letter.lower()
    sentences = re.split(r"(?<=[.!?])\s+", low)
    wants_file = any("claim file" in s and re.search(r"\bcop(?:y|ies)\b", s) for s in sentences)
    return wants_file and bool(re.search(r"criteria|guideline", low))


def ensure_records_request(draft: AppealDraft) -> list[str]:
    """The claim file and the criteria are what the patient needs to win the next round,
    and small models often forget to ask for a copy, so the request is added in code."""
    if asks_for_records(draft.letter):
        return []
    lines = draft.letter.rstrip().splitlines()
    closing = max((i for i, line in enumerate(lines) if CLOSING.match(line)), default=None)
    if closing is None:
        draft.letter = f"{draft.letter.rstrip()}\n\n{RECORDS_REQUEST}"
    else:
        lines[closing:closing] = [RECORDS_REQUEST, ""]
        draft.letter = "\n".join(lines)
    return ["inserted_records_request"]


def made_up_details(letter: str, facts: str, claim_number: str | None) -> list[str]:
    """Details a letter cannot have taken from the facts, phrased as fixes."""
    problems = []
    doctors = sorted({m for m in DOCTOR.findall(letter) if m not in facts})
    if doctors:
        problems.append(
            f"These doctor names are not in the facts: {', '.join(doctors)}. "
            "Write [DOCTOR'S NAME] instead."
        )
    clinical = list(
        dict.fromkeys(t for _, terms in unsupported_claims(letter, facts) for t in terms)
    )
    if clinical:
        problems.append(
            f"These clinical details are not in the facts: {', '.join(clinical)}. Remove "
            "every sentence that states them; never guess symptoms, diagnoses, treatments "
            "or how long they lasted. Write [DESCRIBE YOUR SYMPTOMS AND TREATMENTS TRIED] "
            "where the medical history belongs."
        )
    if claim_number and any(
        "member" in line.lower() and claim_number in line for line in letter.splitlines()
    ):
        problems.append(
            f"{claim_number} is the claim number, not the member ID. "
            "Write [MEMBER ID] for the member ID."
        )
    return problems


def ensure_grounded_clinical(draft: AppealDraft, facts: str) -> list[str]:
    """Replace any sentence stating clinical details the facts do not contain.

    The letter is the patient's own account to the insurer, so an invented diagnosis or
    failed treatment is worse than a gap the patient fills in from their records.
    """
    draft.letter, removed = remove_unsupported_claims(draft.letter, facts)
    return ["removed_unsupported_clinical_claims"] if removed else []


def _replace_dates(text: str, allowed: set[date], placeholder: str) -> str:
    """`text` with every date outside `allowed` swapped for a placeholder."""

    def check(m: re.Match[str]) -> str:
        written = parse_date(m.group(0))
        if written is None or written in allowed:
            return m.group(0)
        line_start = text.rfind("\n", 0, m.start()) + 1
        line = text[line_start:].split("\n", 1)[0]
        alone = line.strip().removeprefix("Date:").strip() == m.group(0)
        return LETTER_DATE_PLACEHOLDER if alone else placeholder

    return re.sub(DATE_PATTERN, check, text)


def ensure_grounded_dates(draft: AppealDraft, allowed: set[date]) -> list[str]:
    """Replace any date the letter or the next steps may not state with a placeholder.

    The last resort when the revision didn't fix it: a wrong date sent to an insurer is
    worse than a gap the patient fills in, and a made-up deadline in the next steps could
    make them miss the real one. A date alone on its line is the letter's own.
    """
    adjustments = []
    letter = _replace_dates(draft.letter, allowed, DATE_PLACEHOLDER)
    if letter != draft.letter:
        draft.letter = letter
        adjustments.append("replaced_unsupported_dates")
    steps = [_replace_dates(step, allowed, STEP_DATE_PLACEHOLDER) for step in draft.next_steps]
    if steps != draft.next_steps:
        draft.next_steps = steps
        adjustments.append("replaced_unsupported_step_dates")
    return adjustments


def check_citations(draft: AppealDraft, passages: list[Passage]) -> CitationCheck:
    """Every [S#] in the letter must point at a passage the model was actually given."""
    found = list(dict.fromkeys(_CITATION.findall(draft.letter)))
    known = {p.id for p in passages}
    return CitationCheck(
        valid=[c for c in found if c in known],
        invalid=[c for c in found if c not in known],
        uncited_letter=not found,
    )


def _allowed_dates(
    extraction: DenialExtraction,
    deadlines: list[Deadline],
    passages: list[Passage],
    source_text: str | None,
    patient_notes: str | None = None,
) -> set[date]:
    """Dates a letter may mention: from the denial, the notes, the deadlines or the sources."""
    if source_text is not None:
        allowed = dates_in(source_text)
    else:
        # Only the model read the file, so its account of the reason is all there is.
        allowed = {getattr(extraction, f) for f in DATE_FIELDS} - {None}
        allowed |= dates_in(extraction.denial_reason_text)
    # A source can give a date too, such as when a law took effect.
    quotable = "\n".join([patient_notes or "", *(p.text for p in passages)])
    return allowed | dates_in(quotable) | {d.due for d in deadlines if d.due}


def draft_problems(
    draft: AppealDraft,
    passages: list[Passage],
    allowed: set[date],
    *,
    facts: str = "",
    claim_number: str | None = None,
) -> list[str]:
    """Deterministic checks a letter must pass, phrased as instructions to fix it."""
    problems = made_up_details(draft.letter, facts, claim_number)
    check = check_citations(draft, passages)
    ids = ", ".join(p.id for p in passages)
    if check.uncited_letter:
        problems.append(
            "The letter cites no sources. After each statement about rights, rules or "
            f"deadlines, add the id of the source that supports it, like [S1]. Ids: {ids}."
        )
    if check.invalid:
        problems.append(
            f"These citation ids do not exist: {', '.join(check.invalid)}. Use only: {ids}."
        )
    if PROMPT_LEAK.search(draft.letter):
        problems.append(
            "The letter contains internal tags such as [denial_facts] or <source>. "
            "Remove them; the letter goes to the insurer as written."
        )
    if looks_spanish(draft.letter):
        problems.append("The letter is in Spanish. Write it in English: the insurer reads it.")
    invented = sorted(dates_in(draft.letter) - allowed)
    if invented:
        shown = ", ".join(f"{d:%B} {d.day}, {d.year}" for d in invented)
        problems.append(
            f"These dates are not in the denial letter or the deadlines: {shown}. "
            "Use only the dates given in <key_dates>, <deadlines> and <patient_notes>."
        )
    return problems


def revision_request(draft: AppealDraft, problems: list[str]) -> str:
    bullet_list = "\n".join(f"- {p}" for p in problems)
    return (
        f"Your previous letter failed these checks:\n{bullet_list}\n\n"
        f"<previous_letter>\n{draft.letter}\n</previous_letter>\n\n"
        "Return the full corrected letter, evidence checklist and next steps. "
        "Keep everything that was already correct."
    )


@track_analysis
def analyze(
    llm: LLMClient,
    *,
    text: str | None = None,
    document: bytes | None = None,
    media_type: str | None = None,
    patient_notes: str | None = None,
    retriever: BaseRetriever | None = None,
    today: date | None = None,
    progress: Progress | None = None,
) -> AnalysisResult:
    """Run the whole pipeline. `progress`, if given, hears about each step as it happens.

    The steps are "facts", "sources", "letter" (many times, with the unchecked letter so
    far), "checking" and "revising". Anything it raises stops the analysis.
    """
    report: Progress = progress or (lambda step, data: None)
    if not text and document is None:
        raise ValueError("Provide denial text or a document.")

    adjustments: list[str] = []
    if document is not None:
        # Read the file's text so it is redacted like pasted text and the file itself
        # never leaves; send the file only when no text can be read from it.
        extracted = extract_text(document, media_type)
        if extracted:
            text = f"{text}\n\n{extracted}" if text else extracted
            document = media_type = None
        else:
            adjustments.append("document_sent_unredacted")

    redactions: dict[str, int] = {}
    if text:
        text, counts = redact(text)
        redactions.update(counts)
    if patient_notes:
        patient_notes, counts = redact(patient_notes)
        for k, v in counts.items():
            redactions[k] = redactions.get(k, 0) + v

    extraction = llm.extract(text=text, document=document, media_type=media_type)
    if text and document is None:
        adjustments += ground_dates(extraction, text)
        adjustments += ground_codes(extraction, text)
        # Read by code, not the model: see DenialExtraction.
        extraction.state = letter_state(text)
    adjustments += ground_deadline(extraction)
    deadlines = compute_deadlines(extraction, today=today)
    report("facts", {"extraction": extraction, "deadlines": deadlines})
    retriever = retriever or make_retriever()
    # Remark codes are read from the letter, not the model, so none can be made up.
    remarks = remark_codes_in(text) if text else []
    passages = retriever.for_denial(extraction, remark_codes=remarks)
    report("sources", {"passages": passages})
    draft_args = dict(
        extraction=extraction,
        passages=passages,
        deadlines=deadlines,
        patient_notes=patient_notes,
    )
    if progress is None:
        draft = llm.draft(**draft_args)
    else:
        draft = llm.draft(**draft_args, on_letter=lambda text: progress("letter", {"text": text}))
    report("checking", {})

    # Validator-driven repair: if a deterministic check fails, send the letter back
    # once with the exact problems, and keep the revision only if it is better.
    allowed = _allowed_dates(
        extraction, deadlines, passages, text if document is None else None, patient_notes
    )
    # What the letter may state about the patient: the extracted facts, the patient's
    # own notes and the (redacted) denial text itself.
    facts = "\n".join([extraction.model_dump_json(), patient_notes or "", text or ""])
    facts += "".join("\n" + facts_in_english(part) for part in (patient_notes, text) if part)
    checks = dict(
        facts=facts,
        claim_number=extraction.claim_number,
    )
    problems = draft_problems(draft, passages, allowed, **checks)
    if problems:
        report("revising", {})
        try:
            revised = llm.draft(**draft_args, feedback=revision_request(draft, problems))
        except RuntimeError:  # refusals, invalid local-model output, server errors
            adjustments.append("revision_failed")
        else:
            if len(draft_problems(revised, passages, allowed, **checks)) < len(problems):
                draft = revised
                adjustments.append("revised_draft")
            else:
                adjustments.append("revision_rejected")

    if looks_spanish(draft.letter):
        adjustments.append("letter_not_in_english")
    adjustments += ensure_grounded_clinical(draft, facts)
    adjustments += ensure_grounded_dates(draft, allowed)
    adjustments += ensure_records_request(draft)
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
