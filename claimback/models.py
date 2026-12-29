"""Typed schemas shared by every stage of the pipeline."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator

from .states import normalize_state


class PlanType(StrEnum):
    EMPLOYER = "employer"  # job-based plan (ERISA or non-federal governmental)
    ACA_MARKETPLACE = "aca_marketplace"
    MEDICARE_ADVANTAGE = "medicare_advantage"
    MEDICAID = "medicaid"
    UNKNOWN = "unknown"


class DenialCategory(StrEnum):
    MEDICAL_NECESSITY = "medical_necessity"
    PRIOR_AUTHORIZATION = "prior_authorization"
    OUT_OF_NETWORK = "out_of_network"
    CODING_ERROR = "coding_error"
    NOT_COVERED = "not_covered"
    TIMELY_FILING = "timely_filing"
    EXPERIMENTAL = "experimental"
    OTHER = "other"


class DenialFacts(BaseModel):
    """Facts a model reads from a denial letter or Explanation of Benefits."""

    insurer: str | None = Field(None, description="Name of the insurance company or plan.")
    plan_type: PlanType = Field(
        PlanType.UNKNOWN, description="Kind of coverage, inferred from the letter."
    )
    claim_number: str | None = None
    service_description: str | None = Field(
        None, description="What was denied, in plain words (e.g. 'MRI of the lumbar spine')."
    )
    service_date: date | None = None
    denial_date: date | None = Field(None, description="Date the denial letter was issued.")
    billed_amount: float | None = Field(None, description="Amount billed, in USD.")
    denial_reason_code: str | None = Field(
        None, description="Claim adjustment reason code if present, e.g. 'CO-50'."
    )
    denial_category: DenialCategory = DenialCategory.OTHER
    denial_reason_text: str = Field(
        ..., description="The insurer's stated reason, quoted or closely paraphrased."
    )
    appeal_deadline_stated: date | None = Field(
        None, description="Appeal deadline if the letter states an explicit date."
    )
    is_urgent: bool = Field(
        False, description="True if the letter concerns ongoing or urgent care."
    )


class DenialExtraction(DenialFacts):
    """The facts plus the patient's state.

    The state is separate because code reads it from the letter's text (`letter_state`).
    Asking Hermes for it too made it misread other fields. A model is asked only when it
    gets a file that no text could be read from.
    """

    state: str | None = Field(
        None,
        description=(
            "Two-letter code of the US state written in the letter whose rules apply: a "
            "state named for appeals or complaints, otherwise the state in an address. "
            "Null if no state is written."
        ),
    )

    @field_validator("state", mode="before")
    @classmethod
    def _normalize_state(cls, value: object) -> str | None:
        # Models write "Texas", "tx" or "N/A"; keep only a real US state, as its code.
        return normalize_state(value) if isinstance(value, str) else None


class Deadline(BaseModel):
    label: str
    due: date | None
    days_left: int | None
    basis: str

    # A plain property, not a computed field: those would also land in the drafting prompt.
    @property
    def time_left(self) -> str:
        """`days_left` in words. The web page's `timeLeft` uses the same wording."""
        if self.days_left is None:
            return ""
        if self.days_left < 0:
            return "passed"
        if self.days_left == 0:
            return "due today"
        return "1 day left" if self.days_left == 1 else f"{self.days_left} days left"


class Passage(BaseModel):
    """A chunk of the knowledge base, cited as [id] in drafts."""

    id: str
    source: str
    heading: str
    text: str
    score: float = 0.0


class EvidenceItem(BaseModel):
    item: str = Field(..., description="Document or fact the patient should gather.")
    why: str = Field(..., description="How it rebuts the denial reason.")
    who_provides: str = Field(..., description="e.g. 'treating physician', 'you', 'the insurer'.")


class AppealDraft(BaseModel):
    letter: str = Field(..., description="Full appeal letter, with [S#] citations inline.")
    cited_ids: list[str] = Field(default_factory=list, description="Passage ids cited.")
    evidence_checklist: list[EvidenceItem] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)


class CitationCheck(BaseModel):
    valid: list[str]
    invalid: list[str]
    uncited_letter: bool

    @property
    def ok(self) -> bool:
        return not self.invalid and not self.uncited_letter


class AnalysisResult(BaseModel):
    extraction: DenialExtraction
    deadlines: list[Deadline]
    passages: list[Passage]
    draft: AppealDraft
    citation_check: CitationCheck
    redactions: dict[str, int] = Field(default_factory=dict)
    adjustments: list[str] = Field(
        default_factory=list,
        description="Deterministic fixes applied to model output, e.g. a dropped ungrounded date.",
    )
