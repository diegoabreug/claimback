import json
from datetime import date
from pathlib import Path

import pytest

from claimback.dates import dates_in
from claimback.demo import HeuristicClient
from claimback.evaluation import score_draft, score_extraction, summarize
from claimback.models import AppealDraft, DenialExtraction, Passage
from claimback.pipeline import analyze, check_citations, ensure_claim_number, ground_dates

ROOT = Path(__file__).resolve().parent.parent
CASES = json.loads((ROOT / "evals" / "expected.json").read_text(encoding="utf-8"))["cases"]


def passage(i: int) -> Passage:
    return Passage(id=f"S{i}", source="x.md", heading="h", text="t")


def test_citation_check_flags_unknown_ids():
    draft = AppealDraft(letter="Per [S1] and [S9], and again [S1].")
    check = check_citations(draft, [passage(1), passage(2)])
    assert check.valid == ["S1"]
    assert check.invalid == ["S9"]
    assert not check.ok


def test_citation_check_flags_uncited_letter():
    check = check_citations(AppealDraft(letter="No sources here."), [passage(1)])
    assert check.uncited_letter and not check.ok


class SpyClient(HeuristicClient):
    """Records what the model would have been sent."""

    def extract(self, *, text=None, document=None, media_type=None):
        self.seen_text = text
        return super().extract(text=text, document=document, media_type=media_type)

    def draft(self, **kw):
        self.seen_notes = kw.get("patient_notes")
        return super().draft(**kw)


def test_pipeline_redacts_before_the_model_sees_text():
    spy = SpyClient()
    text = (ROOT / "samples" / "medical-necessity-mri.txt").read_text(encoding="utf-8")
    result = analyze(
        spy, text=text, patient_notes="Call me at 555-201-3344", today=date(2026, 3, 5)
    )
    assert "Jordan Rivera" not in spy.seen_text
    assert "NWH8842210" not in spy.seen_text
    assert "555-201-3344" not in spy.seen_notes
    assert result.redactions["name"] == 1
    assert result.citation_check.ok
    assert result.deadlines[0].due == date(2026, 8, 29)


def test_pipeline_requires_input():
    with pytest.raises(ValueError):
        analyze(HeuristicClient())


@pytest.mark.parametrize("case", CASES, ids=[c["file"] for c in CASES])
def test_demo_client_baseline_on_eval_set(case):
    """The offline baseline must keep working end to end on every eval case."""
    text = (ROOT / "samples" / case["file"]).read_text(encoding="utf-8")
    result = analyze(HeuristicClient(), text=text)
    draft_scores = score_draft(result, case["patient_name"])
    assert draft_scores["citations_valid"]
    assert draft_scores["no_name_leak"]
    scores = score_extraction(result.extraction, case["expected"])
    assert scores["claim_number"] and scores["plan_type"]


def test_dates_in_finds_every_written_format():
    text = "Notice: March 2, 2026. Service 02/10/2026. Due 2026-12-02. Seen Sept. 3, 2026."
    assert dates_in(text) == {
        date(2026, 3, 2),
        date(2026, 2, 10),
        date(2026, 12, 2),
        date(2026, 9, 3),
    }


def test_ground_dates_drops_only_dates_missing_from_the_letter():
    letter = "Date of Notice: 11/03/2026\nAppeal within 60 days of this notice."
    ex = DenialExtraction(
        denial_reason_text="x",
        denial_date=date(2026, 11, 3),
        appeal_deadline_stated=date(2027, 1, 2),  # computed by the model, not written
    )
    dropped = ground_dates(ex, letter)
    assert dropped == ["dropped_ungrounded_appeal_deadline_stated"]
    assert ex.denial_date == date(2026, 11, 3)
    assert ex.appeal_deadline_stated is None


def test_ensure_claim_number_appends_to_re_line():
    draft = AppealDraft(letter="Insurer\n\nRe: Appeal of denied claim\n\nDear team,")
    assert ensure_claim_number(draft, "ABC-123") == ["inserted_claim_number"]
    assert "Re: Appeal of denied claim (Claim number: ABC-123)" in draft.letter


def test_ensure_claim_number_prepends_without_re_line_and_skips_when_present():
    draft = AppealDraft(letter="Dear team,")
    ensure_claim_number(draft, "ABC-123")
    assert draft.letter.startswith("Re: Claim number ABC-123")
    assert ensure_claim_number(draft, "ABC-123") == []
    assert ensure_claim_number(AppealDraft(letter="x"), None) == []


def test_pipeline_records_adjustments():
    class Forgetful(HeuristicClient):
        def extract(self, **kw):
            ex = super().extract(**kw)
            ex.appeal_deadline_stated = date(2030, 1, 1)
            return ex

        def draft(self, **kw):
            d = super().draft(**kw)
            d.letter = d.letter.replace(kw["extraction"].claim_number, "[CLAIM]")
            return d

    text = (ROOT / "samples" / "medicaid-not-covered.txt").read_text(encoding="utf-8")
    result = analyze(Forgetful(), text=text)
    assert "dropped_ungrounded_appeal_deadline_stated" in result.adjustments
    assert "inserted_claim_number" in result.adjustments
    assert "LCH-2026-554120" in result.draft.letter
    assert score_draft(result)["model_quoted_claim_number"] is False


def test_dates_in_reads_ordinals():
    assert dates_in("services on January 6th, 2023") == {date(2023, 1, 6)}


def test_score_draft_flags_invented_dates_and_prompt_leaks():
    text = (ROOT / "samples" / "coding-error-eob.txt").read_text(encoding="utf-8")
    result = analyze(HeuristicClient(), text=text)
    assert score_draft(result, source_text=text)["letter_dates_grounded"]
    assert score_draft(result)["no_prompt_leak"]

    result.draft.letter += "\nServices on January 6th, 2023 cost $685.00 [denial_facts]."
    scores = score_draft(result, source_text=text)
    assert scores["letter_dates_grounded"] is False
    assert scores["no_prompt_leak"] is False


def test_summarize_averages_per_key():
    assert summarize([{"a": True, "b": False}, {"a": True, "b": True}]) == {"a": 1.0, "b": 0.5}
