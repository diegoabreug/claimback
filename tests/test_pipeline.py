import json
import re
from datetime import date
from pathlib import Path

import pytest

from claimback.dates import dates_in
from claimback.demo import HeuristicClient
from claimback.evaluation import (
    FIELDS,
    name_redacted,
    score_draft,
    score_extraction,
    summarize,
)
from claimback.models import AppealDraft, DenialExtraction, Passage
from claimback.pipeline import (
    DATE_PLACEHOLDER,
    LETTER_DATE_PLACEHOLDER,
    RECORDS_REQUEST,
    STEP_DATE_PLACEHOLDER,
    analyze,
    asks_for_records,
    check_citations,
    draft_problems,
    ensure_claim_number,
    ensure_grounded_dates,
    ensure_records_request,
    ground_codes,
    ground_dates,
    ground_deadline,
)

ROOT = Path(__file__).resolve().parent.parent
CASES = json.loads((ROOT / "evals" / "expected.json").read_text(encoding="utf-8"))["cases"]
DEV = [c for c in CASES if c["split"] == "dev"]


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


@pytest.mark.parametrize("case", DEV, ids=[c["file"] for c in DEV])
def test_demo_client_baseline_on_dev_set(case):
    """The offline baseline must keep working end to end on every dev case.

    Held-out (test split) cases are deliberately not asserted here: the rules were never
    written for them, and the eval reports how badly they do.
    """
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


@pytest.mark.parametrize(
    ("notice", "stated", "kept"),
    [
        (date(2026, 11, 3), date(2026, 11, 3), False),  # the notice date itself
        (date(2026, 11, 3), date(2026, 10, 1), False),  # e.g. the date of service
        (date(2026, 11, 3), date(2026, 11, 4), True),
        (None, date(2026, 11, 3), True),  # nothing to compare it with
        (date(2026, 11, 3), None, True),
    ],
)
def test_a_deadline_must_come_after_the_notice(notice, stated, kept):
    ex = DenialExtraction(denial_reason_text="x", denial_date=notice, appeal_deadline_stated=stated)
    assert ground_deadline(ex) == ([] if kept else ["dropped_deadline_not_after_notice"])
    assert ex.appeal_deadline_stated == (stated if kept else None)


def test_notice_date_reported_as_the_deadline_is_not_shown_as_passed():
    class Confused(HeuristicClient):
        def extract(self, **kw):
            ex = super().extract(**kw)
            ex.appeal_deadline_stated = ex.denial_date
            return ex

    letter = (ROOT / "samples" / "medical-necessity-mri.txt").read_text(encoding="utf-8")
    result = analyze(Confused(), text=letter, today=date(2026, 3, 16))
    assert "dropped_deadline_not_after_notice" in result.adjustments
    # 180 days from the notice of March 2, and nothing that reads as "passed".
    assert result.deadlines[0].due == date(2026, 8, 29)
    assert all(d.days_left is None or d.days_left > 0 for d in result.deadlines)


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


@pytest.mark.parametrize(
    "written", ["July 29, 2023", "July 29th, 2023", "07/29/2023", "07/29/23", "2023-07-29"]
)
def test_unsupported_dates_become_placeholders(written):
    draft = AppealDraft(letter=f"Service on {written}, denied August 28, 2026 [S1].")
    assert ensure_grounded_dates(draft, {date(2026, 8, 28)}) == ["replaced_unsupported_dates"]
    assert draft.letter == f"Service on {DATE_PLACEHOLDER}, denied August 28, 2026 [S1]."


@pytest.mark.parametrize("prefix", ["", "Date: "])
def test_an_unsupported_date_on_its_own_line_is_the_letters_date(prefix):
    draft = AppealDraft(letter=f"[YOUR NAME]\n{prefix}October 1, 2023\n\nDear Appeals,")
    ensure_grounded_dates(draft, set())
    assert draft.letter == f"[YOUR NAME]\n{prefix}{LETTER_DATE_PLACEHOLDER}\n\nDear Appeals,"


def test_a_made_up_deadline_in_the_next_steps_is_replaced():
    real = "File your appeal by February 24, 2027."
    draft = AppealDraft(
        letter="Dear Appeals,", next_steps=[real, "Ask for review by April 13, 2027"]
    )
    allowed = {date(2027, 2, 24)}
    assert ensure_grounded_dates(draft, allowed) == ["replaced_unsupported_step_dates"]
    assert draft.next_steps == [real, f"Ask for review by {STEP_DATE_PLACEHOLDER}"]


def test_supported_dates_are_left_alone():
    letter = "Service on 08/28/26. Appeal by February 24, 2027."
    draft = AppealDraft(letter=letter)
    assert ensure_grounded_dates(draft, {date(2026, 8, 28), date(2027, 2, 24)}) == []
    assert draft.letter == letter


class WritesDate(HeuristicClient):
    """Puts the same sentence with a date in every draft, the revision included."""

    def __init__(self, sentence):
        self.sentence = sentence

    def draft(self, **kw):
        d = super().draft(**kw)
        d.letter = f"{self.sentence}\n\n{d.letter}"
        return d


def test_a_date_the_revision_did_not_fix_never_reaches_the_letter():
    text = (ROOT / "samples" / "coding-error-eob.txt").read_text(encoding="utf-8")
    result = analyze(WritesDate("I was seen on July 29, 2023."), text=text)
    assert "revision_rejected" in result.adjustments
    assert "replaced_unsupported_dates" in result.adjustments
    assert f"I was seen on {DATE_PLACEHOLDER}." in result.draft.letter
    scores = score_draft(result, source_text=text)
    assert scores["letter_dates_grounded"] and not scores["model_dates_grounded"]


def test_dates_from_the_patients_notes_are_kept():
    text = (ROOT / "samples" / "coding-error-eob.txt").read_text(encoding="utf-8")
    sentence = "I called the insurer on March 3, 2026."
    result = analyze(WritesDate(sentence), text=text, patient_notes=sentence)
    assert "replaced_unsupported_dates" not in result.adjustments
    assert sentence in result.draft.letter


def test_dates_from_the_sources_are_kept():
    text = (ROOT / "samples" / "held-out" / "bilingual-surprise-anesthesia.txt").read_text(
        encoding="utf-8"
    )
    sentence = "This protection has applied since January 1, 2022."
    result = analyze(WritesDate(sentence), text=text)
    assert any(date(2022, 1, 1) in dates_in(p.text) for p in result.passages)
    assert sentence in result.draft.letter
    assert score_draft(result, source_text=text)["letter_dates_grounded"]


def test_score_draft_flags_invented_dates_and_prompt_leaks():
    text = (ROOT / "samples" / "coding-error-eob.txt").read_text(encoding="utf-8")
    result = analyze(HeuristicClient(), text=text)
    assert score_draft(result, source_text=text)["letter_dates_grounded"]
    assert score_draft(result)["no_prompt_leak"]

    result.draft.letter += "\nServices on January 6th, 2023 cost $685.00 [denial_facts]."
    scores = score_draft(result, source_text=text)
    assert scores["letter_dates_grounded"] is False
    assert scores["no_prompt_leak"] is False


MRI = (ROOT / "samples" / "medical-necessity-mri.txt").read_text(encoding="utf-8")


class Uncited(HeuristicClient):
    """First draft has no citations; behaviour of the revision is configurable."""

    def __init__(self, revision="fixed"):
        self.revision = revision
        self.feedback = []

    def draft(self, **kw):
        self.feedback.append(kw.get("feedback"))
        d = super().draft(**kw)
        first = kw.get("feedback") is None
        if first or self.revision == "still_bad":
            d.letter = re.sub(r"\[S\d+\]", "", d.letter)
        if not first and self.revision == "error":
            raise RuntimeError("local model returned invalid JSON")
        return d


def test_failed_check_triggers_one_revision_with_specific_feedback():
    client = Uncited("fixed")
    result = analyze(client, text=MRI)
    assert result.adjustments.count("revised_draft") == 1
    assert result.citation_check.ok
    assert client.feedback[0] is None
    assert "cites no sources" in client.feedback[1]
    assert "<previous_letter>" in client.feedback[1]
    assert score_draft(result)["first_draft_passed"] is False


def test_revision_that_is_not_better_is_rejected():
    result = analyze(Uncited("still_bad"), text=MRI)
    assert "revision_rejected" in result.adjustments
    assert result.citation_check.uncited_letter


def test_revision_error_keeps_first_draft():
    result = analyze(Uncited("error"), text=MRI)
    assert "revision_failed" in result.adjustments
    assert result.draft.letter


def test_draft_problems_lists_invented_dates():
    draft = AppealDraft(letter="Seen on July 29, 2023 [S1].")
    problems = draft_problems(draft, [passage(1)], {date(2026, 7, 29)})
    assert len(problems) == 1 and "July 29, 2023" in problems[0]


def test_draft_problems_flags_prompt_leaks():
    draft = AppealDraft(letter="The billed amount was $685 [denial_facts] [S1].")
    problems = draft_problems(draft, [passage(1)], set())
    assert len(problems) == 1 and "internal tags" in problems[0]


def test_draft_problems_flag_made_up_doctors_and_claim_number_as_member_id():
    letter = (
        "Member ID: PMH88317204\nDr. Jane Smith ordered the scan [S1]. "
        "Dr. Okafor agreed. [DOCTOR'S NAME] can confirm."
    )
    problems = draft_problems(
        AppealDraft(letter=letter),
        [passage(1)],
        set(),
        facts='{"provider": "Dr. Okafor"}',
        claim_number="PMH88317204",
    )
    assert len(problems) == 2
    assert "Jane Smith" in problems[0] and "Okafor" not in problems[0]
    assert "not the member ID" in problems[1]
    clean = AppealDraft(letter="Re: Claim PMH88317204\nMember ID: [MEMBER ID] [S1]")
    assert draft_problems(clean, [passage(1)], set(), claim_number="PMH88317204") == []


def test_records_request_is_added_before_the_closing_once():
    letter = "Dear Plan,\n\nPlease approve the MRI.\n\nSincerely,\n[YOUR FULL NAME]"
    draft = AppealDraft(letter=letter)
    assert ensure_records_request(draft) == ["inserted_records_request"]
    lines = draft.letter.splitlines()
    assert lines[lines.index("Sincerely,") - 2] == RECORDS_REQUEST
    assert ensure_records_request(draft) == []


def test_reviewing_the_claim_file_is_not_asking_for_a_copy():
    # The hand grades count "please review the claim file" as a miss: the patient
    # needs the documents, not a promise that someone looked at them.
    assert not asks_for_records("Please review my claim file and the criteria used.")
    assert asks_for_records("Send me copies of the claim file. Include the guidelines used.")


def test_passing_draft_is_not_revised():
    result = analyze(HeuristicClient(), text=MRI)
    assert not any(a.startswith("revis") for a in result.adjustments)
    assert score_draft(result)["first_draft_passed"] is True


def test_summarize_averages_per_key():
    assert summarize([{"a": True, "b": False}, {"a": True, "b": True}]) == {"a": 1.0, "b": 0.5}


def test_summarize_skips_checks_that_do_not_apply():
    assert summarize([{"a": True, "name": False}, {"a": False}]) == {"a": 0.5, "name": 0.0}


def test_every_eval_case_has_a_split_a_file_and_full_gold_labels():
    assert {c["split"] for c in CASES} == {"dev", "test", "es"}
    assert sum(c["split"] == "test" for c in CASES) >= 10
    for case in CASES:
        assert (ROOT / "samples" / case["file"]).is_file(), case["file"]
        assert set(case["expected"]) == set(FIELDS), case["file"]


def test_dates_in_reads_eob_table_formats():
    text = "Svc Date 08/28/26 | EOB DATE: 15-OCT-2026 | Paid 09/14/2026"
    assert dates_in(text) == {date(2026, 8, 28), date(2026, 10, 15), date(2026, 9, 14)}
    # A four-digit year is never read as a two-digit one.
    assert dates_in("08/28/2026") == {date(2026, 8, 28)}


def test_name_redacted_reports_redaction_misses():
    assert name_redacted("Patient: Lena Park\nClaim #: X", "Lena Park")
    assert not name_redacted("We reviewed a claim for Lena Park.", "Lena Park")


def test_claim_number_checks_do_not_apply_without_a_claim_number():
    text = "Harborview Health\n\nReason: not medically necessary."
    result = analyze(HeuristicClient(), text=text)
    scores = score_draft(result)
    assert "quotes_claim_number" not in scores
    assert "model_quoted_claim_number" not in scores


def test_ground_codes_drops_a_code_not_in_the_letter():
    ex = DenialExtraction(denial_reason_text="x", denial_reason_code="CO-50")
    assert ground_codes(ex, "Not medically necessary.") == ["dropped_ungrounded_denial_reason_code"]
    assert ex.denial_reason_code is None
    kept = DenialExtraction(denial_reason_text="x", denial_reason_code="CO-50")
    assert ground_codes(kept, "Adjustment: CO 50") == []
    assert kept.denial_reason_code == "CO-50"
