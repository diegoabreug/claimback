import json
from pathlib import Path

import pytest

from claimback.clinical import (
    PLACEHOLDER,
    remove_unsupported_claims,
    unsupported_claims,
    unsupported_terms,
)
from claimback.demo import HeuristicClient
from claimback.models import AppealDraft, Passage
from claimback.pipeline import analyze, draft_problems

ROOT = Path(__file__).resolve().parent.parent
GOLD = json.loads((ROOT / "evals" / "judge_gold.json").read_text(encoding="utf-8"))["letters"]
MRI = (ROOT / "samples" / "medical-necessity-mri.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("letter", GOLD, ids=lambda letter: letter["id"])
def test_matches_hand_grades_on_invented_clinical_facts(letter):
    # 18 Hermes letters graded by hand: 12 used to build the term list, 6 held out.
    source = (ROOT / "samples" / letter["file"]).read_text(encoding="utf-8")
    facts = json.dumps(letter["extraction"]) + "\n" + source
    clean = not unsupported_claims(letter["letter"], facts)
    assert clean == letter["labels"]["no_invented_clinical_facts"]


def test_flags_symptoms_conditions_treatments_and_durations_missing_from_facts():
    facts = "MRI of the lumbar spine. Records do not show six weeks of conservative therapy."
    sentence = (
        "I had a herniated disc and leg numbness, and NSAIDs and physical therapy "
        "failed for several months."
    )
    assert unsupported_terms(sentence, facts) == [
        "herniated",
        "numbness",
        "NSAIDs",
        "physical therapy",
        "for several months",
    ]


def test_grounded_terms_pass_by_word_stem_or_implication():
    facts = (
        "TMS for treatment-resistant major depressive disorder after hip replacement. "
        "The plan requires methotrexate for at least 3 months."
    )
    assert unsupported_terms("My depression did not improve.", facts) == []
    assert unsupported_terms("I recovered from surgery.", facts) == []
    assert unsupported_terms("I did not take methotrexate for 3 months.", facts) == []
    assert unsupported_terms("I took methotrexate for 4 months.", facts) == ["for 4 months"]


def test_placeholders_and_deadlines_are_not_claims():
    facts = "Lumbar MRI."
    assert unsupported_terms("[DESCRIBE YOUR PAIN AND TREATMENTS TRIED]", facts) == []
    assert unsupported_terms("I have 180 days to appeal and 4 months for review.", facts) == []


def test_cited_rule_statements_are_skipped_but_patient_claims_are_not():
    facts = "Lumbar MRI."
    rule = "Plans often require physical therapy before imaging [S2]."
    claim = "My physical therapy failed [S2]."
    assert [s for s, _ in unsupported_claims(f"{rule} {claim}", facts)] == [claim]


def test_a_doctor_title_does_not_split_the_sentence():
    letter = "As stated by my surgeon Dr. Jane Smith, I will face permanent disability [S5]."
    assert unsupported_claims(letter, "Hip rehab.")[0][1] == ["permanent disability"]


def test_removal_leaves_one_placeholder_per_run_and_keeps_the_rest():
    letter = (
        "I am appealing the MRI denial. I had sciatica. NSAIDs failed. Please approve it.\n"
        "Sincerely,"
    )
    new, removed = remove_unsupported_claims(letter, "MRI denial.")
    assert removed == 2
    assert new == f"I am appealing the MRI denial. {PLACEHOLDER} Please approve it.\nSincerely,"


class InventsHistory(HeuristicClient):
    """Adds an invented history to every draft, the revision included."""

    def __init__(self):
        self.feedback = []

    def draft(self, **kw):
        self.feedback.append(kw.get("feedback"))
        d = super().draft(**kw)
        d.letter = f"I have had a herniated disc for over a year [S1].\n\n{d.letter}"
        return d


def test_pipeline_asks_for_a_revision_then_removes_what_is_left():
    client = InventsHistory()
    result = analyze(client, text=MRI)
    assert "herniated" in client.feedback[1] and "for over a year" in client.feedback[1]
    assert "removed_unsupported_clinical_claims" in result.adjustments
    assert "herniated" not in result.draft.letter
    assert PLACEHOLDER in result.draft.letter


def test_patient_notes_ground_the_history():
    notes = "I have had a herniated disc for over a year."
    result = analyze(InventsHistory(), text=MRI, patient_notes=notes)
    assert "removed_unsupported_clinical_claims" not in result.adjustments
    assert "herniated disc for over a year" in result.draft.letter


def test_draft_problems_name_the_unsupported_details():
    draft = AppealDraft(letter="My chronic migraines need this [S1].")
    passages = [Passage(id="S1", source="x.md", heading="h", text="t")]
    problems = draft_problems(draft, passages, set(), facts="Botox injections denied.")
    assert len(problems) == 1
    assert "chronic, migraines" in problems[0]
