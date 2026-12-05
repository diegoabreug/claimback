import json
from datetime import date
from pathlib import Path

import pytest

from claimback.demo import HeuristicClient
from claimback.evaluation import score_draft, score_extraction, summarize
from claimback.models import AppealDraft, Passage
from claimback.pipeline import analyze, check_citations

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


def test_summarize_averages_per_key():
    assert summarize([{"a": True, "b": False}, {"a": True, "b": True}]) == {"a": 1.0, "b": 0.5}
