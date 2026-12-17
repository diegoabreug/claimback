"""The member's state: extracted, grounded in the letter, and used to route state rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from claimback.demo import HeuristicClient
from claimback.models import DenialCategory, DenialExtraction, PlanType
from claimback.pipeline import ground_state
from claimback.retrieve import Retriever, section_state
from claimback.states import first_state, normalize_state, states_in

ROOT = Path(__file__).resolve().parents[1]
STATE_SECTIONS = {"CA": "California", "NY": "New York", "TX": "Texas"}


@pytest.mark.parametrize(
    ("value", "code"),
    [("TX", "TX"), ("tx", "TX"), ("Texas", "TX"), (" new york ", "NY"), ("N/A", None), ("", None)],
)
def test_normalize_state(value, code):
    assert normalize_state(value) == code


def test_extraction_keeps_only_real_states():
    base = {"denial_reason_text": "Not covered."}
    assert DenialExtraction(**base, state="California").state == "CA"
    assert DenialExtraction(**base, state="Unknown").state is None
    assert DenialExtraction(**base).state is None


def test_states_in_reads_names_and_codes_next_to_a_zip():
    text = "PO Box 1, Austin, TX 78701. Contact the West Virginia insurance office."
    assert states_in(text) == {"TX", "WV"}  # "West Virginia" is not also read as Virginia
    assert first_state(text) == "TX"


def test_codes_that_are_ordinary_words_are_not_states():
    assert states_in("Call us IN the morning OR write to ME about CPT 72148.") == set()


def test_ground_state_drops_a_state_not_in_the_letter():
    ex = DenialExtraction(denial_reason_text="Denied.", state="NY")
    assert ground_state(ex, "Springfield, IL 62701") == ["dropped_ungrounded_state"]
    assert ex.state is None
    kept = DenialExtraction(denial_reason_text="Denied.", state="IL")
    assert ground_state(kept, "Springfield, IL 62701") == []
    assert kept.state == "IL"


def test_demo_client_extracts_the_state():
    letter = (ROOT / "samples" / "medical-necessity-mri.txt").read_text(encoding="utf-8")
    assert HeuristicClient().extract(text=letter).state == "IL"


def _states_retrieved(state: str | None, category: DenialCategory) -> list[str]:
    ex = DenialExtraction(
        denial_reason_text="The service is not medically necessary.",
        denial_category=category,
        plan_type=PlanType.ACA_MARKETPLACE,
        state=state,
    )
    return [p.heading for p in Retriever().for_denial(ex) if p.source == "state-rules.md"]


@pytest.mark.parametrize("state", list(STATE_SECTIONS))
@pytest.mark.parametrize("category", list(DenialCategory))
def test_ca_ny_tx_letters_get_their_own_state_rules_and_no_others(state, category):
    headings = _states_retrieved(state, category)
    assert any(h.startswith(STATE_SECTIONS[state]) for h in headings)
    assert all(section_state("state-rules.md", h) in (None, state) for h in headings)


def test_other_states_get_the_general_insurance_department_section():
    assert _states_retrieved("OH", DenialCategory.OUT_OF_NETWORK) == [
        "Your state insurance department"
    ]


@pytest.mark.parametrize("category", list(DenialCategory))
def test_letters_without_a_state_get_no_state_specific_rules(category):
    headings = _states_retrieved(None, category)
    assert all(section_state("state-rules.md", h) is None for h in headings)
