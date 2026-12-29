"""The patient's state: read from the letter by code, and used to route state rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from claimback.demo import HeuristicClient
from claimback.llm import EXTRACT_SYSTEM, ClaudeClient
from claimback.local import OllamaClient
from claimback.models import DenialCategory, DenialExtraction, DenialFacts, PlanType
from claimback.pipeline import analyze
from claimback.retrieve import Retriever, section_state
from claimback.states import letter_state, normalize_state, states_in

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


def test_codes_that_are_ordinary_words_are_not_states():
    assert states_in("Call us IN the morning OR write to ME about CPT 72148.") == set()


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("PO Box 4410, Springfield, IL 62701", "IL"),
        ("Blue Plan of Ohio, PO Box 1, Columbus, OH 43004", "OH"),
        # A named regulator wins over the addresses.
        ("PO Box 1, Tampa, FL 33601. Contact the Texas Department of Insurance.", "TX"),
        ("Hartford, CT 06101\nCall the Pennsylvania Insurance Department.", "PA"),
        ("Tampa, FL 33601. New\nYork State Department of Financial Services", "NY"),
        ("Tampa, FL 33601. Washington State Office of the Insurance Commissioner", "WA"),
        # Nothing settles which of two states applies.
        ("PO Box 1, Tampa, FL 33601\n12 Main St, Austin, TX 78701", None),
        ("The Texas Department of Insurance or the Ohio Department of Insurance", None),
        # Federal offices are not the patient's state.
        ("HHS, 200 Independence Ave SW, Washington, DC 20201", None),
        ("HHS, Washington, D.C. 20201. Your plan: Austin, TX 78701", "TX"),
        ("CMS, 7500 Security Blvd, Baltimore, MD 21244-1850", None),
        ("12 K Street, Washington, DC 20001", "DC"),
        ("Your claim was denied.", None),
    ],
)
def test_letter_state(text, code):
    assert letter_state(text) == code


def test_analysis_reads_the_state_from_the_letter_not_the_model():
    class SaysNewYork(HeuristicClient):
        def extract(self, **kw):
            return super().extract(**kw).model_copy(update={"state": "NY"})

    letter = (ROOT / "samples" / "medical-necessity-mri.txt").read_text(encoding="utf-8")
    assert analyze(SaysNewYork(), text=letter).extraction.state == "IL"
    assert analyze(SaysNewYork(), text="Your claim was denied.").extraction.state is None


@pytest.mark.parametrize("client", [ClaudeClient, OllamaClient])
def test_models_are_not_asked_for_the_state_of_a_text_letter(client, monkeypatch):
    asked = {}

    def answer(self, **kw):
        asked.update(kw)
        return DenialFacts(denial_reason_text="Denied.")

    monkeypatch.setattr(client, "structured" if client is OllamaClient else "_parse", answer)
    llm = client() if client is OllamaClient else client(client=object())
    assert llm.extract(text="Denied.").state is None
    assert asked["system"] == EXTRACT_SYSTEM
    assert "state" not in asked["schema"].model_json_schema()["properties"]


def test_claude_reports_the_state_of_a_file_without_text(monkeypatch):
    asked = {}

    def answer(self, **kw):
        asked.update(kw)
        return DenialExtraction(denial_reason_text="Denied.", state="Texas")

    monkeypatch.setattr(ClaudeClient, "_parse", answer)
    result = ClaudeClient(client=object()).extract(document=b"scan", media_type="image/png")
    assert result.state == "TX"
    assert "- state:" in asked["system"]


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
