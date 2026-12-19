import re
from pathlib import Path

import pytest

from claimback.demo import HeuristicClient
from claimback.models import DenialCategory, DenialExtraction, PlanType
from claimback.pipeline import analyze
from claimback.retrieve import (
    KNOWLEDGE_DIR,
    MAX_REMARK_PASSAGES,
    REMARK_CODES_FILE,
    Retriever,
    load_chunks,
    remark_codes_in,
    remark_sections,
)

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
REMARKS = list(remark_sections().values())
CODES = list(remark_sections())

MRI = DenialExtraction(
    denial_reason_text="not medically necessary",
    denial_reason_code="CO-50",
    denial_category=DenialCategory.MEDICAL_NECESSITY,
    plan_type=PlanType.EMPLOYER,
)


def test_knowledge_base_covers_at_least_20_remark_codes():
    md = (KNOWLEDGE_DIR / REMARK_CODES_FILE).read_text(encoding="utf-8")
    headings = [line for line in md.splitlines() if line.startswith("## ")]
    assert len(CODES) == len(headings) >= 20  # every section has its own code


def test_remark_sections_stay_out_of_the_ranked_knowledge_base():
    assert all(c.source != REMARK_CODES_FILE for c in load_chunks())


@pytest.mark.parametrize("chunk", REMARKS, ids=CODES)
def test_each_section_is_one_well_formed_remark_code(chunk):
    code = chunk.heading.split()[0]
    assert re.fullmatch(r"(?:MA|M|N)\d{1,3}", code)
    assert chunk.text.startswith(f"RARC {code}: ")


@pytest.mark.parametrize("code", CODES)
def test_every_remark_code_on_a_letter_retrieves_its_section(code):
    eob = f"Adjustment CO-50. Remark: {code}."
    passages = Retriever().for_denial(MRI, remark_codes=remark_codes_in(eob))
    assert passages[-1].heading.split()[0] == code
    assert passages[-1].source == REMARK_CODES_FILE


def test_remark_codes_in_keeps_known_codes_in_order_once():
    text = "Remark codes: M127, N130. See N130 again. Form MA99, 12 N1 Street, n130."
    assert remark_codes_in(text) == ["M127", "N130"]


def test_for_denial_adds_remark_sections_without_dropping_core_ones():
    r = Retriever()
    core = [p.heading for p in r.for_denial(MRI)]
    with_remarks = r.for_denial(MRI, remark_codes=["N130", "M127", "N130", "M15"])
    headings = [p.heading for p in with_remarks]
    assert headings[: len(core)] == core
    added = headings[len(core) :]
    assert [h.split()[0] for h in added] == ["N130", "M127"][:MAX_REMARK_PASSAGES]
    assert [p.id for p in with_remarks] == [f"S{i}" for i in range(1, len(headings) + 1)]


def test_for_denial_ignores_unknown_codes():
    r = Retriever()
    assert r.for_denial(MRI, remark_codes=["N9999", "X1"]) == r.for_denial(MRI)


def test_analyze_retrieves_remark_codes_written_on_the_eob():
    letter = (SAMPLES / "medical-necessity-mri.txt").read_text(encoding="utf-8")
    letter = letter.replace("Adjustment: CO-50", "Adjustment: CO-50  Remark: N130")
    result = analyze(HeuristicClient(), text=letter)
    assert any(p.heading.startswith("N130 ") for p in result.passages)
