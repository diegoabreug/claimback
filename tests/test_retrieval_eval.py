import json
from pathlib import Path

import pytest

from claimback.evaluation import evaluate_retrieval, recall_at_k, reciprocal_rank
from claimback.retrieve import Retriever

GOLD = Path(__file__).resolve().parent.parent / "evals" / "retrieval_gold.json"
CASES = json.loads(GOLD.read_text(encoding="utf-8"))["cases"]


def test_recall_at_k_and_reciprocal_rank():
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, ["b", "d"], 1) == 0
    assert recall_at_k(ranked, ["b", "d"], 2) == 0.5
    assert recall_at_k(ranked, ["b", "d"], 4) == 1
    assert reciprocal_rank(ranked, ["c", "d"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, ["z"]) == 0


def test_every_label_names_a_real_section_and_every_letter_is_labelled():
    sections = {f"{c.source}#{c.heading}" for c in Retriever().chunks}
    for case in CASES:
        assert case["relevant"], case["file"]
        assert set(case["relevant"]) <= sections, case["file"]
    expected = json.loads((GOLD.parent / "expected.json").read_text(encoding="utf-8"))["cases"]
    assert {c["file"] for c in CASES} == {c["file"] for c in expected}


def test_retrieval_does_not_regress():
    # BM25 is deterministic, so CI fails if a change to the retriever or the knowledge
    # base drops recall below what was measured when this eval was added (93% / 0.97).
    overall = evaluate_retrieval(Retriever(), CASES)["splits"]["all"]
    assert overall["cases"] == len(CASES)
    assert overall["recall@6"] >= 0.93
    assert overall["mrr"] >= 0.95
