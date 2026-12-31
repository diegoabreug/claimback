import json
import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from claimback import metrics
from claimback.api import app, get_llm
from claimback.demo import HeuristicClient
from claimback.llm import ClaudeClient, RefusalError
from claimback.local import LocalModelError, OllamaClient
from claimback.metrics import Metrics, estimate_cost
from claimback.models import AppealDraft, DenialExtraction
from claimback.pipeline import analyze

SECRETS = ("Jordan", "Rivera", "ZZ-998877", "fibromyalgia", "acupuncture")
LETTER = (
    "Member: Jordan Rivera\nClaim Number: ZZ-998877\n"
    "Reason for Denial: treatment for fibromyalgia is not medically necessary."
)
NOTES = "I tried acupuncture for 8 weeks."
EXTRACTION = {"denial_reason_text": "fibromyalgia care", "claim_number": "ZZ-998877"}
# Cites a real source and asks for the records, so no revision is needed.
DRAFT = {
    "letter": "Re: ZZ-998877. I appeal [S1]. Please send my claim file and the criteria [S1].",
    "cited_ids": ["S1"],
    "evidence_checklist": [],
    "next_steps": [],
}


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    store = Metrics()
    monkeypatch.setattr(metrics, "METRICS", store)
    monkeypatch.setattr("claimback.api.METRICS", store)
    return store


@pytest.fixture
def records(caplog):
    caplog.set_level(logging.INFO, logger="claimback.metrics")
    return lambda: [
        json.loads(r.getMessage()) for r in caplog.records if r.name == "claimback.metrics"
    ]


class LocalReplies(OllamaClient):
    def __init__(self, *contents):
        super().__init__(model="hermes3:8b", host="http://localhost:11434")
        self.contents = list(contents)

    def _post(self, payload):
        content = self.contents.pop(0)
        if isinstance(content, Exception):
            raise content
        return {"message": {"content": content}, "prompt_eval_count": 900, "eval_count": 100}


def usage(tokens_in, tokens_out, **extra):
    return SimpleNamespace(input_tokens=tokens_in, output_tokens=tokens_out, **extra)


def claude(*responses):
    queue = list(responses)
    messages = SimpleNamespace(parse=lambda **_: queue.pop(0))
    fake = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return ClaudeClient(client=fake, model="claude-opus-5-5")


def reply(parsed, used, model="claude-opus-5-5", stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, parsed_output=parsed, usage=used, model=model)


def test_an_analysis_logs_tokens_latency_and_cost_per_call(records):
    llm = claude(
        reply(DenialExtraction(**EXTRACTION), usage(1000, 200)),
        reply(AppealDraft(**DRAFT), usage(3000, 1000)),
    )
    analyze(llm, text=LETTER)
    (record,) = records()
    assert [c["stage"] for c in record["calls"]] == ["extract", "draft"]
    assert all(c["seconds"] >= 0 and c["error"] is None for c in record["calls"])
    assert (record["input_tokens"], record["output_tokens"]) == (4000, 1200)
    # 4,000 in at $4 and 1,200 out at $20 per million tokens.
    assert record["cost_usd"] == pytest.approx(0.04)


def test_fallback_attempts_are_all_counted_at_their_own_price(records):
    attempts = [
        usage(1000, 50, model="claude-opus-5-5"),
        usage(1000, 200, model="claude-opus-4-8"),
    ]
    llm = claude(
        reply(
            DenialExtraction(**EXTRACTION),
            usage(1000, 200, iterations=attempts),
            model="claude-opus-4-8",
        ),
        reply(AppealDraft(**DRAFT), usage(0, 0)),
    )
    analyze(llm, text=LETTER)
    call = records()[0]["calls"][0]
    assert call["model"] == "claude-opus-4-8"
    assert (call["input_tokens"], call["output_tokens"]) == (2000, 250)
    assert call["cost_usd"] == pytest.approx(0.005 + 0.010)


def test_cached_tokens_are_logged_and_priced(records, fresh):
    # The first draft doesn't cite anything, so it is sent back: the second drafting call
    # reads what the first one wrote. The API's input_tokens leaves both parts out.
    uncited = {**DRAFT, "letter": "Re: ZZ-998877. I appeal.", "cited_ids": []}
    llm = claude(
        reply(DenialExtraction(**EXTRACTION), usage(1000, 0)),
        reply(AppealDraft(**uncited), usage(0, 0, cache_creation_input_tokens=2000)),
        reply(AppealDraft(**DRAFT), usage(500, 0, cache_read_input_tokens=2000)),
    )
    analyze(llm, text=LETTER)
    (record,) = records()
    _, first, second = record["calls"]
    assert (first["input_tokens"], first["cache_write_tokens"]) == (2000, 2000)
    assert (second["input_tokens"], second["cache_read_tokens"]) == (2500, 2000)
    assert first["cost_usd"] == pytest.approx(2000 * 5.00 / 1e6)
    assert second["cost_usd"] == pytest.approx((500 * 4.00 + 2000 * 0.20) / 1e6)
    assert record["cache_hit_rate"] == round(2000 / 5500, 3)
    draft_stage = fresh.summary()["model_calls"][0]
    assert draft_stage["stage"] == "draft"
    assert draft_stage["cache_hit_rate"] == round(2000 / 4500, 3)


def test_no_tokens_means_no_hit_rate(fresh):
    assert fresh.summary()["cache_hit_rate"] is None


def test_unknown_prices_are_reported_not_treated_as_free(records):
    assert estimate_cost("claude-future-9", 1000, 1000) is None
    llm = claude(
        reply(DenialExtraction(**EXTRACTION), usage(10, 10), model="claude-future-9"),
        reply(AppealDraft(**DRAFT), usage(10, 10)),
    )
    analyze(llm, text=LETTER)
    assert records()[0]["unpriced_calls"] == 1


def test_local_retries_are_separate_calls_and_free(records):
    llm = LocalReplies("fibromyalgia, not json", json.dumps(EXTRACTION), json.dumps(DRAFT))
    analyze(llm, text=LETTER)
    (record,) = records()
    assert [c["error"] for c in record["calls"]] == ["ValidationError", None, None]
    assert record["input_tokens"] == 2700
    assert record["cost_usd"] == 0 and record["unpriced_calls"] == 0


def test_nothing_from_the_letter_or_notes_is_logged(caplog, fresh):
    caplog.set_level(logging.DEBUG)
    analyze(
        LocalReplies(json.dumps(EXTRACTION), json.dumps(DRAFT)), text=LETTER, patient_notes=NOTES
    )
    # Validation errors quote the model's output, and server errors can quote anything.
    with pytest.raises(LocalModelError, match="fibromyalgia"):
        analyze(LocalReplies(*['{"plan_type": "fibromyalgia"}'] * 2), text=LETTER)
    with pytest.raises(LocalModelError, match="Jordan"):
        analyze(LocalReplies(LocalModelError("500: Jordan Rivera")), text=LETTER)
    logged = caplog.text + json.dumps(fresh.summary())
    assert logged.count('"event": "analysis"') == 3
    for secret in SECRETS:
        assert secret not in logged


def test_a_refusal_is_logged_as_a_failed_analysis(records, fresh):
    with pytest.raises(RefusalError):
        analyze(claude(reply(None, usage(500, 0), stop_reason="refusal")), text=LETTER)
    (record,) = records()
    assert record["error"] == record["calls"][0]["error"] == "RefusalError"
    assert record["input_tokens"] == 500
    assert fresh.summary()["failed"] == 1


def test_calls_outside_an_analysis_are_not_recorded(records, fresh):
    LocalReplies(json.dumps(DRAFT)).structured(system="s", user="u", schema=AppealDraft)
    assert records() == [] and fresh.summary()["analyses"] == 0


def test_summary_percentiles_and_limit():
    store = Metrics(keep=20)
    for n in range(1, 31):
        store.add(metrics.Analysis(seconds=float(n)))
    summary = store.summary()
    assert summary["analyses"] == 20  # 11 to 30: the oldest ten were dropped
    assert summary["latency_seconds"] == {"p50": 20.0, "p95": 29.0}


def test_metrics_endpoint_counts_analyses():
    app.dependency_overrides[get_llm] = lambda: LocalReplies(
        json.dumps(EXTRACTION), json.dumps(DRAFT)
    )
    try:
        client = TestClient(app)
        empty = client.get("/api/metrics").json()
        assert empty["analyses"] == 0 and empty["latency_seconds"]["p50"] is None
        assert client.post("/api/analyze", data={"text": LETTER}).status_code == 200
        body = client.get("/api/metrics").json()
    finally:
        app.dependency_overrides.clear()
    assert body["analyses"] == 1 and body["failed"] == 0
    assert [(c["stage"], c["calls"]) for c in body["model_calls"]] == [("draft", 1), ("extract", 1)]


def test_demo_mode_makes_no_model_calls(records):
    analyze(HeuristicClient(), text=LETTER)
    assert records()[0]["calls"] == []
