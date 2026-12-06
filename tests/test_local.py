import json

import pytest

from claimback.config import make_client, provider
from claimback.demo import HeuristicClient
from claimback.local import LocalModelError, OllamaClient, inline_refs, output_schema
from claimback.models import AppealDraft, DenialExtraction, Passage

GOOD = json.dumps({"denial_reason_text": "Not medically necessary.", "plan_type": "employer"})
ENV_VARS = ("CLAIMBACK_PROVIDER", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAIMBACK_DEMO")


class Scripted(OllamaClient):
    """OllamaClient whose server replies are scripted."""

    def __init__(self, replies, **kw):
        super().__init__(model="hermes3:8b", host="http://localhost:11434", **kw)
        self.replies = list(replies)
        self.payloads = []

    def _post(self, payload):
        self.payloads.append(payload)
        return {"message": {"content": self.replies.pop(0)}}


def test_inline_refs_flattens_enum_definitions():
    schema = inline_refs(DenialExtraction.model_json_schema())
    assert "$defs" not in json.dumps(schema)
    assert "$ref" not in json.dumps(schema)
    assert "employer" in json.dumps(schema["properties"]["plan_type"])


def test_output_schema_requires_every_field_but_keeps_null_allowed():
    schema = output_schema(DenialExtraction)
    assert set(schema["required"]) == set(schema["properties"])
    assert {"type": "null"} in schema["properties"]["claim_number"]["anyOf"]
    nested = output_schema(AppealDraft)["properties"]["evidence_checklist"]["items"]
    assert set(nested["required"]) == {"item", "why", "who_provides"}


def test_extract_sends_schema_constrained_request():
    client = Scripted([GOOD])
    result = client.extract(text="Claim Number: X1")
    assert result.plan_type.value == "employer"
    payload = client.payloads[0]
    assert payload["model"] == "hermes3:8b"
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0
    assert payload["format"]["type"] == "object"
    assert "<denial_letter>" in payload["messages"][1]["content"]


def test_retries_once_on_invalid_output():
    client = Scripted(["not json", GOOD])
    assert client.extract(text="letter").denial_reason_text == "Not medically necessary."
    assert len(client.payloads) == 2


def test_retries_a_repetition_loop_with_a_nudge():
    class Looping(Scripted):
        def _post(self, payload):
            self.payloads.append(dict(payload, options=dict(payload["options"])))
            if len(self.payloads) == 1:
                raise LocalModelError('Ollama returned 500: {"error":"token repeat limit reached"}')
            return {"message": {"content": GOOD}}

    client = Looping([])
    assert client.extract(text="letter").plan_type.value == "employer"
    first, second = (p["options"] for p in client.payloads)
    assert first["temperature"] == 0
    assert second["temperature"] > 0 and second["repeat_penalty"] > 1


def test_other_server_errors_are_not_retried():
    class Broken(Scripted):
        def _post(self, payload):
            self.payloads.append(payload)
            raise LocalModelError("Ollama returned 404: model not found")

    client = Broken([])
    with pytest.raises(LocalModelError, match="404"):
        client.extract(text="letter")
    assert len(client.payloads) == 1


def test_gives_up_after_max_attempts():
    client = Scripted(["{}", "{}"])
    with pytest.raises(LocalModelError):
        client.extract(text="letter")


def test_rejects_documents():
    with pytest.raises(ValueError):
        Scripted([]).extract(document=b"%PDF", media_type="application/pdf")


def test_draft_uses_shared_prompt():
    reply = json.dumps({"letter": "Per [S1].", "cited_ids": ["S1"]})
    client = Scripted([reply])
    draft = client.draft(
        extraction=DenialExtraction(claim_number="C-9", denial_reason_text="x"),
        passages=[Passage(id="S1", source="a.md", heading="H", text="body")],
        deadlines=[],
    )
    assert isinstance(draft, AppealDraft)
    assert '<source id="S1"' in client.payloads[0]["messages"][1]["content"]


def test_unreachable_server_gives_a_clear_error():
    client = OllamaClient(host="http://127.0.0.1:9", timeout=2)
    with pytest.raises(LocalModelError, match="Can't reach Ollama"):
        client.extract(text="letter")


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"CLAIMBACK_PROVIDER": "ollama"}, "ollama"),
        ({"CLAIMBACK_PROVIDER": "OLLAMA", "ANTHROPIC_API_KEY": "k"}, "ollama"),
        ({"ANTHROPIC_API_KEY": "k"}, "claude"),
        ({"ANTHROPIC_API_KEY": "k", "CLAIMBACK_DEMO": "1"}, "demo"),
        ({}, "demo"),
    ],
)
def test_provider_selection(monkeypatch, env, expected):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert provider() == expected


def test_invalid_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("CLAIMBACK_PROVIDER", "gpt")
    with pytest.raises(ValueError):
        provider()


def test_make_client_builds_each_backend():
    assert isinstance(make_client("demo"), HeuristicClient)
    assert isinstance(make_client("ollama"), OllamaClient)
