from types import SimpleNamespace

import pytest

from claimback.llm import FALLBACK_BETA, ClaudeClient, RefusalError, format_sources
from claimback.models import AppealDraft, DenialExtraction, DenialFacts, Passage


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def client_returning(stop_reason="end_turn", parsed=None):
    messages = FakeMessages(SimpleNamespace(stop_reason=stop_reason, parsed_output=parsed))
    fake = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return ClaudeClient(client=fake, model="claude-opus-5-5"), messages


def test_extract_sends_structured_request_with_fallbacks():
    parsed = DenialExtraction(denial_reason_text="x")
    claude, messages = client_returning(parsed=parsed)
    assert claude.extract(text="Claim Number: ABC12345") == parsed
    call = messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_format"] is DenialFacts
    assert call["betas"] == [FALLBACK_BETA]
    assert call["fallbacks"] == "default"
    assert "<denial_letter>" in call["messages"][0]["content"][0]["text"]


def test_extract_attaches_pdf_as_document_block():
    claude, messages = client_returning(parsed=DenialExtraction(denial_reason_text="x"))
    claude.extract(document=b"%PDF-1.7", media_type="application/pdf")
    block = messages.calls[0]["messages"][0]["content"][0]
    assert block["type"] == "document"
    assert block["source"]["media_type"] == "application/pdf"


def test_unsupported_file_type_is_rejected():
    claude, _ = client_returning(parsed=DenialExtraction(denial_reason_text="x"))
    with pytest.raises(ValueError):
        claude.extract(document=b"...", media_type="application/zip")


def test_refusal_raises():
    claude, _ = client_returning(stop_reason="refusal")
    with pytest.raises(RefusalError):
        claude.extract(text="letter")


def test_truncated_output_raises():
    claude, _ = client_returning(stop_reason="max_tokens")
    with pytest.raises(RuntimeError):
        claude.extract(text="letter")


def test_draft_prompt_contains_sources_and_facts():
    claude, messages = client_returning(parsed=AppealDraft(letter="[S1]"))
    claude.draft(
        extraction=DenialExtraction(claim_number="C-123", denial_reason_text="x"),
        passages=[Passage(id="S1", source="a.md", heading="H", text="body")],
        deadlines=[],
        patient_notes="Tried physical therapy for 8 weeks.",
    )
    prompt = messages.calls[0]["messages"][0]["content"][0]["text"]
    assert '<source id="S1"' in prompt and "C-123" in prompt and "8 weeks" in prompt
    assert messages.calls[0]["output_config"] == {"effort": "high"}


def test_format_sources():
    out = format_sources([Passage(id="S2", source="b.md", heading="Head", text="Body")])
    assert out.startswith('<source id="S2" title="Head" file="b.md">')
