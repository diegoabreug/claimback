"""The letter streams as it is written, and nothing unchecked is passed off as final."""

import asyncio
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import anthropic
import pytest
from fastapi.testclient import TestClient

from claimback import api, local
from claimback.demo import HeuristicClient
from claimback.llm import ClaudeClient, RefusalError
from claimback.local import LocalModelError, OllamaClient
from claimback.models import AppealDraft, DenialExtraction, Passage
from claimback.streaming import LetterStream, partial_letter

DENIAL = "Claim Number: ABC-12345\nReason for Denial: Not covered."
LETTER = 'Dear "Acme",\n\nI appeal claim caf\u00e9 \U0001f600 \\ [S1].\n\nSincerely'
DRAFT_ARGS = dict(
    extraction=DenialExtraction(claim_number="C-9", denial_reason_text="x"),
    passages=[Passage(id="S1", source="a.md", heading="H", text="body")],
    deadlines=[],
)


def draft_json(letter=LETTER):
    return json.dumps({"letter": letter, "cited_ids": ["S1"]})


def pieces(text, size=7):
    return [text[i : i + size] for i in range(0, len(text), size)]


# --- reading unfinished JSON


def test_every_cut_of_the_json_gives_the_start_of_the_letter():
    raw = draft_json()  # json.dumps escapes the accents, emoji, quotes and line breaks
    seen = [partial_letter(raw[:i]) for i in range(len(raw) + 1)]
    assert all(LETTER.startswith(s) for s in seen)
    assert seen[0] == "" and seen[-1] == LETTER


@pytest.mark.parametrize("raw", ["", "not json", "[1]", '"text"', '{"letter": 3', '{"other": "x'])
def test_output_without_a_letter_is_empty(raw):
    assert partial_letter(raw) == ""


def test_letter_is_reported_only_when_it_grows():
    seen = []
    stream = LetterStream(seen.append)
    for piece in pieces(draft_json(), 1):
        stream.add(piece)
    assert seen[-1] == LETTER
    assert len(seen) == len(set(seen))


# --- Ollama


def ollama_lines(raw, **last):
    parts = [{"message": {"content": p}, "done": False} for p in pieces(raw)]
    return [*parts, {"message": {"content": ""}, "done": True, **last}]


@pytest.fixture
def ollama(monkeypatch):
    """An OllamaClient whose server sends each scripted reply line by line."""
    replies, payloads = [], []

    @contextmanager
    def fake_open(host, path, payload, timeout):
        payloads.append(json.loads(json.dumps(payload)))
        yield [json.dumps(part).encode() + b"\n" for part in replies.pop(0)]

    monkeypatch.setattr(local, "_open", fake_open)
    return OllamaClient(model="hermes3:8b"), replies, payloads


def test_ollama_streams_the_letter(ollama):
    client, replies, payloads = ollama
    replies.append(ollama_lines(draft_json(), prompt_eval_count=10, eval_count=5))
    seen = []
    draft = client.draft(**DRAFT_ARGS, on_letter=seen.append)
    assert payloads[0]["stream"] is True
    assert draft.letter == LETTER == seen[-1]
    assert len(seen) > 3


def test_ollama_loop_partway_through_a_stream_is_retried(ollama):
    client, replies, payloads = ollama
    broken = ollama_lines(draft_json("Dear Dear Dear"))[:3]
    replies.append([*broken, {"error": "token repeat limit reached"}])
    replies.append(ollama_lines(draft_json()))
    seen = []
    assert client.draft(**DRAFT_ARGS, on_letter=seen.append).letter == LETTER
    assert payloads[1]["options"]["temperature"] > 0
    assert seen[-1] == LETTER


def test_other_ollama_stream_errors_are_raised(ollama):
    client, replies, _ = ollama
    replies.append([{"error": "out of memory"}])
    with pytest.raises(LocalModelError, match="out of memory"):
        client.draft(**DRAFT_ARGS, on_letter=lambda _: None)


# --- Claude: the real SDK, talking to a local server


def text_block(index, text):
    start = {"type": "text", "text": ""}
    deltas = [
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": piece},
        }
        for piece in pieces(text)
    ]
    return [
        {"type": "content_block_start", "index": index, "content_block": start},
        *deltas,
        {"type": "content_block_stop", "index": index},
    ]


def claude_events(blocks, stop_reason="end_turn", iterations=None):
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 1},
    }
    usage = {"output_tokens": 50, **({"iterations": iterations} if iterations else {})}
    delta = {"stop_reason": stop_reason, "stop_sequence": None}
    return [
        {"type": "message_start", "message": message},
        *blocks,
        {"type": "message_delta", "delta": delta, "usage": usage},
        {"type": "message_stop"},
    ]


@pytest.fixture
def claude():
    """A ClaudeClient and the function that scripts what its server streams back."""
    script, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if not requests[-1].get("stream"):
                message = claude_events([])[0]["message"]
                content = [{"type": "text", "text": draft_json()}]
                body = json.dumps({**message, "content": content, "stop_reason": "end_turn"})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body.encode())
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in script:
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sdk = anthropic.Anthropic(
        api_key="test", base_url=f"http://127.0.0.1:{server.server_port}", max_retries=0
    )
    yield ClaudeClient(client=sdk, model="claude-opus-5-5"), script, requests
    server.shutdown()
    server.server_close()


def test_claude_streams_the_letter(claude):
    client, script, requests = claude
    script += claude_events(text_block(0, draft_json()))
    seen = []
    draft = client.draft(**DRAFT_ARGS, on_letter=seen.append)
    assert draft == AppealDraft(letter=LETTER, cited_ids=["S1"])
    assert seen[-1] == LETTER and len(seen) > 3
    sent = requests[0]
    assert sent["stream"] is True and sent["fallbacks"] == "default"
    assert sent["output_config"]["effort"] == "high"
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert "letter" in sent["output_config"]["format"]["schema"]["properties"]


def test_a_revision_repeats_the_cached_prompt_exactly(claude):
    """The cache only matches an identical start, and one different byte would miss it.

    The first draft is streamed and the revision isn't, so they take different SDK paths.
    """
    client, script, requests = claude
    script += claude_events(text_block(0, draft_json()))
    client.draft(**DRAFT_ARGS, on_letter=lambda _: None)
    client.draft(**DRAFT_ARGS, feedback="Cite a source.")
    first, revision = requests
    (prompt,) = first["messages"][0]["content"]
    same_prompt, request = revision["messages"][0]["content"]
    assert same_prompt == prompt
    assert prompt["cache_control"] == first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "Cite a source." in request["text"] and "cache_control" not in request
    for part in ("model", "system", "output_config"):
        assert json.dumps(first[part]) == json.dumps(revision[part])


def test_claude_fallback_partway_through_replaces_the_unfinished_letter(claude):
    client, script, _ = claude
    fallback = {
        "type": "fallback",
        "from": {"model": "claude-opus-5-5"},
        "to": {"model": "claude-opus-4-8"},
        "trigger": {"type": "refusal", "category": "bio"},
    }
    script += claude_events(
        [
            *text_block(0, '{"letter": "Unfinished lett'),
            {"type": "content_block_start", "index": 1, "content_block": fallback},
            {"type": "content_block_stop", "index": 1},
            *text_block(2, draft_json()),
        ]
    )
    seen = []
    assert client.draft(**DRAFT_ARGS, on_letter=seen.append).letter == LETTER
    assert "Unfinished lett" in seen
    assert seen[-1] == LETTER


@pytest.mark.parametrize(
    ("stop_reason", "error"), [("refusal", RefusalError), ("max_tokens", RuntimeError)]
)
def test_claude_stream_cut_short_raises_the_right_error(claude, stop_reason, error):
    client, script, _ = claude
    script += claude_events(text_block(0, '{"letter": "Dear'), stop_reason)
    with pytest.raises(error, match="declined|ran out"):
        client.draft(**DRAFT_ARGS, on_letter=lambda _: None)


# --- the endpoint


class Typing(HeuristicClient):
    """Writes the demo letter in pieces, after a false start."""

    def draft(self, *, on_letter=None, **kwargs):
        draft = super().draft(**kwargs)
        if on_letter:
            on_letter("Dear Dear Dear")
            for end in range(1, len(draft.letter) + 1, 40):
                on_letter(draft.letter[:end])
            on_letter(draft.letter)
        return draft


@pytest.fixture
def stream():
    def run(llm, data):
        api.app.dependency_overrides[api.get_llm] = lambda: llm
        response = TestClient(api.app).post("/api/analyze/stream", data=data)
        events = []
        for block in response.text.split("\n\n"):
            if block.startswith("event: "):
                name, body = block.removeprefix("event: ").split("\ndata: ")
                events.append((name, json.loads(body)))
        return response, events

    yield run
    api.app.dependency_overrides.clear()


def test_steps_arrive_in_order_and_end_with_the_full_result(stream):
    response, events = stream(Typing(), {"text": DENIAL})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    names = list(dict.fromkeys(name for name, _ in events))
    assert names == ["queued", "reading", "facts", "sources", "letter", "checking", "result"]
    by_name = dict(events)
    assert by_name["facts"]["extraction"]["claim_number"] == "ABC-12345"
    assert by_name["sources"]["passages"] == by_name["result"]["passages"]
    plain = TestClient(api.app).post("/api/analyze", data={"text": DENIAL}).json()
    assert by_name["result"] == plain


def test_letter_pieces_add_up_even_after_a_restart(stream):
    _, events = stream(Typing(), {"text": DENIAL})
    letter, restarts = "", 0
    for name, data in events:
        if name == "letter":
            restarts += data["restart"]
            letter = data["text"] if data["restart"] else letter + data["text"]
    assert restarts == 1
    assert letter == dict(events)["result"]["draft"]["letter"]


def test_a_failed_check_is_announced(stream):
    class NoCitations(HeuristicClient):
        def draft(self, **kwargs):
            draft = super().draft(**kwargs)
            draft.letter = "Re: ABC-12345. Please reconsider."
            return draft

    _, events = stream(NoCitations(), {"text": DENIAL})
    names = [name for name, _ in events]
    assert names[-3:] == ["checking", "revising", "result"]


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (RefusalError("The model declined."), "The model declined."),
        (LocalModelError("Can't reach Ollama"), "Can't reach Ollama"),
        (RuntimeError("Jane Roe, claim 123"), "Something went wrong. Please try again."),
    ],
)
def test_errors_end_the_stream_without_quoting_the_letter(stream, error, shown):
    class Failing(HeuristicClient):
        def extract(self, **kwargs):
            raise error

    response, events = stream(Failing(), {"text": DENIAL})
    assert events[-1] == ("error", {"detail": shown})
    assert "Jane Roe" not in response.text


def test_bad_input_is_a_plain_http_error(stream):
    response, _ = stream(HeuristicClient(), {"text": "  "})
    assert response.status_code == 422


def test_closing_the_page_stops_the_model(monkeypatch):
    monkeypatch.setattr(api, "_analysis_slots", asyncio.Semaphore(1))
    written = []
    stopped = threading.Event()

    class Endless(HeuristicClient):
        def draft(self, *, on_letter=None, **kwargs):
            try:
                for i in range(500):
                    written.append(i)
                    on_letter("word " * (i + 1))
                    time.sleep(0.01)
            finally:
                stopped.set()

    async def scenario():
        events = api._events(Endless(), api.Submission(DENIAL, None, None, None))
        async for message in events:
            if message.startswith("event: letter"):
                break
        await events.aclose()  # what the server does when the browser goes away
        await asyncio.to_thread(stopped.wait, 3)
        # The slot is free again for the next letter.
        await asyncio.wait_for(api._analysis_slots.acquire(), 3)

    asyncio.run(scenario())
    assert len(written) < 100


def test_a_silent_model_gets_a_keep_alive(monkeypatch, stream):
    monkeypatch.setattr(api, "KEEP_ALIVE_SECONDS", 0.05)

    class Thinking(HeuristicClient):
        def extract(self, **kwargs):
            time.sleep(0.3)
            return super().extract(**kwargs)

    response, events = stream(Thinking(), {"text": DENIAL})
    assert ": still working\n\n" in response.text
    assert events[-1][0] == "result"
