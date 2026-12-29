"""`LLMClient` backed by a local model served by Ollama (default: Hermes 3 8B).

Nothing leaves the machine, which makes this the most private way to run ClaimBack.
Output is constrained with Ollama's JSON-schema structured outputs and then validated
with the same Pydantic models the Claude client uses, with one retry on invalid output.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .llm import DRAFT_SYSTEM, EXTRACT_SYSTEM, build_draft_prompt
from .metrics import track_call
from .models import AppealDraft, Deadline, DenialExtraction, DenialFacts, Passage
from .streaming import LetterStream, OnLetter

DEFAULT_LOCAL_MODEL = "hermes3:8b"
DEFAULT_HOST = "http://localhost:11434"

T = TypeVar("T", bound=BaseModel)


class LocalModelError(RuntimeError):
    """The local model server is unreachable or returned unusable output."""


def inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve `$ref`s into `$defs` so grammar-based decoders get a flat schema."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                target = defs[node["$ref"].rsplit("/", 1)[-1]]
                merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
                return walk(merged)
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def require_all(schema: dict[str, Any]) -> dict[str, Any]:
    """Mark every object property as required (nullable fields still accept null).

    Grammar-constrained decoders treat non-required properties as optional and small
    models then skip them entirely. Requiring every key forces an explicit answer.
    """
    if isinstance(schema, dict):
        out = {k: require_all(v) for k, v in schema.items()}
        if out.get("type") == "object" and "properties" in out:
            out["required"] = list(out["properties"])
        return out
    if isinstance(schema, list):
        return [require_all(v) for v in schema]
    return schema


def output_schema(model: type[BaseModel]) -> dict[str, Any]:
    return require_all(inline_refs(model.model_json_schema()))


def ollama_host(host: str | None = None) -> str:
    host = (host or os.environ.get("OLLAMA_HOST", DEFAULT_HOST)).rstrip("/")
    return host if host.startswith("http") else f"http://{host}"


@contextmanager
def _open(host: str, path: str, payload: dict[str, Any], timeout: float) -> Iterator[Any]:
    req = urllib.request.Request(
        f"{host}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            yield resp
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise LocalModelError(f"Ollama returned {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise LocalModelError(
            f"Can't reach Ollama at {host}. Is it running? (`ollama serve`)"
        ) from e


def post_json(host: str, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    with _open(host, path, payload, timeout) as resp:
        return json.loads(resp.read())


def post_stream(
    host: str, path: str, payload: dict[str, Any], timeout: float
) -> Iterator[dict[str, Any]]:
    """One JSON object per line, as Ollama sends them. The last has the token counts."""
    with _open(host, path, payload, timeout) as resp:
        for line in resp:
            if not line.strip():
                continue
            part = json.loads(line)
            if "error" in part:  # the status was already 200 when it went wrong
                raise LocalModelError(f"Ollama returned an error: {str(part['error'])[:300]}")
            yield part


DEFAULT_EMBED_MODEL = "nomic-embed-text"


class OllamaEmbedder:
    """Sentence embeddings from a local Ollama model, for `VectorRetriever`.

    nomic-embed-text is trained with task prefixes, so documents and queries are
    embedded with different ones; other models get the text as is.
    """

    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 120):
        self.model = model or os.environ.get("CLAIMBACK_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.host = ollama_host(host)
        self.timeout = timeout
        nomic = self.model.startswith("nomic-embed")
        self._doc_prefix = "search_document: " if nomic else ""
        self._query_prefix = "search_query: " if nomic else ""

    def _embed(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": texts}
        return post_json(self.host, "/api/embed", payload, self.timeout)["embeddings"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self._doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._query_prefix + text])[0]


class OllamaClient:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout: float = 300.0,
        max_attempts: int = 2,
        think: bool | None = None,
    ):
        self.model = model or os.environ.get("CLAIMBACK_LOCAL_MODEL", DEFAULT_LOCAL_MODEL)
        self.host = ollama_host(host)
        self.timeout = timeout
        self.max_attempts = max_attempts
        # Reasoning models (Qwen 3) think before answering unless told not to. None
        # leaves the field out, for models such as Hermes that don't support it.
        self.think = think

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        return post_json(self.host, "/api/chat", payload, self.timeout)

    def _post_streaming(self, payload: dict[str, Any], on_letter: OnLetter) -> dict[str, Any]:
        """Like `_post`, and returns the same reply, but reports the letter on the way."""
        letter, content = LetterStream(on_letter), ""
        reply: dict[str, Any] = {}
        for reply in post_stream(self.host, "/api/chat", payload, self.timeout):
            piece = reply.get("message", {}).get("content", "")
            content += piece
            letter.add(piece)
        return {**reply, "message": {"content": content}}

    def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        stage: str = "other",
        on_letter: OnLetter | None = None,
    ) -> T:
        """One prompt, one schema-validated answer. Also used by the LLM judge."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": output_schema(schema),
            "stream": on_letter is not None,
        }
        if self.think is not None:
            payload["think"] = self.think
        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            payload["options"] = self._options(attempt)
            try:
                # One record per attempt, so a retry shows up in the metrics.
                with track_call(stage, self.model) as call:
                    call.cost_usd = 0.0  # it runs on this machine
                    if on_letter is None:
                        reply = self._post(payload)
                    else:
                        reply = self._post_streaming(payload, on_letter)
                    call.input_tokens = reply.get("prompt_eval_count", 0)
                    call.output_tokens = reply.get("eval_count", 0)
                    content = reply.get("message", {}).get("content", "")
                    return schema.model_validate_json(content)
            except ValidationError as e:
                last_error = e
            except LocalModelError as e:
                # Small models can loop under constrained decoding; Ollama then aborts.
                if "repeat" not in str(e):
                    raise
                last_error = e
        raise LocalModelError(f"{self.model} returned invalid {schema.__name__}: {last_error}")

    @staticmethod
    def _options(attempt: int) -> dict[str, Any]:
        """Deterministic first try; a retry nudges the model out of a repetition loop."""
        options: dict[str, Any] = {"num_ctx": 8192, "num_predict": 2048}
        if attempt == 0:
            options["temperature"] = 0
        else:
            options.update(temperature=0.4, repeat_penalty=1.15)
        return options

    def extract(
        self,
        *,
        text: str | None = None,
        document: bytes | None = None,
        media_type: str | None = None,
    ) -> DenialExtraction:
        if document is not None:
            raise ValueError(
                "No text could be read from this file (a scan or photo?). Paste the "
                "letter's text or install OCR; the local model reads text only."
            )
        if not text:
            raise ValueError("Provide denial text.")
        user = f"<denial_letter>\n{text}\n</denial_letter>\n\nExtract the denial facts as JSON."
        facts = self.structured(
            system=EXTRACT_SYSTEM, user=user, schema=DenialFacts, stage="extract"
        )
        return DenialExtraction(**facts.model_dump())

    def draft(
        self,
        *,
        extraction: DenialExtraction,
        passages: list[Passage],
        deadlines: list[Deadline],
        patient_notes: str | None = None,
        feedback: str | None = None,
        on_letter: OnLetter | None = None,
    ) -> AppealDraft:
        user = build_draft_prompt(extraction, passages, deadlines, patient_notes, feedback)
        return self.structured(
            system=DRAFT_SYSTEM,
            user=f"{user} Reply as JSON.",
            schema=AppealDraft,
            stage="draft",
            on_letter=on_letter,
        )
