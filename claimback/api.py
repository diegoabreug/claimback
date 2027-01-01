"""HTTP API and web UI."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import load_env, make_client, provider
from .ics import deadline_ics, ics_filename
from .letter_pdf import letter_pdf
from .llm import LLMClient, RefusalError
from .local import LocalModelError
from .metrics import METRICS, log_to_stderr
from .models import AnalysisResult, Deadline, Passage
from .pipeline import Progress, analyze
from .spanish import MONTHS

STATIC_DIR = Path(__file__).parent / "static"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"application/pdf", "image/png", "image/jpeg", "image/webp", "text/plain"}
# Analyses that may run at once. The rest wait here, not at the model, where a long queue
# would use up the request timeout.
MAX_ANALYSES = 4
_analysis_slots = asyncio.Semaphore(MAX_ANALYSES)
_running: set[asyncio.Task[None]] = set()
# Proxies drop a stream that stays silent, and a model can think for a while.
KEEP_ALIVE_SECONDS = 15

load_env()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    log_to_stderr()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="ClaimBack",
    version=__version__,
    description="AI copilot for appealing health-insurance claim denials.",
)


@lru_cache(maxsize=1)
def get_llm() -> LLMClient:
    return make_client()


@app.get("/api/health")
def health() -> dict[str, object]:
    name = provider()
    return {
        "status": "ok",
        "version": __version__,
        "provider": name,
        "demo_mode": name == "demo",
    }


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    """Latency, tokens and estimated cost since this process started. No patient data."""
    return METRICS.summary()


def _long_date(d: date, lang: str = "en") -> str:
    if lang == "es":
        return f"{d.day} de {list(MONTHS)[d.month - 1]} de {d.year}"
    return f"{d:%B} {d.day}, {d.year}"


# File, date of the notice and date of service, as written in the file.
SAMPLES = {
    "en": ("medical-necessity-mri.txt", "March 2, 2026", "February 10, 2026"),
    "es": (
        "spanish/necesidad-medica-fisioterapia.txt",
        "9 de marzo de 2026",
        "17 de febrero de 2026",
    ),
}


@app.get("/api/sample")
def sample(lang: Literal["en", "es"] = "en") -> dict[str, str]:
    name, notice_date, service_date = SAMPLES[lang]
    path = SAMPLES_DIR / name
    if not path.exists():
        raise HTTPException(404, "Sample not found.")
    # The file keeps fixed dates because the evals score against them. The demo gets recent
    # ones, or its deadline would read "passed" and offer no calendar button.
    notice = date.today() - timedelta(days=14)
    text = path.read_text(encoding="utf-8")
    text = text.replace(notice_date, _long_date(notice, lang))
    text = text.replace(service_date, _long_date(notice - timedelta(days=20), lang))
    return {"text": text}


@dataclass
class Submission:
    """What the patient sent, checked and read into memory."""

    text: str | None
    document: bytes | None
    media_type: str | None
    notes: str | None


async def read_submission(
    text: str | None = Form(None),
    notes: str | None = Form(None),
    file: UploadFile | None = File(None),
) -> Submission:
    document: bytes | None = None
    media_type: str | None = None

    if file is not None and file.filename:
        media_type = file.content_type or ""
        if media_type not in ALLOWED_TYPES:
            raise HTTPException(415, f"Unsupported file type: {media_type}")
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is larger than 10 MB.")
        if media_type == "text/plain":
            text = data.decode("utf-8", errors="replace")
        else:
            document = data

    if not (text and text.strip()) and document is None:
        raise HTTPException(422, "Paste the denial letter or upload a file.")
    return Submission(text, document, media_type, notes)


async def _analyze(
    llm: LLMClient, sent: Submission, progress: Progress | None = None
) -> AnalysisResult:
    """Run the pipeline in a worker thread, once there is a free slot.

    `analyze` blocks for as long as the model takes. In a thread, the server keeps
    answering everyone else in the meantime.
    """
    async with _analysis_slots:
        if progress is not None:
            progress("reading", {})
        return await run_in_threadpool(
            analyze,
            llm,
            text=sent.text,
            document=sent.document,
            media_type=sent.media_type,
            patient_notes=sent.notes,
            progress=progress,
        )


@app.post("/api/analyze", response_model=AnalysisResult)
async def analyze_denial(
    sent: Submission = Depends(read_submission), llm: LLMClient = Depends(get_llm)
) -> AnalysisResult:
    try:
        return await _analyze(llm, sent)
    except RefusalError as e:
        raise HTTPException(422, str(e)) from e
    except LocalModelError as e:
        raise HTTPException(503, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


class ClientGone(Exception):
    """The browser closed the stream, so nobody is waiting for the letter."""


def _sse(event: str, data: Any) -> str:
    # JSON escapes line breaks, so the data always fits on one line.
    return f"event: {event}\ndata: {json.dumps(jsonable_encoder(data))}\n\n"


async def _events(llm: LLMClient, sent: Submission) -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    gone = threading.Event()
    shown = ""

    def progress(step: str, data: dict[str, Any]) -> None:
        """Runs in the worker thread. Raising here is what stops the model."""
        nonlocal shown
        if gone.is_set():
            raise ClientGone
        if step == "letter":
            text = data["text"]
            # Send only what is new, unless the model started the letter over.
            fresh = not text.startswith(shown)
            data = {"text": text if fresh else text[len(shown) :], "restart": fresh}
            shown = text
        # Encoded here because the pipeline goes on editing some of these objects.
        loop.call_soon_threadsafe(queue.put_nowait, _sse(step, data))

    async def run() -> None:
        message = ""
        try:
            message = _sse("result", await _analyze(llm, sent, progress))
        except ClientGone:
            pass
        except (RefusalError, LocalModelError, ValueError) as e:
            message = _sse("error", {"detail": str(e)})
        except Exception:
            # Not shown or logged in full: the message could quote the letter. The metrics
            # record has the type of the error.
            message = _sse("error", {"detail": "Something went wrong. Please try again."})
        queue.put_nowait(message)
        queue.put_nowait(None)

    task = asyncio.create_task(run())
    _running.add(task)  # the event loop alone would not keep it alive
    task.add_done_callback(_running.discard)
    try:
        yield _sse("queued", {})
        while True:
            try:
                message = await asyncio.wait_for(queue.get(), KEEP_ALIVE_SECONDS)
            except TimeoutError:
                message = ": still working\n\n"  # a comment, which browsers ignore
            if message is None:
                return
            yield message
    finally:
        gone.set()


@app.post("/api/analyze/stream", response_class=StreamingResponse)
async def analyze_denial_stream(
    sent: Submission = Depends(read_submission), llm: LLMClient = Depends(get_llm)
) -> StreamingResponse:
    """Same input as `/api/analyze`, answered with Server-Sent Events as the work happens."""
    return StreamingResponse(
        _events(llm, sent),
        media_type="text/event-stream",
        # The letter is private, and a proxy that buffers would hold back the stream.
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


class CalendarRequest(BaseModel):
    """A deadline from an analysis, sent back to be turned into a calendar file.

    Sent as a POST body, not a link, so the claim number never lands in a URL or a log.
    """

    deadline: Deadline
    insurer: str | None = None
    claim_number: str | None = None


@app.post("/api/calendar", response_class=Response)
def calendar_file(req: CalendarRequest) -> Response:
    if req.deadline.due is None:
        raise HTTPException(422, "This deadline has no date to put on a calendar.")
    body = deadline_ics(req.deadline, insurer=req.insurer, claim_number=req.claim_number)
    return Response(
        body,
        media_type="text/calendar; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{ics_filename(req.deadline)}"'},
    )


class LetterPdfRequest(BaseModel):
    """The drafted letter, sent back as a POST body so it never lands in a URL or a log."""

    letter: str = Field(..., min_length=1, max_length=50_000)
    claim_number: str | None = None
    insurer: str | None = None
    passages: list[Passage] = Field(default_factory=list)


@app.post("/api/letter.pdf", response_class=Response)
def letter_pdf_file(req: LetterPdfRequest) -> Response:
    try:
        body = letter_pdf(
            req.letter,
            claim_number=req.claim_number,
            insurer=req.insurer,
            passages=req.passages,
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return Response(
        body,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="appeal-letter.pdf"'},
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/i18n.js", include_in_schema=False)
def translations() -> FileResponse:
    # Checked for changes on every load, so the page never runs with texts from an old version.
    headers = {"Cache-Control": "no-cache"}
    return FileResponse(STATIC_DIR / "i18n.js", media_type="text/javascript", headers=headers)
