"""HTTP API and web UI."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from . import __version__
from .config import load_env, make_client, provider
from .ics import deadline_ics, ics_filename
from .letter_pdf import letter_pdf
from .llm import LLMClient, RefusalError
from .local import LocalModelError
from .metrics import METRICS, log_to_stderr
from .models import AnalysisResult, Deadline, Passage
from .pipeline import analyze

STATIC_DIR = Path(__file__).parent / "static"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"application/pdf", "image/png", "image/jpeg", "image/webp", "text/plain"}
# Analyses that may run at once. The rest wait here, not at the model, where a long queue
# would use up the request timeout.
MAX_ANALYSES = 4
_analysis_slots = asyncio.Semaphore(MAX_ANALYSES)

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


def _long_date(d: date) -> str:
    return f"{d:%B} {d.day}, {d.year}"


@app.get("/api/sample")
def sample() -> dict[str, str]:
    path = SAMPLES_DIR / "medical-necessity-mri.txt"
    if not path.exists():
        raise HTTPException(404, "Sample not found.")
    # The file keeps fixed dates because the evals score against them. The demo gets recent
    # ones, or its deadline would read "passed" and offer no calendar button.
    notice = date.today() - timedelta(days=14)
    text = path.read_text(encoding="utf-8")
    text = text.replace("March 2, 2026", _long_date(notice))
    text = text.replace("February 10, 2026", _long_date(notice - timedelta(days=20)))
    return {"text": text}


@app.post("/api/analyze", response_model=AnalysisResult)
async def analyze_denial(
    text: str | None = Form(None),
    notes: str | None = Form(None),
    file: UploadFile | None = File(None),
    llm: LLMClient = Depends(get_llm),
) -> AnalysisResult:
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

    try:
        # `analyze` blocks for as long as the model takes. In a thread, the server keeps
        # answering everyone else in the meantime.
        async with _analysis_slots:
            return await run_in_threadpool(
                analyze,
                llm,
                text=text,
                document=document,
                media_type=media_type,
                patient_notes=notes,
            )
    except RefusalError as e:
        raise HTTPException(422, str(e)) from e
    except LocalModelError as e:
        raise HTTPException(503, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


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
