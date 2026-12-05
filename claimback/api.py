"""HTTP API and web UI."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from . import __version__
from .demo import HeuristicClient
from .llm import ClaudeClient, LLMClient, RefusalError
from .models import AnalysisResult
from .pipeline import analyze

STATIC_DIR = Path(__file__).parent / "static"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"application/pdf", "image/png", "image/jpeg", "image/webp", "text/plain"}

app = FastAPI(
    title="ClaimBack",
    version=__version__,
    description="AI copilot for appealing health-insurance claim denials.",
)


def demo_mode() -> bool:
    return os.environ.get("CLAIMBACK_DEMO") == "1" or not (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    )


@lru_cache(maxsize=1)
def get_llm() -> LLMClient:
    return HeuristicClient() if demo_mode() else ClaudeClient()


@app.get("/api/health")
def health() -> dict[str, object]:
    return {"status": "ok", "version": __version__, "demo_mode": demo_mode()}


@app.get("/api/sample")
def sample() -> dict[str, str]:
    path = SAMPLES_DIR / "medical-necessity-mri.txt"
    if not path.exists():
        raise HTTPException(404, "Sample not found.")
    return {"text": path.read_text(encoding="utf-8")}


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
        return analyze(
            llm,
            text=text,
            document=document,
            media_type=media_type,
            patient_notes=notes,
        )
    except RefusalError as e:
        raise HTTPException(422, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
