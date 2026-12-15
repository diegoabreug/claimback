"""Uploaded PDFs and photos are read and redacted locally; the file is sent only as a fallback."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from claimback.api import app, get_llm
from claimback.demo import HeuristicClient
from claimback.documents import extract_text, pdf_text
from claimback.pipeline import analyze

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "medical-necessity-mri.txt"
NAME = "Jordan Rivera"


def make_pdf(text: str) -> bytes:
    """A minimal one-page PDF with `text` in its text layer (no PDF library needed)."""
    lines = []
    for line in text.splitlines():
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        lines.append(f"({safe}) Tj T*")
    stream = "BT /F1 9 Tf 11 TL 40 760 Td " + " ".join(lines) + " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    ]
    out, offsets = "%PDF-1.4\n", []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


class RecordingClient(HeuristicClient):
    """The offline client, recording everything the pipeline sends to the model."""

    def __init__(self):
        self.sent: list[str] = []
        self.files: list[bytes] = []

    def extract(self, *, text=None, document=None, media_type=None):
        self.sent.append(text or "")
        if document is not None:
            self.files.append(document)
            return super().extract(text="Claim denied: not medically necessary.")
        return super().extract(text=text)

    def draft(self, **kwargs):
        self.sent.append(repr(kwargs))
        return super().draft(**kwargs)


def test_pdf_text_reads_the_text_layer():
    letter = SAMPLE.read_text(encoding="utf-8")
    text = pdf_text(make_pdf(letter))
    assert text is not None
    assert "NWH-2026-0318842" in text and NAME in text


def test_a_name_in_a_pdf_never_reaches_the_model():
    llm = RecordingClient()
    pdf = make_pdf(SAMPLE.read_text(encoding="utf-8"))
    result = analyze(llm, document=pdf, media_type="application/pdf")

    assert llm.files == []  # the PDF itself was never sent
    assert llm.sent and all(NAME not in s and "Rivera" not in s for s in llm.sent)
    assert result.redactions.get("name", 0) >= 1
    assert "document_sent_unredacted" not in result.adjustments
    # Facts the appeal needs survive redaction.
    assert result.extraction.claim_number == "NWH-2026-0318842"


def test_unreadable_pdf_falls_back_to_the_file_and_says_so():
    llm = RecordingClient()
    scan = make_pdf("")  # no text layer, like a scanned letter
    result = analyze(llm, document=scan, media_type="application/pdf")
    assert llm.files == [scan]
    assert "document_sent_unredacted" in result.adjustments


@pytest.mark.parametrize("blob", [b"", b"not a pdf", b"%PDF-1.4\ngarbage"])
def test_broken_pdfs_yield_no_text_instead_of_crashing(blob):
    assert pdf_text(blob) is None


def test_images_use_ocr_when_tesseract_is_available(monkeypatch):
    letter = SAMPLE.read_text(encoding="utf-8")
    fake_tess = types.SimpleNamespace(image_to_string=lambda image: letter)
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = types.SimpleNamespace(open=lambda f: object())
    monkeypatch.setitem(sys.modules, "pytesseract", fake_tess)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_pil.Image)
    assert NAME in extract_text(b"png bytes", "image/png")


def test_images_without_ocr_yield_no_text(monkeypatch):
    monkeypatch.setitem(sys.modules, "pytesseract", None)  # import raises ImportError
    assert extract_text(b"png bytes", "image/png") is None


def test_pdf_upload_works_offline_through_the_api():
    app.dependency_overrides[get_llm] = HeuristicClient
    try:
        pdf = make_pdf(SAMPLE.read_text(encoding="utf-8"))
        r = TestClient(app).post(
            "/api/analyze", files={"file": ("denial.pdf", pdf, "application/pdf")}
        )
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 200
    body = r.json()
    assert body["extraction"]["claim_number"] == "NWH-2026-0318842"
    assert NAME not in r.text
