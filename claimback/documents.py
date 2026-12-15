"""Read the text of an uploaded denial letter so it can be redacted before any model sees it.

PDFs with a text layer are read with pypdf. Photos and scanned PDFs need OCR, which is
optional (`pip install claimback[ocr]` plus the Tesseract program). When no text can
be read, the caller falls back to sending the file itself and says so.
"""

from __future__ import annotations

import io
import logging

log = logging.getLogger(__name__)

# Fewer readable characters than this means a scan or an image-only PDF, not a letter.
MIN_TEXT_CHARS = 80
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}


def _enough(text: str | None) -> str | None:
    if text and len("".join(text.split())) >= MIN_TEXT_CHARS:
        return text.strip()
    return None


def pdf_text(document: bytes) -> str | None:
    """The text layer of a PDF, or None for a scan, an encrypted file or a broken one."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(document))
        if reader.is_encrypted:
            reader.decrypt("")  # many insurer PDFs are "encrypted" with an empty password
        return _enough("\n".join(page.extract_text() or "" for page in reader.pages))
    except Exception as e:  # pypdf raises many types on malformed input
        log.info("Could not read the PDF's text: %s", type(e).__name__)
        return None


def image_text(document: bytes) -> str | None:
    """OCR an image with Tesseract, if it is installed; otherwise None."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    try:
        return _enough(pytesseract.image_to_string(Image.open(io.BytesIO(document))))
    except Exception as e:  # Tesseract missing from PATH, or an unreadable image
        log.info("OCR failed: %s", type(e).__name__)
        return None


def extract_text(document: bytes, media_type: str | None) -> str | None:
    """Readable text from a PDF or image upload, or None if there is none."""
    if media_type == "application/pdf":
        return pdf_text(document)
    if media_type in IMAGE_TYPES:
        return image_text(document)
    return None
