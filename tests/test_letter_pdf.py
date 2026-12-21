import io

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from claimback.api import app, get_llm
from claimback.demo import HeuristicClient
from claimback.letter_pdf import letter_pdf, printable
from claimback.models import Passage

LETTER = (
    "Northwind Health Plan\nAttn: Appeals\n\n"
    "I appeal the denial of my MRI [S2]. You must send my claim file [S1].\n\n"
    "Sincerely,\n[YOUR FULL NAME]"
)
PASSAGES = [
    Passage(id="S1", source="appeal-rights.md", heading="Your claim file", text="..."),
    Passage(id="S2", source="denial-strategies.md", heading="Medical necessity", text="..."),
    Passage(id="S3", source="appeal-rights.md", heading="Never cited", text="..."),
]


def read(pdf: bytes) -> tuple[PdfReader, str]:
    reader = PdfReader(io.BytesIO(pdf))
    return reader, "\n".join(page.extract_text() for page in reader.pages)


def test_is_a_printable_us_letter_pdf_with_letterhead_and_letter():
    pdf = letter_pdf(LETTER, claim_number="NWH-1", insurer="Northwind Health Plan")
    assert pdf.startswith(b"%PDF-")
    reader, text = read(pdf)
    box = reader.pages[0].mediabox
    assert (float(box.width), float(box.height)) == (612, 792)  # 8.5 x 11 in
    assert "APPEAL OF A DENIED HEALTH INSURANCE CLAIM" in text
    assert "Northwind Health Plan | Claim NWH-1" in text
    assert "I appeal the denial of my MRI [S2]." in text
    assert "[YOUR FULL NAME]" in text
    assert "Page 1 of 1" in text


def test_lists_only_cited_sources_in_the_order_the_letter_cites_them():
    _, text = read(letter_pdf(LETTER + " See [S9].", passages=PASSAGES))
    tail = text[text.index("Sources cited in this letter") :]
    assert tail.index("[S2] Medical necessity") < tail.index("[S1] Your claim file")
    assert "Never cited" not in text and "[S9] " not in tail


def test_no_sources_section_when_nothing_is_cited():
    _, text = read(letter_pdf("Please reconsider.", passages=PASSAGES))
    assert "Sources cited" not in text


def test_long_letters_flow_onto_numbered_pages():
    long = "\n\n".join(f"Paragraph {i}: " + "the care was needed. " * 30 for i in range(30))
    reader, text = read(letter_pdf(long))
    assert len(reader.pages) > 1
    assert f"Page {len(reader.pages)} of {len(reader.pages)}" in text
    assert "Paragraph 29:" in text


def test_printable_keeps_accents_and_flattens_typographic_punctuation():
    assert printable("“Café” — it’s… done") == '"Café" - it\'s... done'
    assert printable("中") == "?"
    # Model output with smart quotes still renders as a whole PDF.
    assert letter_pdf("I’m appealing — “urgent”.").startswith(b"%PDF-")


def test_an_empty_letter_is_refused():
    with pytest.raises(ValueError):
        letter_pdf("   \n ")


@pytest.fixture
def client():
    app.dependency_overrides[get_llm] = HeuristicClient
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_the_analyzed_letter_downloads_as_a_pdf(client):
    sample = client.get("/api/sample").json()["text"]
    result = client.post("/api/analyze", data={"text": sample}).json()
    ex = result["extraction"]
    r = client.post(
        "/api/letter.pdf",
        json={
            "letter": result["draft"]["letter"],
            "claim_number": ex["claim_number"],
            "insurer": ex["insurer"],
            "passages": result["passages"],
        },
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"] == 'attachment; filename="appeal-letter.pdf"'
    _, text = read(r.content)
    assert ex["claim_number"] in text
    assert "Sources cited in this letter" in text


def test_letter_endpoint_refuses_a_blank_letter(client):
    assert client.post("/api/letter.pdf", json={"letter": "  "}).status_code == 422
    assert client.post("/api/letter.pdf", json={"letter": ""}).status_code == 422
