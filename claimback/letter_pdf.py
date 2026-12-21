"""A printable PDF of the appeal letter, on a plain letterhead ready to sign and mail."""

from __future__ import annotations

import re
from collections.abc import Sequence

from fpdf import FPDF

from .models import Passage

# The built-in PDF fonts only cover Latin-1, so typographic punctuation models like to
# write is mapped to plain equivalents instead of turning into question marks.
_PLAIN = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u2022": "-",
        "\u00a0": " ",
        "\u200b": "",
    }
)
_CITATION = re.compile(r"\[(S\d+)\]")
MARGIN_MM = 25.4  # one inch


def printable(text: str) -> str:
    """Text the built-in fonts can draw: smart quotes and dashes made plain, the rest kept
    when it is Latin-1 (accented letters included) and replaced with "?" otherwise."""
    text = text.translate(_PLAIN).replace("\r\n", "\n")
    return text.encode("latin-1", "replace").decode("latin-1")


class _Letterhead(FPDF):
    def __init__(self, claim_number: str | None, insurer: str | None):
        super().__init__(format="Letter", unit="mm")
        self.claim_number, self.insurer = claim_number, insurer

    def header(self) -> None:
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(90, 90, 90)
        self.cell(0, 5, "APPEAL OF A DENIED HEALTH INSURANCE CLAIM")
        right = " | ".join(
            printable(v)
            for v in (self.insurer, self.claim_number and f"Claim {self.claim_number}")
            if v
        )
        if right:
            self.set_font("Helvetica", "", 9)
            self.set_x(self.l_margin)
            self.cell(0, 5, right, align="R")
        self.ln(7)
        self.set_draw_color(180, 180, 180)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(8)
        self.set_text_color(0, 0, 0)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 5, f"Page {self.page_no()} of {{nb}}", align="C")


def letter_pdf(
    letter: str,
    *,
    claim_number: str | None = None,
    insurer: str | None = None,
    passages: Sequence[Passage] = (),
) -> bytes:
    """The letter as a US Letter PDF; the sources it cites are listed after it, so an
    "[S2]" in the letter means something to the reviewer who reads it."""
    if not letter.strip():
        raise ValueError("The letter is empty.")
    pdf = _Letterhead(claim_number, insurer)
    pdf.set_title("Appeal letter")
    pdf.set_creator("ClaimBack")
    pdf.set_margins(MARGIN_MM, 18, MARGIN_MM)
    pdf.set_auto_page_break(True, margin=22)
    pdf.add_page()

    pdf.set_font("Times", "", 11.5)
    for line in printable(letter.strip()).split("\n"):
        if line.strip():
            pdf.multi_cell(0, 5.6, line, align="L", new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.ln(4)

    cited = dict.fromkeys(_CITATION.findall(letter))
    by_id = {p.id: p for p in passages}
    sources = [by_id[i] for i in cited if i in by_id]
    if sources:
        pdf.ln(8)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, "Sources cited in this letter", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9.5)
        for p in sources:
            pdf.multi_cell(0, 5, printable(f"[{p.id}] {p.heading}"), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
