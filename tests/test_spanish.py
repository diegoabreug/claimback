"""Spanish letters and notes: the checks on the model must understand what they check."""

import re
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from claimback.api import app
from claimback.clinical import _TERMS, unsupported_terms
from claimback.dates import dates_in
from claimback.demo import HeuristicClient
from claimback.pipeline import analyze
from claimback.spanish import _CLINICAL, facts_in_english, looks_spanish
from claimback.states import letter_state

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
LETTER = (SAMPLES / "spanish" / "necesidad-medica-fisioterapia.txt").read_text(encoding="utf-8")
ENGLISH = [p for p in SAMPLES.rglob("*.txt") if p.parent.name != "spanish"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("9 de marzo de 2026", date(2026, 3, 9)),
        ("1.º de Setiembre del 2026", date(2026, 9, 1)),
        ("1º de enero de 2027", date(2027, 1, 1)),
        ("30 de junio, 2026", date(2026, 6, 30)),
        ("31 de febrero de 2026", None),
        ("12 de sesiones de 2026", None),
    ],
)
def test_spanish_dates(text, expected):
    assert dates_in(f"Fecha: {text}.") == ({expected} if expected else set())


@pytest.mark.parametrize(
    ("letter", "facts"),
    [
        ("I completed 8 weeks of physical therapy.", "Hice 8 semanas de fisioterapia."),
        ("I have had pain for a year.", "Tengo dolor desde hace un año en la espalda."),
        ("I had surgery and still have weakness.", "Me operaron y sigo con debilidad."),
        ("I have been unable to work.", "No puedo trabajar por la lesión."),
        ("I have chronic headaches.", "Sufro de dolor de cabeza crónico."),
        ("I have tried it for several months.", "Lo probé durante varios meses."),
    ],
)
def test_facts_written_in_spanish_support_the_english_letter(letter, facts):
    assert unsupported_terms(letter, facts)
    assert unsupported_terms(letter, facts_in_english(facts)) == []


def test_spanish_facts_do_not_support_anything_else():
    facts = facts_in_english("Hice 8 semanas de fisioterapia y el dolor bajó.")
    letter = "After 6 months of physical therapy and surgery I have numbness for 6 months."
    assert unsupported_terms(letter, facts) == ["surgery", "numbness", "for 6 months"]


def test_every_translated_term_is_one_the_clinical_check_looks_for():
    for _, english in _CLINICAL:
        assert re.search("|".join(_TERMS), english, re.I), english


@pytest.mark.parametrize("path", ENGLISH, ids=lambda p: p.name)
def test_english_letters_are_not_taken_for_spanish(path):
    assert not looks_spanish(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("text", "state"),
    [
        ("El Departamento de Seguros de Texas. PO Box 1, Tampa, FL 33601", "TX"),
        ("Departamento de Seguros del Estado de Nueva York. Tampa, FL 33601", "NY"),
        ("Vive en Virginia Occidental", "WV"),
        ("Vive en Carolina del Sur", "SC"),
    ],
)
def test_states_written_in_spanish(text, state):
    assert letter_state(text) == state


def test_a_spanish_letter_gets_its_deadline():
    result = analyze(HeuristicClient(), text=LETTER, today=date(2026, 3, 20))
    assert result.extraction.denial_date == date(2026, 3, 9)
    assert result.deadlines[0].due == date(2026, 9, 5)
    assert not [a for a in result.adjustments if a.startswith("dropped")]


def test_a_letter_in_spanish_is_sent_back_and_then_flagged():
    class SpanishWriter(HeuristicClient):
        feedback = None

        def draft(self, *, feedback=None, **kwargs):
            self.feedback = feedback or self.feedback
            draft = super().draft(**kwargs)
            draft.letter = "Escribo para apelar la decisión de no cubrir el servicio [S1]."
            return draft

    llm = SpanishWriter()
    result = analyze(llm, text=LETTER)
    assert "Write it in English" in llm.feedback
    assert "letter_not_in_english" in result.adjustments


def test_the_spanish_sample_has_recent_dates():
    client = TestClient(app)
    text = client.get("/api/sample?lang=es").json()["text"]
    notice = date.today() - timedelta(days=14)
    assert {notice, notice - timedelta(days=20)} <= dates_in(text)
    assert "Date of Notice" in client.get("/api/sample").json()["text"]
    assert client.get("/api/sample?lang=fr").status_code == 422
