"""The page is never half translated: both languages have every text, including the server's."""

import json
import re
from datetime import date
from html import unescape
from itertools import product

import pytest
from fastapi.testclient import TestClient

from claimback import api
from claimback.deadlines import compute_deadlines
from claimback.llm import RefusalError, _check_stop
from claimback.models import DenialCategory, DenialExtraction, DenialFacts, PlanType

PAGE = (api.STATIC_DIR / "index.html").read_text(encoding="utf-8")
SCRIPT = (api.STATIC_DIR / "i18n.js").read_text(encoding="utf-8")
MESSAGES = json.loads(SCRIPT[SCRIPT.index("= {") + 2 : SCRIPT.rindex(";")])
EN, ES, SERVER_ES = MESSAGES["en"], MESSAGES["es"], MESSAGES["server_es"]


def test_both_languages_have_the_same_texts():
    assert EN.keys() == ES.keys()
    assert all(ES.values()) and all(SERVER_ES.values())
    for key in EN:
        assert re.findall(r"\{\w+\}", EN[key]) == re.findall(r"\{\w+\}", ES[key]), key


def test_every_key_the_page_uses_exists():
    groups = "|".join({k.split(".")[0] for k in EN})
    quoted = re.findall(rf'"((?:{groups})\.\w+)"', PAGE)
    marked = re.findall(r'data-i18n(?:-placeholder)?="([\w.]+)"', PAGE)
    assert len(marked) > 20
    assert set(quoted + marked) <= EN.keys()


def test_the_english_written_in_the_page_matches_the_table():
    """The page shows its own text until the script runs, so the two must not drift apart."""
    html = PAGE[: PAGE.index("<script")]
    found = re.findall(r'data-i18n="([\w.]+)"[^>]*>([^<]*)<', html)
    found += re.findall(r'data-i18n-placeholder="([\w.]+)"\s+placeholder="([^"]*)"', html)
    assert len(found) > 20
    for key, text in found:
        assert " ".join(unescape(text).split()) == EN[key], key


def test_every_plan_denial_type_and_adjustment_has_a_text():
    used = {f"plan.{p.value}" for p in PlanType} | {f"denial.{c.value}" for c in DenialCategory}
    source = (api.STATIC_DIR.parent / "pipeline.py").read_text(encoding="utf-8")
    added = re.findall(r'(?:\.append\(|return \[)"([a-z]+(?:_[a-z]+)+)"[\])]', source)
    added += [f"dropped_ungrounded_{f}" for f in DenialFacts.model_fields if f.endswith("_date")]
    assert len(added) > 8
    assert used | {f"note.{a}" for a in added} <= EN.keys()


def test_every_deadline_has_a_translation():
    day = date(2026, 3, 2)
    for plan, denied, stated, urgent in product(PlanType, (day, None), (day, None), (True, False)):
        facts = DenialExtraction(
            denial_reason_text="x",
            plan_type=plan,
            denial_date=denied,
            appeal_deadline_stated=stated,
            is_urgent=urgent,
        )
        for deadline in compute_deadlines(facts, today=day):
            for text in (deadline.label, deadline.basis):
                assert text in SERVER_ES
                # A translated rule must keep its numbers and its legal citation.
                assert re.findall(r"\d+", SERVER_ES[text]) == re.findall(r"\d+", text)


def test_common_errors_have_a_translation(monkeypatch):
    client = TestClient(api.app)
    errors = [client.post("/api/analyze", data={"text": " "}).json()["detail"]]
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 1)
    upload = {"file": ("a.txt", b"long", "text/plain")}
    errors.append(client.post("/api/analyze", files=upload).json()["detail"])
    with pytest.raises(RefusalError) as refused:
        _check_stop("refusal")
    errors += [str(refused.value), "Something went wrong. Please try again."]
    assert set(errors) <= SERVER_ES.keys()


def test_the_translations_are_served():
    r = TestClient(api.app).get("/i18n.js")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/javascript")
    assert r.headers["cache-control"] == "no-cache"
    assert "Sus plazos" in r.text
