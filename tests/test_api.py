from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from claimback.api import app, get_llm
from claimback.demo import HeuristicClient


@pytest.fixture
def client():
    app.dependency_overrides[get_llm] = HeuristicClient
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"


def test_index_serves_ui(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "ClaimBack" in r.text


def test_analyze_pasted_text(client):
    sample = client.get("/api/sample").json()["text"]
    r = client.post("/api/analyze", data={"text": sample, "notes": "PT for 8 weeks"})
    assert r.status_code == 200
    body = r.json()
    assert body["extraction"]["claim_number"] == "NWH-2026-0318842"
    assert body["citation_check"]["invalid"] == []
    # 180 days from a notice dated two weeks ago: the demo's deadline is always open.
    notice = date.today() - timedelta(days=14)
    assert body["extraction"]["denial_date"] == notice.isoformat()
    service = notice - timedelta(days=20)
    assert body["extraction"]["service_date"] == service.isoformat()
    assert body["deadlines"][0]["due"] == (notice + timedelta(days=180)).isoformat()
    assert body["deadlines"][0]["days_left"] > 0


def test_analyze_text_file_upload(client):
    letter = b"Claim Number: ABC-12345\nReason for Denial: Not covered."
    r = client.post("/api/analyze", files={"file": ("denial.txt", letter, "text/plain")})
    assert r.status_code == 200
    assert r.json()["extraction"]["claim_number"] == "ABC-12345"


def test_rejects_empty_request(client):
    assert client.post("/api/analyze", data={"text": "  "}).status_code == 422


def test_rejects_unsupported_file_type(client):
    files = {"file": ("x.zip", b"PK", "application/zip")}
    assert client.post("/api/analyze", files=files).status_code == 415
