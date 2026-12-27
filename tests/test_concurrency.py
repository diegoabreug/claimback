"""The server has to keep answering while a slow model works on a letter."""

import asyncio
import threading
import time

import httpx
import pytest

from claimback import api
from claimback.demo import HeuristicClient

LETTER = "Claim Number: ABC-12345\nReason for Denial: Not covered."


class SlowClient(HeuristicClient):
    """Blocks inside `extract`, as a real model call does, until the test lets go."""

    def __init__(self):
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.running = 0
        self.most = 0

    def extract(self, **kwargs):
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)
        # The timeout only matters when the test fails: it ends instead of hanging.
        self.release.wait(timeout=3)
        with self.lock:
            self.running -= 1
        return super().extract(**kwargs)


@pytest.fixture
def slow(monkeypatch):
    # A fresh semaphore, because one belongs to the event loop that first waits on it.
    monkeypatch.setattr(api, "_analysis_slots", asyncio.Semaphore(api.MAX_ANALYSES))
    llm = SlowClient()
    api.app.dependency_overrides[api.get_llm] = lambda: llm
    yield llm
    llm.release.set()
    api.app.dependency_overrides.clear()


def _http():
    return httpx.AsyncClient(transport=httpx.ASGITransport(api.app), base_url="http://test")


async def _wait_for_running(llm, count):
    deadline = time.monotonic() + 2
    while llm.running < count and time.monotonic() < deadline:
        await asyncio.sleep(0.01)


def test_other_requests_are_answered_during_an_analysis(slow):
    async def scenario():
        async with _http() as http:
            analysis = asyncio.create_task(http.post("/api/analyze", data={"text": LETTER}))
            await _wait_for_running(slow, 1)
            health = await http.get("/api/health")
            still_running = slow.running == 1 and not analysis.done()
            slow.release.set()
            return health, still_running, await analysis

    health, still_running, analysis = asyncio.run(scenario())
    assert health.status_code == 200
    assert still_running, "the health check had to wait for the analysis"
    assert analysis.status_code == 200


def test_extra_analyses_wait_their_turn_and_then_finish(slow):
    async def scenario():
        async with _http() as http:
            tasks = [
                asyncio.create_task(http.post("/api/analyze", data={"text": LETTER}))
                for _ in range(api.MAX_ANALYSES + 2)
            ]
            await _wait_for_running(slow, api.MAX_ANALYSES)
            await asyncio.sleep(0.1)  # time for one too many to start
            health = await http.get("/api/health")
            slow.release.set()
            return health, await asyncio.gather(*tasks)

    health, responses = asyncio.run(scenario())
    assert health.status_code == 200
    assert slow.most == api.MAX_ANALYSES
    assert [r.status_code for r in responses] == [200] * (api.MAX_ANALYSES + 2)
