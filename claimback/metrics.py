"""Latency, tokens and estimated cost for every analysis, with no patient data.

Each analysis logs one JSON line and feeds the totals behind `GET /api/metrics`. A record
only has fields for numbers, model names, stage names and exception class names. There is
nowhere to put letter text, and error messages are left out because they can quote it.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import wraps
from math import ceil
from typing import Any, ParamSpec, TypeVar

log = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

# USD per million tokens (input, cache read, output), checked 2026-12-31:
# https://platform.claude.com/docs/en/about-claude/pricing
PRICES = {
    "claude-opus-5-6": (4.00, 0.20, 20.00),
    "claude-opus-5-5": (4.00, 0.20, 20.00),
    "claude-opus-5": (5.00, 0.50, 25.00),
    "claude-opus-4-8": (5.00, 0.50, 25.00),
    "claude-sonnet-5-6": (2.00, 0.10, 10.00),
    "claude-sonnet-5-5": (2.00, 0.10, 10.00),
    "claude-sonnet-5": (2.00, 0.20, 10.00),
}
# Writing to the 5-minute cache costs this many times the input price, on every model.
CACHE_WRITE_MULTIPLIER = 1.25


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float | None:
    """List-price cost in USD, or None when the model's price isn't in the table.

    `input_tokens` is the whole prompt, including the part read from or written to the cache.
    """
    if model not in PRICES:
        return None
    price_in, price_read, price_out = PRICES[model]
    uncached = input_tokens - cache_read_tokens - cache_write_tokens
    return (
        uncached * price_in
        + cache_read_tokens * price_read
        + cache_write_tokens * price_in * CACHE_WRITE_MULTIPLIER
        + output_tokens * price_out
    ) / 1_000_000


@dataclass
class ModelCall:
    stage: str
    model: str
    seconds: float = 0.0
    input_tokens: int = 0  # the whole prompt, cached or not
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    error: str | None = None


@dataclass
class Analysis:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    seconds: float = 0.0
    error: str | None = None
    calls: list[ModelCall] = field(default_factory=list)

    def record(self) -> dict[str, Any]:
        return {"event": "analysis", **_rounded(asdict(self)), **_totals(self.calls)}


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return [_rounded(v) for v in value] if isinstance(value, list) else value


def _totals(calls: list[ModelCall]) -> dict[str, Any]:
    prompt = sum(c.input_tokens for c in calls)
    read = sum(c.cache_read_tokens for c in calls)
    return {
        "input_tokens": prompt,
        "cache_read_tokens": read,
        "cache_write_tokens": sum(c.cache_write_tokens for c in calls),
        # Share of all prompt tokens that came from the cache.
        "cache_hit_rate": round(read / prompt, 3) if prompt else None,
        "output_tokens": sum(c.output_tokens for c in calls),
        # Unknown prices are counted, not treated as free.
        "cost_usd": round(sum(c.cost_usd or 0.0 for c in calls), 6),
        "unpriced_calls": sum(c.cost_usd is None for c in calls),
    }


def _percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile, so the answer is always a latency that happened."""
    if not values:
        return None
    return round(sorted(values)[max(0, ceil(q * len(values)) - 1)], 3)


class Metrics:
    """The most recent analyses of this process, kept in memory."""

    def __init__(self, keep: int = 1000):
        self._recent: deque[Analysis] = deque(maxlen=keep)
        self._lock = threading.Lock()
        self._since = datetime.now(UTC)

    def add(self, analysis: Analysis) -> None:
        with self._lock:
            self._recent.append(analysis)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            recent = list(self._recent)
        groups: dict[tuple[str, str], list[ModelCall]] = {}
        for call in (c for a in recent for c in a.calls):
            groups.setdefault((call.model, call.stage), []).append(call)
        return {
            "since": self._since.isoformat(timespec="seconds"),
            "analyses": len(recent),
            "failed": sum(a.error is not None for a in recent),
            "latency_seconds": _latency([a.seconds for a in recent]),
            **_totals([c for a in recent for c in a.calls]),
            "model_calls": [
                {
                    "model": model,
                    "stage": stage,
                    "calls": len(calls),
                    "failed": sum(c.error is not None for c in calls),
                    "latency_seconds": _latency([c.seconds for c in calls]),
                    **_totals(calls),
                }
                for (model, stage), calls in sorted(groups.items())
            ],
        }


def _latency(seconds: list[float]) -> dict[str, float | None]:
    return {"p50": _percentile(seconds, 0.5), "p95": _percentile(seconds, 0.95)}


METRICS = Metrics()
_current: ContextVar[Analysis | None] = ContextVar("claimback_analysis", default=None)


@contextmanager
def track_call(stage: str, model: str) -> Iterator[ModelCall]:
    """Time one model call. The caller fills in tokens and cost on the yielded record.

    Outside an analysis (the LLM judge, for example) the record is simply dropped.
    """
    call = ModelCall(stage=stage, model=model)
    started = time.perf_counter()
    try:
        yield call
    except Exception as e:
        call.error = type(e).__name__
        raise
    finally:
        call.seconds = time.perf_counter() - started
        if (analysis := _current.get()) is not None:
            analysis.calls.append(call)


def track_analysis(fn: Callable[P, R]) -> Callable[P, R]:
    """Decorator: log one record per call of `fn`, whether it succeeds or raises."""

    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        analysis = Analysis()
        token = _current.set(analysis)
        started = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            analysis.error = type(e).__name__
            raise
        finally:
            analysis.seconds = time.perf_counter() - started
            _current.reset(token)
            METRICS.add(analysis)
            log.info(json.dumps(analysis.record()))

    return wrapper


def log_to_stderr() -> None:
    """Print the records as JSON lines. Uvicorn only sets up its own loggers."""
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)
