"""Runtime configuration: `.env` loading and model-provider selection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm import LLMClient

PROVIDERS = ("claude", "ollama", "demo")


def provider() -> str:
    """Which model backend to use.

    CLAIMBACK_PROVIDER wins when set. Otherwise: demo if CLAIMBACK_DEMO=1, Claude if an
    Anthropic credential is present, and the offline demo client as a last resort.
    """
    explicit = os.environ.get("CLAIMBACK_PROVIDER", "").strip().lower()
    if explicit:
        if explicit not in PROVIDERS:
            raise ValueError(f"CLAIMBACK_PROVIDER must be one of {PROVIDERS}, got {explicit!r}")
        return explicit
    if os.environ.get("CLAIMBACK_DEMO") == "1":
        return "demo"
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "claude"
    return "demo"


def make_client(name: str | None = None) -> LLMClient:
    name = name or provider()
    if name == "claude":
        from .llm import ClaudeClient

        return ClaudeClient()
    if name == "ollama":
        from .local import OllamaClient

        return OllamaClient()
    from .demo import HeuristicClient

    return HeuristicClient()


def load_env(path: Path | str = ".env") -> list[str]:
    """Load KEY=value lines into os.environ without overriding variables already set.

    Returns the names that were loaded (never the values).
    """
    path = Path(path)
    if not path.is_file():
        return []
    loaded = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded
