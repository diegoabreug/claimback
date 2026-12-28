"""Read a letter out of JSON that is still being written."""

from __future__ import annotations

from collections.abc import Callable

from pydantic_core import from_json

# Called with the whole letter so far, not just the new part, each time it grows. When a
# model starts over, the next call simply has a different beginning.
OnLetter = Callable[[str], None]


def partial_letter(raw: str) -> str:
    """The `letter` field of an unfinished `AppealDraft` JSON, or "" before it starts."""
    try:
        value = from_json(raw, allow_partial="trailing-strings")
    except ValueError:
        return ""
    letter = value.get("letter") if isinstance(value, dict) else None
    return letter if isinstance(letter, str) else ""


class LetterStream:
    """Feed it the model's output piece by piece; it reports the letter as it grows."""

    def __init__(self, on_letter: OnLetter):
        self._on_letter = on_letter
        self._raw = ""
        self._letter = ""

    def add(self, piece: str) -> None:
        self._raw += piece
        letter = partial_letter(self._raw)
        if letter and letter != self._letter:
            self._letter = letter
            self._on_letter(letter)
