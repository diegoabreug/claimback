"""US state names and codes, and finding the states a denial letter mentions."""

from __future__ import annotations

import re

STATES: dict[str, str] = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan",
    "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}  # fmt: skip
_BY_NAME = {name.lower(): code for code, name in STATES.items()}

# Longest names first, so "West Virginia" is read whole, not as "Virginia".
_NAME = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, STATES.values()), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
# A bare code is only trusted next to a ZIP code ("Austin, TX 78701"): codes such as
# IN, OR and ME are also ordinary words.
_CODE_ZIP = re.compile(r"\b([A-Z]{2})[ \t]+\d{5}(?:-\d{4})?\b")


def normalize_state(value: str | None) -> str | None:
    """A two-letter code from a code or a full name; None if it isn't a US state."""
    if not value:
        return None
    value = value.strip()
    if value.upper() in STATES:
        return value.upper()
    return _BY_NAME.get(value.lower())


def _mentions(text: str) -> list[tuple[int, str]]:
    """(position, code) for every state written in `text`."""
    found = [(m.start(), _BY_NAME[m.group(1).lower()]) for m in _NAME.finditer(text)]
    found += [(m.start(), m.group(1)) for m in _CODE_ZIP.finditer(text) if m.group(1) in STATES]
    return sorted(found)


def states_in(text: str) -> set[str]:
    """Codes of the states written in `text`, by full name or as a code next to a ZIP."""
    return {code for _, code in _mentions(text)}


def first_state(text: str) -> str | None:
    """The first state written in `text`, or None."""
    mentions = _mentions(text)
    return mentions[0][1] if mentions else None
