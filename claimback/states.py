"""US state names and codes, and finding the state whose rules apply to a denial letter."""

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
# Only the names that Spanish writes differently.
_SPANISH_NAMES = {
    "Nueva York": "NY", "Nueva Jersey": "NJ", "Nuevo Jersey": "NJ", "Nuevo México": "NM",
    "Nuevo Hampshire": "NH", "Nueva Hampshire": "NH", "Carolina del Norte": "NC",
    "Carolina del Sur": "SC", "Dakota del Norte": "ND", "Dakota del Sur": "SD",
    "Virginia Occidental": "WV", "Pensilvania": "PA", "Luisiana": "LA", "Misisipi": "MS",
    "Misuri": "MO", "Oregón": "OR", "Hawái": "HI",
}  # fmt: skip
_BY_NAME = {name.lower(): code for code, name in STATES.items()} | {
    name.lower(): code for name, code in _SPANISH_NAMES.items()
}

# Longest names first, so "West Virginia" is read whole, not as "Virginia". A name may be
# split over two lines, and "Washington, DC" is not the state of Washington.
_STATE = (
    "("
    + "|".join(
        n.replace(" ", r"\s+")
        for n in sorted([*STATES.values(), *_SPANISH_NAMES], key=len, reverse=True)
    )
    + r")\b(?!,?\s+D\.?\s?C\b)"
)
_NAME = re.compile(r"\b" + _STATE, re.IGNORECASE)
# A bare code is only trusted next to a ZIP code ("Austin, TX 78701"): codes such as
# IN, OR and ME are also ordinary words.
_CODE_ZIP = re.compile(r"\b([A-Z]{2})[ \t]+(\d{5})(?:-\d{4})?\b")
# Federal offices that letters give for complaints (HHS, Labor, OPM, CMS). Their address
# says nothing about the patient's state.
_FEDERAL_ZIPS = {"20201", "20210", "20415", "21244"}
# "Texas Department of Insurance", "Pennsylvania Insurance Department", "Washington State
# Office of the Insurance Commissioner".
_REGULATOR = re.compile(
    r"\b"
    + _STATE
    + r"\s+(?:State\s+)?(?:Department|Division|Bureau|Office|Commissioner"
    + r"|Insurance\s+(?:Department|Division|Bureau|Commissioner|Administration))\b",
    re.IGNORECASE,
)

# "Departamento de Seguros de Texas", "Departamento de Seguros del Estado de Nueva York".
_SPANISH_REGULATOR = re.compile(
    r"\b(?:Departamento|División|Oficina|Comisionad[oa])\s+(?:\w+\s+){1,6}?"
    + r"de(?:l\s+estado\s+de)?\s+"
    + _STATE,
    re.IGNORECASE,
)


def normalize_state(value: str | None) -> str | None:
    """A two-letter code from a code or a full name; None if it isn't a US state."""
    if not value:
        return None
    value = value.strip()
    if value.upper() in STATES:
        return value.upper()
    return _BY_NAME.get(value.lower())


def _code(name: str) -> str:
    return _BY_NAME[" ".join(name.lower().split())]


def states_in(text: str) -> set[str]:
    """Codes of the states written in `text`, by full name or as a code next to a ZIP."""
    named = {_code(m.group(1)) for m in _NAME.finditer(text)}
    addresses = {
        m.group(1)
        for m in _CODE_ZIP.finditer(text)
        if m.group(1) in STATES and m.group(2) not in _FEDERAL_ZIPS
    }
    return named | addresses


def letter_state(text: str) -> str | None:
    """The state whose rules apply to this letter, or None if the letter doesn't settle it.

    A state whose regulator is named wins over any address. When several states are left,
    none is picked: the general rules are safer than another state's law.
    """
    regulators = {
        _code(m.group(1)) for rule in (_REGULATOR, _SPANISH_REGULATOR) for m in rule.finditer(text)
    }
    candidates = regulators or states_in(text)
    return candidates.pop() if len(candidates) == 1 else None
