"""Find clinical statements in a letter that the facts do not support, and take them out.

An appeal letter goes to the insurer as the patient's own account. A small model fills
the medical argument with details it never saw ("a herniated disc confirmed by MRI",
"failed NSAIDs and physical therapy"), and prompting alone did not stop it. This module
is the deterministic backstop: a sentence that names a specific symptom, condition,
treatment, impact or duration missing from the facts is replaced with a placeholder
the patient fills in from their own records.

It matches a fixed vocabulary, so it misses clinical terms it does not list; it never
judges whether a grounded statement is medically right.
"""

from __future__ import annotations

import re

_TERMS = [
    # Symptoms
    r"pain(?:ful)?",
    r"numb(?:ness)?",
    r"tingling",
    r"nause\w*",
    r"vomit\w*",
    r"dizz\w*",
    r"fatigue",
    r"(?:daytime )?sleepiness",
    r"snor\w*",
    r"insomnia",
    r"headaches?",
    r"migraines?",
    r"seizures?",
    r"fevers?",
    r"swell\w*",
    r"bleeding",
    r"shortness of breath",
    r"weakness",
    r"stiffness",
    r"anxiety",
    r"depress\w*",
    # Conditions and findings
    r"herniat\w*",
    r"(?:osteo|psoriatic |rheumatoid )?arthritis",
    r"cholecystitis",
    r"apnea",
    r"diabet\w*",
    r"cancer",
    r"tumou?rs?",
    r"fractur\w*",
    r"infections?",
    r"stenosis",
    r"sciatica",
    r"radiculopathy",
    r"neuropathy",
    r"(?:genetic |chronic )?(?:disorder|disease|syndrome)s?",
    r"liver enzymes?",
    r"kidney stones?",
    r"blood pressure",
    # Treatments tried
    r"physical therapy",
    r"physiotherapy",
    r"psychotherapy",
    r"chiropractic",
    r"nsaids?",
    r"ibuprofen",
    r"opioids?",
    r"antidepressants?",
    r"steroids?",
    r"injections?",
    r"methotrexate",
    r"adalimumab",
    r"insulin",
    r"pain medications?",
    r"surger(?:y|ies)",
    # Severity and impact
    r"chronic",
    r"worsening",
    r"life[- ]threatening",
    r"(?:permanent )?disability",
    r"loss of (?:mobility|function)",
    r"(?:unable|not been able|inability) to (?:work|walk|sleep)",
]
TERM = re.compile(r"\b(?:" + "|".join(_TERMS) + r")\b", re.I)

_NUMBERS = {
    "a": "1",
    "an": "1",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "twelve": "12",
}
_LENGTH = (
    r"(?P<count>\d+|several|many|few|" + "|".join(_NUMBERS) + r")\s+"
    r"(?P<unit>day|week|month|year)s?\b"
)
# Any length of time in the facts: "a trial of methotrexate for at least 3 months".
FACT_DURATION = re.compile(r"\b" + _LENGTH, re.I)
# How long the letter says the patient had or tried something: "for over a year",
# "several months". A bare "60 days" is left alone: it is usually a deadline.
DURATION = re.compile(
    r"\b(?:(?:for|over|past|last)\s+"
    r"(?:(?:over|more than|at least|about|nearly|the past|the last)\s+)?|(?=several|many))"
    + _LENGTH,
    re.I,
)
_FIRST_PERSON = re.compile(r"\b(?:I|I'm|I've|[Mm]y|[Mm]e|[Mm]yself)\b")
_CITATION = re.compile(r"\[S\d+\]")
_BRACKETS = re.compile(r"\[[^\]]*\]")
# Split after . ! or ?, but not after a title or abbreviation such as "Dr." or "e.g.".
_SENTENCE = re.compile(
    r"(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bSt\.)(?<!\be\.g\.)(?<!\bi\.e\.)"
    r"(?<=[.!?])\s+"
)
PLACEHOLDER = "[DESCRIBE YOUR SYMPTOMS AND TREATMENTS TRIED, ONLY AS YOUR MEDICAL RECORDS SHOW]"


def _duration_key(m: re.Match[str]) -> tuple[str, str]:
    count = m.group("count").lower()
    return _NUMBERS.get(count, count), m.group("unit").lower()


# Terms a fact implies without naming them: a hip replacement is surgery.
_SURGICAL = r"surg|replacement|removal|ectomy|otomy|plasty|repair|transplant|fusion|laparoscop"
_IMPLIED = {"surgery": _SURGICAL, "surgeries": _SURGICAL}


def _stem_in(term: str, facts: str) -> bool:
    """'depression' is grounded by 'depressive', 'herniation' by 'herniated'.

    Only single words: "therapy" in the facts must not ground "physical therapy".
    """
    word = term.lower()
    return (
        " " not in word
        and len(word) > 6
        and re.search(rf"\b{re.escape(word[:6])}", facts, re.I) is not None
    )


def unsupported_terms(sentence: str, facts: str) -> list[str]:
    """Clinical terms and durations in a sentence that the facts never mention."""
    text = _BRACKETS.sub(" ", sentence)  # placeholders are the patient's to fill in
    missing = [
        m.group(0)
        for m in TERM.finditer(text)
        if not re.search(rf"\b{re.escape(m.group(0))}\b", facts, re.I)
        and not _stem_in(m.group(0), facts)
        and not re.search(_IMPLIED.get(m.group(0).lower(), r"(?!)"), facts, re.I)
    ]
    fact_durations = {_duration_key(m) for m in FACT_DURATION.finditer(facts)}
    missing += [
        m.group(0) for m in DURATION.finditer(text) if _duration_key(m) not in fact_durations
    ]
    return list(dict.fromkeys(missing))


def is_patient_claim(sentence: str) -> bool:
    """A sentence about the patient, as opposed to a cited statement of plan rules."""
    return bool(_FIRST_PERSON.search(sentence)) or not _CITATION.search(sentence)


def _sentences(letter: str) -> list[list[str]]:
    return [_SENTENCE.split(line) for line in letter.splitlines()]


def unsupported_claims(letter: str, facts: str) -> list[tuple[str, list[str]]]:
    """(sentence, unsupported terms) for each patient claim the facts do not support."""
    found = []
    for line in _sentences(letter):
        for sentence in line:
            missing = unsupported_terms(sentence, facts) if is_patient_claim(sentence) else []
            if missing:
                found.append((sentence, missing))
    return found


def remove_unsupported_claims(letter: str, facts: str) -> tuple[str, int]:
    """Replace unsupported sentences with a placeholder, one per run of removed sentences.

    Returns the new letter and how many sentences were removed.
    """
    removed = 0
    out = []
    for line in _sentences(letter):
        kept: list[str] = []
        for sentence in line:
            if is_patient_claim(sentence) and unsupported_terms(sentence, facts):
                removed += 1
                if not kept or kept[-1] != PLACEHOLDER:
                    kept.append(PLACEHOLDER)
            else:
                kept.append(sentence)
        out.append(" ".join(kept))
    return "\n".join(out), removed
