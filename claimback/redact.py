"""Local PHI redaction, applied to text before it leaves the machine.

This is a deliberately conservative, regex-based first pass. It removes identifiers the
model never needs to draft an appeal (SSNs, member and account numbers, contact details,
street addresses, personal portal links, birth dates, patient names on labelled lines and
in greetings), in English and Spanish. Clinical and claim facts are kept because the
appeal depends on them.
"""

from __future__ import annotations

import re
from collections import Counter

_LABEL = r"(?:[ \t]*[:#]?[ \t]*)"
# Labels for the person a denial letter is about.
_PERSON_WORDS = (
    r"Patient|Member|Subscriber|Insured|Enrollee|Beneficiary|Employee|Dependent"
    r"|Policy ?holder|Recipient"
)
_PERSON = rf"(?:{_PERSON_WORDS})"
# A name on a labelled line: words separated by single spaces, stopping at a wide gap,
# so "Patient: Lena Park      Member ID: X" keeps the next column.
_VALUE = r"(?![ \t]*\[)([^\s\[]\S*(?: [^\s]+)*)"
_STREET = (
    r"(?i:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way"
    r"|Place|Pl|Terrace|Ter|Circle|Cir|Parkway|Pkwy|Highway|Hwy)"
)
# One word of a name, with the accents that Spanish names often have.
_NAME = r"[A-ZÁÉÍÓÚÜÑ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ'-]+"

# The same labels in Spanish. "Aseguradora" (the insurer) is not a person and is kept.
_ES_PERSON = (
    r"(?:Paciente|Afiliad[oa]|Miembro|Asegurad[oa]|Suscriptora?|Beneficiari[oa]|Titular"
    r"|Emplead[oa]|Dependiente)(?:/a|\(a\))?"
)
_ES_OF = r"(?:[ \t]+de(?:l|[ \t]+la)?[ \t]+)"
_ES_NUMBER = r"(?:N[úu]mero|N[úu]m\.?|N\.?[º°]|Nro\.?|No\.?|ID|Identificaci[óo]n)"
_ES_STREET = r"(?:Calle|Avenida|Av\.|Avda\.|Carretera|Paseo|Camino|Bulevar)"

_RULES: list[tuple[str, re.Pattern[str], str]] = [
    # Portal links can carry session tokens or account ids in the path or query.
    ("url", re.compile(r"\b(?:https?://|www\.)[^\s<>\"')\]]+"), "[URL]"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL]",
    ),
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}\b"),
        "[PHONE]",
    ),
    (
        "dob",
        re.compile(
            rf"(?im)\b(?:DOB|D\.O\.B\.|Date of Birth|Birth ?date){_LABEL}"
            r"[0-9]{1,2}[/-][0-9]{1,2}[/-][0-9]{2,4}"
        ),
        "Date of Birth: [DOB]",
    ),
    (
        "member_id",
        re.compile(
            rf"(?im)\b({_PERSON_WORDS}|Policy|Medicaid|Medicare|Plan member)"
            rf" ?(?:ID|No\.?|Number){_LABEL}[A-Z0-9-]{{5,}}"
        ),
        r"\1 ID: [MEMBER_ID]",
    ),
    (
        "account",
        re.compile(
            rf"(?im)\b((?:Patient )?(?:Account|Acct\.?))(?: ?(?:No\.?|Number|#))?{_LABEL}"
            r"(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,}"
        ),
        r"\1: [ACCOUNT]",
    ),
    (
        "address",
        re.compile(
            r"\b\d{1,6}[ \t]+(?:[A-Z][A-Za-z0-9.'-]*[ \t]+){1,4}" + _STREET + r"\b\.?"
            r"(?:,?[ \t]+(?i:Apt|Unit|Suite|Ste|#)\.?[ \t]*[A-Za-z0-9-]+)?"
        ),
        "[ADDRESS]",
    ),
    (
        # "Label: value" lines only, so "Member ID: ..." is left to the rule above. An
        # optional prefix covers bilingual labels such as "Paciente / Patient:".
        "name",
        re.compile(
            rf"(?im)^([ \t]*(?:[^\n:/]{{1,30}}/[ \t]*)?{_PERSON}(?: Name)?[ \t]*:[ \t]*)" + _VALUE
        ),
        r"\1[PATIENT_NAME]",
    ),
    (
        # Greetings: "Dear Ms. Rivera," / "Hi Priya Raman,". Not "Dear Member,".
        "name",
        re.compile(
            r"(?m)^([ \t]*(?:Dear|Hi|Hello)[ \t]+)"
            r"(?!(?:Member|Members|Patient|Customer|Sir|Madam|Provider|Subscriber)\b)"
            rf"((?:(?:Mr|Mrs|Ms|Mx|Dr)\.?[ \t]+)?{_NAME}(?:[ \t]+{_NAME}){{0,3}})"
            r"(?=[ \t]*[,:!])"
        ),
        r"\1[PATIENT_NAME]",
    ),
    (
        "dob",
        re.compile(
            rf"(?i)\b(Fecha de nacimiento){_LABEL}"
            r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2} de [a-z]+ del? \d{4})"
        ),
        r"\1: [DOB]",
    ),
    (
        # "Número de afiliado: X", "ID de miembro: X", "Número de identificación del
        # paciente: X". The claim number ("Número de reclamación") is kept.
        "member_id",
        re.compile(
            rf"(?i)\b({_ES_NUMBER}(?:{_ES_OF}identificaci[óo]n)?{_ES_OF}"
            rf"(?:{_ES_PERSON}|p[óo]liza|Medicaid|Medicare)){_LABEL}(?=[A-Z0-9-]*\d)[A-Z0-9-]{{5,}}"
        ),
        r"\1: [MEMBER_ID]",
    ),
    (
        "account",
        re.compile(
            rf"(?i)\b({_ES_NUMBER}{_ES_OF}cuenta(?:{_ES_OF}{_ES_PERSON})?){_LABEL}"
            r"(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,}"
        ),
        r"\1: [ACCOUNT]",
    ),
    (
        # "Calle Luna 45" and "45 Calle Luna".
        "address",
        re.compile(
            rf"\b(?:{_ES_STREET}(?:[ \t]+(?:de|del|la|las|los|{_NAME})){{1,5}},?[ \t]+"
            rf"(?:#|No\.?|N[úu]m\.?)?[ \t]*\d{{1,6}}\b|\d{{1,6}}[ \t]+{_ES_STREET}"
            rf"(?:[ \t]+(?:de|del|la|las|los|{_NAME}|\d{{1,4}})){{1,5}})"
        ),
        "[ADDRESS]",
    ),
    (
        "name",
        re.compile(
            rf"(?im)^([ \t]*(?:[^\n:/]{{1,30}}/[ \t]*)?"
            rf"(?:Nombre(?: completo)?(?:{_ES_OF}{_ES_PERSON})?|{_ES_PERSON})[ \t]*:[ \t]*)"
            + _VALUE
        ),
        r"\1[PATIENT_NAME]",
    ),
    (
        # "Estimada Sra. López:" / "Estimado/a Juan Pérez,". Not "Estimado miembro:".
        "name",
        re.compile(
            r"(?m)^([ \t]*(?:Estimad[oa](?:/a|\(a\))?|Hola)[ \t]+)"
            r"(?!(?:Miembro|Afiliad[oa]|Paciente|Client[ea]|Señora?|Asegurad[oa]|Proveedora?)\b)"
            rf"((?:(?:Sra?|Srta|Dra?)\.?[ \t]+)?{_NAME}(?:[ \t]+(?:de|del|la|los|{_NAME})){{0,5}})"
            r"(?=[ \t]*[,:!])"
        ),
        r"\1[PATIENT_NAME]",
    ),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return redacted text and a count of replacements per identifier type."""
    counts: Counter[str] = Counter()
    for kind, pattern, replacement in _RULES:
        text, n = pattern.subn(replacement, text)
        if n:
            counts[kind] += n
    return text, dict(counts)
