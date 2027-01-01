"""Property-based tests for local redaction.

Hypothesis generates identifiers in the shapes denial letters use and embeds them in a
letter. Every identifier must be removed, claim facts must survive, and redacting twice
must change nothing.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from claimback.redact import redact

# Words a greeting or label could start with that are not names.
NOT_NAMES = {
    "Member",
    "Members",
    "Patient",
    "Customer",
    "Sir",
    "Madam",
    "Provider",
    "Subscriber",
    "Mr",
    "Mrs",
    "Ms",
    "Mx",
    "Dr",
}

NAME_LABELS = [
    "Patient",
    "Patient Name",
    "Member",
    "Member Name",
    "Subscriber",
    "Insured",
    "Enrollee",
    "Beneficiary",
    "Employee",
    "Dependent",
    "Policyholder",
    "Paciente / Patient",
    "Nombre / Member Name",
]
ID_LABELS = [
    "Member ID",
    "Subscriber ID",
    "Employee ID",
    "Enrollee ID",
    "Medicaid ID",
    "Medicare Number",
    "Policy Number",
    "Plan member number",
    "Member No.",
]
LABELS = NAME_LABELS + ID_LABELS


def is_name(w: str) -> bool:
    """Not a word, or part of one, that the letter keeps: "Dat" would be found in "Date"."""
    kept = letter(*NOT_NAMES, *LABELS, "We reviewed your claim.")
    return w not in kept


word = st.from_regex(r"[A-Z][a-z]{2,10}", fullmatch=True).filter(is_name)
names = st.lists(word, min_size=1, max_size=3).map(" ".join)
name_labels = st.sampled_from(NAME_LABELS)
id_values = st.from_regex(r"[A-Z0-9]{2,4}(-[A-Z0-9]{2,5}){1,3}", fullmatch=True)
id_labels = st.sampled_from(ID_LABELS)
accounts = st.from_regex(r"[A-Z]{0,2}[0-9]{4,10}", fullmatch=True)
account_labels = st.sampled_from(["Account Number", "Account #", "Patient Account No.", "Acct"])
streets = st.builds(
    lambda n, words, suffix, unit: f"{n} {words} {suffix}{unit}",
    st.integers(1, 99999),
    st.lists(word, min_size=1, max_size=3).map(" ".join),
    st.sampled_from(
        [
            "Street",
            "St.",
            "Avenue",
            "Ave",
            "Road",
            "Blvd",
            "Lane",
            "Drive",
            "Court",
            "Way",
            "Parkway",
            "HWY",
        ]
    ),
    st.sampled_from(["", ", Apt 4B", " Suite 210", " #12"]),
)
urls = st.builds(
    lambda host, path: f"https://{host}.example/{path}",
    st.from_regex(r"[a-z]{3,12}", fullmatch=True),
    st.from_regex(r"[a-zA-Z0-9/_=?&-]{0,30}", fullmatch=True),
)
ssns = st.from_regex(r"[0-9]{3}-[0-9]{2}-[0-9]{4}", fullmatch=True)
phones = st.from_regex(r"\(?[2-9][0-9]{2}\)? ?[0-9]{3}-[0-9]{4}", fullmatch=True)

CLAIM_FACTS = (
    "Claim Number: NWH-2026-0318842\n"
    "Date of Service: February 10, 2026\n"
    "Billed Amount: $2,450.00\n"
    "Adjustment: CO-50\n"
)


def letter(*lines: str) -> str:
    return "Northwind Health Plan\n\n" + "\n".join(lines) + "\n" + CLAIM_FACTS


def assert_clean(text: str, *secrets: str) -> str:
    out, _ = redact(text)
    for secret in secrets:
        assert secret not in out, f"{secret!r} survived:\n{out}"
    for fact in CLAIM_FACTS.splitlines():
        assert fact in out, f"claim fact lost: {fact!r}"
    assert redact(out)[0] == out, "redaction is not idempotent"
    return out


@given(name_labels, names, id_labels, id_values)
def test_labelled_names_and_member_ids_are_removed(name_label, name, id_label, member_id):
    out = assert_clean(letter(f"{name_label}: {name}", f"{id_label}: {member_id}"), name, member_id)
    assert "[PATIENT_NAME]" in out
    # An ID shaped like an SSN (000-00-0000) is caught by the SSN rule first: still removed.
    assert "[MEMBER_ID]" in out or "[SSN]" in out


@given(names, id_values)
def test_name_and_id_in_two_columns_are_both_removed(name, member_id):
    assert_clean(letter(f"Patient: {name}          Member ID: {member_id}"), name, member_id)


@given(st.sampled_from(["Dear", "Hi", "Hello"]), st.sampled_from(["", "Ms. ", "Dr "]), names)
def test_greeting_names_are_removed(greeting, title, name):
    out = assert_clean(letter(f"{greeting} {title}{name},", "We reviewed your claim."), name)
    assert f"{greeting} [PATIENT_NAME]," in out


@given(account_labels, accounts)
def test_account_numbers_are_removed(label, account):
    assert "[ACCOUNT]" in assert_clean(letter(f"{label}: {account}"), account)


@given(streets)
def test_street_addresses_are_removed(address):
    assert "[ADDRESS]" in assert_clean(letter(f"Mail to: {address}, Springfield, IL"), address)


@given(urls, ssns, phones)
def test_urls_ssns_and_phones_are_removed(url, ssn, phone):
    assert_clean(letter(f"Log in at {url} today.", f"SSN {ssn}, call {phone}."), url, ssn, phone)


@given(st.text(alphabet=st.characters(codec="ascii"), max_size=300))
def test_redaction_is_idempotent_on_any_text(text):
    once, _ = redact(text)
    assert redact(once)[0] == once


def test_generic_greetings_and_insurer_lines_are_kept():
    text = letter("Dear Member,", "Hi there,", "Group Plan: Lakeshore Logistics Employee Plan")
    out, counts = redact(text)
    assert "Dear Member," in out and "Hi there," in out
    assert "Lakeshore Logistics Employee Plan" in out
    assert "name" not in counts


@pytest.mark.parametrize(
    ("line", "secret", "label"),
    [
        ("Nombre del afiliado: Juan Pérez Gómez", "Juan", "Nombre del afiliado: "),
        ("Nombre de la paciente: Ana Ruiz", "Ana", "Nombre de la paciente: "),
        ("Paciente: María de la Cruz", "Cruz", "Paciente: "),
        ("Asegurado/a: Luis Ortiz", "Luis", "Asegurado/a: "),
        ("Patient / Paciente: Luis Ortiz", "Luis", "Patient / Paciente: "),
        ("Número de afiliado: XYZ998877", "998877", "Número de afiliado: "),
        ("ID de miembro XYZ998877", "998877", "ID de miembro: "),
        ("No. de identificación del paciente: 99-88771", "88771", "No. de identificación"),
        ("Número de póliza: AB-123456", "123456", "Número de póliza: "),
        ("Número de cuenta del paciente: 445566", "445566", "Número de cuenta"),
        ("Fecha de nacimiento: 04/17/1988", "1988", "Fecha de nacimiento: "),
        ("Fecha de nacimiento: 17 de abril de 1988", "1988", "Fecha de nacimiento: "),
        ("Estimado Juan Pérez:", "Juan", "Estimado "),
        ("Estimada Sra. López de la Torre,", "Torre", "Estimada "),
        ("Dear María López,", "María", "Dear "),
        ("Vive en Calle de la Luna 45", "Luna", "Vive en "),
        ("Vive en 45 Calle Ocho", "Ocho", "Vive en "),
    ],
)
def test_spanish_identifiers_are_removed(line, secret, label):
    out, counts = redact(line)
    assert secret not in out and out.startswith(label)
    assert sum(counts.values()) == 1
    assert redact(out)[0] == out


@pytest.mark.parametrize(
    "line",
    [
        "Aseguradora: Plan de Salud Northwind",
        "Número de reclamación: NWH-2026-0318842",
        "Estimado miembro:",
        "Estimado Afiliado:",
        "Fecha de la denegación: 03/02/2026",
        "El paciente completó 8 semanas de fisioterapia.",
        "Número de póliza: consulte su tarjeta",
    ],
)
def test_spanish_claim_facts_are_kept(line):
    assert redact(line) == (line, {})
