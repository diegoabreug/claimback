"""Property-based tests for local redaction.

Hypothesis generates identifiers in the shapes denial letters use and embeds them in a
letter. Every identifier must be removed, claim facts must survive, and redacting twice
must change nothing.
"""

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

word = st.from_regex(r"[A-Z][a-z]{2,10}", fullmatch=True).filter(lambda w: w not in NOT_NAMES)
names = st.lists(word, min_size=1, max_size=3).map(" ".join)
name_labels = st.sampled_from(
    [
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
)
id_values = st.from_regex(r"[A-Z0-9]{2,4}(-[A-Z0-9]{2,5}){1,3}", fullmatch=True)
id_labels = st.sampled_from(
    [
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
)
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
