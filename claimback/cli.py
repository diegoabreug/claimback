"""Command line: `claimback analyze denial.pdf`."""

from __future__ import annotations

import argparse
import mimetypes
import sys
from pathlib import Path

from .config import PROVIDERS, load_env, make_client
from .llm import RefusalError
from .local import LocalModelError
from .pipeline import analyze


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="claimback", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="Analyze a denial letter and draft an appeal.")
    a.add_argument("path", type=Path, help="Denial letter: .txt, .pdf, .png or .jpg")
    a.add_argument("--notes", help="Extra context from the patient (treatments tried, etc.)")
    a.add_argument("--json", action="store_true", help="Print the full result as JSON.")
    a.add_argument(
        "--provider",
        choices=PROVIDERS,
        help="Model backend (default: CLAIMBACK_PROVIDER, else Claude if a key is set, else demo).",
    )
    a.add_argument("--demo", action="store_true", help="Shortcut for --provider demo.")
    args = parser.parse_args(argv)
    load_env()

    media_type = mimetypes.guess_type(args.path.name)[0] or "text/plain"
    text = document = None
    if media_type == "text/plain":
        text = args.path.read_text(encoding="utf-8")
    else:
        document = args.path.read_bytes()

    llm = make_client("demo" if args.demo else args.provider)
    try:
        result = analyze(
            llm, text=text, document=document, media_type=media_type, patient_notes=args.notes
        )
    except (LocalModelError, RefusalError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(result.model_dump_json(indent=2))
        return 0

    ex = result.extraction
    print(f"Insurer:   {ex.insurer or '-'}")
    print(f"Claim:     {ex.claim_number or '-'}")
    print(f"Denied:    {ex.service_description or '-'}")
    print(f"Reason:    {ex.denial_category.value} ({ex.denial_reason_code or 'no code'})")
    print("\nDeadlines:")
    for d in result.deadlines:
        when = f"{d.due} ({d.days_left} days left)" if d.due else "see note"
        print(f"  - {d.label}: {when}")
    print("\n" + "-" * 72 + "\n" + result.draft.letter + "\n" + "-" * 72)
    if not result.citation_check.ok:
        print("Warning: some citations could not be verified.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
