"""Run the ClaimBack eval suite.

    python evals/run_evals.py --client demo     # offline baseline, free
    python evals/run_evals.py --client claude   # real model, needs ANTHROPIC_API_KEY

Scores field-level extraction accuracy plus draft checks (citation validity, evidence
checklist present, claim number quoted, no patient-name leak). Writes a JSON report to
evals/results/<client>.json and prints a markdown table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from claimback.demo import HeuristicClient  # noqa: E402
from claimback.evaluation import FIELDS, score_draft, score_extraction, summarize  # noqa: E402
from claimback.llm import ClaudeClient  # noqa: E402
from claimback.pipeline import analyze  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", choices=["demo", "claude"], default="demo")
    args = parser.parse_args()

    llm = HeuristicClient() if args.client == "demo" else ClaudeClient()
    cases = json.loads((ROOT / "evals" / "expected.json").read_text(encoding="utf-8"))["cases"]

    extraction_rows, draft_rows, per_case = [], [], []
    started = time.perf_counter()
    for case in cases:
        text = (ROOT / "samples" / case["file"]).read_text(encoding="utf-8")
        result = analyze(llm, text=text)
        ex = score_extraction(result.extraction, case["expected"])
        dr = score_draft(result, case.get("patient_name"))
        extraction_rows.append(ex)
        draft_rows.append(dr)
        misses = [k for k, ok in {**ex, **dr}.items() if not ok]
        per_case.append({"file": case["file"], "misses": misses})
        print(f"{case['file']:<36} {'ok' if not misses else 'missed: ' + ', '.join(misses)}")

    report = {
        "client": args.client,
        "cases": len(cases),
        "seconds": round(time.perf_counter() - started, 1),
        "extraction": summarize(extraction_rows),
        "draft": summarize(draft_rows),
        "per_case": per_case,
    }
    overall = sum(report["extraction"].values()) / len(report["extraction"])
    report["extraction_overall"] = round(overall, 3)

    out = ROOT / "evals" / "results" / f"{args.client}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n| Field | {args.client} |\n|---|---|")
    for f in FIELDS:
        print(f"| {f} | {report['extraction'][f]:.0%} |")
    print(f"| **extraction overall** | **{overall:.0%}** |")
    for k, v in report["draft"].items():
        print(f"| {k} | {v:.0%} |")
    print(f"\nReport written to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
