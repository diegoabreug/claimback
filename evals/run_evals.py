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
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from claimback.config import load_env, make_client  # noqa: E402
from claimback.evaluation import FIELDS, score_draft, score_extraction, summarize  # noqa: E402
from claimback.pipeline import analyze  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", choices=["demo", "claude", "ollama"], default="demo")
    parser.add_argument(
        "--runs", type=int, default=1, help="Repeat the suite to measure run-to-run variance."
    )
    args = parser.parse_args()

    load_env(ROOT / ".env")
    if args.client == "claude" and not (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    ):
        sys.exit("No ANTHROPIC_API_KEY found. Add it to .env (see .env.example).")

    llm = make_client(args.client)
    label = getattr(llm, "model", args.client)
    cases = json.loads((ROOT / "evals" / "expected.json").read_text(encoding="utf-8"))["cases"]

    extraction_rows, draft_rows, per_case, runs = [], [], [], []
    started = time.perf_counter()
    for run in range(1, args.runs + 1):
        if args.runs > 1:
            print(f"\n--- run {run}/{args.runs}")
        run_ex, run_dr = [], []
        for case in cases:
            text = (ROOT / "samples" / case["file"]).read_text(encoding="utf-8")
            try:
                result = analyze(llm, text=text)
            except Exception as e:  # a failed case scores zero but doesn't stop the run
                run_ex.append({f: False for f in FIELDS})
                run_dr.append({})
                per_case.append(
                    {"run": run, "file": case["file"], "error": f"{type(e).__name__}: {e}"}
                )
                print(f"{case['file']:<36} ERROR {type(e).__name__}: {e}")
                continue
            ex = score_extraction(result.extraction, case["expected"])
            dr = score_draft(result, case.get("patient_name"), source_text=text)
            run_ex.append(ex)
            run_dr.append(dr)
            misses = [k for k, ok in {**ex, **dr}.items() if not ok]
            per_case.append(
                {
                    "run": run,
                    "file": case["file"],
                    "misses": misses,
                    "adjustments": result.adjustments,
                }
            )
            print(f"{case['file']:<36} {'ok' if not misses else 'missed: ' + ', '.join(misses)}")
        extraction_rows += run_ex
        draft_rows += run_dr
        run_extraction = summarize(run_ex)
        runs.append(
            {
                "extraction_overall": round(
                    sum(run_extraction.values()) / len(run_extraction), 3
                ),
                "draft": summarize(run_dr),
            }
        )

    report = {
        "client": args.client,
        "model": label,
        "cases": len(cases),
        "runs": args.runs,
        "seconds": round(time.perf_counter() - started, 1),
        "extraction": summarize(extraction_rows),
        "draft": summarize(draft_rows),
        "errors": sum("error" in c for c in per_case),
        "per_run": runs,
        "per_case": per_case,
    }
    overall = sum(report["extraction"].values()) / len(report["extraction"])
    report["extraction_overall"] = round(overall, 3)

    out = ROOT / "evals" / "results" / f"{args.client}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def spread(values: list[float]) -> str:
        return f" (runs: {min(values):.0%}-{max(values):.0%})" if len(values) > 1 else ""

    title = f"{label}, mean of {args.runs} runs" if args.runs > 1 else label
    print(f"\n| Field | {title} |\n|---|---|")
    for f in FIELDS:
        print(f"| {f} | {report['extraction'][f]:.0%} |")
    overall_runs = [r["extraction_overall"] for r in runs]
    print(f"| **extraction overall** | **{overall:.0%}**{spread(overall_runs)} |")
    for k, v in report["draft"].items():
        print(f"| {k} | {v:.0%}{spread([r['draft'].get(k, 0.0) for r in runs])} |")
    print(f"\nReport written to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
