"""Run the ClaimBack eval suite.

    python evals/run_evals.py --client demo                 # offline baseline, free
    python evals/run_evals.py --client ollama --runs 3      # local open model, mean of 3 runs
    python evals/run_evals.py --client claude --split test  # held-out cases only

Cases in evals/expected.json carry a split: `dev` (the clean letters the pipeline was
built against) or `test` (held-out messy layouts, never used for tuning). Scores are
reported per split. Writes a JSON report to evals/results/<client>.json and prints a
markdown table.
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
from claimback.evaluation import (  # noqa: E402
    DRAFT_CHECKS,
    FIELDS,
    name_redacted,
    score_draft,
    score_extraction,
    summarize,
)
from claimback.pipeline import analyze  # noqa: E402

SPLITS = ("dev", "test")


def block(rows: list[dict]) -> dict:
    """Extraction and draft scores for a set of scored cases."""
    extraction = summarize([r["extraction"] for r in rows])
    return {
        "cases": len(rows),
        "extraction_overall": round(sum(extraction.values()) / len(extraction), 3)
        if extraction
        else 0.0,
        "extraction": extraction,
        "draft": summarize([r["draft"] for r in rows]),
    }


def by_split(rows: list[dict]) -> dict[str, dict]:
    out = {s: block([r for r in rows if r["split"] == s]) for s in SPLITS}
    out = {s: b for s, b in out.items() if b["cases"]}
    if len(out) > 1:
        out["all"] = block(rows)
    return out


def score_case(llm, case: dict, text: str) -> tuple[dict, dict, dict]:
    name = case.get("patient_name")
    try:
        result = analyze(llm, text=text)
    except Exception as e:  # a failed case scores zero but doesn't stop the run
        failed = {k: False for k in DRAFT_CHECKS if name or "name" not in k}
        if name:
            failed["name_redacted"] = name_redacted(text, name)
        return (
            {f: False for f in FIELDS},
            failed,
            {"error": f"{type(e).__name__}: {e}"},
        )
    ex = score_extraction(result.extraction, case["expected"])
    dr = score_draft(result, name, source_text=text)
    if name:
        dr["name_redacted"] = name_redacted(text, name)
    misses = [k for k, ok in {**ex, **dr}.items() if not ok]
    return ex, dr, {"misses": misses, "adjustments": result.adjustments}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", choices=["demo", "claude", "ollama"], default="demo")
    parser.add_argument(
        "--runs", type=int, default=1, help="Repeat the suite to measure run-to-run variance."
    )
    parser.add_argument("--split", choices=["all", *SPLITS], default="all")
    args = parser.parse_args()

    load_env(ROOT / ".env")
    if args.client == "claude" and not (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    ):
        sys.exit("No ANTHROPIC_API_KEY found. Add it to .env (see .env.example).")

    llm = make_client(args.client)
    label = getattr(llm, "model", args.client)
    cases = json.loads((ROOT / "evals" / "expected.json").read_text(encoding="utf-8"))["cases"]
    cases = [c for c in cases if args.split == "all" or c["split"] == args.split]

    rows, per_case, runs = [], [], []
    started = time.perf_counter()
    for run in range(1, args.runs + 1):
        if args.runs > 1:
            print(f"\n--- run {run}/{args.runs}")
        run_rows = []
        for case in cases:
            text = (ROOT / "samples" / case["file"]).read_text(encoding="utf-8")
            ex, dr, info = score_case(llm, case, text)
            run_rows.append({"split": case["split"], "extraction": ex, "draft": dr})
            per_case.append({"run": run, "file": case["file"], "split": case["split"], **info})
            status = (
                f"ERROR {info['error']}"
                if "error" in info
                else "ok" if not info["misses"] else "missed: " + ", ".join(info["misses"])
            )
            print(f"[{case['split']}] {case['file']:<44} {status}")
        rows += run_rows
        runs.append(by_split(run_rows))

    splits = by_split(rows)
    report = {
        "client": args.client,
        "model": label,
        "cases": len(cases),
        "runs": args.runs,
        "seconds": round(time.perf_counter() - started, 1),
        "errors": sum("error" in c for c in per_case),
        "splits": splits,
        "per_run": runs,
        "per_case": per_case,
    }
    out = ROOT / "evals" / "results" / f"{args.client}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def cell(split: str, value: float, pick) -> str:
        values = [pick(r[split]) for r in runs]
        spread = f" ({min(values):.0%}-{max(values):.0%})" if len(values) > 1 else ""
        return f"{value:.0%}{spread}"

    cols = list(splits)
    title = f"{label}, mean of {args.runs} runs" if args.runs > 1 else label
    print(f"\n{title}\n")
    print("| Metric | " + " | ".join(f"{s} ({splits[s]['cases']})" for s in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for f in FIELDS:
        print(f"| {f} | " + " | ".join(f"{splits[s]['extraction'][f]:.0%}" for s in cols) + " |")
    print(
        "| **extraction overall** | "
        + " | ".join(
            "**" + cell(s, splits[s]["extraction_overall"], lambda b: b["extraction_overall"])
            + "**"
            for s in cols
        )
        + " |"
    )
    for k in DRAFT_CHECKS:
        if any(k in splits[s]["draft"] for s in cols):
            print(
                f"| {k} | "
                + " | ".join(
                    cell(s, splits[s]["draft"][k], lambda b, k=k: b["draft"].get(k, 0.0))
                    if k in splits[s]["draft"]
                    else "-"
                    for s in cols
                )
                + " |"
            )
    print(f"\nErrors: {report['errors']}. Report written to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
