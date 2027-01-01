"""Run the ClaimBack eval suite.

    python evals/run_evals.py --client demo                 # offline baseline, free
    python evals/run_evals.py --client ollama --runs 3      # local open model, mean of 3 runs
    python evals/run_evals.py --client claude --split test  # held-out cases only
    python evals/run_evals.py --client ollama --judge       # + rubric scores from a judge

Cases in evals/expected.json carry a split: `dev` (the clean letters the pipeline was
built against), `test` (held-out messy layouts, never used for tuning) or `es` (letters
in Spanish). Scores are reported per split. `--judge` adds an LLM-as-judge rubric (see
claimback/judge.py): a separate grader call scores each letter pass/fail on five criteria.
Writes a JSON report to evals/results/<client>.json (<client>_<split>.json for a single
split) and prints a markdown table.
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

from claimback.config import load_env, make_client, make_judge  # noqa: E402
from claimback.evaluation import (  # noqa: E402
    DRAFT_CHECKS,
    FIELDS,
    evaluate_retrieval,
    name_redacted,
    score_draft,
    score_extraction,
    summarize,
)
from claimback.judge import CRITERIA, judge_letter  # noqa: E402
from claimback.pipeline import analyze  # noqa: E402
from claimback.retrieve import Retriever  # noqa: E402

SPLITS = ("dev", "test", "es")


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
        "judge": summarize([r["judge"] for r in rows if r["judge"]]),
    }


def by_split(rows: list[dict]) -> dict[str, dict]:
    out = {s: block([r for r in rows if r["split"] == s]) for s in SPLITS}
    out = {s: b for s, b in out.items() if b["cases"]}
    if len(out) > 1:
        out["all"] = block(rows)
    return out


def score_case(llm, case: dict, text: str, judge=None) -> tuple[dict, dict, dict, dict]:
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
            {},  # no letter, nothing to judge
            {"error": f"{type(e).__name__}: {e}"},
        )
    ex = score_extraction(result.extraction, case["expected"])
    dr = score_draft(result, name, source_text=text)
    if name:
        dr["name_redacted"] = name_redacted(text, name)
    info = {"adjustments": result.adjustments}
    verdicts: dict[str, bool] = {}
    if judge is not None:
        try:
            grade = judge_letter(judge, result.draft, result.extraction)
        except Exception as e:  # a judge failure is reported, not scored as a bad letter
            info["judge_error"] = f"{type(e).__name__}: {e}"
        else:
            verdicts = grade.passes()
            info["judge_evidence"] = {c: grade.evidence(c) for c, ok in verdicts.items() if not ok}
    info["misses"] = [k for k, ok in {**ex, **dr}.items() if not ok] + [
        f"judge:{k}" for k, ok in verdicts.items() if not ok
    ]
    return ex, dr, verdicts, info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client", choices=["demo", "claude", "ollama"], default="demo")
    parser.add_argument(
        "--runs", type=int, default=1, help="Repeat the suite to measure run-to-run variance."
    )
    parser.add_argument("--split", choices=["all", *SPLITS], default="all")
    parser.add_argument(
        "--judge",
        nargs="?",
        const="ollama",
        choices=["ollama", "claude"],
        help="Grade every letter with an LLM judge (default: local Qwen 3 8B via Ollama).",
    )
    parser.add_argument("--judge-model", help="Override the judge model.")
    args = parser.parse_args()

    load_env(ROOT / ".env")
    if "claude" in (args.client, args.judge) and not (
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    ):
        sys.exit("No ANTHROPIC_API_KEY found. Add it to .env (see .env.example).")

    llm = make_client(args.client)
    judge = make_judge(args.judge, args.judge_model) if args.judge else None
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
            ex, dr, verdicts, info = score_case(llm, case, text, judge)
            run_rows.append(
                {"split": case["split"], "extraction": ex, "draft": dr, "judge": verdicts}
            )
            per_case.append({"run": run, "file": case["file"], "split": case["split"], **info})
            status = (
                f"ERROR {info['error']}"
                if "error" in info
                else "ok"
                if not info["misses"]
                else "missed: " + ", ".join(info["misses"])
            )
            print(f"[{case['split']}] {case['file']:<44} {status}")
        rows += run_rows
        runs.append(by_split(run_rows))

    splits = by_split(rows)
    # Retrieval is scored on hand-written queries, so it does not depend on the client.
    gold = json.loads((ROOT / "evals" / "retrieval_gold.json").read_text(encoding="utf-8"))
    retrieval = evaluate_retrieval(
        Retriever(), [c for c in gold["cases"] if args.split == "all" or c["split"] == args.split]
    )
    report = {
        "client": args.client,
        "model": label,
        "cases": len(cases),
        "runs": args.runs,
        "seconds": round(time.perf_counter() - started, 1),
        "errors": sum("error" in c for c in per_case),
        "judge": {"client": args.judge, "model": judge.model, "criteria": list(CRITERIA)}
        if judge
        else None,
        "judge_errors": sum("judge_error" in c for c in per_case),
        "splits": splits,
        "retrieval": retrieval,
        "per_run": runs,
        "per_case": per_case,
    }
    name = f"{args.client}_judged_by_{args.judge}" if judge else args.client
    if args.split != "all":  # never replace the full report with part of one
        name += f"_{args.split}"
    out = ROOT / "evals" / "results" / f"{name}.json"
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
            "**"
            + cell(s, splits[s]["extraction_overall"], lambda b: b["extraction_overall"])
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
    if judge:
        print(f"| *judge: {judge.model}* |" + " |" * len(cols))
        for k in CRITERIA:
            print(
                f"| {k} | "
                + " | ".join(
                    cell(s, splits[s]["judge"][k], lambda b, k=k: b["judge"].get(k, 0.0))
                    if k in splits[s]["judge"]
                    else "-"
                    for s in cols
                )
                + " |"
            )
        print(f"\nJudge errors: {report['judge_errors']}.")
    rs = retrieval["splits"]
    print("\nRetrieval (BM25, hand-labelled sections)\n")
    print("| Metric | " + " | ".join(f"{s} ({rs[s]['cases']})" for s in rs) + " |")
    print("|---|" + "---|" * len(rs))
    for m in [k for k in next(iter(rs.values())) if k != "cases"]:
        print(
            f"| {m} | "
            + " | ".join(f"{rs[s][m]:.0%}" if m != "mrr" else f"{rs[s][m]:.2f}" for s in rs)
            + " |"
        )
    print(f"\nErrors: {report['errors']}. Report written to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
