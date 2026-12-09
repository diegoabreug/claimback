"""Spot-check the LLM judge against hand-graded letters.

    python evals/check_judge.py                       # local judge (Qwen 3 8B via Ollama)
    python evals/check_judge.py --judge claude        # Claude as the judge
    python evals/check_judge.py --judge-model hermes3:8b

evals/judge_gold.json holds appeal letters graded by hand on the same rubric the judge
uses (see claimback/judge.py), in two sets: `tuning` (the judge prompt was revised once
after seeing these) and `validation` (graded before the revised judge saw them). A judge
score only means something if the judge agrees with a careful human reader, so this
reports agreement per criterion (accuracy and Cohen's kappa) and lists every
disagreement with the judge's evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from claimback.config import load_env, make_judge  # noqa: E402
from claimback.judge import CRITERIA, agreement, judge_letter  # noqa: E402
from claimback.models import DenialExtraction  # noqa: E402

SETS = ("tuning", "validation")


def gold_problems(letters: list[dict]) -> list[str]:
    """Everything wrong with the hand-graded file, found before any judge call.

    A full check takes minutes on a local model; a missing label should not surface as a
    KeyError halfway through it.
    """
    problems, seen = [], set()
    for i, item in enumerate(letters):
        name = item.get("id") or f"letter #{i + 1}"
        if name in seen:
            problems.append(f"{name}: duplicate id")
        seen.add(name)
        if item.get("set") not in SETS:
            problems.append(f"{name}: set must be one of {', '.join(SETS)}")
        if not str(item.get("letter", "")).strip():
            problems.append(f"{name}: letter is empty")
        for field in ("labels", "notes"):
            got = item.get(field) or {}
            missing = [c for c in CRITERIA if c not in got]
            extra = sorted(set(got) - set(CRITERIA))
            if missing:
                problems.append(f"{name}: {field} missing {', '.join(missing)}")
            if extra:
                problems.append(f"{name}: {field} has unknown {', '.join(extra)}")
        if any(not isinstance(v, bool) for v in (item.get("labels") or {}).values()):
            problems.append(f"{name}: labels must be true or false")
        try:
            DenialExtraction.model_validate(item.get("extraction"))
        except Exception as e:
            problems.append(f"{name}: extraction is invalid ({type(e).__name__})")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=["ollama", "claude"], default="ollama")
    parser.add_argument("--judge-model", help="Override the judge model.")
    args = parser.parse_args()

    letters = json.loads((ROOT / "evals" / "judge_gold.json").read_text(encoding="utf-8"))[
        "letters"
    ]
    problems = gold_problems(letters)
    if problems:
        print("evals/judge_gold.json has problems; fix them before running the judge:")
        print("\n".join(f"  - {p}" for p in problems))
        return 1

    load_env(ROOT / ".env")
    judge = make_judge(args.judge, args.judge_model)

    rows: list[tuple[str, str, bool, bool]] = []  # (set, criterion, judge, human)
    disagreements, errors = [], []
    started = time.perf_counter()
    for item in letters:
        extraction = DenialExtraction.model_validate(item["extraction"])
        try:
            grade = judge_letter(judge, item["letter"], extraction, item.get("patient_notes"))
        except Exception as e:  # report and keep going
            errors.append({"id": item["id"], "error": f"{type(e).__name__}: {e}"})
            print(f"{item['id']:<12} ERROR {e}")
            continue
        verdicts = grade.passes()
        wrong = []
        for c in CRITERIA:
            human = item["labels"][c]
            rows.append((item["set"], c, verdicts[c], human))
            if verdicts[c] != human:
                wrong.append(c)
                disagreements.append(
                    {
                        "id": item["id"],
                        "criterion": c,
                        "human": human,
                        "judge": verdicts[c],
                        "judge_evidence": grade.evidence(c),
                        "human_note": item["notes"][c],
                    }
                )
        print(f"{item['id']:<12} " + ("agrees" if not wrong else "differs: " + ", ".join(wrong)))

    def summary(subset: str | None) -> dict:
        sel = [r for r in rows if subset is None or r[0] == subset]
        return {
            "letters": sum(subset is None or item["set"] == subset for item in letters),
            "overall": agreement([(j, h) for _, _, j, h in sel]),
            "per_criterion": {
                c: {
                    **agreement([(j, h) for _, k, j, h in sel if k == c]),
                    "human_fails": sum(not h for _, k, _, h in sel if k == c),
                }
                for c in CRITERIA
            },
        }

    sets = {s: summary(s) for s in SETS}
    sets["all"] = summary(None)
    report = {
        "judge": {"client": args.judge, "model": judge.model},
        "seconds": round(time.perf_counter() - started, 1),
        "errors": errors,
        "sets": sets,
        "disagreements": disagreements,
    }
    out = ROOT / "evals" / "results" / f"judge_check_{args.judge}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def fmt(a: dict) -> str:
        return f"{a['accuracy']:.0%} (kappa {a['kappa']:.2f}; {a['human_fails']} fails)"

    print(f"\nJudge {judge.model} vs. hand labels\n")
    print("| Criterion | " + " | ".join(f"{s} ({sets[s]['letters']})" for s in sets) + " |")
    print("|---|" + "---|" * len(sets))
    for c in CRITERIA:
        print(f"| {c} | " + " | ".join(fmt(sets[s]["per_criterion"][c]) for s in sets) + " |")
    overall = " | ".join(
        f"**{sets[s]['overall']['accuracy']:.0%} (kappa {sets[s]['overall']['kappa']:.2f})**"
        for s in sets
    )
    print(f"| **overall** | {overall} |")
    print(f"\nErrors: {len(errors)}. Report written to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
