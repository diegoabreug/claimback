"""Compare BM25, vector and hybrid retrieval on the hand-labelled retrieval cases.

    python evals/compare_retrievers.py                # all three; needs `ollama serve`
    python evals/compare_retrievers.py --split dev    # tune on dev, check test once

The vector and hybrid retrievers embed with a local Ollama model (default
nomic-embed-text, override with CLAIMBACK_EMBED_MODEL). Results are written to
evals/results/retrieval_comparison.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from claimback.config import RETRIEVERS, make_retriever  # noqa: E402
from claimback.evaluation import RETRIEVAL_KS, evaluate_retrieval  # noqa: E402
from claimback.local import OllamaEmbedder  # noqa: E402

SPLITS = ("dev", "test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["all", *SPLITS], default="all")
    parser.add_argument("--retrievers", nargs="+", choices=RETRIEVERS, default=list(RETRIEVERS))
    args = parser.parse_args(argv)

    gold = json.loads((ROOT / "evals" / "retrieval_gold.json").read_text(encoding="utf-8"))
    cases = [
        c for c in gold["cases"] if c["split"] in (SPLITS if args.split == "all" else (args.split,))
    ]

    results = {name: evaluate_retrieval(make_retriever(name), cases) for name in args.retrievers}
    uses_embeddings = bool(set(args.retrievers) - {"bm25"})
    report = {
        "embed_model": OllamaEmbedder().model if uses_embeddings else None,
        "split": args.split,
        "results": results,
    }
    out = ROOT / "evals" / "results" / "retrieval_comparison.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    metrics = [f"recall@{k}" for k in RETRIEVAL_KS] + ["mrr"]
    first = results[args.retrievers[0]]["splits"]
    shown = (*SPLITS, "all") if args.split == "all" else (args.split,)
    for split in [s for s in shown if s in first]:
        print(f"\n{split} ({first[split]['cases']} cases)\n")
        print("| Retriever | " + " | ".join(metrics) + " |")
        print("|---|" + "---|" * len(metrics))
        for name in args.retrievers:
            row = results[name]["splits"][split]
            cells = [f"{row[m]:.2f}" if m == "mrr" else f"{row[m]:.0%}" for m in metrics]
            print(f"| {name} | " + " | ".join(cells) + " |")
    print(f"\nWrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
