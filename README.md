# ClaimBack

**An AI copilot that helps patients fight wrongful health-insurance claim denials.**

Upload a denial letter or Explanation of Benefits. ClaimBack reads it, works out your appeal
deadlines, and drafts an appeal letter that cites the actual appeal rules, with every citation
checked before you see it.

[![CI](https://github.com/diegoabreug/claimback/actions/workflows/ci.yml/badge.svg)](https://github.com/diegoabreug/claimback/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

---

## Why this exists

US health insurers deny a large share of claims. A KFF analysis of federal data on ACA
Marketplace plans found that insurers denied about 17% of in-network claims, and patients
appealed only a tiny fraction of those denials. Appeals often succeed, but the process is
confusing: deadlines depend on the type of plan, the rules are spread across federal
regulations, and a good letter has to rebut the insurer's exact reason.

ClaimBack turns a confusing letter into three things a patient can act on today:

1. **The facts.** Insurer, claim number, what was denied, the reason code, and the amount.
2. **The deadlines.** Computed in code from the plan type and the denial date, never guessed by the model.
3. **A cited appeal letter.** Plus an evidence checklist and next steps.

## How it works

```mermaid
flowchart LR
    A[Denial letter<br/>text / PDF / photo] --> B[Local PHI redaction]
    B --> C[Claude: structured extraction<br/>Pydantic schema]
    C --> D[Deterministic deadline engine<br/>CFR-based rules]
    C --> E[BM25 retrieval over<br/>curated appeal knowledge base]
    D --> F[Claude: grounded drafting<br/>cites sources as S#]
    E --> F
    F --> G[Citation verifier]
    G --> H[Letter + deadlines +<br/>evidence checklist]
```

| Stage | Module | Notes |
|---|---|---|
| Redaction | [`redact.py`](claimback/redact.py) | Strips names, member IDs, SSNs, contact details and birth dates from text **before** it leaves the machine. |
| Extraction | [`llm.py`](claimback/llm.py) | Claude with structured outputs, validated against a typed Pydantic schema. Reads text, PDFs and photos. |
| Deadlines | [`deadlines.py`](claimback/deadlines.py) | Pure functions: 180 days for job-based and Marketplace plans, 65 for Medicare Advantage, 60 for Medicaid, expedited and external review. |
| Retrieval | [`retrieve.py`](claimback/retrieve.py) | Dependency-free BM25 over a curated knowledge base, routed by plan type and denial category. |
| Drafting | [`llm.py`](claimback/llm.py) | Claude writes the letter using only the retrieved sources and the extracted facts; unknowns become `[PLACEHOLDERS]`. |
| Verification | [`pipeline.py`](claimback/pipeline.py) | Every `[S#]` citation is checked against the sources the model was given. |

More detail in [docs/architecture.md](docs/architecture.md).

### Design decisions

- **The model never computes deadlines.** A wrong date can cost a patient their appeal rights, so deadline math is deterministic, cited and unit tested.
- **Grounded generation with verified citations.** The drafting prompt allows legal claims only when a numbered source supports them, and the pipeline flags any citation that doesn't match a real source.
- **Privacy by default.** Text is redacted locally first. The eval suite checks that patient names never reach the letter.
- **Swappable model layer.** Everything talks to an `LLMClient` protocol. The Claude client is the product; an offline rule-based client powers demo mode and the test suite.
- **Resilient API usage.** Typed structured outputs, explicit handling of refusals and truncated output, and server-side model fallbacks.

## Quickstart

```bash
git clone https://github.com/diegoabreug/claimback.git
cd claimback
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env            # add your ANTHROPIC_API_KEY (leave it out to run in demo mode)
uvicorn claimback.api:app --reload
```

Open http://localhost:8000 and click **Load a sample denial**.

With no API key the app runs in **demo mode**: a rule-based client that works fully offline, so anyone can try the UI.

### Command line

```bash
claimback analyze samples/medical-necessity-mri.txt --notes "8 weeks of physical therapy first"
claimback analyze my-denial.pdf --json
```

### Docker

```bash
docker build -t claimback .
docker run -p 8000:8000 --env-file .env claimback
```

### API

`POST /api/analyze` takes multipart form data: `text` and/or `file` (PDF, PNG, JPEG, WebP or TXT), plus optional `notes`. It returns the extraction, deadlines, retrieved sources, draft and citation check. Interactive docs are at `/docs`.

## Evaluation

ClaimBack ships with an eval suite over synthetic denial letters in [`samples/`](samples), with gold labels in [`evals/expected.json`](evals/expected.json).

```bash
python evals/run_evals.py --client demo     # offline baseline, free
python evals/run_evals.py --client claude   # real model, needs ANTHROPIC_API_KEY
```

It scores field-level extraction accuracy and four checks on each draft: citations valid, evidence checklist present, claim number quoted, and no patient-name leak.

Current results for the offline baseline (6 cases):

| Metric | Demo baseline |
|---|---|
| Extraction accuracy (10 fields) | 95% |
| Citations valid | 100% |
| No patient-name leak | 100% |

The rule-based baseline was written against these same samples, so it is an upper bound for rules, not a fair benchmark. Harder held-out cases (scanned PDFs, OCR noise, unusual layouts) are the next step on the [roadmap](https://github.com/diegoabreug/claimback/issues).

## Development

```bash
pytest            # unit + API tests (no API key needed)
ruff check .      # lint
```

CI runs lint, tests and the offline eval on every push.

## Roadmap

Planned work is tracked in [GitHub issues](https://github.com/diegoabreug/claimback/issues): harder eval cases, an LLM-as-judge for letter quality, a vector store for a larger knowledge base, state-specific rules, PDF export, and a deadline-reminder feature.

## Disclaimer

ClaimBack provides general information, not legal or medical advice. Always read your plan documents and confirm deadlines with your insurer. Use synthetic data or your own documents only.

## License

[MIT](LICENSE)
