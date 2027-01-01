# ClaimBack

**An AI copilot that helps patients fight wrongful health-insurance claim denials.**

Upload a denial letter or Explanation of Benefits. ClaimBack reads it, works out your appeal
deadlines, and drafts an appeal letter that cites the actual appeal rules, with every citation
checked before you see it.

[![CI](https://github.com/diegoabreug/claimback/actions/workflows/ci.yml/badge.svg)](https://github.com/diegoabreug/claimback/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Loading a sample denial, analyzing it, then viewing the deadlines, the draft letter and the source behind a citation](docs/images/demo.gif)

*Recorded in demo mode, which runs offline on fixed rules with no AI model. The denial letter and the patient are fictional.*

---

## Why this exists

US health insurers deny a large share of claims. A KFF analysis of federal data on ACA
Marketplace plans found that insurers denied about 17% of in-network claims, and patients
appealed only a tiny fraction of those denials. Appeals often succeed, but the process is
confusing: deadlines depend on the type of plan, the rules are spread across federal
regulations, and a good letter has to rebut the insurer's exact reason.

ClaimBack turns a confusing letter into three things a patient can act on today:

1. **The facts.** Insurer, claim number, what was denied, the reason code, and the amount.
2. **The deadlines.** Computed in code from the plan type and the denial date, never guessed by the model. Each dated deadline has an **Add to calendar** button that downloads an `.ics` event with a reminder 7 days before.
3. **A cited appeal letter.** Plus an evidence checklist and next steps. **Download PDF** prints it on a plain letterhead, with the sources it cites listed at the end.

| Facts, deadlines and evidence | Draft letter with checked citations |
|---|---|
| ![The facts from the letter, the appeal deadline with days left, and the evidence to gather](docs/images/results.png) | ![The draft appeal letter with numbered citations and placeholders to fill in](docs/images/letter.png) |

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
| Redaction | [`redact.py`](claimback/redact.py) | Strips names, member and account numbers, SSNs, contact details, street addresses, portal links and birth dates from text **before** it leaves the machine. Property-tested with Hypothesis. |
| Extraction | [`llm.py`](claimback/llm.py) | Claude with structured outputs, validated against a typed Pydantic schema. Reads text, PDFs and photos. |
| Deadlines | [`deadlines.py`](claimback/deadlines.py) | Pure functions: 180 days for job-based and Marketplace plans, 65 for Medicare Advantage, 60 for Medicaid, expedited and external review. |
| Retrieval | [`retrieve.py`](claimback/retrieve.py) | Dependency-free BM25 over a curated knowledge base, routed by plan type and denial category. |
| Drafting | [`llm.py`](claimback/llm.py) | Claude writes the letter using only the retrieved sources and the extracted facts; unknowns become `[PLACEHOLDERS]`. |
| Verification | [`pipeline.py`](claimback/pipeline.py), [`clinical.py`](claimback/clinical.py) | Every `[S#]` citation is checked against the sources the model was given. Any sentence stating a symptom, diagnosis, treatment or duration that isn't in the denial, the extracted facts or the patient's notes is replaced with a placeholder. |

More detail in [docs/architecture.md](docs/architecture.md).

### Design decisions

- **The model never computes deadlines.** A wrong date can cost a patient their appeal rights, so deadline math is deterministic, cited and unit tested.
- **Grounded generation with verified citations.** The drafting prompt allows legal claims only when a numbered source supports them, and the pipeline flags any citation that doesn't match a real source.
- **Privacy by default.** Text is redacted locally first. Uploaded PDFs are read locally with pypdf, and photos with Tesseract OCR when it is installed. That text is redacted and sent instead of the file. The file itself is sent only when no text can be read from it (a scan without OCR), and the result then warns that it went unredacted. The eval suite checks that the patient name was removed before the model saw the text, and that it never reaches the letter. [A test](tests/test_documents.py) proves a name in a PDF never reaches the model.
- **Swappable model layer.** Everything talks to an `LLMClient` protocol with three backends: Claude (best quality, reads PDFs and photos), a local open model through Ollama (free and fully private), and an offline rule-based client for demo mode and tests. The same eval suite scores all three.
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

### Run fully local with an open model (free, private)

ClaimBack can run on an open-weight model through [Ollama](https://ollama.com), so no document ever leaves your computer. Hermes 3 8B runs on a laptop GPU with 8 GB of VRAM.

```bash
ollama pull hermes3:8b
CLAIMBACK_PROVIDER=ollama uvicorn claimback.api:app      # or set it in .env
claimback analyze samples/medical-necessity-mri.txt --provider ollama
```

Set `CLAIMBACK_LOCAL_MODEL` to try another model (for example `llama3.1:8b` or `qwen2.5:14b`). The local client uses Ollama's JSON-schema structured outputs and validates every reply against the same Pydantic models as the Claude client, retrying once on invalid output. It reads text, including the text read from uploaded PDFs (and photos, with OCR). A scan with no readable text needs the Claude provider.

To redact photos and scanned letters too, install the OCR extra and the [Tesseract](https://github.com/tesseract-ocr/tesseract) program: `pip install -e ".[ocr]"`.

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

`POST /api/analyze/stream` takes the same input and answers with Server-Sent Events as the work happens, which is what the web page uses:

| Event | Data |
|---|---|
| `queued`, `reading` | Accepted, then started (at most four letters are analyzed at once) |
| `facts` | Extraction and deadlines |
| `sources` | The retrieved passages; drafting starts |
| `letter` | The next piece of the letter in `text`. `restart: true` means the model started over, so it replaces what came before |
| `checking`, `revising` | The draft is being checked, or sent back once for a problem |
| `result` | The same JSON as `/api/analyze` |
| `error` | `detail`, a message for the user |

The streamed letter is unchecked, and the final one in `result` can differ, so the page labels it and keeps Copy and Download off until the checks finish. Closing the connection stops the analysis.

`POST /api/calendar` takes JSON `{deadline, insurer, claim_number}` (one deadline from that response) and returns an all-day `.ics` event with a 7-day reminder, built to RFC 5545 in [`ics.py`](claimback/ics.py). It is a POST, not a link, so the claim number never ends up in a URL or a server log.

`POST /api/letter.pdf` takes JSON `{letter, claim_number, insurer, passages}` and returns the letter as a US Letter PDF ([`letter_pdf.py`](claimback/letter_pdf.py), using fpdf2): a letterhead with the insurer and claim number, the letter, the cited sources (only those the letter cites, in the order it cites them) and page numbers. It is a POST for the same reason: the letter holds the patient's details. The PDF uses the built-in fonts, so accented letters print, smart quotes and dashes become plain ones, and characters outside Latin-1 print as "?".

`GET /api/metrics` returns latency (p50 and p95), tokens and estimated cost for the last 1,000 analyses, in total and per model and stage. See [Latency, tokens and cost](#latency-tokens-and-cost).

## Evaluation

ClaimBack ships with an eval suite over 18 synthetic denial letters in [`samples/`](samples), with gold labels in [`evals/expected.json`](evals/expected.json). Every case belongs to a split:

- **dev (6 letters):** clean letters the pipeline was built and tuned against.
- **test (10 letters, [`samples/held-out/`](samples/held-out)):** messy layouts that are never used to tune prompts or rules: OCR noise, an EOB table where only one line is denied, a letter covering two claims, a letter with most fields missing, a patient-portal message, a bilingual EOB, an all-caps claim-system printout, a timely-filing denial and a Medicaid drug step-therapy denial.
- **es (2 letters, [`samples/spanish/`](samples/spanish)):** letters written in Spanish, reported apart from the other scores. See [Spanish](#spanish).

```bash
python evals/run_evals.py --client demo                # offline baseline, free
python evals/run_evals.py --client ollama --runs 3     # local open model, free; mean of 3 runs
python evals/run_evals.py --client claude --split test # Claude on the held-out set only
python evals/run_evals.py --client ollama --split es   # the Spanish letters only
```

It scores field-level extraction accuracy and these checks on each draft:

- citations valid (the letter cites at least one source, and only sources it was given)
- every date in the letter appears in the denial, the deadline engine or a cited source
- no internal prompt tags leaked into the letter
- the claim number is included, and whether the model wrote it without the code fallback
- an evidence checklist is present
- no patient-name leak, and whether local redaction removed the name before the model saw the text

A check that doesn't apply to a case (no claim number, no patient name) is skipped, not counted as a failure.

Current results (Hermes is the mean of 3 runs, 48 analyses):

| Metric | Rules: dev | Rules: held-out | Hermes 3 8B: dev | Hermes 3 8B: held-out | Claude |
|---|---|---|---|---|---|
| Extraction accuracy (10 fields) | 95% | **72%** | 100% | **99%** | [pending](https://github.com/diegoabreug/claimback/issues/2) |
| Denial category correct | 100% | 90% | 100% | 100% | pending |
| Citations valid | 100% | 100% | 94% | 97% | pending |
| First draft passed every check | 100% | 100% | 28% | 47% | pending |
| Letter dates grounded | 100% | 100% | 100% | 90% | pending |
| No prompt leak | 100% | 100% | 100% | 100% | pending |
| No patient-name leak in the letter | 100% | 100% | 100% | 100% | pending |
| Patient name redacted before the model | 100% | 100% | 100% | 100% | pending |

Hermes took ~646 s per run of 16 cases on an RTX 5050 laptop GPU; the rules take under a second. That time is from the previous 3-run session: the laptop slept during the latest one, so the `seconds` in its report are not a speed measurement.

How to read this:

- **The held-out set is the honest number.** The rule-based baseline was written against the dev letters and falls from 95% to 72% on layouts it hasn't seen. Hermes holds at 99%, which is the point of using a model.
- **Extraction is stable; drafting isn't.** Extraction scores were identical in all 3 runs. Draft scores swing even when nothing changes: between the last two 3-run sessions, first drafts passing on dev went from 56% to 28%, although for 5 of the 6 dev letters the model was given the same facts and the same drafting request. GPU inference isn't perfectly deterministic and retries use a small temperature, so the eval supports `--runs`, the table shows the mean of 3, and the JSON report has every run. Small differences in the draft rows are noise.
- **Most first drafts fail a check.** The checks cover citations, dates, prompt leaks, made-up clinical facts, doctors' names and member IDs. A failed draft is sent back once, and clinical claims and dates that still aren't supported are replaced with a placeholder. The date step is newer than these scores: in this run, 3 of 48 finished letters kept a wrong date. The eval now reports what the model got right on its own (`model_dates_grounded`) apart from the finished letter.
- **Remaining extraction miss:** the plan type on the OCR-noisy scan.
- **Text only.** Uploaded PDFs are turned into text before redaction, so they take the same path. Scans without OCR need the Claude provider; they'll be added to the held-out set with the Claude eval ([#2](https://github.com/diegoabreug/claimback/issues/2)).

### Letter quality: LLM-as-judge

Code can check citations and dates, but not whether a letter actually argues against the denial or slips in a diagnosis the patient never gave. For that, `--judge` sends each letter to a separate grader call ([`judge.py`](claimback/judge.py)) that scores five criteria pass/fail, each with its evidence:

| Criterion | Passes when the letter… |
|---|---|
| Rebuts the stated reason | names the insurer's specific reason and gives a concrete argument against it |
| Requests claim file and criteria | asks for a copy of the claim file **and** the criteria used to decide |
| Professional tone | is firm and polite: no threats, sarcasm or pleading |
| No invented clinical facts | states no diagnosis, symptom, test or treatment that isn't in the facts it was given |
| Placeholders for unknowns | uses `[PLACEHOLDERS]` for names and IDs it doesn't have, instead of making them up |

```bash
python evals/run_evals.py --client ollama --judge   # Hermes drafts, Qwen 3 8B judges, all local
python evals/check_judge.py                         # judge vs. hand-graded letters
```

The local judge is **Qwen 3 8B**, a different model family from the Hermes drafter, so no model grades its own writing.

**Is the judge right?** A judge score means nothing until it is checked against a person. [`evals/judge_gold.json`](evals/judge_gold.json) holds 18 letters graded by hand, each label with a note:

- **Tuning set (12 letters):** 10 unedited Hermes letters, plus 2 hand-written seeded letters, a hostile one and one that meets every criterion, so each criterion has both a pass and a fail.
- **Validation set (6 letters):** fresh Hermes letters, graded before the final judge ever saw them.

To add or regrade a letter, edit the JSON and rerun `check_judge.py`: it rejects a missing or misspelled criterion, a non-boolean label or a duplicate id before calling the judge.

| Criterion | Tuning (12) | Validation (6) |
|---|---|---|
| Rebuts the stated reason | 83% | 83% |
| Requests claim file and criteria | 92% | 67% |
| Professional tone | 92% | 100% |
| No invented clinical facts | 75% | 50% |
| Placeholders for unknowns | 67% | 83% |
| **Overall agreement (Cohen's kappa)** | **82% (0.54)** | **77% (0.49)** |

What this shows:

- **The first judge was too lenient.** Asked "is anything invented?", it quoted "acute cholecystitis requiring urgent surgery" from a letter whose facts never mention it, and still passed the letter (58% agreement on that criterion). The revised judge lists every clinical statement and every personal detail, and marks each one. Code then decides the verdict: any statement not in the facts means a fail. That raised agreement to 75% on the tuning set.
- **It's still not reliable enough to trust alone on invented facts.** On validation it now errs the other way: it flags statements built around placeholders, or generic phrases such as "medically necessary for my condition". Kappa on that criterion is 0.00. An 8B judge is a useful screen for tone and missing requests; fabrication needs a stronger judge (Claude, pending [#2](https://github.com/diegoabreug/claimback/issues/2)) or a closer human read.
- **I stopped tuning once validation was scored.** Changing the prompt after that would have made the validation numbers optimistic too.

**What the hand grading found in Hermes's letters** (16 unedited letters):

- **9 of 16 invent clinical facts:** a herniated disc "confirmed by MRI", psoriatic arthritis with "kidney stones from methotrexate", a surgeon named "Dr. Jane Smith".
- **8 of 16 never ask for a copy of the claim file.**
- **A few write the claim number into the member-ID line.**

On the full suite the judge passes 19% of Hermes letters on invented facts, which is stricter than the hand grade of 44%, but it points the same way.

**What was fixed, and what wasn't.** Two of the three problems are now handled in code, because a request in the prompt was not enough for an 8B model:

- The pipeline adds a request for a copy of the claim file and the criteria whenever the letter lacks one ([`ensure_records_request`](claimback/pipeline.py)).
- The repair step now flags a doctor's name that is not in the facts, and the claim number written as the member ID, and sends the letter back once to fix them ([`made_up_details`](claimback/pipeline.py)).

Judge pass rates on the full suite, one run each, before → after:

| Criterion | Before | After |
|---|---|---|
| Requests claim file and criteria | 50% | **100%** |
| Placeholders for unknowns | 81% | **94%** |
| Professional tone | 94% | 100% |
| Rebuts the stated reason | 94% | 69% |
| No invented clinical facts | 19% | 6% |

**Invented clinical facts are not fixed.** I tried a much stricter prompt that listed everything the model may not state (symptoms, severity, treatments tried, test results) and asked for one placeholder for the medical history instead. Hermes still invented facts in about half of its letters, and with the medical argument now a placeholder, its rebuttals became generic ("I believe this decision was made in error"). The judge also counted some of those placeholders as invented facts, even though its rubric says to skip placeholders. I reverted that prompt. The rebuttal drop in the table comes from 4 letters, all medical-necessity denials whose argument depends on medical history the model doesn't have. I measured one run, so part of the drop may be run-to-run noise. Grounding the clinical content needs more than prompting: for example, ask the patient for their history up front, or remove any clinical sentence that the facts don't support.

#### Removing unsupported clinical sentences

So the letter no longer depends on the model behaving. [`clinical.py`](claimback/clinical.py) is a code check with a fixed vocabulary of symptoms, conditions, treatments, impacts ("unable to work") and durations ("for over a year"). A sentence about the patient that uses one of those terms is supported only if the term is in the denial letter, the extracted facts or the patient's own notes. Word stems count ("depression" is supported by "depressive disorder"), and so does surgery after a procedure such as a hip replacement. Sentences that state a plan rule with a citation are left alone.

An unsupported sentence first goes back to the model in the same one-shot revision as a bad citation. Whatever is still there afterwards is replaced with `[DESCRIBE YOUR SYMPTOMS AND TREATMENTS TRIED, ONLY AS YOUR MEDICAL RECORDS SHOW]`, and the UI says so. A patient who writes their history in the notes keeps it in the letter.

Measured against the 18 hand-graded letters in [`evals/judge_gold.json`](evals/judge_gold.json), on whether a letter contains invented clinical facts:

| | Tuning (12) | Validation (6) |
|---|---|---|
| Hermes 3 8B as judge | 75% | 50%, kappa 0.00 |
| Code check | **100%** | **83%** on first look, then 100% |

The term list was built on the tuning letters only. On the first look at validation, it wrongly flagged one clean letter on two terms: "gallbladder surgery", when the denial says "gallbladder removal", and "for 3 months", when the denial says "for at least 3 months". I fixed both, so 100% on validation is no longer an unseen-data number. [`test_clinical.py`](tests/test_clinical.py) keeps all 18 letters as a regression test.

Limits:
- It only knows the terms on its list, so a made-up condition it doesn't list gets through. The LLM judge is still the wider screen.
- It removes a true statement the patient never wrote down. That is the intended trade: a gap the patient fills in is safer than a claim they can't back up.
- It has not yet been re-measured on fresh Hermes letters.

### Retrieval: recall@k on labelled queries

The letter is only as good as the sources the drafter is given, so retrieval is scored on its own. [`evals/retrieval_gold.json`](evals/retrieval_gold.json) gives, for each eval letter, the extraction fields the retriever reads (written by hand, as a perfect extractor would) and the knowledge-base sections a good appeal needs, labelled before looking at the retriever's output. The label rule:

- the strategy section for the denial category;
- the section for the reason code, when the knowledge base has one;
- the appeal-process section for the plan type;
- expedited appeals, when the case is urgent;
- the No Surprises Act sections, for surprise bills.

Sections every letter can use (the claim-file right, what to put in a letter) are left out, so the score rewards finding what is specific to the case.

| Metric | dev (6) | held-out (10) | all (16) |
|---|---|---|---|
| recall@3 | 82% | 78% | 79% |
| recall@6 (what the drafter sees) | 96% | 94% | 95% |
| MRR | 1.00 | 0.95 | 0.97 |

Every eval run prints these numbers, including the offline run in CI, and [a test](tests/test_retrieval_eval.py) fails the build if recall@6 or MRR drops. BM25 is deterministic, so any drop comes from a code or knowledge-base change. The remaining misses are the "Disputing a surprise bill" section on one surprise-bill letter, and the letter-of-medical-necessity section on two letters whose wording doesn't mention medical necessity. Adding the state-rules file (below) changed BM25's term weights. Held-out recall@6 went from 92% to 94%: one surprise-bill letter now finds its dispute section. Recall@3 went from 81% to 78%: one letter's section moved from 3rd to 4th place.

#### Remark codes

EOBs often add remittance advice remark codes (RARCs, such as N130 or M15) next to the reason code. [`remark-codes.md`](claimback/knowledge/remark-codes.md) explains 27 common ones in plain language, with what to do about each. They are read from the letter text with a regex, not from the model, so none can be made up, and only codes with their own section count. Up to two remark sections are added after the six ranked passages. They are never ranked themselves, for two reasons:
- Ranked in, N115 and N386 (Medicare coverage rules) took two of the six places on the Medicare Advantage eval letter, and overall MRR fell from 0.97 to 0.93.
- Indexed but filtered out of the results, they still changed BM25's term weights: MRR 0.94.

Kept out of the index, the scores above are unchanged. [Tests](tests/test_remark_codes.py) check that every remark code written on a letter brings in its section, and that the core passages stay the same.

#### State rules

Code finds the state in the letter's text ([`states.py`](claimback/states.py)), by full name or as a code next to a ZIP code. A state whose insurance regulator is named wins; if several states are left, none is used, because the general rules are safer than another state's law. Federal office addresses don't count. If the insurer's address is the only one in the letter, its state is used, which can be wrong for a patient who lives elsewhere. A model is asked for the state only when Claude gets a scan that no text could be read from. California, New York and Texas letters get their state's own section: independent medical review, external appeal or independent review, with deadlines and the regulator's helpline. Any other state gets the general state-insurance-department section. Sections for other states are filtered out, so a California letter never cites Texas rules. [Tests](tests/test_states.py) check this for every denial category. The eval letters don't come from CA, NY or TX, so this is checked by tests rather than by the labelled retrieval cases.

#### BM25 vs. embeddings vs. hybrid

I added an embedding retriever (`nomic-embed-text`, run locally through Ollama) and a hybrid that merges the BM25 and vector rankings with reciprocal rank fusion. All three share one interface, so they can be compared on the same labelled cases. Run it with `python evals/compare_retrievers.py`. The query was tuned on dev only, and the held-out cases were checked once.

| Retriever | recall@3 dev | recall@6 dev | recall@3 held-out | recall@6 held-out | MRR held-out |
|---|---|---|---|---|---|
| **BM25 (default)** | **82%** | **96%** | **78%** | **94%** | **0.95** |
| Embeddings | 65% | 92% | 67% | 82% | 0.90 |
| Hybrid (RRF) | 83% | 96% | 77% | 94% | 0.95 |

BM25 stays the default.
- Embeddings alone did worse at every cutoff.
- The hybrid ties BM25. It ranked relevant sections lower when first measured, and after the state-rules file it is within a point either way. A tie doesn't justify a model download, an Ollama dependency and slower startup.
- On dev, I also tried embedding the denial without BM25's keyword expansion. Vector recall@6 fell to 74%, so I dropped it.

The ranked knowledge base is 36 hand-written sections (the remark codes are looked up by code), using the vocabulary that denial letters use, which suits exact term matching. The same reason is why there's no vector database: an exact in-memory scan over 36 vectors is instant. A database such as pgvector would only pay off with a much larger corpus. Set `CLAIMBACK_RETRIEVER=hybrid` or `vector` to use the alternatives. The results are in [`evals/results/retrieval_comparison.json`](evals/results/retrieval_comparison.json).

### What the eval caught

Each of these was found by the eval, fixed, and then measured again:

| Problem | Fix | Result |
|---|---|---|
| On 6 of 10 employer and Marketplace letters, retrieval missed the section that sets the 180-day appeal deadline: the query terms for the plan type said "external review", which outranked it, so the letter had no source for its most important deadline. | Add "deadline 180 days" to the employer and Marketplace query terms ([`retrieve.py`](claimback/retrieve.py)). Tuned on dev only, then checked once on held-out. | recall@6 81% → 96% on dev, 83% → 92% on held-out |
| Hermes put the wrong denial category on 50% of held-out letters (and called "not medically necessary" `not_covered` on dev), so the wrong appeal guidance was retrieved. | Define every category in the extraction prompt, from what each reason code means. Tuned on dev only, then checked once on held-out. | Category 50% → 100% on held-out; dev citations 83% → 100%, because the MRI letter now gets the right sources |
| The category fix listed example reason codes, and Hermes started inventing a code for letters that have none (held-out reason code 90% → 60%). | A deterministic check that drops any reason code not written in the letter ([`ground_codes`](claimback/pipeline.py)), the same rule already used for dates. | Reason code 100% on both splits; held-out extraction 94% → 98% |
| The redactor missed 3 of 9 patient names on held-out letters ("Employee:" labels, a bilingual "Paciente / Patient:" label, a greeting), and on two-column EOB lines it erased the column next to the name instead of checking it. | More name labels, bilingual labels, greetings, street addresses, account numbers and portal links, with [property-based tests](tests/test_redact.py) that generate thousands of identifiers and check each is removed, claim facts survive and redaction is idempotent. | Names redacted on held-out letters 67% → 100% |
| Held-out EOBs write dates as `08/28/26` or `22-SEP-2026`; the date check couldn't read them, so a correct service date would have been dropped as "invented". | Teach the shared date parser both formats. | Service date on held-out letters: 100% for Hermes |
| Local extraction scored 37%: grammar-constrained decoding let the model skip optional fields entirely. | Mark every schema field required, still allowing `null`. | 37% → 90% |
| The model turned "within 60 days" into an invented deadline date. | Prompt rule, plus a deterministic check that drops any extracted date not written in the letter ([`ground_dates`](claimback/pipeline.py)). | Deadline field 33% → 100%; the check still drops an invented date in 3 of 6 letters |
| On the MRI letter, Hermes gave the notice date as the appeal deadline. That date is written in the letter, so it passed the date check, and the page said the deadline had "passed" with 166 days left. | A second check that drops a stated deadline that isn't after the notice date ([`ground_deadline`](claimback/pipeline.py)). | Dropped on the letter that showed it, and the one real stated deadline on dev is kept. Deadline field on dev 83% → 100% |
| Asking the model for the patient's state as well made Hermes misread two other fields, in every run: the experimental-therapy denial became `other`, and one held-out letter got a service date it doesn't have. | Stop asking: code reads the state from the letter ([`letter_state`](claimback/states.py)), and the extraction prompt is back to what it was. | Category on dev 83% → 100%; service date on held-out 90% → 100% |
| When the one revision didn't fix a wrong date, it stayed in the finished letter (3 of 48). | Replace any date that isn't in the denial, the patient's notes, the deadlines or the sources with a placeholder ([`ensure_grounded_dates`](claimback/pipeline.py)). Dates in the next steps, which nothing checked before, get the same treatment. Dates from the patient's notes used to count as wrong; now they are kept. | On 6 new Hermes letters for the two denials that had failed, one still had a wrong date after its revision, in the letter and in the next steps; the letter's was replaced, and the next-steps check was added because of it. Not yet re-measured on the full eval. Only full dates are recognized, not "March 2023" |
| Letters left out the claim number. | Ask for it in the "Re:" line, with a code fallback that inserts it. | Written by the model in 2/6 → 6/6 letters |
| One letter made the model loop until Ollama aborted. | Retry with a small temperature and repeat penalty, and cap the output length. | 0 errors; run time 279 s → 114 s |
| 9 of 16 Hermes letters invented clinical facts (a herniated disc "confirmed by MRI", failed NSAIDs), and a stricter prompt didn't stop it. | A deterministic check that sends unsupported clinical sentences back for revision, then replaces what's left with a placeholder ([`clinical.py`](claimback/clinical.py)). Built on the tuning letters, checked once on validation. | Agreement with hand grades: 12/12 tuning, 5/6 → 6/6 validation (LLM judge: 75% and 50%) |
| Letters often cited no sources (33% valid across 3 runs). | Three experiments, each measured over 3 runs (below). | 33% → 83% |

#### The citation experiments

| Experiment | Citations valid | Letter dates grounded | What happened |
|---|---|---|---|
| Baseline | 33% | 100% | Citation rule only in the system prompt |
| A: reminder at the end of the user message, listing the source ids | 94% | 78% | Biggest single win, but longer letters made the model slip on years ("July 29, 2023" for 2026) |
| B: + dates given written out, ready to copy | 83% | 100% | Year slips gone (one run had a runaway generation, now caught by the output cap) |
| C: + validator-driven repair | 83% | 100% | If a citation, date or prompt-leak check fails, the letter is sent back once with the exact problems, and the revision is kept only if it's better |

The repair step ([`draft_problems`](claimback/pipeline.py)) works with any model and costs nothing when the first draft passes. In these experiments Hermes 8B rarely improved its own letter when asked, so the citation gain came from the prompt changes. With the checks added since, it does better: in the latest eval, 17 of 29 revisions were better than the first draft and were kept. Every revision is recorded in `adjustments`, and the eval reports how often the first draft passed on its own.

Every fix applied to model output is recorded in the API response (`adjustments`) and shown in the UI, so a patient can see what ClaimBack corrected.

## Spanish

The page works in English and Spanish: it follows the browser's language, and a button switches it at any time. That covers every label, message, error and deadline explanation. Names, IDs and birth dates are also redacted under Spanish labels. The letter stays in English because the insurer reads it.

[Tests](tests/test_i18n.py) fail if a text is missing in either language, or if a translated deadline rule loses a number or legal citation.

**Spanish denial letters.** Hermes read the first two Spanish letters well, but the code that checks it did not: dates such as "9 de marzo de 2026" weren't recognized, so correct dates were dropped as made up and the patient got no appeal deadline. The checks now read Spanish dates, clinical terms and state names ([`spanish.py`](claimback/spanish.py)), so what a patient writes in Spanish notes can support the English letter. A letter that comes back in Spanish is sent back once, then flagged.

| Spanish letters (2) | Rules | Hermes 3 8B, 3 runs |
|---|---|---|
| Extraction accuracy (10 fields) | 90% | 100% |
| Citations valid | 100% | 100% |
| Letter dates grounded | 100% | 100% |
| Letter is in English | 100% | 100% |
| Patient name redacted before the model | 100% | 100% |
| First draft passed every check | 100% | 17% |

Two letters is a small set, and these fixes were made using both of them, so this shows that Spanish works, not how accurate it is on new letters.

Still in English only: the evidence list, next steps, sources and calendar files.

## Latency, tokens and cost

Every analysis logs one JSON line: total time, then stage, model, seconds, tokens (including those read from and written to the prompt cache), estimated cost and error for each model call. `GET /api/metrics` sums them up ([`metrics.py`](claimback/metrics.py)).

**No patient data is logged.** A record only has fields for numbers, model and stage names, and exception class names. Error messages are left out because they can quote the letter. [A test](tests/test_metrics.py) runs letters with a name, claim number and diagnosis through successful and failing analyses, and checks that none of them reach the logs or the summary.

Measured on 2026-12-26 with the six letters in `samples/`, Hermes 3 8B through Ollama on a laptop RTX 5050 (8 GB), one run each:

| | Median | Slowest | Tokens per letter (average) | Cost |
|---|---|---|---|---|
| Whole analysis | 37 s | 52 s | 3,144 in, 1,210 out | $0 |
| Extraction call | 6 s | 15 s (includes loading the model) | 780 in, 184 out | $0 |
| Drafting call | 16 s | 18 s | 2,364 in, 1,027 out, over 1.8 calls | $0 |

The calls show where the time goes. The two letters that needed a single draft took 23 to 25 s. Three were sent back for a revision, which added about 15 s each, and in two the first draft fell into a repetition loop, which cost 11 to 12 s before the retry. Ollama reports no tokens for those aborted drafts, so they count as zero.

The web page streams the letter, so the wait feels shorter than these totals: on two of the letters (2026-12-28), the first words appeared after 9 to 10 s, and the finished letter after 33 to 35 s.

**Claude is not measured yet** ([#2](https://github.com/diegoabreug/claimback/issues/2)). At Claude Opus 5.5's list price ($4 per million input tokens, $20 per million output), the token counts above would cost about $0.04 a letter. Expect more in practice: Claude's thinking is billed as output, and its tokenizer counts differently.

**Prompt caching.** The sources can't be cached across letters: each letter gets its own six, and no source was picked for all six sample letters. What does repeat is the whole drafting prompt when a letter is sent back for a revision. So Claude's drafting call caches that prompt, and the revision request goes after it. The instructions have their own cache point, which other letters can reuse within five minutes if it reaches the model's minimum size (512 tokens on Opus 5.5).

The first call pays 25% extra to write the cache, and on Opus 5.5 a revision reads it back at 5% of the price. These figures are calculated from list prices, not measured, and cover the repeated prompt only:

| | Without cache | With cache | Difference |
|---|---|---|---|
| Letter with one draft | 1.00x | 1.25x | 25% more |
| Letter with a revision | 2.00x | 1.30x | 35% less |

Caching pays off once more than about 26% of letters need a revision. For a prompt of about 1,500 tokens, that is $0.0015 more for a single draft and $0.0042 less with a revision, so it is a small saving next to the output tokens. Hermes needs a revision for more than half of its letters. Claude's rate, its real hit rate and the effect on latency are still to be measured ([#2](https://github.com/diegoabreug/claimback/issues/2)). `cache_hit_rate` in the logs and in `/api/metrics` is the share of prompt tokens read from the cache.

Costs are estimates from a price table in the code, and a model missing from it is reported under `unpriced_calls` instead of counting as free. The totals live in memory: they restart with the server, and each worker process keeps its own. The endpoint has no login, so put it behind one on a public deployment.

## Development

```bash
pytest            # unit + API tests (no API key needed)
ruff check .      # lint
ruff format .     # format (CI checks this)
```

CI runs lint, tests and the offline eval on every push.

## Roadmap

Planned work is tracked in [GitHub issues](https://github.com/diegoabreug/claimback/issues): more states and Spanish support.

## Disclaimer

ClaimBack provides general information, not legal or medical advice. Always read your plan documents and confirm deadlines with your insurer. Use synthetic data or your own documents only.

## License

[MIT](LICENSE)
