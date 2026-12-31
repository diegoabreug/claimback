# Architecture

## Request flow

1. **Input.** `POST /api/analyze` accepts pasted text, a file (PDF, image or text) and optional
   patient notes. The CLI (`claimback analyze`) calls the same pipeline.
2. **Redaction** (`redact.py`). Text and notes pass through regex rules that replace
   identifiers with tokens such as `[MEMBER_ID]`. Counts are returned so the UI can show what
   was removed. An uploaded file is first turned into text (`documents.py`: pypdf for PDFs,
   Tesseract OCR for images when installed), so it is redacted the same way and the file never
   leaves. Only when no text can be read is the file sent as is, flagged in `adjustments` as
   `document_sent_unredacted`.
3. **Extraction** (`llm.py`, `ClaudeClient.extract`). One structured-output call returns a
   validated `DenialExtraction`. The prompt forbids guessing: absent fields stay `null`.
4. **Deadlines** (`deadlines.py`). Pure functions map plan type and denial date to filing
   windows, each with its legal basis. Unit tested with fixed dates.
5. **Retrieval** (`retrieve.py`). The knowledge base in `claimback/knowledge/` is split into one
   passage per `##` section. A BM25 query is built from the denial reason, the code, the
   service, and terms for the plan type and denial category. Results are numbered `S1..Sk`.
   Remittance advice remark codes (RARCs such as N130 or M15) are not ranked. They are read
   from the letter text with a regex, kept only if `knowledge/remark-codes.md` explains them,
   and up to two of their sections are added after the ranked passages.
6. **Drafting** (`llm.py`, `ClaudeClient.draft`). A second structured-output call gets the
   sources, the extracted facts, the deadlines and the notes, and returns an `AppealDraft`.
7. **Verification** (`pipeline.check_citations`). Every `[S#]` in the letter must match a
   passage the model was given. The result is returned and shown in the UI.
8. **Clinical grounding** (`clinical.py`, `pipeline.ensure_grounded_clinical`). A sentence
   about the patient that names a symptom, condition, treatment or duration missing from
   the denial, the extracted facts and the notes is sent back once for revision, then
   replaced with a placeholder for the patient to fill in from their records.
9. **Metrics** (`metrics.py`). `analyze` is wrapped so that every run, including a failed one,
   logs one JSON record and feeds `GET /api/metrics`. The model clients report each call's
   tokens through a context variable, so the `LLMClient` protocol didn't have to change.

The API runs each analysis in a worker thread, so the server keeps answering while a model
works. At most four run at once (`MAX_ANALYSES`); further letters wait their turn.

`analyze` reports each step to an optional `progress` callback, and `/api/analyze/stream` turns
those reports into Server-Sent Events. The models write JSON, so `streaming.py` reads the letter
out of the unfinished JSON as it grows. If a retry, or a fallback model, starts the letter over,
the page is told to replace the text. When the browser disconnects, the next report raises an
exception in the worker thread, which closes the connection to the model.

## Why these choices

| Choice | Reason |
|---|---|
| Deterministic deadlines | Correctness matters more than flexibility; dates are auditable. |
| BM25 instead of embeddings | A small curated corpus; zero infrastructure; easy to debug. The `Retriever` interface allows a vector store later. |
| Structured outputs | Typed, validated responses instead of parsing free text. |
| `LLMClient` protocol | Lets the tests, evals and demo mode run without network access. |
| Separate extraction and drafting calls | Each call has one job, a smaller prompt and its own effort level. |

## Model usage

- Model: `claude-opus-5-5` by default, overridable with `CLAIMBACK_MODEL`.
- Extraction runs at `effort: low`; drafting at `effort: high`.
- The drafting prompt is cached for five minutes, so a revision reuses it. The revision request
  goes after the cached part, and a test checks that both calls start with the same prompt.
- Server-side fallbacks are enabled, so a policy decline is retried on a fallback model inside
  the same call. A remaining refusal raises `RefusalError`, and the API returns a 422.
