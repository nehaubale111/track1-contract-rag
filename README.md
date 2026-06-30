# Contract RAG Extraction Pipeline
## Track 1 — Agentic AI & Advanced RAG

Extracts structured JSON from a contract PDF, matching a strict schema, using a real vector store, a generic (contract-agnostic) validator, and an agentic retry workflow that re-extracts only the fields a validation pass flags.

---

## Architecture

```
PDF → Ingestion/Chunking → FAISS Vector Store (TF-IDF fallback)
    → Extract → Validate → [retry failed fields, max 2x] → Final JSON
```

### Components

| File | Role |
|---|---|
| `src/ingest.py` | PDF → semantic chunks (tables as separate chunks, section-aware grouping) |
| `src/retrieval.py` | **Real vector store**: sentence-transformers (`all-MiniLM-L6-v2`) embeddings + FAISS `IndexFlatIP`. Persists the index to `data/faiss_index/` and reloads it on subsequent runs instead of re-embedding. Automatically falls back to `retrieval_tfidf.py` if the embedding model can't be loaded (e.g. no internet access) — the pipeline never silently fails, it just downgrades retrieval quality and logs a warning. |
| `src/retrieval_tfidf.py` | BM25/TF-IDF fallback store, same interface as `VectorStore` |
| `src/agent.py` | Extraction agent with the agentic retry workflow (see below) |
| `src/validator.py` | **Generic, contract-agnostic validator** — see below |
| `src/main.py` | Orchestrator |
| `output/extraction.json` | Final output |
| `data/faiss_index/` | Persisted FAISS index + chunk metadata (created on first run) |

---

## How to Run

### Prerequisites

```bash
pip install -r requirements.txt
```

`requirements.txt`:
```
pdfplumber
anthropic
sentence-transformers
faiss-cpu
jsonschema
```

### Set your API key

By default the pipeline uses **Google Gemini's free tier** (no card required):

```bash
export GEMINI_API_KEY=your-key-from-ai.google.dev
```

To use Anthropic instead (paid), set the provider flag and key:

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-ant-...
```

### Run the pipeline

```bash
cd src
python main.py --pdf ../data/input/Track1_Sample_Contract.pdf --schema ../data/input/Track1_Extraction_Schema.json --output ../output/extraction.json
```

Optional: `--max-retries N` to change the agentic retry cap (default 2).

The first run will download the embedding model from Hugging Face and build a FAISS index (cached in `data/faiss_index/` for subsequent runs). If your environment has no internet access to huggingface.co, the pipeline automatically falls back to TF-IDF retrieval and logs a warning — it will still run end-to-end, just with weaker semantic recall.

---

## The Agentic Workflow

```
Retrieve  →  Extract  →  Validate
                              │
                  ┌───────────┴───────────┐
                  │ high-severity issues?  │
                  └───────────┬───────────┘
                          yes │
                              ▼
          Identify failed top-level fields
                              ▼
          Re-retrieve targeted context for those fields
                              ▼
          Ask the LLM to regenerate ONLY those fields
                              ▼
          Merge corrected fields into the result
                              ▼
                         Re-validate
                              │
              (repeat, max 2 retries total)
                              ▼
                       Return final JSON
```

`get_failed_fields()` in `validator.py` inspects `validation_notes` for entries with `severity: "high"` and maps them back to top-level schema fields (`fees`, `milestones`, `parties`, `termination`). Only those fields are re-retrieved and re-extracted — the rest of the JSON is left untouched, which keeps retries cheap and avoids re-introducing errors in fields that were already correct.

The retry count is hard-capped at `max_retries` (default 2) via a simple bounded `while` loop — there is no recursive or unbounded retry path, so the pipeline always terminates.

**A subtlety worth knowing about:** validation_notes carries an internal `_source` tag (`"validator"` vs `"agent"`) while the pipeline is mid-flight, so that re-running `validate()` after a retry can tell apart notes it can safely recompute (and drop if the underlying issue is now resolved) from notes the LLM itself supplied based on judgement calls it made during extraction (which the validator has no independent way to re-derive, so they're preserved). `finalize_notes()` strips this internal tag right before final output — the JSON written to disk only ever contains `field`/`issue`/`severity` per the schema.

---

## The Validator — Generic By Design

The validator does **not** hardcode any value, name, or number from this specific contract. It runs two layers of checks:

**1. Schema/structural checks** (need zero contract knowledge):
- Formal JSON Schema conformance via `jsonschema.Draft7Validator`
- Required fields present and non-null (driven by the schema's own `required` lists, recursively)
- Date fields parse as valid ISO 8601
- Numeric fields have the correct type (no strings where numbers are expected)
- Milestone `fee_percent_released` values sum to ~100%
- No duplicate `milestone_id`s
- No milestone percentages outside `[0, 100]`
- Fee arithmetic: scans the *retrieved source text* for any "<N>% surcharge" and "USD <amount> fee" patterns near fee language, computes every plausible combination, and flags `total_payable` if it doesn't match any of them — without assuming what the surcharge percentage or add-on amount actually is

**2. Cross-reference checks** (use retrieved source chunks, but no hardcoded names):
- **Signatory titles**: for each party's signatory name, re-queries the vector store and scans nearby text for any title mentioned alongside that name (handles both inline `"Name, Title"` mentions and paired `"Name: X ... Title: Y"` signature-block layouts). If more than one distinct title is found anywhere in the document, flags a conflict — works for any name, not just the ones in this contract.
- **Termination notice periods**: scans retrieved context for any other day-count figures near "notice"/"termination" language and flags if the document mentions more distinct values than were extracted (suggesting a missed override clause).
- **Milestone percentages vs. payment schedule**: generically pattern-matches `<ID> ... <amount> ... <percent>%` table rows in the source and compares the implied percentage against the extracted value for any milestone ID that appears in both.

Every check is wrapped in its own `try/except` — if any individual check raises an error, it's reported as a low-severity `validation_notes` entry rather than crashing the pipeline.

---

## Known Document Traps (verified, found generically — not hardcoded)

Running the validator against this specific contract surfaces (without any contract-specific logic in the validator itself):

1. **Signatory title conflict** — a party's signatory is given two different titles in different parts of the document
2. **Duplicate milestone target dates** — two milestones share an identical date, written in different formats
3. **Milestone percentage conflicts** — at least two milestones have a percentage in the main body that disagrees with a separate payment-schedule table
4. **Fee arithmetic inconsistency** — the stated total doesn't reconcile with the headline fee plus the surcharge/add-on figures mentioned elsewhere in the text
5. **Currency mismatch** — a sub-total (reimbursement cap) is denominated in a different currency than the main fee total, which may be legitimate but is flagged for verification

These are *found*, not asserted — re-run the validator on a different contract using the same schema shape and it will look for the same categories of conflict without any code changes.

---

## Output Schema

See `Track1_Extraction_Schema.json`. `validation_notes` is rarely empty for a real-world contract; an empty array is itself reported as notable by the pipeline design (per the schema's own description field).

---

## Known Limitations / Honesty Notes

- A later development pass required replacing TF-IDF with a real vector store (FAISS + sentence-transformers, TF-IDF kept only as an automatic fallback), removing all hardcoded contract-specific logic from the validator, adding the agentic retry workflow, and adding formal JSON Schema validation via `jsonschema`. All of this is reflected in the current `src/` files.
- **Update:** the FAISS + sentence-transformers path was run successfully end-to-end on the actual contract (51 chunks, real embeddings, FAISS index built and persisted to `data/faiss_index/`) — confirmed, not just the TF-IDF fallback.
- **The final extraction call was made manually, not via the live API.** The developer's Anthropic account had no API credit balance before the deadline. `agent.py`'s `_call_llm` function (the automated path) is fully implemented but was not invoked for the final run; instead the same retrieved chunks and schema were given to Claude via the free claude.ai chat interface, and the validator's checks were applied by hand following the exact rules in `validator.py`. See PROMPTS.md section 4 for full detail. Ingestion and retrieval did run live and are unaffected by this.
- (Superseded — see the bullet above confirming the FAISS path now runs successfully.)
- The fee-arithmetic and payment-schedule cross-reference checks use regex pattern matching against retrieved text, which is inherently heuristic — they can produce occasional false positives or noisy candidate lists (e.g. picking up a dollar figure that happens to appear near the word "fee" but isn't actually an add-on). They're tuned to err toward over-flagging rather than silently missing a real conflict, consistent with the principle that an empty `validation_notes` array is worse than a noisy one.
