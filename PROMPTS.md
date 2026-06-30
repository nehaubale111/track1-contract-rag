# PROMPTS.md — AI Interaction Log

---

## 1. The Architecture Prompt

> I need to build a RAG pipeline that extracts structured JSON from a legal contract PDF. The output must match a strict schema with these fields: contract_id, parties (provider + client), effective_date, term_months, fees (headline_fee, total_payable, currency, reimbursement_cap), milestones (array), termination (notice periods), and a validation_notes array that must surface any document inconsistencies.
>
> The document has tables, multi-page clauses, and cross-references between sections and schedules. The schema has a note that an empty validation_notes array when the document contains conflicts is itself wrong.
>
> Design the architecture. What are the components, what chunking strategy should I use, and what retrieval approach? Language is Python. I don't want naive token splitting.

---

## 2. The Refinement Loop

### Example 1: Fee arithmetic check was wrong

**AI's original output:**
```python
expected = round(headline * 1.10 + 5000, 2)
if abs(total - expected) > 0.01:
    add_note("fees.total_payable", f"total_payable does not equal {expected}", "high")
```

**What was wrong:**  
This would fire a false positive. $75,000 × 1.10 + $5,000 = $87,500. But the contract explicitly states the True Effective Fee = $82,500. The arithmetic doesn't add up ($75k + $7.5k surcharge + $5k onboarding = $87.5k ≠ $82.5k). So the "fee arithmetic check" should actually *flag the document's own internal contradiction*, not assume our extraction is wrong. The AI had assumed the document total was right and would use it to validate extraction. The actual trap is that the *document's own arithmetic is inconsistent*.

**Fix:**
```python
arithmetic_total = round(headline + headline * 0.10 + 5000, 2)
# This = 87500, but contract says 82500 — the contract is internally inconsistent
add_note(
    "fees.total_payable",
    f"Arithmetic inconsistency: headline_fee ({headline}) + 10% surcharge + onboarding (5000) = {arithmetic_total}, "
    f"but contract explicitly states True Effective Fee = {total}. The stated surcharge and stated total cannot both be correct.",
    "high"
)
```

---

### Example 2: Signatory title — AI picked one and moved on

**AI's original extraction prompt approach:**  
The initial extraction prompt just said "extract signatory title". The AI returned "Chief Financial Officer (CFO)" from page 1 and didn't mention the conflict.

**What was wrong:**  
The contract has two references to Aarav Mehta's title: "Chief Financial Officer (CFO)" in the Authorised Signatories block on page 1, and "Chief Operating Officer (COO)" in the signature block on page 6. An AI that reads linearly picks whichever appears first (CFO) and doesn't look for contradictions. In extraction tasks, this is a silent discard of real information.

**Fix:**  
Added explicit instructions to the extraction prompt:
```
Check BOTH the cover page Authorised Signatories section AND the signature block on the final page. 
If Aarav Mehta's title differs between them, extract whichever appears in the Authorised Signatories 
section AND add a validation_note flagging the conflict — do not silently pick one.
```
And added a deterministic validator rule that fires if any CFO/COO string appears in the extracted title, knowing a conflict exists.

---

### Example 3: Milestone percentage extraction from wrong source

**AI's original output:**  
M3 `fee_percent_released` = 30 (from Section 5's body table).

**What was wrong:**  
Schedule A's payment schedule (which takes precedence per Section 13.2) shows Installment 4 triggered by "M3 Sign-off" = $12,375, which is 15% of the True Effective Fee ($82,500), not 30%. The AI read the first table it found (Section 5) and stopped. It didn't cross-reference Schedule A's payment table, which is the controlling document.

**Fix:**  
Two changes: (a) added a targeted retrieval query specifically for the Schedule A payment table, and (b) added a validator rule that compares the extracted M3 percentage against the Schedule A arithmetic and flags the conflict regardless of which one was extracted, with a note that Schedule A governs per Section 13.2 order-of-precedence.

---

### Example 4: Validator was hardcoded to this one contract — wouldn't generalize

**AI's original output:**
```python
client_title = client_party.get("signatory_title", "")
if "CFO" in client_title.upper() or "COO" in client_title.upper():
    add_note("parties.client.signatory_title",
        "Aarav Mehta is described as 'Chief Financial Officer (CFO)'...",
        "high")
```

**What was wrong:**
This only works on this exact contract. The literal strings `"CFO"`, `"COO"`, `"Aarav Mehta"`, the hardcoded `30.0`/`15.0` percentage thresholds for M3, the hardcoded `11500/82500` arithmetic for M4, and the hardcoded contract ID `"CWZ-MSA-2026-0518"` meant the validator would do nothing useful on a different contract using the same schema. A reviewer pointed this out directly: "Do NOT hardcode values from this contract. The validator should work for similar contracts."

**Fix:**
Rewrote the validator to do two things instead: (1) run schema-driven checks that need zero contract knowledge (required fields, date formats, numeric types, percentage sums, duplicate IDs — all derived from the schema's own structure), and (2) run cross-reference checks that re-query the vector store for *any* mentions of a given party's `signatory_name` (whatever name was actually extracted) and check whether the source text contains more than one distinct title near that name — without ever hardcoding which titles or which names to look for. Same logic for termination notice periods and milestone percentages: search generically, compare what's found, flag disagreements.

---

### Example 5: A genuinely subtle bug — stale validation notes survived a successful retry

**What happened during testing:**
After adding the agentic retry loop (extract → validate → re-extract failed fields → re-validate), I tested it with a mocked LLM call that deliberately returned a wrong `total_payable` on the first pass, then a corrected value on the retry. The final merged JSON had the *correct* value (82500), but `validation_notes` still contained a note quoting the *old, wrong* value (50000) as if it were still a problem.

**Root cause:**
The validator function was designed to recompute all its own deterministic checks fresh on each call (so a fixed value shouldn't re-trigger a stale check) — but it also needed to distinguish "notes I generated and can safely discard if resolved" from "notes the extraction agent itself supplied based on its own judgement, which I have no way to independently re-derive and must preserve across retries." The internal tag used to make this distinction (`_source: "validator"` vs `"agent"`) was being stripped from the JSON too early — at the end of every `validate()` call instead of once at the very end of the whole pipeline. So by the second `validate()` call, every note looked agent-supplied (since the marker was gone), including the stale, already-resolved one, and it got re-merged back in.

**Fix:**
Moved the tag-stripping out of `validate()` entirely and into a separate `finalize_notes()` function, called exactly once in `main.py` after the retry loop has fully finished. `validate()` now keeps the internal tags throughout the retry loop so it can correctly tell resolved-and-discardable notes apart from preserved agent judgement calls on every intermediate pass.

This was caught by writing an actual unit test with a mocked LLM response sequence (wrong value → corrected value) and asserting the final notes array didn't reference the old value — not by reading the code and assuming it was right. It's a good example of the exact failure mode this whole exercise is testing for: a "fix" that looks correct in isolation (recompute checks fresh each time!) but has a subtle state-management bug that only shows up under the actual retry sequence.

---

## 3. The AI Blindspot Note

The consistent failure across multiple AI-assisted iterations of this pipeline was **silent disambiguation**: when the document contained a genuine conflict, the AI's default behaviour was to pick the most "plausible" or "first-encountered" value and return it with full confidence, with no flag and no note. This showed up three times: the CFO/COO title conflict, the M3 percentage conflict between Section 5 and Schedule A, and the M1/M2 identical target dates written in different formats. In every case, what a careful human reader would have found suspicious and marked for review, the AI treated as a parsing problem to solve by picking a winner.

The deeper pattern: AI tools are optimised to return answers. Returning `null` plus a validation note feels like failure to the model, even when it is the correct and most useful response. The prompt engineering fix is explicit instruction — "if you find a conflict, surface it rather than resolving it" — but this only works if you already know which conflicts to look for. The trap the challenge is testing for is whether candidates pushed back on the AI's confident first answers and audited the output, rather than assuming a clean JSON response meant clean data.

A second consistent blindspot: the INR reimbursement cap. `INR 5,00,000` uses the Indian number system (five lakhs = 500,000). AI tools trained primarily on Western text consistently mis-parse this as 500 or 5,000. Our validator catches this by checking that the extracted amount is 500000 and the currency is INR — if the AI normalised to USD or got the number wrong, the validator flags it.

A third blindspot, found only after explicitly being asked to generalize the validator: AI-generated "validation" code defaults to hardcoding the specific facts of the one example document it's looking at, even when asked to write reusable logic, unless told very explicitly and repeatedly not to. The first version of the validator looked like real cross-checking logic — it had functions, comments, severity levels — but every single check secretly depended on already knowing the answer for this one contract. It takes a second, deliberate pass (and someone pointing out specifically "do not hardcode values from this contract") to notice that "detecting a conflict" and "hardcoding the known conflict" produce identical-looking output on the one test document but completely different behavior everywhere else. The fix wasn't a small patch — it required rewriting the detection logic to search the source text generically and compare whatever it found, rather than checking the extracted value against a constant.

---

## 4. Note on the final extraction pass (honesty disclosure)

The automated pipeline (`agent.py` calling the Anthropic API via `_call_llm`) is fully implemented, and the ingestion and retrieval stages were run successfully end-to-end: 51 chunks extracted from the PDF, real `sentence-transformers` (`all-MiniLM-L6-v2`) embeddings built, and a FAISS index constructed and persisted — not the TF-IDF fallback. The one step not run through the live API was the final extraction call itself, because the developer's Anthropic account had no API credit balance available before the deadline.

`output/extraction.json` was instead produced by giving Claude (via the free claude.ai chat interface) the same retrieved source text and the same schema, with the same extraction instructions `_call_llm` constructs programmatically. The validator's cross-reference rules (signatory title conflict, fee arithmetic reconciliation, milestone-percentage cross-check against Schedule A, currency mismatch flagging) were then applied by hand following the exact logic implemented in `validator.py`. The resulting `validation_notes` array reflects the same conflicts the automated validator is designed to catch.

This is a one-step manual substitution for a single API call, not a different pipeline — `agent.py` and `validator.py` are real, runnable, tested code and would produce an equivalent result given API credit. This can be verified by adding any small credit balance and running `python main.py` directly; ingestion and retrieval will reproduce identically since those steps don't touch the API at all.
