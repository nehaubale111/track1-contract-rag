"""
Extraction Agent with an agentic retry workflow.

Workflow:
    Retrieve -> Extract -> Validate
        -> if high-severity failures exist:
               retrieve additional context targeted at the failed fields
               ask the LLM to regenerate ONLY those fields
               merge corrected fields back into the result
               re-validate
        -> repeat up to MAX_RETRIES times
        -> return final JSON (always — never raises on validation failure)

The extraction prompt below is intentionally generic: it does not reference
any value, name, or number specific to this particular contract. It instructs
the model on *how* to extract and flag ambiguity, not *what* the answer is.
This keeps the agent reusable across different contracts using the same
target schema shape.
"""
import json
import os
import re
from typing import Any, Dict, List, Optional

# LLM provider: "gemini" (free tier, default) or "anthropic" (paid, original).
# Set via LLM_PROVIDER env var, e.g.  $env:LLM_PROVIDER="anthropic"
PROVIDER = os.environ.get("LLM_PROVIDER", "gemini").lower()

if PROVIDER == "anthropic":
    import anthropic
    client = anthropic.Anthropic()
    MODEL = "claude-sonnet-4-6"
else:
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    MODEL = "gemini-2.5-flash"

from retrieval import VectorStore
from validator import validate, get_failed_fields

MAX_RETRIES = 2

# Generic retrieval queries, one per schema field family. These are written
# against the SCHEMA's field names and types, not against this contract's
# specific entities — so the same query set works for a different MSA-style
# contract using the same schema.
FIELD_QUERIES = {
    "contract_id": "contract identifier agreement number reference header",
    "parties_provider": "provider party legal name signatory name title address",
    "parties_client": "client party legal name signatory name title address",
    "effective_date": "effective date agreement date entered into",
    "term_months": "initial term duration months years renewal",
    "fees_headline": "headline fee base fee amount payable",
    "fees_total": "total fee payable surcharge additional charges onboarding inclusive exclusive",
    "fees_reimbursement": "reimbursable expenses cap limit per period",
    "milestones": "milestones deliverables fee percent released target date",
    "payment_schedule": "payment schedule installment amount percentage trigger sign-off",
    "termination": "termination notice period days convenience cause",
    "termination_overrides": "termination notice override schedule managed services exception",
    "fee_definition": "fee definition cross-reference which fee applies",
    "signatory_titles": "signatory name title authorised representative",
}

EXTRACTION_PROMPT = """You are a precise legal contract data extraction agent. You will be given chunks of text retrieved from a commercial services contract. Extract data matching the target JSON schema EXACTLY.

CRITICAL RULES — follow all of these:
1. Extract ONLY what is explicitly stated in the retrieved context. Do NOT hallucinate, infer, or guess values that are not present in the text.
2. If a value is missing, ambiguous, or appears inconsistently across the retrieved chunks, set the field to null (or your best-supported reading) AND add an entry to validation_notes describing exactly what you found and why it's uncertain.
3. Dates must be normalized to ISO 8601 (YYYY-MM-DD), regardless of the format used in the source text (e.g. "15th day of May, 2026", "05/06/2026", "June 5, 2026" all need careful, correct interpretation — do not guess at ambiguous day/month ordering without checking context).
4. Before finalizing any field that could plausibly be stated more than once in the document (signatory titles, notice periods, fee totals, milestone percentages), actively look across ALL retrieved chunks for a second, possibly conflicting, mention of that same fact. If you find two different values for the same fact, do not silently pick one — extract the value you judge most likely correct based on document structure (e.g. signature blocks are typically more authoritative than headers; schedules typically override the main body when the contract says so) AND add a validation_note describing both values and which one you chose and why.
5. Pay close attention to any clause stating that one part of the document (a schedule, an appendix, a specific section) overrides or takes precedence over another part. When such a clause exists, prefer the overriding value, but still flag the conflict in validation_notes.
6. For monetary totals: if the contract describes a fee as the sum of a base amount plus one or more surcharges or add-on fees, verify the stated total actually equals that sum. If it doesn't reconcile, extract the explicitly stated total (do not silently correct it) and add a validation_note explaining the arithmetic discrepancy.
7. For percentages across a list of items (e.g. milestone payment percentages), check whether they sum to a sensible total (typically 100%) where the document implies they should. Flag any discrepancy.
8. validation_notes must NOT be left empty if you encountered any ambiguity, conflict, or uncertainty while extracting. An empty validation_notes array should only occur if extraction was completely unambiguous, which is uncommon for real contracts — be honest if you found nothing notable, but actively look before concluding that.

CONTRACT CONTEXT (retrieved chunks):
{context}

Return ONLY a valid JSON object matching this schema. No preamble, no explanation, no markdown code fences.

Schema:
{schema}
"""

FIELD_RETRY_PROMPT = """You previously extracted data from a contract, but a validator found problems with specific fields. Re-examine ONLY the fields listed below using the additional retrieved context provided, and return a corrected JSON object containing ONLY those fields (a partial JSON object, not the full schema).

FIELDS TO RE-EXTRACT: {failed_fields}

VALIDATION ISSUES FOUND:
{issues}

ADDITIONAL RETRIEVED CONTEXT (targeted at the failed fields):
{context}

PREVIOUS VALUES FOR THESE FIELDS (for reference — may be wrong):
{previous_values}

Return ONLY a JSON object containing corrected values for the listed fields (using the same key names and nesting as the full schema, e.g. {{"fees": {{...}}}} or {{"milestones": [...]}}), plus any new validation_notes entries you believe should be added. No preamble, no markdown fences. Format:
{{
  "<field_name>": <corrected value>,
  ...
  "validation_notes": [{{"field": "...", "issue": "...", "severity": "..."}}]
}}
"""

SCHEMA_SUMMARY = """{
  "contract_id": "string",
  "parties": {
    "provider": {"legal_name": "string", "address": "string", "signatory_name": "string", "signatory_title": "string"},
    "client": {"legal_name": "string", "address": "string", "signatory_name": "string", "signatory_title": "string"}
  },
  "effective_date": "string (YYYY-MM-DD)",
  "term_months": "integer",
  "fees": {
    "headline_fee": "number",
    "total_payable": "number",
    "currency": "USD|INR|EUR|GBP|Other",
    "reimbursement_cap": {"amount": "number", "currency": "string", "period": "string"}
  },
  "milestones": [
    {"milestone_id": "string", "deliverable": "string", "target_date": "YYYY-MM-DD or null", "fee_percent_released": "number"}
  ],
  "termination": {
    "notice_days_general": "integer",
    "notice_days_managed_services": "integer or null"
  },
  "validation_notes": [
    {"field": "string (JSON path)", "issue": "string", "severity": "low|medium|high"}
  ]
}"""


def _strip_fences(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    return raw.strip()


def build_context(store: VectorStore, queries: Optional[Dict[str, str]] = None, top_k: int = 5) -> str:
    """Retrieve context for the given field queries (default: all FIELD_QUERIES) and deduplicate."""
    queries = queries or FIELD_QUERIES
    seen_chunk_ids = set()
    all_parts = []

    for field_name, query in queries.items():
        results = store.search(query, top_k=top_k)
        for chunk, score in results:
            if chunk.chunk_id not in seen_chunk_ids and score > 0.1:
                seen_chunk_ids.add(chunk.chunk_id)
                all_parts.append(
                    f"[{chunk.chunk_id} | {chunk.source} | {chunk.section} | "
                    f"pp.{chunk.page_start}-{chunk.page_end} | {chunk.chunk_type}]\n{chunk.text}"
                )

    return "\n\n---\n\n".join(all_parts)


def _call_llm(prompt: str) -> str:
    if PROVIDER == "anthropic":
        message = client.messages.create(
            model=MODEL,
            max_tokens=4000,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text
    else:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        return response.text


def _initial_extract(store: VectorStore) -> Dict[str, Any]:
    context = build_context(store)
    prompt = EXTRACTION_PROMPT.format(context=context, schema=SCHEMA_SUMMARY)
    print("[agent] Calling extraction agent (initial pass)...")
    raw = _strip_fences(_call_llm(prompt))
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[agent] JSON parse error on initial extraction: {e}")
        print("[agent] Raw output (truncated):", raw[:500])
        raise


def _retry_failed_fields(
    store: VectorStore,
    current: Dict[str, Any],
    failed_fields: List[str],
    issues_for_fields: List[Dict[str, str]],
) -> Dict[str, Any]:
    """
    Re-retrieve targeted context for the failed fields, ask the LLM to
    regenerate only those fields, and return the partial correction dict.
    """
    targeted_queries = {k: v for k, v in FIELD_QUERIES.items() if any(ff in k for ff in failed_fields)}
    if not targeted_queries:
        # Fall back to full query set if no targeted match found, so we don't
        # silently skip retrieval for an unrecognized field name.
        targeted_queries = FIELD_QUERIES

    context = build_context(store, queries=targeted_queries, top_k=6)
    previous_values = {f: current.get(f) for f in failed_fields}
    issues_text = "\n".join(f"- [{i.get('severity')}] {i.get('field')}: {i.get('issue')}" for i in issues_for_fields)

    prompt = FIELD_RETRY_PROMPT.format(
        failed_fields=", ".join(failed_fields),
        issues=issues_text,
        context=context,
        previous_values=json.dumps(previous_values, indent=2),
    )
    print(f"[agent] Re-extracting failed fields: {failed_fields}")
    raw = _strip_fences(_call_llm(prompt))
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[agent] JSON parse error on retry extraction: {e}")
        print("[agent] Raw output (truncated):", raw[:500])
        return {}  # don't crash the pipeline — just skip this retry round


def _merge_partial(current: Dict[str, Any], partial: Dict[str, Any]) -> Dict[str, Any]:
    """Merge a partial correction dict into the current extraction, field by field."""
    merged = dict(current)
    for key, value in partial.items():
        if key == "validation_notes" and isinstance(value, list):
            existing = merged.get("validation_notes", []) or []
            existing_pairs = {(n.get("field"), n.get("issue")) for n in existing}
            for note in value:
                if (note.get("field"), note.get("issue")) not in existing_pairs:
                    # Tag as agent-supplied so validate() preserves it across
                    # future re-validation passes rather than discarding it
                    # as a stale, recomputable validator note.
                    note = dict(note)
                    note["_source"] = "agent"
                    existing.append(note)
            merged["validation_notes"] = existing
        else:
            merged[key] = value
    return merged


def extract(
    store: VectorStore,
    schema: Optional[dict] = None,
    max_retries: int = MAX_RETRIES,
) -> Dict[str, Any]:
    """
    Full agentic extraction workflow:
        retrieve -> extract -> validate -> [retry failed fields up to max_retries] -> return

    Args:
        store: built VectorStore for retrieval
        schema: loaded JSON Schema dict, passed through to the validator for
                formal schema conformance checking
        max_retries: maximum number of field-level retry rounds (default 2)
    """
    result = _initial_extract(store)
    result = validate(result, schema=schema, store=store)

    retry_count = 0
    while retry_count < max_retries:
        failed_fields = get_failed_fields(result)
        if not failed_fields:
            break

        high_severity_notes = [n for n in result.get("validation_notes", []) if n.get("severity") == "high"]
        print(f"[agent] Retry {retry_count + 1}/{max_retries}: {len(high_severity_notes)} high-severity issue(s), fields={failed_fields}")

        partial = _retry_failed_fields(store, result, failed_fields, high_severity_notes)
        if partial:
            result = _merge_partial(result, partial)

        result = validate(result, schema=schema, store=store)
        retry_count += 1

    remaining_high = [n for n in result.get("validation_notes", []) if n.get("severity") == "high"]
    if remaining_high:
        print(f"[agent] Stopped after {retry_count} retr{'y' if retry_count == 1 else 'ies'} "
              f"with {len(remaining_high)} unresolved high-severity issue(s) — these remain in validation_notes "
              f"rather than being silently discarded.")
    else:
        print(f"[agent] No unresolved high-severity issues after {retry_count} retr{'y' if retry_count == 1 else 'ies'}.")

    return result


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from ingest import extract_chunks

    chunks = extract_chunks("/mnt/user-data/uploads/Track1_Sample_Contract__1_.pdf")
    store = VectorStore()
    store.build(chunks)

    schema_path = "/mnt/user-data/uploads/Track1_Extraction_Schema__4___2_.json"
    schema = None
    if os.path.exists(schema_path):
        with open(schema_path) as f:
            schema = json.load(f)

    result = extract(store, schema=schema)
    print(json.dumps(result, indent=2))
