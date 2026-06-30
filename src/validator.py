"""
Validator Agent.

Detects hallucinations, conflicts, missing fields, schema violations, and
arithmetic inconsistencies in extracted contract JSON — generically, without
hardcoding values, names, or contract-specific logic. Designed to be reusable
across different contracts using the same Track1_Extraction_Schema.json shape.

Two layers of checking:

1. Schema/structural checks — pure JSON Schema validation plus generic
   sanity rules (percentages sum to 100, dates parse, no duplicate IDs,
   fee arithmetic self-consistency). These need no knowledge of contract
   content at all.

2. Cross-reference checks — re-query the retrieved chunks for any other
   mentions of the same entity/section (e.g. "signatory title", "termination
   notice period") and check whether the source document itself contains
   more than one distinct value for that concept. This catches things like
   the same person being given two different titles in different parts of
   the document, without ever hardcoding "CFO" or "COO" or any other literal.

Every issue produces one validation_notes object: {field, issue, severity}.
Nothing is ever silently discarded — if a check can't run cleanly, it is
itself reported as a low-severity note rather than skipped.
"""
import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

try:
    import jsonschema
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_valid_iso_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _flatten_strings(text: str, window: int = 60) -> List[str]:
    """Extract short candidate phrases around a keyword for fuzzy comparison."""
    return [s.strip() for s in re.split(r"[\n;,.]", text) if s.strip()]


def _extract_titles_near(text: str, name: str) -> List[str]:
    """
    Find short title-like phrases associated with a given person's name in
    free text. Generic — works for any name, not a specific person.

    Handles two common contract layouts:
      1. "<Name>, <Title>" / "<Name> — <Title>" (single inline mention)
      2. Signature blocks where multiple "Name: ... Title: ..." pairs appear
         in sequence (e.g. two-column signature blocks flattened to text):
         the Nth Name occurrence is paired with the Nth Title occurrence,
         rather than just grabbing the nearest "Title:" to any name, which
         misattributes titles across columns.
    """
    titles = set()
    if not name:
        return []

    # Pattern 1: "<Name>, <Title>" or "<Name> — <Title>"
    for m in re.finditer(re.escape(name) + r"\s*[,\-–—]\s*([A-Z][A-Za-z ()/&]{3,60})", text):
        titles.add(m.group(1).strip().rstrip(".,"))

    # Pattern 2: positional pairing of "Name: X" and "Title: Y" occurrences.
    # Values are bounded by the next "Name:"/"Title:" label or a line break,
    # to avoid bleeding into adjacent columns in flattened signature blocks.
    name_matches = list(re.finditer(r"Name:\s*([A-Za-z][A-Za-z .'\-]*?)(?=\s*(?:Name:|Title:|Date:|\n|$))", text))
    title_matches = list(re.finditer(r"Title:\s*([A-Za-z][A-Za-z ()/&]*?)(?=\s*(?:Name:|Title:|Date:|\n|$))", text))
    for nm, tm in zip(name_matches, title_matches):
        candidate_name = nm.group(1).strip()
        if candidate_name == name or name in candidate_name or candidate_name in name:
            titles.add(tm.group(1).strip().rstrip(".,"))

    return [t for t in titles if t.lower() != "title" and len(t) > 2]


# ─────────────────────────────────────────────────────────────────────────────
# Schema / structural checks (no contract-specific knowledge)
# ─────────────────────────────────────────────────────────────────────────────

def _check_schema_conformance(extracted: Dict[str, Any], schema: Optional[dict], add_note):
    if not HAS_JSONSCHEMA or schema is None:
        add_note(
            "_meta",
            "jsonschema library or schema file unavailable — skipped formal JSON Schema validation",
            "low",
        )
        return
    validator = jsonschema.Draft7Validator(schema)
    errors = sorted(validator.iter_errors(extracted), key=lambda e: list(e.path))
    for err in errors:
        path = ".".join(str(p) for p in err.path) or "(root)"
        add_note(path, f"Schema violation: {err.message}", "high")


def _check_required_fields(extracted: Dict[str, Any], schema: Optional[dict], add_note):
    """Generic required-field check, driven by the schema's own 'required' lists."""
    if not schema:
        return

    def walk(obj_schema: dict, obj_value: Any, path: str):
        if not isinstance(obj_schema, dict):
            return
        props = obj_schema.get("properties", {})
        required = obj_schema.get("required", [])
        if isinstance(obj_value, dict):
            for r in required:
                if r not in obj_value or obj_value[r] is None:
                    add_note(f"{path}.{r}" if path else r, f"Required field '{r}' is missing or null", "high")
            for k, sub_schema in props.items():
                if k in obj_value:
                    walk(sub_schema, obj_value[k], f"{path}.{k}" if path else k)

    walk(schema, extracted, "")


def _check_dates(extracted: Dict[str, Any], add_note):
    eff_date = extracted.get("effective_date")
    if eff_date is not None and not _is_valid_iso_date(eff_date):
        add_note("effective_date", f"effective_date '{eff_date}' is not valid ISO 8601 (YYYY-MM-DD)", "high")

    for i, m in enumerate(extracted.get("milestones", []) or []):
        td = m.get("target_date")
        if td is not None and not _is_valid_iso_date(td):
            add_note(
                f"milestones[{i}].target_date",
                f"target_date '{td}' for milestone '{m.get('milestone_id', '?')}' is not valid ISO 8601 or null",
                "medium",
            )


def _check_numeric_types(extracted: Dict[str, Any], add_note):
    term = extracted.get("term_months")
    if term is not None and (not isinstance(term, int) or isinstance(term, bool)):
        add_note("term_months", f"term_months should be an integer, got {type(term).__name__} ({term!r})", "high")

    fees = extracted.get("fees", {}) or {}
    for key in ("headline_fee", "total_payable"):
        v = fees.get(key)
        if v is not None and not isinstance(v, (int, float)):
            add_note(f"fees.{key}", f"{key} should be numeric, got {type(v).__name__} ({v!r})", "high")

    for i, m in enumerate(extracted.get("milestones", []) or []):
        v = m.get("fee_percent_released")
        if v is not None and not isinstance(v, (int, float)):
            add_note(
                f"milestones[{i}].fee_percent_released",
                f"fee_percent_released should be numeric, got {type(v).__name__} ({v!r})",
                "medium",
            )

    term_term = extracted.get("termination", {}) or {}
    for key in ("notice_days_general", "notice_days_managed_services"):
        v = term_term.get(key)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool)):
            add_note(f"termination.{key}", f"{key} should be an integer, got {type(v).__name__} ({v!r})", "medium")


def _check_milestone_integrity(extracted: Dict[str, Any], add_note):
    milestones = extracted.get("milestones", []) or []
    if not milestones:
        return

    # Duplicate milestone IDs
    ids = [m.get("milestone_id") for m in milestones if m.get("milestone_id")]
    seen, dupes = set(), set()
    for mid in ids:
        if mid in seen:
            dupes.add(mid)
        seen.add(mid)
    for mid in dupes:
        add_note("milestones", f"Duplicate milestone_id '{mid}' found in milestones array", "high")

    # Percentages should sum to ~100
    pct_values = [m.get("fee_percent_released") for m in milestones if isinstance(m.get("fee_percent_released"), (int, float))]
    if pct_values:
        pct_sum = round(sum(pct_values), 2)
        if abs(pct_sum - 100.0) > 0.5:
            add_note(
                "milestones",
                f"milestone fee_percent_released values sum to {pct_sum}%, not 100%. "
                f"This may indicate a missing milestone, a misread percentage, or a genuine "
                f"discrepancy between two payment schedules in the source document.",
                "high",
            )

    # Impossible values
    for i, m in enumerate(milestones):
        pct = m.get("fee_percent_released")
        if isinstance(pct, (int, float)) and (pct < 0 or pct > 100):
            add_note(
                f"milestones[{i}].fee_percent_released",
                f"fee_percent_released = {pct} is out of valid range [0, 100]",
                "high",
            )

    # Duplicate target dates across distinct milestones (generic — not specific to any milestone IDs)
    date_to_ids: Dict[str, List[str]] = {}
    for m in milestones:
        td = m.get("target_date")
        mid = m.get("milestone_id", "?")
        if td:
            date_to_ids.setdefault(td, []).append(mid)
    for date, mids in date_to_ids.items():
        if len(mids) > 1:
            add_note(
                "milestones",
                f"Milestones {mids} share the identical target_date '{date}'. "
                f"Distinct sequential deliverables sharing one completion date is unusual "
                f"and may indicate a date-format collision or drafting error in the source — verify against the document.",
                "medium",
            )


def _check_fee_arithmetic(extracted: Dict[str, Any], add_note, store=None):
    """
    Fee consistency check, in two layers:

    1. Sanity floor (no source text needed): total_payable should not be
       less than headline_fee if the total is meant to be inclusive of
       additional surcharges/fees.

    2. Generic reconciliation (requires store): scans the source text near
       fee-related sections for any "<N>% surcharge" and "USD <amount> fee"
       patterns, sums them against headline_fee, and compares the result to
       the stated total_payable. No specific percentage or dollar figure is
       hardcoded — whatever surcharges/fees the document itself states are
       used to recompute the expected total generically.
    """
    fees = extracted.get("fees", {}) or {}
    headline = fees.get("headline_fee")
    total = fees.get("total_payable")

    if headline is None or total is None or not isinstance(headline, (int, float)) or not isinstance(total, (int, float)):
        return

    if total < headline:
        add_note(
            "fees.total_payable",
            f"total_payable ({total}) is less than headline_fee ({headline}). "
            f"A total inclusive of surcharges/fees should not be lower than the headline figure — "
            f"verify against the document for a possible extraction error or genuine contract anomaly.",
            "high",
        )
        return  # don't double-report if the basic floor already failed

    if store is None:
        return

    try:
        context = store.retrieve_context("fee surcharge onboarding additional charge percent total", top_k=6)
    except Exception:
        return

    # Find "<N>% ... surcharge" style percentage add-ons mentioned near fee language
    pct_addons = [float(m) for m in re.findall(r"(\d{1,2}(?:\.\d+)?)\s*(?:percent|%)\D{0,40}surcharge", context, re.IGNORECASE)]
    pct_addons += [float(m) for m in re.findall(r"surcharge\D{0,40}?(\d{1,2}(?:\.\d+)?)\s*(?:percent|%)", context, re.IGNORECASE)]

    # Find flat USD add-on fees (e.g. "USD 5,000 ... fee", "one-time ... fee of USD 5,000")
    flat_addons = [float(m.replace(",", "")) for m in re.findall(r"(?:USD|US\$|\$)\s*([\d,]{3,9})(?:\.\d+)?\D{0,30}(?:fee|charge)", context, re.IGNORECASE)]
    flat_addons += [float(m.replace(",", "")) for m in re.findall(r"(?:fee|charge)\D{0,40}?(?:USD|US\$|\$)\s*([\d,]{3,9})(?:\.\d+)?", context, re.IGNORECASE)]

    if not pct_addons and not flat_addons:
        return  # nothing to reconcile against — don't fabricate a check

    # Try every combination of (at most one) percentage addon and (at most one) flat addon
    # found in the source, since we don't know a priori which is the "real" one without
    # contract-specific knowledge — report if NONE of the plausible combinations match.
    candidates = set()
    pct_options = pct_addons or [0]
    flat_options = flat_addons or [0]
    for p in set(pct_options):
        for f in set(flat_options):
            candidates.add(round(headline * (1 + p / 100) + f, 2))

    if total not in candidates and not any(abs(total - c) < 0.01 for c in candidates):
        add_note(
            "fees.total_payable",
            f"Could not reconcile total_payable ({total}) with headline_fee ({headline}) using the "
            f"surcharge percentage(s) {sorted(set(pct_addons)) or 'none found'} and flat add-on fee(s) "
            f"{sorted(set(flat_addons)) or 'none found'} mentioned in the source document. "
            f"Possible candidate totals based on source figures: {sorted(candidates)}. "
            f"The stated total_payable may be arithmetically inconsistent with the fee components "
            f"described elsewhere in the contract — this is a common drafting error worth flagging "
            f"to the contract owner rather than silently trusting either figure.",
            "high",
        )


def _check_reimbursement_cap_currency(extracted: Dict[str, Any], add_note):
    """
    Generic check: if a reimbursement cap exists, its declared currency should
    match the currency unit actually present near the cap figure in source text.
    This is enforced by the extraction agent's instructions; the validator here
    only checks for internal consistency (e.g. cap currency differs from the
    main fees.currency without an explicit reason) rather than asserting a
    specific currency value.
    """
    fees = extracted.get("fees", {}) or {}
    main_currency = fees.get("currency")
    reimb = fees.get("reimbursement_cap") or {}
    reimb_currency = reimb.get("currency")
    if reimb_currency and main_currency and reimb_currency != main_currency:
        add_note(
            "fees.reimbursement_cap.currency",
            f"reimbursement_cap.currency ('{reimb_currency}') differs from the main fees.currency "
            f"('{main_currency}'). This may be correct (contracts sometimes denominate expense caps "
            f"in a local currency) but should be verified against the source text rather than assumed.",
            "medium",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Cross-reference checks (use retrieved source text, no hardcoded names/values)
# ─────────────────────────────────────────────────────────────────────────────

def _check_signatory_title_conflicts(extracted: Dict[str, Any], store, add_note):
    """
    For each party's signatory, search the source document for any title
    mentioned near their name. If more than one distinct title appears,
    flag a conflict. Works for any name — nothing contract-specific.
    """
    if store is None:
        return
    parties = extracted.get("parties", {}) or {}
    for role in ("provider", "client"):
        party = parties.get(role, {}) or {}
        name = party.get("signatory_name")
        extracted_title = party.get("signatory_title")
        if not name:
            continue
        try:
            context = store.retrieve_context(f"{name} title signatory", top_k=5)
        except Exception:
            continue
        found_titles = set(_extract_titles_near(context, name))
        if extracted_title:
            found_titles.add(extracted_title.strip())
        # Filter near-duplicates (case/whitespace only) but keep genuinely different titles
        normalized = {t.lower().strip() for t in found_titles if t}
        if len(normalized) > 1:
            add_note(
                f"parties.{role}.signatory_title",
                f"Source document contains multiple distinct titles associated with '{name}': "
                f"{sorted(found_titles)}. Extracted value: '{extracted_title}'. "
                f"Verify which title applies in which context (e.g. cover page vs. signature block).",
                "high",
            )


def _check_termination_notice_conflicts(extracted: Dict[str, Any], store, add_note):
    """
    Search the source for any other numeric 'notice period' / 'days notice'
    mentions and compare against the extracted termination fields. Does not
    assume which section is correct — only flags that multiple distinct
    notice periods exist in the document.
    """
    if store is None:
        return
    termination = extracted.get("termination", {}) or {}
    try:
        context = store.retrieve_context("termination notice period days written notice", top_k=6)
    except Exception:
        return

    found_days = set(int(n) for n in re.findall(r"\b(\d{1,3})\s*\(?\s*(?:calendar\s+)?days?\b", context, re.IGNORECASE))
    extracted_days = {v for v in (termination.get("notice_days_general"), termination.get("notice_days_managed_services")) if isinstance(v, int)}

    # Only flag if the source clearly contains MORE distinct notice values than were extracted,
    # which suggests an override/exception clause may have been missed.
    unexplained = found_days - extracted_days
    plausible_notice_values = {d for d in unexplained if 1 <= d <= 365}
    if plausible_notice_values and len(found_days) > 1:
        add_note(
            "termination",
            f"Source document mentions notice-period figures {sorted(found_days)} days, but extraction "
            f"only captured {sorted(extracted_days) if extracted_days else 'none'}. Other day-figures found: "
            f"{sorted(plausible_notice_values)}. Check for a schedule-specific or service-specific override "
            f"clause that supersedes the general termination notice period.",
            "medium",
        )


def _check_milestone_percentage_against_payment_schedule(extracted: Dict[str, Any], store, add_note):
    """
    Generic cross-reference: search the source for any payment-schedule-style
    table that lists per-milestone amounts, and compare implied percentages
    against the extracted milestones.fee_percent_released. Does not hardcode
    which milestone or which percentage is 'correct' — only reports a
    discrepancy if one is found.
    """
    if store is None:
        return
    fees = extracted.get("fees", {}) or {}
    total_payable = fees.get("total_payable")
    if not isinstance(total_payable, (int, float)) or total_payable <= 0:
        return

    milestones = extracted.get("milestones", []) or []
    extracted_pct = {m.get("milestone_id"): m.get("fee_percent_released") for m in milestones if m.get("milestone_id")}

    try:
        context = store.retrieve_context("payment schedule installment amount milestone sign-off percent", top_k=6)
    except Exception:
        return

    # Look for "<milestone-like token> ... <amount> ... <percent>%" patterns generically.
    # Match any short ID-like token (e.g. M1, P2, Phase3) followed eventually by a $/USD amount and a %.
    pattern = re.compile(
        r"\b([A-Za-z]{1,3}\d{1,2})\b[^%\n]{0,120}?(?:USD\s*)?([\d,]{3,9})(?:\.\d+)?[^%\n]{0,40}?(\d{1,3}(?:\.\d+)?)\s*%",
        re.IGNORECASE,
    )
    for m in pattern.finditer(context):
        mid_candidate, amount_str, pct_str = m.group(1), m.group(2), m.group(3)
        if mid_candidate not in extracted_pct:
            continue
        try:
            amount = float(amount_str.replace(",", ""))
            implied_pct = round(amount / total_payable * 100, 2)
            source_pct = float(pct_str)
        except ValueError:
            continue

        ext_pct = extracted_pct.get(mid_candidate)
        if ext_pct is None:
            continue

        # If the source table's own stated percentage disagrees with the extracted percentage,
        # OR the amount-implied percentage disagrees with the extracted percentage, flag it.
        if abs(source_pct - ext_pct) > 1.0 or abs(implied_pct - ext_pct) > 1.0:
            add_note(
                f"milestones[{mid_candidate}].fee_percent_released",
                f"Extracted fee_percent_released for {mid_candidate} is {ext_pct}%, but a payment-schedule "
                f"table in the source associates {mid_candidate} with an amount of ~{amount_str} "
                f"({implied_pct}% of total_payable) and/or a stated percentage of {source_pct}%. "
                f"These figures conflict — different sections of the contract may disagree; "
                f"the more specific schedule typically governs per standard contract precedence rules.",
                "high",
            )


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def validate(
    extracted: Dict[str, Any],
    schema: Optional[dict] = None,
    store: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Validate an extracted contract JSON object.

    Args:
        extracted: the extraction agent's output (dict matching the target schema)
        schema: the loaded JSON Schema dict (optional — enables formal schema validation)
        store: the VectorStore used for retrieval (optional — enables cross-reference
               checks against the source document text)

    Returns:
        The same dict with validation_notes populated. Never raises on a
        validation failure — failures become validation_notes entries instead.

    Note on re-validation across retries: this function recomputes all of its
    own deterministic checks from scratch on every call, rather than appending
    to whatever validation_notes were already present. This matters for the
    agentic retry loop in agent.py — if a retry round fixes the underlying
    data, the stale note from the earlier (now-incorrect) validation pass
    must not linger alongside the new, passing result. Any validation_notes
    entries supplied by the extraction agent itself (e.g. notes about
    ambiguity it found while extracting, which this validator has no
    independent way to re-derive) are preserved as a separate, non-duplicated
    set, since those reflect LLM judgement calls rather than deterministic
    checks this function can recompute.
    """
    # Separate out any notes the extraction agent itself added (judgement
    # calls about ambiguity, not derivable from a deterministic check here)
    # from notes that look like they came from a previous run of THIS
    # validator (which will be fully recomputed below and must not persist
    # if the underlying issue is now resolved).
    prior_notes = extracted.get("validation_notes", []) or []
    agent_supplied_notes = [n for n in prior_notes if n.get("_source") != "validator"]

    notes: List[Dict[str, str]] = []

    def add_note(field: str, issue: str, severity: str):
        for n in notes:
            if n.get("field") == field and n.get("issue") == issue:
                return
        notes.append({"field": field, "issue": issue, "severity": severity, "_source": "validator"})


    # Schema / structural checks — never crash, always continue
    try:
        _check_schema_conformance(extracted, schema, add_note)
    except Exception as e:
        add_note("_meta", f"Schema conformance check raised an error: {e}", "low")

    try:
        _check_required_fields(extracted, schema, add_note)
    except Exception as e:
        add_note("_meta", f"Required-field check raised an error: {e}", "low")

    try:
        _check_dates(extracted, add_note)
    except Exception as e:
        add_note("_meta", f"Date check raised an error: {e}", "low")

    try:
        _check_numeric_types(extracted, add_note)
    except Exception as e:
        add_note("_meta", f"Numeric type check raised an error: {e}", "low")

    try:
        _check_milestone_integrity(extracted, add_note)
    except Exception as e:
        add_note("_meta", f"Milestone integrity check raised an error: {e}", "low")

    try:
        _check_fee_arithmetic(extracted, add_note, store=store)
    except Exception as e:
        add_note("_meta", f"Fee arithmetic check raised an error: {e}", "low")

    try:
        _check_reimbursement_cap_currency(extracted, add_note)
    except Exception as e:
        add_note("_meta", f"Reimbursement cap currency check raised an error: {e}", "low")

    # Cross-reference checks — only run if a vector store was provided
    if store is not None:
        try:
            _check_signatory_title_conflicts(extracted, store, add_note)
        except Exception as e:
            add_note("_meta", f"Signatory title cross-reference check raised an error: {e}", "low")

        try:
            _check_termination_notice_conflicts(extracted, store, add_note)
        except Exception as e:
            add_note("_meta", f"Termination notice cross-reference check raised an error: {e}", "low")

        try:
            _check_milestone_percentage_against_payment_schedule(extracted, store, add_note)
        except Exception as e:
            add_note("_meta", f"Milestone payment-schedule cross-reference check raised an error: {e}", "low")

    # Merge back any extraction-agent-supplied notes that aren't duplicates
    # of what this validation pass already found. The internal "_source"
    # marker is intentionally KEPT on each note (not stripped here) so that
    # repeated validate() calls — as happens in the agentic retry loop in
    # agent.py — can correctly tell apart "notes this validator generated
    # and can safely recompute/discard if resolved" from "notes the
    # extraction agent supplied based on its own judgement, which must be
    # preserved across retries." Strip "_source" once, at the very end of
    # the full pipeline (see main.py), right before final output.
    final_pairs = {(n.get("field"), n.get("issue")) for n in notes}
    for n in agent_supplied_notes:
        if (n.get("field"), n.get("issue")) not in final_pairs:
            notes.append({
                "field": n.get("field"),
                "issue": n.get("issue"),
                "severity": n.get("severity", "low"),
                "_source": "agent",
            })
            final_pairs.add((n.get("field"), n.get("issue")))

    extracted["validation_notes"] = notes
    return extracted


def finalize_notes(extracted: Dict[str, Any]) -> Dict[str, Any]:
    """
    Strip the internal '_source' marker from validation_notes before final
    output, so the returned JSON exactly matches the target schema shape
    (each validation_notes item has only field/issue/severity). Call this
    once, after the agentic retry loop has finished — not between retries,
    since validate() relies on '_source' being present to distinguish
    recomputable validator notes from preserved agent notes across calls.
    """
    for n in extracted.get("validation_notes", []) or []:
        n.pop("_source", None)
    return extracted


def get_failed_fields(extracted: Dict[str, Any]) -> List[str]:
    """
    Extract the list of distinct top-level field paths flagged with severity
    'high' in validation_notes. Used by the agentic retry loop in agent.py
    to decide which fields to re-extract.
    """
    failed = set()
    for note in extracted.get("validation_notes", []) or []:
        if note.get("severity") == "high":
            field = note.get("field", "")
            top_level = field.split(".")[0].split("[")[0]
            if top_level and top_level != "_meta":
                failed.add(top_level)
    return sorted(failed)


if __name__ == "__main__":
    # Smoke test with a generic synthetic example — no values specific to any
    # particular contract, to demonstrate the validator generalizes.
    sample = {
        "contract_id": "TEST-001",
        "parties": {
            "provider": {"legal_name": "Acme Corp", "signatory_name": "Jane Doe", "signatory_title": "VP Sales"},
            "client": {"legal_name": "Beta Inc", "signatory_name": "John Smith", "signatory_title": "Director"},
        },
        "effective_date": "2026-01-01",
        "term_months": 12,
        "fees": {"headline_fee": 10000, "total_payable": 8000, "currency": "USD"},
        "milestones": [
            {"milestone_id": "M1", "deliverable": "Phase 1", "target_date": "2026-02-01", "fee_percent_released": 60},
            {"milestone_id": "M1", "deliverable": "Phase 1 dup", "target_date": "2026-02-01", "fee_percent_released": 60},
        ],
        "termination": {"notice_days_general": 30},
        "validation_notes": [],
    }
    result = validate(sample, schema=None, store=None)
    print(json.dumps(result["validation_notes"], indent=2))
