"""Cache-only, claim-level Formal proof checks (no PDF or model access).

V3's five/three/two thresholds remain available as legacy diagnostics.  This
module cannot itself promote a paper: callers must also pass the independent
PDF, scope, metadata, full-source and RAG gates.  In particular, a model's
``resolved`` flag is never treated as proof of scientific support.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any


RULE_VERSION = "formal-claim-experiment-provenance-v4.1"
LEGACY_RULE_VERSION = "formal-v3-five-three-two"
UNKNOWN = {"", "NOT_REPORTED", "UNKNOWN", "NONE", "NULL"}


def norm(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).casefold().replace("–", "-").replace("−", "-")


def known(value: Any) -> bool:
    return str(value if value is not None else "").strip().upper() not in UNKNOWN


def explicit_group(record: dict) -> str:
    value = str(record.get("experiment_id") or "").strip()
    return value if known(value) else ""


def source_bound_group(record: dict, pages: dict[int, str]) -> str:
    """Accept an internal ID only when the source names its group at this fact.

    The ID is our stable identifier, not a purported author-supplied number.
    A group mentioned elsewhere on the page is not an attribution link.
    """
    group = explicit_group(record)
    label = str(record.get("source_group_label") or "").strip()
    anchor = str(record.get("source_group_quote") or "").strip()
    fact = str(record.get("full_source_quote") or "").strip()
    if not group or not known(label) or not fact:
        return ""
    anchored = dict(record, full_source_quote=anchor,
                    pdf_page=record.get("source_group_page") or record.get("pdf_page"))
    if not quote_on_page(anchored, pages):
        return ""
    if norm(label) not in norm(anchor):
        return ""
    if norm(fact) not in norm(anchor) and norm(anchor) not in norm(fact):
        return ""
    return group


def audited_absence(claim: dict) -> bool:
    digest = str(claim.get("full_source_audit_proof_sha256") or "")
    return (claim.get("full_source_not_reported_verified") is True
            and claim.get("full_source_audit_complete") is True
            and bool(re.fullmatch(r"[a-fA-F0-9]{64}", digest)))


def quote_on_page(record: dict, pages: dict[int, str], *, field: str = "full_source_quote") -> bool:
    try:
        page = int(record.get("pdf_page") or record.get("page_number") or 0)
    except (TypeError, ValueError):
        return False
    quote = norm(record.get(field))
    return bool(page > 0 and len(quote) >= 15 and quote in norm(pages.get(page)))


def legacy_counts(decision: dict, evidence: list[dict], conditions: list[dict]) -> dict:
    """Preserve the old verdict inputs; counts are *diagnostics* in V4."""
    ids = {str(e.get("evidence_id")) for e in evidence}
    accepted = set(decision.get("accepted_evidence_ids") or []) & ids
    supporting = set(decision.get("supporting_evidence_ids") or []) & accepted
    condition_ids = set(decision.get("condition_supported_evidence_ids") or []) & supporting
    by_id = {str(c.get("evidence_id")): c for c in conditions}
    meaningful = {eid for eid in condition_ids if any(
        known(by_id.get(eid, {}).get(key)) for key in (
            "stress_ratio_R", "temperature", "environment", "loading_mode",
            "surface_treatment", "heat_treatment", "frequency",
            "manufacturing_process", "stress_amplitude", "fatigue_regime"
        ))}
    return {
        "rule_version": LEGACY_RULE_VERSION,
        "accepted": len(accepted),
        "supporting_results": len(supporting),
        "condition_matched_results": len(meaningful),
        "five_accepted": len(accepted) >= 5,
        "three_results": len(supporting) >= 3,
        "two_conditions": len(meaningful) >= 2,
    }


def assemble_claim_window(
    claim: dict,
    evidence: list[dict],
    bundles: list[dict],
    pages: dict[int, str],
    pdf_sha256: str,
) -> dict:
    """Pair exact cached Results/Methods/captions by *explicit* experiment ID.

    No paper-level or page-adjacency inference is allowed. A missing method in
    this bounded cache is WINDOW_INSUFFICIENT, never SOURCE_NOT_REPORTED unless
    a separate completed full-source audit explicitly says it was not reported.
    """
    evidence_id = str(claim.get("evidence_id") or "")
    result = next((e for e in evidence if e.get("evidence_id") == evidence_id), None)
    base = {"claim_id": str(claim.get("claim_id") or evidence_id),
            "evidence_id": evidence_id, "rule_version": RULE_VERSION,
            "status": "WINDOW_INSUFFICIENT", "pages_used": [],
            "method_fact_ids": [], "result_fact_ids": [], "caption_fact_ids": [],
            "condition_fields_verified": [], "reason": ""}
    if not result:
        base["reason"] = "RESULT_EVIDENCE_NOT_IN_CACHE"
        return base
    if not quote_on_page(result, pages, field="original_text"):
        base["reason"] = "RESULT_QUOTE_NOT_SOURCE_ALIGNED"
        return base
    result_page = int(result["page_number"])
    base["pages_used"] = [result_page]
    # Counter-evidence can itself be a valid source-grounded claim. Only an
    # explicit audited contradiction of *this* claim is a scientific conflict.
    if claim.get("source_contradiction") is True:
        base.update(status="SOURCE_CONTRADICTION", reason="CACHED_SOURCE_COUNTERS_CLAIM")
        return base
    matching = [b for b in bundles if b.get("pdf_sha256") == pdf_sha256
                and evidence_id in (b.get("evidence_ids") or [])
                and quote_on_page(b, pages)]
    result_facts = [b for b in matching if b.get("role") == "result"]
    base["result_fact_ids"] = [str(b.get("fact_id")) for b in result_facts]
    expected_group = str(claim.get("experiment_id") or "").strip()
    result_groups = {source_bound_group(b, pages) for b in result_facts
                     if source_bound_group(b, pages)}
    if expected_group and known(expected_group) and result_groups and expected_group not in result_groups:
        base.update(status="ATTRIBUTION_CONFLICT", reason="RESULT_EXPERIMENT_GROUP_MISMATCH")
        return base
    if len(result_groups) > 1:
        base.update(status="ATTRIBUTION_CONFLICT", reason="MULTIPLE_RESULT_EXPERIMENT_GROUPS")
        return base
    group = expected_group if known(expected_group) else next(iter(result_groups), "")
    if not group or group not in result_groups:
        base["reason"] = "EXPLICIT_RESULT_EXPERIMENT_LINK_MISSING"
        return base
    result_labels = {norm(b.get("source_group_label")) for b in result_facts
                     if source_bound_group(b, pages) == group}
    if len(result_labels) != 1:
        base.update(status="ATTRIBUTION_CONFLICT", reason="RESULT_GROUP_LABEL_CONFLICT")
        return base
    source_label = next(iter(result_labels))
    methods = [b for b in bundles if b.get("role") == "method" and
               b.get("pdf_sha256") == pdf_sha256 and source_bound_group(b, pages) == group and
               norm(b.get("source_group_label")) == source_label and
               b.get("contiguous") is True and quote_on_page(b, pages)]
    if not methods:
        proposed = set(claim.get("proposed_method_fact_ids") or [])
        wrong_group = [b for b in bundles if b.get("fact_id") in proposed and
                       b.get("role") == "method" and source_bound_group(b, pages) and
                       (source_bound_group(b, pages) != group or
                        norm(b.get("source_group_label")) != source_label)]
        if wrong_group:
            base.update(status="ATTRIBUTION_CONFLICT", reason="PROPOSED_METHOD_DIFFERENT_EXPERIMENT_GROUP")
            return base
        if audited_absence(claim):
            base.update(status="SOURCE_NOT_REPORTED", reason="AUDITED_FULL_SOURCE_NOT_REPORTED")
        else:
            base["reason"] = "SAME_EXPERIMENT_METHOD_WINDOW_MISSING"
        return base
    base["method_fact_ids"] = [str(b.get("fact_id")) for b in methods]
    captions = [b for b in bundles if b.get("role") in {"table", "figure", "caption"}
                and b.get("pdf_sha256") == pdf_sha256 and source_bound_group(b, pages) == group
                and norm(b.get("source_group_label")) == source_label
                and quote_on_page(b, pages)]
    base["caption_fact_ids"] = [str(b.get("fact_id")) for b in captions]
    base["pages_used"] = sorted({result_page} | {int(b["pdf_page"]) for b in methods + captions})
    required = set(claim.get("required_condition_fields") or [])
    known_fields: dict[str, set[str]] = {}
    for b in methods:
        for key, value in (b.get("condition_fields") or {}).items():
            if known(value):
                known_fields.setdefault(key, set()).add(norm(value))
    if any(len(values) > 1 for values in known_fields.values()):
        base.update(status="ATTRIBUTION_CONFLICT", reason="CONFLICTING_SAME_GROUP_METHOD_CONDITIONS")
        return base
    reported = {key for key, values in known_fields.items() if values}
    missing = required - reported
    if missing:
        audited_nr = set(claim.get("verified_not_reported_fields") or [])
        if missing <= audited_nr and audited_absence(claim):
            base.update(status="SOURCE_NOT_REPORTED", reason="AUDITED_REQUIRED_CONDITION_NOT_REPORTED")
        else:
            base["reason"] = "REQUIRED_CONDITION_NOT_IN_LINKED_CACHE"
        return base
    if claim.get("independently_audited_support") is not True:
        base["reason"] = "CLAIM_SOURCE_SEMANTICS_NOT_INDEPENDENTLY_VERIFIED"
        return base
    base.update(status="SOURCE_ALIGNED", reason="CLAIM_RESULT_METHOD_SAME_EXPERIMENT_VERIFIED",
                condition_fields_verified=sorted(reported))
    return base


def assess_paper(claims: list[dict], windows: list[dict], legacy: dict) -> dict:
    """Only explicitly audited critical claims can satisfy this sub-gate."""
    by_claim = {w["claim_id"]: w for w in windows}
    critical = [str(c.get("claim_id") or c.get("evidence_id") or "") for c in claims if c.get("critical") is True]
    counts = Counter(w["status"] for w in windows)
    if not critical:
        status = "WINDOW_INSUFFICIENT"
        reason = "AUDITED_CRITICAL_CLAIM_INVENTORY_MISSING"
    elif any(cid not in by_claim for cid in critical):
        status = "WINDOW_INSUFFICIENT"
        reason = "CRITICAL_CLAIM_WINDOW_MISSING"
    elif all(by_claim[cid]["status"] == "SOURCE_ALIGNED" for cid in critical):
        status = "CLAIM_COVERAGE_PASS"
        reason = "ALL_AUDITED_CRITICAL_CLAIMS_SOURCE_ALIGNED"
    else:
        status = "CLAIM_COVERAGE_BLOCKED"
        reason = "CRITICAL_CLAIM_UNRESOLVED_OR_CONFLICTING"
    return {"rule_version": RULE_VERSION, "status": status, "reason": reason,
            "critical_claims": len(critical), "status_counts": dict(counts),
            "legacy_count_diagnostics": legacy,
            "formal_gate_pass": False}  # Other independent gates are never inferred here.


def classify_retrieval(*, indexed_in_test_build: bool, chunk_count: int,
                       semantic_hit: bool, identity_ok: bool,
                       same_vector_model: bool) -> str:
    """Keep identity, indexing, representation and ranking failures separate."""
    if not indexed_in_test_build or chunk_count < 1:
        return "INDEX_MISSING"
    if not identity_ok:
        return "IDENTITY_OR_PATH_MAPPING_FAILURE"
    if not same_vector_model:
        return "QUERY_INDEX_REPRESENTATION_MISMATCH"
    if not semantic_hit:
        return "INDEXED_BUT_SEMANTIC_RANKING_MISS"
    return "RETRIEVAL_PASS"
