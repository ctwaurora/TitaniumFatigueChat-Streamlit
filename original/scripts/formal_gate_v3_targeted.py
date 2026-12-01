"""Bounded, resumable targeted verification of the first 50 V2 leftovers.

Only SHA-bound cached page excerpts are sent to DeepSeek. Prior model decisions
are preserved; a new decision considers a newly curated subset, never the same
unfiltered question. No PDF parser, download, or full-source reread is used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import formal_mapping_v2 as mapping
from scripts import reading_promotion_lane as lane
from scripts import reviewed_paper_promotion_lane as gate
from scripts.run_full_source_reader import parse_json_answer
from src.deepseek_client import DeepSeekClient, DeepSeekRequestError

V2 = ROOT / "outputs/FORMAL_GATE_REMEDIATION_V2"
OUT = ROOT / "outputs/FORMAL_GATE_REMEDIATION_V3_FIRST_50"
SELECTED = OUT / "selected_50.json"
BASELINE = 396
MAX_PAGES = 8
MAX_RECORDS = 14
MAX_INPUT_CHARS = 24000
FATIGUE = re.compile(r"fatigue|crack|life|strength|疲劳|疲労|裂纹|き裂", re.I)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(6):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                import time
                time.sleep(0.05 * 2**attempt)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def registry_ids() -> set[str]:
    rows = lane.read_jsonl(ROOT / "data/system/active_formal_registry.jsonl")
    if len(rows) != BASELINE:
        raise RuntimeError(f"FORMAL_BASELINE_CHANGED:{len(rows)}")
    return {str(r["document_id"]) for r in rows}


def choose() -> list[dict]:
    if SELECTED.is_file():
        selected = read(SELECTED)
        if len(selected) != 50 or len({r["candidate_id"] for r in selected}) != 50:
            raise RuntimeError("FROZEN_50_INVALID")
        return selected
    active = registry_ids()
    queue = read(V2 / "targeted_verification_queue.json")
    frozen = {r["candidate_id"]: r for r in read(ROOT / "outputs/BATCH_FORMAL_GATE_REMEDIATION_273/frozen_cohort.json")}
    ranked = []
    for item in queue:
        if item["status"] != "TARGETED_VERIFICATION_CANDIDATE":
            continue
        cid = item["candidate_id"]
        row = frozen[cid]
        if item["paper_id"] in active:
            continue
        directory = lane.INCOMING / cid
        prior = read(directory / "targeted_formal_remediation.json")
        decision = prior.get("decision") or {}
        blockers = list(dict.fromkeys(item["current_gate_reasons"] + item["mapping_failures"] + item["curation_failures"]))
        critical = bool(item["remaining_global_issues"]) or any(
            b in {"SCIENTIFIC_SCOPE", "SCIENTIFIC_CONFLICTS_RESOLVED"} for b in blockers)
        deep = read(directory / "deep_read_report.json")
        pid = deep.get("paper_id") or item["paper_id"]
        evidence_path = directory / "isolated_evidence_workspace/data/evidence/trusted_evidence.csv"
        _, evidence = mapping.table(evidence_path)
        conditions = lane.read_jsonl(directory / "isolated_evidence_workspace/data/evidence/condition_evidence_records.jsonl")
        page_file = directory / "isolated_evidence_workspace/data/deep_read" / pid / "page_records.jsonl"
        provenance = page_file.is_file() and bool(read(directory / "full_source_review.json").get("reviewed_page_numbers"))
        sort_key = (
            len(blockers) + (10 if critical else 0),
            not bool(evidence), not bool(conditions), not provenance,
            decision.get("resolved") is False,
            cid,
        )
        ranked.append((sort_key, {
            "candidate_id": cid, "document_id": pid, "blocking_gates": blockers,
            "blocker_count": len(blockers), "existing_evidence": len(evidence),
            "existing_condition_evidence": len(conditions), "page_provenance_available": provenance,
            "previous_semantic_status": prior.get("status") or "NOT_CALLED",
            "previous_resolved": decision.get("resolved"), "critical_conflict": critical,
            "source_sha256": row["sha256"], "rank_reason": "FEWEST_BLOCKERS_WITH_EXISTING_EVIDENCE_CONDITION_AND_PROVENANCE",
        }))
    selected = [value for _, value in sorted(ranked, key=lambda pair: pair[0])[:50]]
    if len(selected) != 50:
        raise RuntimeError(f"NOT_50_CANDIDATES:{len(selected)}")
    write(SELECTED, selected)
    write(OUT / "ranking_summary.json", {
        "selected": 50,
        "blocker_count": dict(Counter(str(x["blocker_count"]) for x in selected)),
        "previous_semantic_status": dict(Counter(x["previous_semantic_status"] for x in selected)),
        "critical_conflict": sum(x["critical_conflict"] for x in selected),
        "created_at": now(),
    })
    return selected


def source_windows(row: dict, item: dict) -> tuple[dict | None, str | None]:
    cid = row["candidate_id"]
    directory = lane.INCOMING / cid
    audit = gate.audit(row)
    if audit["status"] != "SOURCE_ALIGNED_PREFLIGHT":
        return None, "DETERMINISTIC_PREFLIGHT:" + ",".join(audit["reasons"])
    prior = read(directory / "targeted_formal_remediation.json")
    old = prior.get("decision") or {}
    _, evidence = mapping.table(directory / "isolated_evidence_workspace/data/evidence/trusted_evidence.csv")
    conditions = lane.read_jsonl(directory / "isolated_evidence_workspace/data/evidence/condition_evidence_records.jsonl")
    if len(evidence) < 5 or len(conditions) < 5:
        return None, "INSUFFICIENT_EXISTING_EVIDENCE_OR_CONDITIONS"
    by_condition = {c["evidence_id"]: c for c in conditions}
    previously_accepted = set(mapping.curated_decision(old, evidence, conditions)["accepted"]) if old else set()
    supporting = set(old.get("supporting_evidence_ids") or [])
    rejected = set(old.get("reviewed_evidence_ids") or []) - previously_accepted if old else set()
    usable = [e for e in evidence if e["evidence_id"] not in rejected and
              len(mapping.norm(e.get("original_text"))) >= 45 and
              not re.search(r"references|bibliography|^introduction$", str(e.get("section") or ""), re.I)]
    if previously_accepted:
        usable = [e for e in usable if e["evidence_id"] in previously_accepted]
    # Prefer already-reviewed current-study result IDs; never silently restore
    # records previously rejected by the model.
    usable.sort(key=lambda e: (
        e["evidence_id"] not in supporting,
        not any(mapping.meaningful(by_condition.get(e["evidence_id"], {}).get(k)) for k in mapping.CONDITION_KEYS),
        not bool(FATIGUE.search(str(e.get("original_text") or ""))),
        -len(str(e.get("original_text") or "")),
        e["evidence_id"],
    ))
    proposed = []
    used_pages: set[int] = set()
    for e in usable:
        page = int(e.get("page_number") or 0)
        if page <= 0 or (page not in used_pages and len(used_pages) >= MAX_PAGES):
            continue
        proposed.append(e)
        used_pages.add(page)
        if len(proposed) == MAX_RECORDS:
            break
    if len(proposed) < 5:
        return None, "NO_FIVE_RELIABLE_LOCAL_RECORDS_WITHIN_PAGE_BUDGET"
    if sum(any(mapping.meaningful(by_condition.get(e["evidence_id"], {}).get(k)) for k in mapping.CONDITION_KEYS)
           for e in proposed) < 2:
        return None, "NO_TWO_EXPLICIT_CONDITION_RECORDS_IN_BOUNDED_WINDOW"
    page_path = directory / "isolated_evidence_workspace/data/deep_read" / item["document_id"] / "page_records.jsonl"
    pages = {int(p["page_number"]): str(p.get("raw_text") or "") for p in lane.read_jsonl(page_path)
             if int(p.get("page_number") or 0) in used_pages}
    records = []
    for e in proposed:
        page = int(e["page_number"])
        quote = str(e["original_text"])
        raw = pages.get(page, "")
        at = mapping.norm(raw).find(mapping.norm(quote))
        if at < 0:
            return None, f"SOURCE_QUOTE_NOT_ON_PAGE:{e['evidence_id']}"
        # Locate a character-accurate context, while the normalized membership
        # check tolerates only line-wrap whitespace and Unicode dashes.
        exact = raw.casefold().find(quote.casefold())
        context = raw[max(0, exact-180):exact+len(quote)+180] if exact >= 0 else quote
        condition = by_condition.get(e["evidence_id"], {})
        records.append({"id": e["evidence_id"], "page": page, "section": e.get("section"),
                        "claim": e.get("claim"), "quote": quote, "context": context,
                        "current_study_result_previously_supported": e["evidence_id"] in supporting,
                        "existing_condition": {k: condition.get(k) for k in mapping.CONDITION_KEYS
                                               if mapping.meaningful(condition.get(k))}})
    cached_bundles = read(directory / "cached_condition_bundles_v2.json").get("bundles") or []
    method = [b for b in cached_bundles if b.get("role") == "method" and
              b.get("pdf_sha256") == row["sha256"] and
              b.get("contiguous") is True and
              len(str(b.get("full_source_quote") or "")) >= 30]
    method.sort(key=lambda b: (int(b.get("pdf_page") or 0) not in used_pages,
                               not bool(FATIGUE.search(str(b.get("full_source_quote") or ""))),
                               int(b.get("pdf_page") or 0)))
    selected_methods = []
    for b in method:
        page = int(b["pdf_page"])
        if page not in pages:
            if len(used_pages) >= MAX_PAGES:
                continue
            # Only the selected extra method page is inspected.
            source = next((p for p in lane.read_jsonl(page_path) if int(p.get("page_number") or 0) == page), None)
            if not source:
                continue
            pages[page] = str(source.get("raw_text") or "")
            used_pages.add(page)
        quote = str(b["full_source_quote"])
        if mapping.norm(quote) not in mapping.norm(pages[page]):
            continue
        selected_methods.append({"fact_id": b["fact_id"], "page": page,
                                 "section": b.get("section"), "quote": quote[:850],
                                 "condition_fields": b.get("condition_fields") or {},
                                 "experiment_id": b.get("experiment_id") or "NOT_REPORTED"})
        if len(selected_methods) >= 5:
            break
    review = read(directory / "full_source_review.json")
    material_quote = str(old.get("primary_material_source_quote") or "")
    material_window = None
    if material_quote:
        if any(mapping.norm(material_quote) in mapping.norm(x) for x in pages.values()):
            material_window = {"quote": material_quote, "page": next(p for p, t in pages.items()
                               if mapping.norm(material_quote) in mapping.norm(t))}
        elif len(used_pages) < MAX_PAGES:
            for p in lane.read_jsonl(page_path):
                page = int(p.get("page_number") or 0)
                if mapping.norm(material_quote) in mapping.norm(p.get("raw_text") or ""):
                    material_window = {"quote": material_quote, "page": page}
                    used_pages.add(page)
                    break
        if not material_window:
            material_quote = ""
    identity_window = ""
    if 1 in used_pages:
        identity_window = pages.get(1, "")[:1200]
    elif len(used_pages) < MAX_PAGES:
        first = next((p for p in lane.read_jsonl(page_path) if int(p.get("page_number") or 0) == 1), None)
        if first:
            identity_window = str(first.get("raw_text") or "")[:1200]
            used_pages.add(1)
    payload = {
        "title": row["title"], "doi": row.get("doi"), "material_from_prior_review": review.get("material"),
        "prior_model_decision": {
            "resolved": old.get("resolved"),
            "previously_rejected_ids_not_resubmitted": sorted(rejected),
            "previously_supported_result_ids": sorted(supporting & {r["id"] for r in records}),
            "previous_material": old.get("primary_material"),
            "previous_material_source_quote": material_quote,
        },
        "method_windows": selected_methods,
        "result_windows": records,
        "material_source_window": material_window,
        "identity_window": identity_window,
    }
    if len(json.dumps(payload, ensure_ascii=False)) > MAX_INPUT_CHARS:
        return None, "BOUNDED_WINDOW_TOO_LARGE"
    return {"payload": payload, "pages_used": sorted(used_pages),
            "page_count": len(used_pages), "records": records,
            "source_hash": hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}, None


def validate_answer(answer: dict, window: dict, row: dict) -> tuple[bool, list[str]]:
    payload = window["payload"]
    ids = {r["id"] for r in window["records"]}
    accepted = set(answer.get("accepted_evidence_ids") or [])
    supporting = set(answer.get("supporting_evidence_ids") or [])
    condition_ids = set(answer.get("condition_supported_evidence_ids") or [])
    actual_source = "\n".join(str(v) for r in window["records"] for v in (r["quote"], r["context"]))
    actual_source += "\n" + "\n".join(m["quote"] for m in payload["method_windows"])
    actual_source += "\n" + str((payload.get("material_source_window") or {}).get("quote") or "")
    actual_source += "\n" + str(payload.get("identity_window") or "")
    material_quote = str(answer.get("primary_material_source_quote") or "")
    support_map = answer.get("condition_support_map") or []
    supported = set()
    malformed_map = False
    for link in support_map:
        if not isinstance(link, dict):
            malformed_map = True
            continue
        eid = str(link.get("evidence_id") or "")
        # DeepSeek sometimes emits the synonymous, explicit key below. Treat
        # this as schema normalization only; exact-source binding is unchanged.
        quote = str(link.get("condition_source_quote") or link.get("exact_condition_source_quote") or "")
        experiment = str(link.get("experiment_id") or "")
        reason = str(link.get("same_experiment_reason") or "")
        if (eid in condition_ids and len(mapping.norm(quote)) >= 20 and
            mapping.norm(quote) in mapping.norm(actual_source) and
            mapping.meaningful(experiment) and len(reason.strip()) >= 20):
            supported.add(eid)
        else:
            malformed_map = True
    checks = {
        "resolved_without_global_issue": answer.get("resolved") is True and not answer.get("unresolved_issues"),
        "all_proposed_reviewed": set(answer.get("reviewed_evidence_ids") or []) == ids,
        "five_accepted": len(accepted) >= 5 and accepted <= ids,
        "three_supported_results": len(supporting) >= 3 and supporting <= accepted,
        "two_condition_results": len(condition_ids) >= 2 and condition_ids <= supporting,
        "condition_map_bound": not malformed_map and condition_ids <= supported,
        "material_quote_bound": len(mapping.norm(material_quote)) >= 15 and
                                mapping.norm(material_quote) in mapping.norm(actual_source),
        "study_type_valid": answer.get("study_type") in {
            "ORIGINAL_EXPERIMENTAL_STUDY", "ORIGINAL_NUMERICAL_MODEL_WITH_EXTERNAL_EXPERIMENTAL_COMPARISON",
            "FOUNDATIONAL_ORIGINAL_STUDY"},
    }
    directory = lane.INCOMING / row["candidate_id"]
    _, evidence = mapping.table(directory / "isolated_evidence_workspace/data/evidence/trusted_evidence.csv")
    conditions = lane.read_jsonl(directory / "isolated_evidence_workspace/data/evidence/condition_evidence_records.jsonl")
    by_condition = {c["evidence_id"]: c for c in conditions}
    checks["existing_conditions_meaningful"] = len({eid for eid in condition_ids
        if eid in by_condition and any(mapping.meaningful(by_condition[eid].get(k)) for k in mapping.CONDITION_KEYS)}) >= 2
    checks["material_source_scientific_scope"] = (
        bool(re.search(r"(?i)\btitanium\b|\bTi[-– ]?\d|\bTiAl\b|\bTC\d|\bVT\d", str(answer.get("primary_material") or "")))
        and not bool(re.search(r"(?i)NiTi|nitinol|TiO2|titanium dioxide|\bsteel\b|\balumin(?:um|ium)\b|\bmagnesium\b", str(answer.get("primary_material") or ""))))
    return all(checks.values()), [key for key, value in checks.items() if not value]


def run_one(item: dict, row: dict) -> dict:
    cid = item["candidate_id"]
    progress_path = OUT / "per_paper" / f"{cid}.json"
    if progress_path.is_file():
        return read(progress_path)
    window, issue = source_windows(row, item)
    result = {"document_id": item["document_id"], "candidate_id": cid,
              "blocking_gate": item["blocking_gates"], "pages_used": [], "model_call_count": 0,
              "resolved_status": "UNRESOLVED", "promotion_result": "NOT_PROMOTED",
              "remaining_blocker": [issue] if issue else [], "whole_paper_reread": False,
              "at": now()}
    if issue:
        write(progress_path, result)
        return result
    result["pages_used"] = window["pages_used"]
    result["source_window_sha256"] = window["source_hash"]
    payload = window["payload"]
    prompt = (
        "Assess ONLY these previously cached page/section windows for this already-full-reviewed paper. "
        "This is a NEW narrowed subset: previously rejected records are excluded and must not be restored. "
        "Do not infer conditions not reported, do not join different materials, specimens, loading groups, "
        "experiments, or background citations. A prior model negative decision is not overridden unless "
        "the narrower surviving records independently prove current-study results and their conditions. "
        "A method condition may support a result only with an explicit same-experiment link; generic paper-level "
        "conditions or all-NOT_REPORTED do not suffice. Assess ALL provided result IDs. Reject uncertain records. "
        "Return JSON only: resolved, reviewed_evidence_ids, accepted_evidence_ids (at least five valid), "
        "supporting_evidence_ids (at least three current-study results), condition_supported_evidence_ids "
        "(at least two results with explicit same-experiment conditions), condition_support_map "
        "(list of evidence_id, exact condition_source_quote, experiment_id, same_experiment_reason), "
        "unresolved_issues, primary_material, primary_material_source_quote (exact supplied quote), "
        "primary_process (NOT_REPORTED allowed), study_type "
        "(ORIGINAL_EXPERIMENTAL_STUDY or ORIGINAL_NUMERICAL_MODEL_WITH_EXTERNAL_EXPERIMENTAL_COMPARISON "
        "or FOUNDATIONAL_ORIGINAL_STUDY). Do not report resolved=true if a critical scientific conflict remains.\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    try:
        response = DeepSeekClient().chat([
            {"role": "system", "content": "Conservative source-grounded fatigue-paper auditor. JSON only. Never fabricate verification."},
            {"role": "user", "content": prompt}], temperature=0, max_tokens=2300,
            timeout=180, max_retries=0)
        result["model_call_count"] = 1
        answer = parse_json_answer(response)
    except ValueError:
        result.update(resolved_status="MODEL_RESPONSE_INVALID_JSON", remaining_blocker=["MODEL_RESPONSE_INVALID_JSON"], model_call_count=1)
        write(progress_path, result)
        return result
    except DeepSeekRequestError as exc:
        result.update(resolved_status="MODEL_FAILURE_PAUSED", remaining_blocker=[exc.category or "MODEL_FAILURE"],
                      model_call_count=1, model_http_status=exc.status_code)
        write(progress_path, result)
        return result
    valid, failed = validate_answer(answer, window, row)
    write(OUT / "model_decisions" / f"{cid}.json", {"candidate_id": cid, "decision": answer,
          "input_fingerprint": window["source_hash"], "pages_used": window["pages_used"], "at": now()})
    result["model_decision_sha256"] = hashlib.sha256(json.dumps(answer, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    result["remaining_blocker"] = failed
    if not valid:
        result["resolved_status"] = "TARGETED_SEMANTIC_BLOCKED"
        write(progress_path, result)
        return result
    directory = lane.INCOMING / cid
    target = directory / "targeted_formal_remediation.json"
    backup = OUT / "backups" / cid / "targeted_formal_remediation.json"
    backup.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and not backup.is_file():
        shutil.copy2(target, backup)
    source = "\n".join(r["quote"] + "\n" + r["context"] for r in window["records"])
    source += "\n" + "\n".join(m["quote"] for m in payload["method_windows"])
    source += "\n" + str((payload.get("material_source_window") or {}).get("quote") or "")
    source += "\n" + str(payload.get("identity_window") or "")
    new_target = {
        "candidate_id": cid, "status": "TARGETED_SEMANTIC_PASS", "source_sha256": row["sha256"],
        "input_fingerprint": window["source_hash"], "decision": answer,
        "material_quote_bound": mapping.norm(answer["primary_material_source_quote"]) in mapping.norm(source),
        "v3_targeted_audit": True, "v3_prior_decision_backup": str(backup),
        "pages_used": window["pages_used"], "model_calls": 1, "whole_paper_reread": False,
    }
    write(target, new_target)
    mapped = mapping.process(row, apply=True)
    valid_mapping = mapping.mapping_valid(directory, row["sha256"], item["document_id"])
    result["resolved_status"] = "STRUCTURED_GATE_PASS" if valid_mapping else "STRUCTURED_MAPPING_STILL_BLOCKED"
    result["remaining_blocker"] = [] if valid_mapping else [key for key, value in mapped["mapped"]["checks"].items() if not value]
    write(progress_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "v3.lock"), timeout=0):
        selected = choose()
        if args.prepare or not args.run:
            print(json.dumps({"selected": len(selected), "ranking": read(OUT / "ranking_summary.json")}, ensure_ascii=False))
            return 0
        frozen = {r["candidate_id"]: r for r in read(ROOT / "outputs/BATCH_FORMAL_GATE_REMEDIATION_273/frozen_cohort.json")}
        results = []
        for item in selected:
            result = run_one(item, frozen[item["candidate_id"]])
            results.append(result)
            write(OUT / "progress.json", {"completed": len(results), "total": len(selected),
                  "model_calls": sum(x["model_call_count"] for x in results),
                  "structured_gate_pass": sum(x["resolved_status"] == "STRUCTURED_GATE_PASS" for x in results),
                  "last_document_id": item["document_id"], "updated_at": now()})
            if result["resolved_status"] == "MODEL_FAILURE_PAUSED":
                print(json.dumps(read(OUT / "progress.json"), ensure_ascii=False))
                return 2
        write(OUT / "targeted_results.json", results)
        print(json.dumps({"completed": len(results),
                          "statuses": dict(Counter(x["resolved_status"] for x in results)),
                          "model_calls": sum(x["model_call_count"] for x in results),
                          "unique_cached_pages_read": sum(len(x["pages_used"]) for x in results)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
