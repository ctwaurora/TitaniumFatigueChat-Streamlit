"""Conservatively repair source-page and obvious variable-attribution errors.

Only FULL_SOURCE_REVIEWED Incoming candidates are eligible. Every mutation is
backed up; no Evidence claim or experimental condition is invented. This pass
does not resolve higher-level scientific conflicts and never promotes Formal.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import new_unread_reading_lane as unread
from scripts import reading_promotion_lane as lane

OUT = lane.OUTPUT / "reviewed_paper_promotion_lane"


def norm(value: object) -> str:
    return re.sub(r"\s+", "", str(value or "")).casefold()


def read_mapping(value: str) -> dict:
    for parse in (json.loads, ast.literal_eval):
        try:
            data = parse(value)
        except (ValueError, SyntaxError, TypeError):
            continue
        if isinstance(data, dict):
            return data
    return {}


def atomic_text(path: Path, value: str) -> None:
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def audit_and_repair(row: dict, *, apply: bool) -> dict:
    candidate_id = str(row.get("candidate_id") or "")
    directory = lane.INCOMING / candidate_id
    digest = str(row.get("sha256") or "").lower()
    page_count = int((row.get("integrity") or {}).get("page_count") or 0)
    if not unread.source_review_complete(directory, digest, page_count):
        return {"candidate_id": candidate_id, "status": "NOT_FULL_SOURCE_REVIEWED"}
    deep_path = directory / "deep_read_report.json"
    deep = lane.read_json(deep_path)
    paper_id = str(deep.get("paper_id") or "")
    workspace = directory / "isolated_evidence_workspace"
    evidence_path = workspace / "data/evidence/trusted_evidence.csv"
    condition_path = workspace / "data/evidence/condition_evidence_records.jsonl"
    page_file = workspace / "data/deep_read" / paper_id / "page_records.jsonl"
    if not all(path.is_file() for path in (evidence_path, condition_path, page_file)):
        return {"candidate_id": candidate_id, "status": "SOURCE_ARTIFACT_MISSING"}
    with evidence_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
        evidence = list(reader)
    conditions = lane.read_jsonl(condition_path)
    pages = {int(item.get("page_number") or 0): norm(item.get("raw_text"))
             for item in lane.read_jsonl(page_file)}
    if set(pages) != set(range(1, page_count + 1)):
        return {"candidate_id": candidate_id, "status": "PAGE_RECORD_INTEGRITY_ERROR"}
    actions = []
    kept: list[dict] = []
    for item in evidence:
        eid = str(item.get("evidence_id") or "")
        quote = norm(item.get("original_text"))
        try:
            old_page = int(item.get("page_number") or 0)
        except (ValueError, TypeError):
            old_page = 0
        matches = [page for page, text in pages.items() if len(quote) >= 15 and quote in text]
        if item.get("paper_id") != paper_id or not matches:
            actions.append({"evidence_id": eid, "action": "QUARANTINE_UNALIGNED_QUOTE",
                            "old_page": old_page})
            continue
        if old_page not in matches:
            if len(matches) != 1:
                actions.append({"evidence_id": eid, "action": "QUARANTINE_AMBIGUOUS_PAGE",
                                "old_page": old_page, "matching_pages": matches})
                continue
            item["page_number"] = str(matches[0])
            actions.append({"evidence_id": eid, "action": "CORRECT_PDF_PAGE",
                            "old_page": old_page, "new_page": matches[0]})
        condition = read_mapping(str(item.get("experimental_conditions") or ""))
        stress_ratio = str(condition.get("stress_ratio_R") or "")
        # In formula-heavy papers, a lower-case r is often a contact radius or
        # crack-length symbol. Never relabel it as a fatigue load ratio unless
        # the same sourced span explicitly says stress/load ratio or R=.
        if (stress_ratio and re.fullmatch(r"r\s*=\s*[-+]?\d+(?:[.,]\d+)?", stress_ratio)
                and not re.search(r"(?:stress|load)\s*ratio|\bR\s*=", str(item.get("original_text") or ""))):
            condition.pop("stress_ratio_R", None)
            item["experimental_conditions"] = json.dumps(condition, ensure_ascii=False)
            actions.append({"evidence_id": eid, "action": "REMOVE_UNSUPPORTED_STRESS_RATIO",
                            "old_value": stress_ratio})
        kept.append(item)
    by_eid = {str(item.get("evidence_id") or ""): item for item in kept}
    kept_conditions: list[dict] = []
    for item in conditions:
        eid = str(item.get("evidence_id") or "")
        if eid not in by_eid or item.get("canonical_paper_id") != paper_id:
            actions.append({"condition_evidence_id": item.get("condition_evidence_id"),
                            "action": "QUARANTINE_ORPHAN_CONDITION"})
            continue
        expected_page = str(by_eid[eid].get("page_number") or "")
        if str(item.get("page_number") or "") != expected_page:
            actions.append({"condition_evidence_id": item.get("condition_evidence_id"),
                            "action": "CORRECT_CONDITION_PAGE",
                            "old_page": item.get("page_number"), "new_page": expected_page})
            item["page_number"] = expected_page
        if any(action.get("evidence_id") == eid
               and action.get("action") == "REMOVE_UNSUPPORTED_STRESS_RATIO" for action in actions):
            item["stress_ratio_R"] = "NOT_REPORTED"
        kept_conditions.append(item)
    if len(kept_conditions) != len(kept):
        return {"candidate_id": candidate_id, "status": "CONDITION_ONE_TO_ONE_REPAIR_REQUIRED",
                "actions": actions, "active_modified": False}
    if not actions:
        return {"candidate_id": candidate_id, "status": "NO_DETERMINISTIC_REPAIR_NEEDED",
                "evidence_count": len(kept), "condition_count": len(kept_conditions),
                "active_modified": False}
    if not apply:
        return {"candidate_id": candidate_id, "status": "REPAIR_DRY_RUN",
                "actions": actions, "active_modified": False}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = directory / "evidence_repair_backups" / stamp
    backup.mkdir(parents=True, exist_ok=False)
    for path in (evidence_path, condition_path, deep_path):
        shutil.copy2(path, backup / path.name)
    import io
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(kept)
    atomic_text(evidence_path, text.getvalue())
    atomic_text(condition_path, "".join(json.dumps(item, ensure_ascii=False) + "\n"
                                        for item in kept_conditions))
    deep["evidence_count"] = len(kept)
    deep["condition_evidence_count"] = len(kept_conditions)
    if len(kept) < 5:
        deep["evidence_gate_pass"] = False
        deep["evidence_gate_reasons"] = sorted(set(
            list(deep.get("evidence_gate_reasons") or []) + ["CURATED_EVIDENCE_BELOW_MINIMUM"]
        ))
    atomic_text(deep_path, json.dumps(deep, ensure_ascii=False, indent=2) + "\n")
    report = {"candidate_id": candidate_id, "paper_id": paper_id,
              "status": "DETERMINISTIC_PROVENANCE_REPAIR_APPLIED",
              "actions": actions, "backup": str(backup.resolve()),
              "evidence_count_before": len(evidence), "evidence_count_after": len(kept),
              "condition_count_before": len(conditions),
              "condition_count_after": len(kept_conditions),
              "scientific_conflicts_resolved": False, "formal_accepted": False,
              "active_modified": False}
    atomic_text(directory / "evidence_provenance_repair.json",
                json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--offset", type=int, default=0,
                        help="Reviewed-candidate offset for checkpointed batches")
    args = parser.parse_args()
    if not 20 <= args.batch_size <= 50:
        parser.error("--batch-size must be 20..50")
    if args.offset < 0:
        parser.error("--offset must be nonnegative")
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "evidence_provenance_repair.lock"), timeout=0):
        rows = lane.read_json(lane.MANIFEST).get("results") or []
        selected = [row for row in rows if lane.read_json(
            lane.INCOMING / str(row.get("candidate_id") or "") / "full_source_review.json"
        ).get("status") == "FULL_SOURCE_REVIEWED"]
        selected.sort(key=lambda row: (
            not (lane.INCOMING / str(row.get("candidate_id")) /
                 "metadata_verification.json").is_file(),
            str(row.get("candidate_id")),
        ))
        selected = selected[args.offset:args.offset + args.batch_size]
        results = []
        for row in selected:
            try:
                results.append(audit_and_repair(row, apply=args.apply))
            except (OSError, ValueError, KeyError) as exc:
                results.append({"candidate_id": row.get("candidate_id"),
                                "status": "REPAIR_EXCEPTION_NO_FORMAL",
                                "error": f"{type(exc).__name__}:{str(exc)[:200]}"})
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        (OUT / f"evidence_provenance_repair_{stamp}.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in results),
            encoding="utf-8")
    print(json.dumps({"offset": args.offset, "processed": len(results),
                      "applied": sum(item.get("status") == "DETERMINISTIC_PROVENANCE_REPAIR_APPLIED"
                                     for item in results),
                      "active_modified": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
