"""Prioritize first-pass full-source reading of already-downloaded Incoming PDFs.

This lane never discovers or downloads papers and never calls a candidate
Formal merely because its PDF was parsed or a bounded Evidence Pack exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import reading_promotion_lane as lane

INCOMING_ROOT = ROOT / "paper/incoming"
QUEUE_ROOT = lane.OUTPUT / "new_unread_reading_lane"
PREPARE = Path("C:/Users/ctw/.codex/skills/nature-paper-card/scripts/prepare_paper.py")


def source_review_complete(candidate_dir: Path, sha: str, pages: int) -> bool:
    """Accept only a recorded full-PDF scientific review plus card/metadata gates."""
    if not sha or pages <= 0:
        return False
    deep = lane.read_json(candidate_dir / "deep_read_report.json")
    bibliography = lane.read_json(candidate_dir / "bibliographic_verification.json")
    reading_identity = lane.read_json(candidate_dir / "reading_identity_verification.json")
    audit = lane.read_json(candidate_dir / "paper-card-audit.json")
    if not audit:
        audit = lane.read_json(candidate_dir / "audit-report.json")
    strict_bibliography = (bibliography.get("status") == "VERIFIED_BIBLIOGRAPHY_ONLY"
                           and bibliography.get("pdf_sha256") == sha
                           and not bibliography.get("critical_conflicts"))
    provisional_identity = (reading_identity.get("status") == "READING_IDENTITY_CONFIRMED_METADATA_PENDING"
                            and reading_identity.get("pdf_sha256") == sha
                            and float(reading_identity.get("pdf_title_word_coverage") or
                                      reading_identity.get("pdf_front_title_word_coverage") or 0) >= 0.85
                            and not reading_identity.get("hard_conflicts")
                            and ("pdf_title_word_coverage" not in reading_identity
                                 or reading_identity.get("pdf_front_expected_doi_present") is True
                                 or reading_identity.get("bilingual_title_verified") is True
                                 or reading_identity.get("publisher_identity_verified") is True)
                            and reading_identity.get("metadata_reconciliation_required") is True)
    if (deep.get("deep_read_complete") is not True
            or int(deep.get("page_record_count") or 0) != pages
            or not (strict_bibliography or provisional_identity)
            or not (candidate_dir / "paper-card.md").is_file()
            or (audit.get("summary") or {}).get("status") != "pass"):
        return False
    for name in ("full_source_review.json", "paper_card_fulltext_review.json"):
        review = lane.read_json(candidate_dir / name)
        if (review.get("status") in {"FULL_SOURCE_REVIEW_COMPLETE", "FULL_TEXT_REVIEWED",
                                      "FULL_SOURCE_REVIEWED"}
                and review.get("source_sha256") == sha
                and int(review.get("pages_read") or 0) == pages
                and review.get("reviewed_page_numbers") == list(range(1, pages + 1))
                and review.get("reviewed_at")
                and review.get("scientific_review_complete") is True
                and (strict_bibliography or review.get("basic_metadata_verification")
                     == "READING_IDENTITY_CONFIRMED_METADATA_PENDING")
                and review.get("paper_card_audit_status") == "PASS"
                and set(review.get("reviewed_components") or []) >= {
                    "abstract", "introduction", "methods", "results", "discussion",
                    "conclusion", "tables", "figures", "page_anchors"}):
            return True
    return False


def physical_inventory(unified: list[dict]) -> dict:
    registered = {str(Path(str(row["local_path"])).resolve()).casefold()
                  for row in unified if row.get("local_path")}
    physical = [path for path in INCOMING_ROOT.rglob("*.pdf")
                if "isolated_evidence_workspace" not in path.parts]
    unregistered = [path for path in physical if str(path.resolve()).casefold() not in registered]
    return {
        "physical_pdf_count_excluding_isolated_workspace_copies": len(physical),
        "manifested_pdf_files_present": sum(
            Path(str(row.get("local_path") or "")).is_file() for row in unified
            if row.get("local_path")
        ),
        "unregistered_pdf_count": len(unregistered),
        "unregistered_paths": [str(path.resolve()) for path in unregistered],
    }


def readability_score(bundle: dict, pages: int, doi: str) -> int:
    """Order new PDFs by cheap extraction quality, never by scientific acceptance."""
    page_rows = bundle.get("pages") or []
    if len(page_rows) != pages or pages <= 0:
        return 0
    lengths = [len(str(page.get("text") or "").strip()) for page in page_rows]
    return (3 * sum(length >= 500 for length in lengths)
            + sum(length >= 1500 for length in lengths)
            + (5 if doi else 0)
            + (5 if min(lengths) >= 200 else 0))


def snapshot() -> tuple[dict, list[dict]]:
    unified = lane.read_jsonl(lane.UNIFIED_INCOMING)
    inventory = physical_inventory(unified)
    existing = [row for row in unified if row.get("local_path")
                and Path(str(row["local_path"])).is_file()]
    legacy = {str(row.get("candidate_id") or ""): row
              for row in lane.read_json(lane.MANIFEST).get("results") or []}
    routes = {str(row.get("candidate_id") or ""): row
              for row in lane.read_jsonl(lane.OUTPUT / "existing_incoming_review_routes.jsonl")}
    inspected = lane.snapshot()  # disk/SHA and Active DOI/SHA checks
    queue: list[dict] = []
    already_read = 0
    partial_old = 0
    formal_present = 0
    rejected_manual_rescue = 0
    evidence_repairs: list[dict] = []
    promotion_ready: list[dict] = []
    source_repairs: list[dict] = []
    for row in inspected:
        if row["active_duplicate"]:
            if row["stages"]["legal_valid_incoming"]:
                formal_present += 1
            continue
        if not row["stages"]["legal_valid_incoming"]:
            continue
        candidate_id = row["candidate_id"]
        original = legacy.get(candidate_id) or {}
        candidate_dir = lane.INCOMING / candidate_id
        pages = int((original.get("integrity") or {}).get("page_count") or 0)
        sha = str(row.get("sha256") or "").lower()
        disposition = lane.read_json(candidate_dir / "manual_rescue_disposition.json")
        if (disposition.get("status") == "REJECTED"
                and disposition.get("candidate_id") == candidate_id
                and disposition.get("source_sha256") == sha
                and int(disposition.get("pdf_page_count") or 0) == pages
                and disposition.get("verified_from_pdf") is True
                and disposition.get("formal_eligible") is False
                and disposition.get("pdf_evidence")):
            rejected_manual_rescue += 1
            continue
        complete = source_review_complete(candidate_dir, sha, pages)
        if complete:
            already_read += 1
            review = lane.read_json(candidate_dir / "full_source_review.json")
            if review.get("formal_preflight") == "PASS" and review.get("formal_eligible") is True:
                promotion_ready.append({
                    "candidate_id": candidate_id, "title": row["title"],
                    "source_sha256": sha, "status": "FORMAL_PROMOTION_READY",
                    "reader_owner": row["reader_owner"],
                })
            else:
                evidence_repairs.append({
                    "candidate_id": candidate_id, "title": row["title"],
                    "status": "EVIDENCE_REPAIR_REQUIRED",
                    "reason": review.get("repair_reason") or "FORMAL_PREFLIGHT_PENDING",
                    "source_sha256": sha,
                    "formal_eligible": False,
                })
            continue
        card_exists = (candidate_dir / "paper-card.md").is_file()
        in_new_lane = (candidate_dir / "new_unread_source_index.json").is_file()
        prior_repair = not in_new_lane and (card_exists or row["next_action"] in {
            "HUMAN_EXTRACTION_OR_EVIDENCE_REVIEW", "PAPER_CARD_FULLTEXT_REVIEW",
            "METADATA_VERIFICATION", "FORMAL_CURATION_FAILED_REVIEW",
            "HUMAN_SCIENTIFIC_REVIEW_REQUIRED", "READING_LANE_FAILURE_REVIEW",
        })
        if prior_repair:
            partial_old += 1
        route = (routes.get(candidate_id) or {}).get("route") or "UNROUTED"
        source_index = lane.read_json(candidate_dir / "new_unread_source_index.json")
        new_source_repair = source_index.get("review_status") == "NEW_REPAIR_QUEUE"
        if new_source_repair:
            source_repairs.append({
                "candidate_id": candidate_id, "title": row["title"],
                "priority": "P2_NEW_REPAIR",
                "reason": source_index.get("reason") or "SOURCE_PREPARATION_FAILED",
                "source_sha256": sha, "formal_eligible": False,
            })
        priority = ("P2_NEW_REPAIR" if new_source_repair else
                    "P3_OLD_PARTIAL_REPAIR" if prior_repair else
                    "P1_NEW_FIRST_PASS" if route == "FULL_SOURCE_FAST_PATH" else
                    "P2_NEW_SOURCE_OR_SCOPE_REVIEW")
        bundle = lane.read_json(candidate_dir / "source_bundle.json")
        cache_valid = (bundle.get("source_sha256") == sha
                       and int(bundle.get("page_count") or 0) == pages
                       and [item.get("pdf_page") for item in bundle.get("pages") or []]
                       == list(range(1, pages + 1))
                       and (bundle.get("validation") or {}).get("status") in
                       {"valid", "valid_with_warnings"})
        queue.append({
            "candidate_id": candidate_id, "title": row["title"], "doi": row["doi"],
            "local_pdf_path": row["file_path"], "source_sha256": sha,
            "pdf_page_count": pages, "route": route, "priority": priority,
            "reader_owner": row["reader_owner"], "old_next_action": row["next_action"],
            "deep_read_record_complete": row["stages"]["deep_read_complete"],
            "full_source_review_complete": False, "cached_full_pdf_parse_valid": cache_valid,
            "paper_card_exists": card_exists, "formal_eligible": False,
            "readability_score": readability_score(bundle, pages, row.get("doi") or ""),
        })
    ordering = {"P1_NEW_FIRST_PASS": 0, "P2_NEW_REPAIR": 1,
                "P2_NEW_SOURCE_OR_SCOPE_REVIEW": 2, "P3_OLD_PARTIAL_REPAIR": 3}
    queue.sort(key=lambda item: (ordering[item["priority"]],
                                 item["route"] != "FULL_SOURCE_FAST_PATH",
                                 -item["readability_score"], item["candidate_id"]))
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "TOTAL_INCOMING_EXISTING": inventory["physical_pdf_count_excluding_isolated_workspace_copies"],
        "MANIFESTED_EXISTING": inventory["manifested_pdf_files_present"],
        "UNREGISTERED_PDF_REVIEW": inventory["unregistered_pdf_count"],
        "UNREAD_FULL_SOURCE": len(queue),  # includes the old partial subset
        "ALREADY_FULL_READ": already_read,
        "PARTIAL_OLD_REPAIR": partial_old,
        "NEW_REPAIR_QUEUE": len(source_repairs) + len(evidence_repairs),
        "EVIDENCE_REPAIR_QUEUE": len(evidence_repairs),
        "FORMAL_PROMOTION_READY": len(promotion_ready),
        "REJECTED_BY_LIGHT_SCOPE": sum(row.get("download_status") ==
                                        "MATERIAL_OR_SCIENTIFIC_SCOPE_REJECTED" for row in existing),
        "REJECTED_BY_MANUAL_RESCUE": rejected_manual_rescue,
        "INVALID_FULLTEXT": sum(row.get("download_status") ==
                                "FULLTEXT_VALIDATION_FAILED" for row in existing),
        "FORMAL_DUPLICATE_IN_INCOMING": formal_present,
        "ACTIVE_FORMAL": len(lane.read_jsonl(lane.ACTIVE)),
        "priority_counts": dict(Counter(item["priority"] for item in queue)),
        "formal_promoted": 0,
        "acquisition_started": False,
    }
    QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
    (QUEUE_ROOT / "unread_full_source_queue.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in queue), encoding="utf-8")
    (QUEUE_ROOT / "new_repair_queue.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in source_repairs + evidence_repairs),
        encoding="utf-8")
    (QUEUE_ROOT / "evidence_repair_queue.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in evidence_repairs),
        encoding="utf-8")
    (QUEUE_ROOT / "formal_promotion_ready.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in promotion_ready),
        encoding="utf-8")
    (QUEUE_ROOT / "physical_inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (QUEUE_ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary, queue


def prepare_batch(queue: list[dict], batch_size: int) -> dict:
    """Cache all PDF pages for a new-first-pass batch; do not sign off reading."""
    if not PREPARE.is_file():
        raise FileNotFoundError(f"Bundled Paper Card preparer missing: {PREPARE}")
    selected = [item for item in queue if item["priority"] == "P1_NEW_FIRST_PASS"][:batch_size]
    results = []
    for item in selected:
        base = lane.INCOMING / item["candidate_id"]
        bundle_path = base / "source_bundle.json"
        if not item["cached_full_pdf_parse_valid"]:
            completed = subprocess.run(
                [sys.executable, str(PREPARE), item["local_pdf_path"], "--output", str(bundle_path)],
                cwd=ROOT, capture_output=True, text=True, timeout=900,
            )
            if completed.returncode:
                (base / "new_unread_source_index.json").write_text(
                    json.dumps({"candidate_id": item["candidate_id"],
                                "source_sha256": item["source_sha256"],
                                "review_status": "NEW_REPAIR_QUEUE",
                                "reason": "PDF_PREPARE_FAILED", "formal_eligible": False},
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                results.append({"candidate_id": item["candidate_id"],
                                "status": "NEW_REPAIR_QUEUE", "reason": "PDF_PREPARE_FAILED",
                                "diagnostic": completed.stderr[-400:]})
                continue
        bundle = lane.read_json(bundle_path)
        pages = bundle.get("pages") or []
        complete_cache = (
            bundle.get("source_sha256") == item["source_sha256"]
            and len(pages) == item["pdf_page_count"]
            and [page.get("pdf_page") for page in pages] ==
            list(range(1, item["pdf_page_count"] + 1))
            and (bundle.get("validation") or {}).get("status") in {"valid", "valid_with_warnings"}
        )
        if not complete_cache:
            (base / "new_unread_source_index.json").write_text(
                json.dumps({"candidate_id": item["candidate_id"],
                            "source_sha256": item["source_sha256"],
                            "review_status": "NEW_REPAIR_QUEUE",
                            "reason": "FULL_PAGE_CACHE_INVALID", "formal_eligible": False},
                           ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            results.append({"candidate_id": item["candidate_id"],
                            "status": "NEW_REPAIR_QUEUE", "reason": "FULL_PAGE_CACHE_INVALID"})
            continue
        # The complete original page text stays in source_bundle.json.  This
        # is an index of pages to review, not a substitute for reading them.
        index = {
            "candidate_id": item["candidate_id"], "source_sha256": item["source_sha256"],
            "pdf_page_count": len(pages),
            "pages": [{"pdf_page": page["pdf_page"],
                       "character_count": len(str(page.get("text") or "")),
                       "page_text_sha256": hashlib.sha256(
                           str(page.get("text") or "").encode("utf-8")).hexdigest(),
                       "methods_signal": bool(re.search(r"methods?|experimental|材料|実験方法", str(page.get("text") or ""), re.I)),
                       "results_signal": bool(re.search(r"results?|discussion|conclusion|結果|考察|結論", str(page.get("text") or ""), re.I))}
                      for page in pages],
            "review_status": "FULL_PDF_PARSED_AWAITING_SCIENTIFIC_FULL_SOURCE_REVIEW",
            "full_source_review_complete": False, "formal_eligible": False,
        }
        (base / "new_unread_source_index.json").write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        results.append({"candidate_id": item["candidate_id"],
                        "status": "FULL_PDF_PARSED_AWAITING_SCIENTIFIC_FULL_SOURCE_REVIEW",
                        "pages": len(pages)})
    report = {"generated_at": datetime.now(timezone.utc).isoformat(),
              "selected": len(selected), "statuses": dict(Counter(row["status"] for row in results)),
              "results": results, "full_source_reviews_completed": 0,
              "formal_promoted": 0}
    (QUEUE_ROOT / "first_pass_batch_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("snapshot", "prepare-batch"))
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()
    if not 20 <= args.batch_size <= 50:
        parser.error("batch-size must be 20..50")
    summary, queue = snapshot()
    if args.command == "snapshot":
        print(json.dumps(summary, ensure_ascii=False))
    else:
        report = prepare_batch(queue, args.batch_size)
        print(json.dumps({"summary": summary, "batch": {key: value for key, value in report.items()
                                                      if key != "results"}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
