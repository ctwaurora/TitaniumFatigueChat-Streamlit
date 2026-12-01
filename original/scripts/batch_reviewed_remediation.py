"""Cached-source remediation of the frozen reviewed cohort; no PDF parsing/model calls.

Never equate schema migration with scientific approval. Preserve original cards,
review histories and pre-repair records. Semantic conflicts stay fail-closed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from filelock import FileLock
from scripts import reading_promotion_lane as lane
from scripts import reviewed_paper_promotion_lane as gate
from scripts import repair_reviewed_evidence_provenance as repair
from scripts.stage3c_recovery import atomic_write

OUT = ROOT / "outputs/BATCH_FORMAL_GATE_REMEDIATION_273"


def card_proof(card: str, audit: dict, review: dict, digest: str, pages: int) -> dict:
    headings = re.findall(r"^##\s+(\d{1,2})\b", card, re.M)
    complete_sections = {int(x) for x in headings} >= set(range(1, 17))
    passed = (complete_sections and audit.get("summary", {}).get("status") == "pass"
              and audit.get("summary", {}).get("errors") == 0
              and review.get("scientific_review_complete") is True
              and review.get("source_sha256") == digest
              and review.get("reviewed_page_numbers") == list(range(1, pages + 1)))
    return {"status": "STRUCTURAL_CARD_PROOF_SYNCED" if passed else "CARD_PROOF_INCOMPLETE",
            "structural_complete": passed, "sections": sorted({int(x) for x in headings}),
            "source_sha256": digest, "paper_card_sha256": hashlib.sha256(card.encode()).hexdigest(),
            "scientific_approval_inferred": False,
            "limitations_preserved": True,
            "basis": "EXISTING_16_SECTIONS_AUDIT_AND_FULL_SOURCE_REVIEW",
            "not_reported_is_not_a_failure": True}


def classify(result: dict, missing_evidence: bool) -> str:
    reasons = set(result.get("reasons") or [])
    if missing_evidence or reasons & {"PDF_SHA_MATCH", "PDF_HEADER", "SCIENTIFIC_SCOPE",
                                    "SCIENTIFIC_CONFLICTS_RESOLVED", "FULL_SOURCE_REVIEW_GATE_FAILED"}:
        return "BLOCKED"
    if "EVIDENCE_SOURCE_ALIGNMENT" in reasons:
        return "EVIDENCE_ALIGNMENT_REPAIR"
    if "CONDITION_EVIDENCE_LINKS" in reasons:
        return "CONDITION_EVIDENCE_REPAIR"
    if "PAGE_RECORDS_COMPLETE" in reasons:
        return "PROVENANCE_REPAIR"
    if "BIBLIOGRAPHY_VERIFIED" in reasons:
        return "METADATA_REPAIR_ONLY"
    if reasons - {"CARD_COMPLETE"}:
        return "TARGETED_SOURCE_VERIFICATION"
    return "PROOF_SYNC_ONLY"


def save(path: Path, data: dict, candidate: str) -> None:
    content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return
    backup = OUT / "backups" / candidate / path.name
    if path.is_file() and not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
    atomic_write(path, data)


def one(row: dict, apply: bool) -> dict:
    cid = row["candidate_id"]
    directory = lane.INCOMING / cid
    before = gate.audit(row)
    deep_path = directory / "deep_read_report.json"
    deep = lane.read_json(deep_path)
    review = lane.read_json(directory / "full_source_review.json")
    card_path = directory / "paper-card.md"
    card = card_path.read_text(encoding="utf-8")
    audit = lane.read_json(directory / "paper-card-audit.json") or lane.read_json(directory / "audit-report.json")
    digest = row["sha256"]
    pages = int(row["integrity"]["page_count"])
    proof = card_proof(card, audit, review, digest, pages)
    category = classify(before, before.get("evidence_count", 0) == 0)
    changed = []
    if apply and before.get("checks", {}).get("pdf_sha_match") and proof["structural_complete"]:
        save(directory / "paper_card_compatibility_proof.json", proof, cid)
        if deep.get("paper_card_complete") is not True:
            deep["paper_card_complete"] = True
            deep["paper_card_proof_path"] = str(directory / "paper_card_compatibility_proof.json")
            save(deep_path, deep, cid)
            changed.append("PAPER_CARD_STATUS_SYNC")
        save(directory / "paper_card_fulltext_review.json", {
            "candidate_id": cid, "status": "FULL_TEXT_REVIEWED", "reviewer": review.get("reviewer", "AI"),
            "reviewed_at": review.get("reviewed_at"), "source_sha256": digest,
            "pdf_page_count": pages, "pages_read": pages,
            "source_review_path": str(directory / "full_source_review.json"),
            "proof_sync_only": True, "new_review_performed": False,
        }, cid)
    repaired = repair.audit_and_repair(row, apply=apply)
    # The existing repair retains a byte-for-byte backup and quarantines unsupported
    # quotes instead of manufacturing replacements. It never grants semantic PASS.
    after = gate.audit(row)
    metadata = None
    if apply and after["status"] == "SOURCE_ALIGNED_PREFLIGHT":
        metadata = gate.prepare_metadata_and_card_review(row, after)
    evidence_path = directory / "isolated_evidence_workspace/data/evidence/trusted_evidence.csv"
    import csv
    evidence = []
    if evidence_path.is_file():
        with evidence_path.open(encoding="utf-8-sig", newline="") as stream:
            evidence = list(csv.DictReader(stream))
    page_path = directory / "isolated_evidence_workspace/data/deep_read" / str(deep.get("paper_id")) / "page_records.jsonl"
    page_rows = lane.read_jsonl(page_path)
    by_page = {int(r.get("page_number") or 0): r for r in page_rows}
    anchors = []
    for ev in evidence:
        page = int(ev.get("page_number") or 0)
        source = by_page.get(page, {})
        quote = str(ev.get("original_text") or "")
        exact = len(repair.norm(quote)) >= 15 and repair.norm(quote) in repair.norm(source.get("raw_text"))
        anchors.append({"evidence_id": ev.get("evidence_id"), "document_id": deep.get("paper_id"),
                        "pdf_sha256": digest, "page": page, "section": source.get("section_title"),
                        "source_text_hash": hashlib.sha256(str(source.get("raw_text") or "").encode()).hexdigest(),
                        "quote_hash": hashlib.sha256(quote.encode()).hexdigest(), "exact_quote_match": exact,
                        "semantic_condition_verified": False})
    if apply:
        save(directory / "cached_provenance_remediation.json", {"anchors": anchors,
              "pdf_sha256": digest, "all_exact": bool(anchors) and all(a["exact_quote_match"] for a in anchors),
              "semantic_approval_inferred": False}, cid)
    return {"candidate_id": cid, "document_id": deep.get("paper_id"), "primary_class": category,
            "before": before, "after": after, "proof": proof, "changes": changed,
            "repair": repaired, "metadata": metadata,
            "model_required": after["status"] == "SOURCE_ALIGNED_PREFLIGHT"
                and lane.read_json(directory / "evidence_alignment_review.json").get("status") != "EVIDENCE_CONDITION_PROVENANCE_VERIFIED",
            "formal_promoted": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "remediation.lock"), timeout=0):
        rows = [r for r in lane.read_json(lane.MANIFEST)["results"]
                if lane.read_json(lane.INCOMING / r["candidate_id"] / "full_source_review.json").get("status") in {"FULL_SOURCE_REVIEWED", "FULL_SOURCE_REVIEW_COMPLETE"}]
        if len(rows) != 273:
            raise RuntimeError(f"FROZEN_COHORT_CHANGED:{len(rows)}")
        # Cache the immutable baseline exactly once; no repeated review/model work.
        frozen = OUT / "frozen_cohort.json"
        if not frozen.exists():
            atomic_write(frozen, rows)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda row: one(row, args.apply), rows))
        atomic_write(OUT / "results.json", results)
        summary = {"at": datetime.now(timezone.utc).isoformat(), "cohort": len(results),
                   "classification": dict(Counter(r["primary_class"] for r in results)),
                   "structural_proof_synced": sum(r["proof"]["structural_complete"] for r in results),
                   "source_aligned_after": sum(r["after"]["status"] == "SOURCE_ALIGNED_PREFLIGHT" for r in results),
                   "metadata_results": dict(Counter((r["metadata"] or {}).get("status", "NOT_ATTEMPTED") for r in results)),
                   "targeted_semantic_verification_required": sum(r["model_required"] for r in results),
                   "elapsed_seconds": time.monotonic() - started, "model_calls": 0,
                   "whole_paper_rereads": 0, "active_mutated": False}
        atomic_write(OUT / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
