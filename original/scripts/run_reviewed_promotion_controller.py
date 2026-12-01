"""Independent continuous promotion controller for FULL_SOURCE_REVIEWED Incoming.

The unread full-source reader runs separately. This controller never discovers
or downloads PDFs and never promotes fewer than ten strictly curated papers.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import reading_promotion_lane as lane
from scripts import reviewed_paper_promotion_lane as reviewed
from src.local_state_io import atomic_write_json

OUT = reviewed.OUT
HEARTBEAT = OUT / "promotion_controller_heartbeat.json"
LOCK = OUT / "promotion_controller.lock"


def _json(path: Path) -> dict:
    return lane.read_json(path)


def _atomic_json(path: Path, payload: dict) -> None:
    atomic_write_json(path, payload, retries=8, newline=None)


def active_parity() -> dict:
    registry = lane.read_jsonl(lane.ACTIVE)
    pdfs = list((ROOT / "paper/pdfs").glob("*.pdf"))
    rag = _json(ROOT / "data/rag/manifest.json")
    ids = {str(item.get("document_id") or "") for item in registry}
    rag_ids = set(rag.get("paper_ids") or [])
    if not (len(registry) == len(pdfs) == len(rag_ids) and ids == rag_ids):
        raise RuntimeError("ACTIVE_FORMAL_PDF_RAG_PARITY_FAILED")
    return {"formal_pdfs": len(pdfs), "formal_registry": len(registry),
            "rag_documents": len(rag_ids)}


def cycle(*, batch_size: int, attempted: set[str], last_promotion_signature: str) -> tuple[dict, str]:
    counts_before = active_parity()
    manifest = _json(lane.MANIFEST)
    source_aligned = []
    for row in manifest.get("results") or []:
        directory = lane.INCOMING / str(row.get("candidate_id") or "")
        review = _json(directory / "full_source_review.json")
        if review.get("status") != "FULL_SOURCE_REVIEWED":
            continue
        if (directory / "metadata_verification.json").is_file() or row["candidate_id"] in attempted:
            continue
        result = reviewed.audit(row)
        if result.get("status") == "SOURCE_ALIGNED_PREFLIGHT":
            source_aligned.append((row, result))
    structured = []
    for row, audit_result in source_aligned[:batch_size]:
        item = reviewed.prepare_metadata_and_card_review(row, audit_result)
        structured.append(item)
        if item.get("status") != "METADATA_AND_CARD_REVIEW_STRUCTURED":
            attempted.add(str(row["candidate_id"]))
    staged = []
    for row in manifest.get("results") or []:
        if len(staged) >= batch_size:
            break
        directory = lane.INCOMING / str(row.get("candidate_id") or "")
        alignment = _json(directory / "evidence_alignment_review.json")
        if alignment.get("status") != "EVIDENCE_CONDITION_PROVENANCE_VERIFIED":
            continue
        if not (directory / "metadata_verification.json").is_file():
            continue
        existing = _json(directory / "staged_rag_report.json")
        if existing.get("status") == "STAGED_RAG_RETRIEVAL_VERIFIED":
            continue
        command = [sys.executable, str(ROOT / "scripts/stage_incoming_rag.py"),
                   "--candidate-id", str(row["candidate_id"])]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                timeout=1800)
        staged.append({"candidate_id": row["candidate_id"],
                       "status": "STAGED_RAG_VERIFIED" if result.returncode == 0 else "STAGED_RAG_FAILED",
                       "detail": result.stderr[-300:] if result.returncode else ""})
    rows = lane.snapshot()
    ready = [row for row in rows if row.get("next_action") == "FORMAL_CURATION_PREFLIGHT"]
    promotion = []
    signature = "|".join(sorted(str(item["candidate_id"]) + ":" + str(
        _json(lane.INCOMING / str(item["candidate_id"]) / "evidence_alignment_review.json").get("audited_at") or "")
        for item in ready[:batch_size]))
    if len(ready) >= 10 and signature != last_promotion_signature:
        # Recheck immediately before the only Active-mutating operation.
        active_parity()
        promotion = lane.promote_ready(rows, output_dir=lane.OUTPUT,
                                       apply=True, batch_size=batch_size)
        last_promotion_signature = signature
    counts_after = active_parity()
    snapshot = _json(lane.OUTPUT / "new_unread_reading_lane/summary.json")
    status = {"at": datetime.now(timezone.utc).isoformat(),
              "full_source_reviewed_snapshot": snapshot.get("ALREADY_FULL_READ"),
              "unread_full_source_snapshot": snapshot.get("UNREAD_FULL_SOURCE"),
              "promotion_ready": len(ready),
              "structured": structured, "staged_rag": staged,
              "promotion_results": promotion,
              "before": counts_before, "after": counts_after,
              "acquisition_started": False}
    _atomic_json(HEARTBEAT, status)
    return status, last_promotion_signature


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    if not 20 <= args.batch_size <= 50:
        parser.error("--batch-size must be 20..50")
    OUT.mkdir(parents=True, exist_ok=True)
    attempted: set[str] = set()
    last_signature = ""
    with FileLock(str(LOCK), timeout=0):
        while True:
            try:
                status, last_signature = cycle(batch_size=args.batch_size,
                                               attempted=attempted,
                                               last_promotion_signature=last_signature)
            except Exception as exc:
                status = {"at": datetime.now(timezone.utc).isoformat(),
                          "status": "PROMOTION_CONTROLLER_ERROR_NO_ACTIVE_MUTATION_CLAIM",
                          "error": f"{type(exc).__name__}:{str(exc)[:500]}"}
                _atomic_json(HEARTBEAT, status)
            if not args.continuous:
                print(json.dumps(status, ensure_ascii=False))
                return 0 if not status.get("error") else 2
            time.sleep(120)


if __name__ == "__main__":
    raise SystemExit(main())
