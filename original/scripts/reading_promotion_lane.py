"""Private, resumable reading queue for validated Incoming main-paper PDFs.

Acquisition can keep writing its atomic manifest while this lane takes snapshots.
The lane never treats a downloaded PDF as Formal.  Its batch command performs
only isolated DeepRead/source preparation; the existing card, metadata,
Evidence, staged-RAG and Formal gates remain authoritative.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
INCOMING = ROOT / "paper/incoming/expansion_1000/oa_pilot_20260925"
MANIFEST = INCOMING / "manifest.json"
ACTIVE = ROOT / "data/system/active_formal_registry.jsonl"
OUTPUT = ROOT / "paper/incoming/expansion_1000/adaptive_controller/reading_promotion_lane"
UNIFIED_INCOMING = ROOT / "paper/incoming/incoming_fulltext_manifest.jsonl"
CARD_PREPARE = Path("C:/Users/ctw/.codex/skills/nature-paper-card/scripts/prepare_paper.py")
OWNERS = {"AI", "MANUAL_REVIEW_REQUIRED"}
SCREEN_PASS = "SCREEN_PASS_PENDING_DEEP_READ_PAPER_CARD_EVIDENCE"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def normalized_doi(value: str) -> str:
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(value or "").strip().casefold())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validated_pdf(row: dict) -> tuple[bool, str]:
    """Recheck the actual file, not only an acquisition manifest assertion."""
    if not (row.get("integrity") or {}).get("fulltext_validated"):
        return False, "NOT_VALIDATED_BY_ACQUISITION"
    path = Path(str(row.get("file_path") or ""))
    private_incoming_root = (ROOT / "paper/incoming").resolve()
    allowed_roots = {private_incoming_root, INCOMING.resolve()}
    if not path.is_file() or not any(root in path.resolve().parents for root in allowed_roots):
        return False, "INCOMING_PDF_MISSING_OR_OUTSIDE_PRIVATE_POOL"
    if path.stat().st_size < 8192:
        return False, "PDF_TOO_SMALL"
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            return False, "PDF_MAGIC_INVALID"
    if sha256(path) != str(row.get("sha256") or "").lower():
        return False, "PDF_SHA_MISMATCH"
    return True, "VALID"


def human_route(row: dict, report: dict) -> tuple[str, list[str]]:
    reasons: list[str] = []
    integrity = row.get("integrity") or {}
    if report.get("ingest_status") == "DEEP_READ_PARTIAL" or int(integrity.get("text_characters") or 0) < 3000:
        reasons.append("OCR_OR_PARTIAL_EXTRACTION")
    metadata = read_json(INCOMING / str(row["candidate_id"]) / "metadata_verification.json")
    scientific_conflict = read_json(INCOMING / str(row["candidate_id"]) / "scientific_conflict_review.json")
    if scientific_conflict.get("status") == "HUMAN_SCIENTIFIC_REVIEW_REQUIRED" and scientific_conflict.get("decision") != "RESOLVED":
        reasons.append("SCIENTIFIC_SOURCE_CONFLICT")
    if metadata.get("critical_conflicts"):
        reasons.append("METADATA_CONFLICT")
    if metadata and not metadata.get("evidence_tier"):
        reasons.append("TIER_AMBIGUITY")
    tags = " ".join(str(row.get(key) or "") for key in ("gap", "gap_tag", "topic", "coverage_gap"))
    title = str(row.get("title") or "")
    if re.search(r"Ti17|Ti60|Ti1023|Ti6242|Ti6246|TC11|dwell|TMF", f"{title} {tags}", re.I):
        reasons.append("CORE_COVERAGE_GAP")
    if re.search(r"Delta\s*Keff|closure|short.crack|facet|environment|multiaxial|mechanism", title, re.I):
        reasons.append("COMPLEX_MECHANISM")
    # Stable 5% quality sample independent of queue ordering or retry count.
    if int(hashlib.sha256(str(row["candidate_id"]).encode()).hexdigest()[:8], 16) % 20 == 0:
        reasons.append("RANDOM_QA_SAMPLE")
    # Risk flags inform automatic fallbacks; they do not assign a person or
    # preemptively block full-source reading.
    return "AI", reasons


def readiness(row: dict, active_dois: set[str], active_hashes: set[str]) -> dict:
    candidate_id = str(row.get("candidate_id") or "")
    candidate_dir = INCOMING / candidate_id
    deep = read_json(candidate_dir / "deep_read_report.json")
    card = read_json(candidate_dir / "audit-report.json") or read_json(candidate_dir / "paper-card-audit.json")
    card_review = read_json(candidate_dir / "paper_card_fulltext_review.json")
    metadata = read_json(candidate_dir / "metadata_verification.json")
    rag = read_json(candidate_dir / "staged_rag_report.json")
    formal_audit = read_json(candidate_dir / "formal_curation_audit.json")
    full_review = read_json(candidate_dir / "full_source_review.json")
    alignment_review = read_json(candidate_dir / "evidence_alignment_review.json")
    scientific_conflict = read_json(candidate_dir / "scientific_conflict_review.json")
    disposition = read_json(candidate_dir / "scientific_disposition.json")
    lane_failure = read_json(candidate_dir / "reading_lane_failure.json")
    owner, reasons = human_route(row, deep)
    valid, validity_reason = validated_pdf(row)
    active = normalized_doi(row.get("doi")) in active_dois or str(row.get("sha256") or "").lower() in active_hashes
    stages = {
        "legal_valid_incoming": valid and row.get("status") == SCREEN_PASS
            and disposition.get("status") != "QUARANTINED_SCIENTIFIC_REJECT",
        "deep_read_complete": deep.get("ingest_status") == "DEEP_READ_COMPLETE" and deep.get("deep_read_complete") is True,
        "evidence_gate_pass": deep.get("evidence_gate_pass") is True,
        "condition_evidence_complete": int(deep.get("condition_evidence_count") or 0) > 0,
        "paper_card_audit_pass": (candidate_dir / "paper-card.md").is_file() and card.get("summary", {}).get("status") == "pass" and card.get("summary", {}).get("errors") == 0,
        "paper_card_fulltext_reviewed": card_review.get("status") == "FULL_TEXT_REVIEWED"
            and bool(card_review.get("reviewed_at"))
            and card_review.get("source_sha256") == str(row.get("sha256") or "").lower()
            and card_review.get("pages_read") == int((row.get("integrity") or {}).get("page_count") or 0),
        "metadata_verified": bool(metadata.get("verified_fields")) and not metadata.get("critical_conflicts"),
        "staged_rag_verified": rag.get("status") == "STAGED_RAG_RETRIEVAL_VERIFIED",
        "full_source_review_complete": (
            full_review.get("status") == "FULL_SOURCE_REVIEWED"
            and full_review.get("scientific_review_complete") is True
            and full_review.get("source_sha256") == str(row.get("sha256") or "").lower()
            and int(full_review.get("pages_read") or 0) == int((row.get("integrity") or {}).get("page_count") or 0)
        ),
        "evidence_repair_resolved": (
            alignment_review.get("status") == "EVIDENCE_CONDITION_PROVENANCE_VERIFIED"
            and alignment_review.get("source_sha256") == str(row.get("sha256") or "").lower()
            and not alignment_review.get("unresolved_issues")
        ),
    }
    if active:
        next_action = "ALREADY_ACTIVE"
    elif not valid:
        next_action = validity_reason
    elif row.get("status") != SCREEN_PASS:
        next_action = "SCREEN_NOT_PASSED"
    elif disposition.get("status") == "QUARANTINED_SCIENTIFIC_REJECT":
        next_action = "QUARANTINED_SCIENTIFIC_REJECT"
        reasons.append(str(disposition.get("reason") or "SCIENTIFIC_SCOPE_REJECTED"))
        owner = "MANUAL_REVIEW_REQUIRED"
    elif scientific_conflict.get("decision") == "PENDING":
        next_action = "HUMAN_SCIENTIFIC_REVIEW_REQUIRED"
        reasons.append("UNRESOLVED_SCIENTIFIC_CONFLICT")
        owner = "MANUAL_REVIEW_REQUIRED"
    elif lane_failure:
        next_action = "READING_LANE_FAILURE_REVIEW"
        reasons.append(str(lane_failure.get("reason") or "READER_LANE_FAILURE"))
        owner = "MANUAL_REVIEW_REQUIRED"
    elif not deep:
        next_action = "DEEP_READ"
    elif not stages["deep_read_complete"] or not stages["evidence_gate_pass"] or not stages["condition_evidence_complete"]:
        next_action = "HUMAN_EXTRACTION_OR_EVIDENCE_REVIEW"
        if "OCR_OR_PARTIAL_EXTRACTION" not in reasons:
            reasons.append("DEEP_READ_OR_EVIDENCE_GATE_FAILED")
    elif not stages["paper_card_audit_pass"]:
        next_action = "PAPER_CARD_AND_AUDIT"
    elif not stages["paper_card_fulltext_reviewed"]:
        next_action = "PAPER_CARD_FULLTEXT_REVIEW"
        reasons.append("PAPER_CARD_PARTIAL_OR_NOT_FULLY_REVIEWED")
    elif not stages["full_source_review_complete"]:
        next_action = "FULL_SOURCE_REVIEW_REQUIRED"
    elif not stages["evidence_repair_resolved"]:
        next_action = "EVIDENCE_REPAIR_REQUIRED"
    elif not stages["metadata_verified"]:
        next_action = "METADATA_VERIFICATION"
    elif not stages["staged_rag_verified"]:
        next_action = "STAGE_AND_VERIFY_RAG"
    else:
        next_action = "FORMAL_CURATION_PREFLIGHT"
    return {
        "candidate_id": candidate_id, "title": row.get("title"), "doi": row.get("doi"),
        "file_path": row.get("file_path"), "sha256": row.get("sha256"),
        "reader_owner": owner, "human_review_reasons": reasons,
        "next_action": next_action, "stages": stages, "active_duplicate": active,
    }


def snapshot() -> list[dict]:
    manifest = read_json(MANIFEST)
    active = read_jsonl(ACTIVE)
    active_dois = {normalized_doi(row.get("doi")) for row in active if row.get("doi")}
    active_hashes = {str(row.get("sha256") or "").lower() for row in active}
    # The acquisition manifest contains same-work and same-PDF copies.  Only
    # the disk/SHA-verified, unique rows in the unified Incoming audit may
    # enter batch reading; this prevents duplicate DeepRead and promotion.
    unique_ready = {
        str(row.get("candidate_id") or "")
        for row in read_jsonl(UNIFIED_INCOMING)
        if row.get("reading_ready") is True
        and row.get("duplicate_status") == "UNIQUE"
    }
    result = []
    for row in manifest.get("results") or []:
        item = readiness(row, active_dois, active_hashes)
        if (item["candidate_id"] not in unique_ready
                and item["next_action"] not in {"ALREADY_ACTIVE", "SCREEN_NOT_PASSED",
                                                "QUARANTINED_SCIENTIFIC_REJECT"}):
            item["next_action"] = "NOT_UNIQUE_VERIFIED_INCOMING"
            item["stages"]["legal_valid_incoming"] = False
        result.append(item)
    return result


def write_snapshot(rows: list[dict], output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    queue = [row for row in rows if row["reader_owner"] == "MANUAL_REVIEW_REQUIRED" and not row["active_duplicate"]
             and row["stages"]["legal_valid_incoming"]]
    with (output_dir / "reading_queue.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    card_queue = [row for row in rows if row["next_action"] == "PAPER_CARD_AND_AUDIT"]
    with (output_dir / "ai_card_queue.jsonl").open("w", encoding="utf-8") as stream:
        for row in card_queue:
            source_bundle = INCOMING / row["candidate_id"] / "source_bundle.json"
            stream.write(json.dumps({
                "candidate_id": row["candidate_id"], "title": row["title"], "doi": row["doi"],
                "reader_owner": row["reader_owner"], "source_bundle_path": str(source_bundle.resolve()) if source_bundle.is_file() else None,
                "pdf_path": row["file_path"], "required_output": "paper-card.md + audit-report.json",
                "card_status": "NOT_COMPLETE", "formal_accepted": False,
            }, ensure_ascii=False) + "\n")
    with (output_dir / "human_reading_queue.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["candidate_id", "title", "doi", "reader_owner", "review_reason", "next_action", "local_file_path"])
        writer.writeheader()
        for row in queue:
            writer.writerow({"candidate_id": row["candidate_id"], "title": row["title"], "doi": row["doi"],
                             "reader_owner": row["reader_owner"], "review_reason": ";".join(row["human_review_reasons"]),
                             "next_action": row["next_action"], "local_file_path": row["file_path"]})
    summary = {"generated_at": datetime.now(timezone.utc).isoformat(), "active_registry_count": len(read_jsonl(ACTIVE)),
               "incoming_manifest_rows": len(rows), "valid_screened_not_active": sum(r["next_action"] not in {"ALREADY_ACTIVE", "SCREEN_NOT_PASSED"} and r["stages"]["legal_valid_incoming"] for r in rows),
               "awaiting_deep_read": sum(r["next_action"] == "DEEP_READ" for r in rows),
               "awaiting_source_grounded_paper_card": len(card_queue),
               "human_review_queue": len(queue), "formal_curate_ready": sum(r["next_action"] == "FORMAL_CURATION_PREFLIGHT" for r in rows),
               "active_modified": False}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def run_batch(rows: list[dict], *, batch_size: int, registry: Path | None,
              prepare_source: bool, excluded_ids: set[str] | None = None) -> list[dict]:
    excluded_ids = excluded_ids or set()
    selected = [row for row in rows if row["next_action"] == "DEEP_READ"
                and row["reader_owner"] != "MANUAL_REVIEW_REQUIRED"
                and row["candidate_id"] not in excluded_ids][:batch_size]
    results: list[dict] = []
    for row in selected:
        # A few pre-existing lawful PDFs live in other private Incoming
        # subdirectories.  DeepRead still writes their outputs to the isolated
        # candidate workspace; no PDF is copied or counted a second time.
        candidate_dir = INCOMING / row["candidate_id"]
        candidate_dir.mkdir(parents=True, exist_ok=True)
        source_registry = find_source_registry(row["candidate_id"], registry)
        if source_registry is None:
            failure = {"candidate_id": row["candidate_id"], "reason": "DISCOVERY_SOURCE_NOT_FOUND",
                       "at": datetime.now(timezone.utc).isoformat(), "active_modified": False}
            candidate_dir = INCOMING / row["candidate_id"]
            (candidate_dir / "reading_lane_failure.json").write_text(
                json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            results.append({"candidate_id": row["candidate_id"], "deep_read_exit_code": 2,
                            "deep_read_error": "DISCOVERY_SOURCE_NOT_FOUND"})
            continue
        command = [sys.executable, str(ROOT / "scripts/deep_read_incoming_oa.py"), "--candidate-id", row["candidate_id"]]
        command.extend(["--registry", str(source_registry)])
        try:
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=900)
            result = {"candidate_id": row["candidate_id"], "deep_read_exit_code": completed.returncode,
                      "deep_read_error": completed.stderr[-1200:] if completed.returncode else ""}
        except (subprocess.TimeoutExpired, OSError) as exc:
            result = {"candidate_id": row["candidate_id"], "deep_read_exit_code": 1,
                      "deep_read_error": f"{type(exc).__name__}:{str(exc)[:900]}"}
            candidate_dir = INCOMING / row["candidate_id"]
            (candidate_dir / "reading_lane_failure.json").write_text(
                json.dumps({"candidate_id": row["candidate_id"],
                            "reason": result["deep_read_error"],
                            "at": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            results.append(result)
            continue
        if completed.returncode != 0:
            candidate_dir = INCOMING / row["candidate_id"]
            (candidate_dir / "reading_lane_failure.json").write_text(
                json.dumps({"candidate_id": row["candidate_id"],
                            "reason": result["deep_read_error"] or "DEEP_READ_FAILED",
                            "at": datetime.now(timezone.utc).isoformat(),
                            "active_modified": False}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if completed.returncode == 0 and prepare_source and CARD_PREPARE.is_file():
            candidate_dir = INCOMING / row["candidate_id"]
            try:
                prepared = subprocess.run([sys.executable, str(CARD_PREPARE), str(row["file_path"]),
                                           "--output", str(candidate_dir / "source_bundle.json")],
                                          cwd=ROOT, capture_output=True, text=True, timeout=900)
                result["source_prepare_exit_code"] = prepared.returncode
                result["source_prepare_error"] = prepared.stderr[-1200:] if prepared.returncode else ""
            except (subprocess.TimeoutExpired, OSError) as exc:
                result["source_prepare_exit_code"] = 1
                result["source_prepare_error"] = f"{type(exc).__name__}:{str(exc)[:900]}"
        results.append(result)
    return results


def find_source_registry(candidate_id: str, preferred: Path | None) -> Path | None:
    """Resolve historical discovery provenance without inventing metadata."""
    recovered = OUTPUT / "recovered_source_registry.jsonl"
    if recovered.is_file() and any(row.get("candidate_id") == candidate_id for row in read_jsonl(recovered)):
        return recovered
    if preferred and preferred.is_file():
        try:
            if any(str(item.get("candidate_id") or "") == candidate_id for item in read_jsonl(preferred)):
                return preferred.resolve()
        except (OSError, json.JSONDecodeError):
            pass
    search_roots = [ROOT / "paper/incoming/expansion_1000", ROOT / "outputs/literature_expansion_v1_2"]
    candidates: list[Path] = []
    if not candidate_id.startswith("MS-"):
        try:
            found = subprocess.run(
                ["rg", "--no-ignore", "--files-with-matches", "--fixed-strings",
                 "--glob", "*registry*.jsonl", candidate_id, *map(str, search_roots)],
                cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            candidates.extend(Path(line) for line in found.stdout.splitlines() if line.strip())
        except (OSError, subprocess.TimeoutExpired):
            pass
    for path in candidates:
        if path is None or not path.is_file():
            continue
        try:
            if any(str(item.get("candidate_id") or "") == candidate_id for item in read_jsonl(path)):
                return path.resolve()
        except (OSError, json.JSONDecodeError):
            continue
    # Some historical multisource candidate registries were overwritten by a
    # later empty discovery run.  Recover only facts already preserved in the
    # downloaded-file manifest and its disk-verified unified audit.  This is
    # provenance reconstruction, not a new literature search or verification.
    original = next((row for row in (read_json(MANIFEST).get("results") or [])
                     if row.get("candidate_id") == candidate_id), None)
    audited = next((row for row in read_jsonl(UNIFIED_INCOMING)
                    if row.get("candidate_id") == candidate_id and row.get("reading_ready")), None)
    if not original or not audited or original.get("status") != SCREEN_PASS:
        return None
    successful = next((attempt for attempt in original.get("attempts") or []
                       if attempt.get("status") == "PDF_DOWNLOADED"), None)
    if not successful:
        return None
    with FileLock(str(recovered) + ".lock", timeout=30):
        rows = read_jsonl(recovered)
        if not any(row.get("candidate_id") == candidate_id for row in rows):
            rows.append({
                "candidate_id": candidate_id,
                "title": audited.get("canonical_title") or original.get("title"),
                "DOI": audited.get("DOI") or original.get("doi"),
                "authors": audited.get("authors") or [],
                "year": audited.get("year") or "",
                "journal": audited.get("journal") or "",
                "sources": ["RECOVERED_FROM_EXISTING_INCOMING_PROVENANCE"],
                "OA_locations": [{"pdf_url": successful.get("url") or "",
                                  "source": successful.get("source") or "",
                                  "license": successful.get("license") or ""}],
                "metadata_verification_status": "PROVISIONAL_REQUIRES_INDEPENDENT_CHECK",
            })
            recovered.parent.mkdir(parents=True, exist_ok=True)
            temporary = recovered.with_suffix(".jsonl.tmp")
            temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                 encoding="utf-8")
            temporary.replace(recovered)
    return recovered


def promote_ready(rows: list[dict], *, output_dir: Path, apply: bool, batch_size: int) -> list[dict]:
    """Delegate every scientific check to the existing fail-closed curator/promoter.

    A human-routed candidate additionally requires explicit private review signoff.
    This function never fabricates a missing card, metadata field or Evidence row.
    """
    results: list[dict] = []
    ready = [row for row in rows if row["next_action"] == "FORMAL_CURATION_PREFLIGHT"][:batch_size]
    with FileLock(str(output_dir / "formal_promotion.lock"), timeout=60):
        selected_rows: list[dict] = []
        eligible_ids: list[str] = []
        for row in ready:
            candidate_id = row["candidate_id"]
            candidate_dir = INCOMING / candidate_id
            if row["reader_owner"] == "MANUAL_REVIEW_REQUIRED":
                human = read_json(candidate_dir / "human_review_record.json")
                if not human.get("reviewer") or human.get("decision") != "APPROVED" or not human.get("reviewed_at"):
                    results.append({"candidate_id": candidate_id, "status": "HUMAN_REVIEW_REQUIRED", "active_modified": False})
                    continue
            eligible_ids.append(candidate_id)
        if not eligible_ids:
            return results
        curate_command = [sys.executable, str(ROOT / "scripts/curate_expansion_1000_pilot.py"),
                          "--batch-ids", *eligible_ids]
        curate_result = subprocess.run(curate_command, cwd=ROOT, capture_output=True, text=True, timeout=3600)
        try:
            curated = json.loads(curate_result.stdout) if curate_result.returncode == 0 else {}
        except json.JSONDecodeError:
            curated = {}
        curation_by_id = {str(item.get("candidate_id")): item for item in curated.get("results") or []}
        for candidate_id in eligible_ids:
            decision = curation_by_id.get(candidate_id) or {}
            if decision.get("status") != "PASS":
                results.append({"candidate_id": candidate_id, "status": "CURATION_FAILED",
                                "detail": decision.get("failed_checks") or decision.get("error")
                                or curate_result.stderr[-1200:] or curate_result.stdout[-1200:],
                                "active_modified": False})
                continue
            selected = INCOMING / f"formal_selected_{candidate_id}.jsonl"
            if not selected.is_file():
                results.append({"candidate_id": candidate_id, "status": "CURATION_SELECTED_FILE_MISSING", "active_modified": False})
                continue
            lines = [line for line in selected.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if len(lines) != 1:
                results.append({"candidate_id": candidate_id, "status": "CURATION_SELECTED_ROW_COUNT_INVALID", "active_modified": False})
                continue
            selected_row = json.loads(lines[0])
            if selected_row.get("candidate_id") != candidate_id or selected_row.get("curation_status") != "FORMAL_ACCEPTED_EXPANSION_1000":
                results.append({"candidate_id": candidate_id, "status": "CURATION_SELECTED_ID_OR_STATUS_INVALID", "active_modified": False})
                continue
            selected_rows.append(selected_row)

        if not selected_rows:
            return results
        # Formal selection is a batch transaction, never an implicit one-paper
        # index rebuild. Curator failures stay queued until a real batch exists.
        if apply and len(selected_rows) < 10:
            results.extend({"candidate_id": item["candidate_id"], "status": "WAIT_FOR_PROMOTION_BATCH_MIN_10",
                            "active_modified": False} for item in selected_rows)
            return results
        seen: dict[str, set[str]] = {"document_id": set(), "doi": set(), "title": set(), "sha256": set()}
        unique_rows: list[dict] = []
        for item in selected_rows:
            keys = {key: str(item.get(key) or "").strip().casefold() for key in seen}
            if any(value and value in seen[key] for key, value in keys.items()):
                results.append({"candidate_id": item["candidate_id"], "status": "INTRA_BATCH_DUPLICATE_REVIEW",
                                "active_modified": False})
                continue
            for key, value in keys.items():
                if value:
                    seen[key].add(value)
            unique_rows.append(item)
        selected_rows = unique_rows
        if apply and len(selected_rows) < 10:
            results.extend({"candidate_id": item["candidate_id"], "status": "WAIT_FOR_PROMOTION_BATCH_MIN_10",
                            "active_modified": False} for item in selected_rows)
            return results
        batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        batch_dir = output_dir / "promotions" / f"batch_{batch_id}"
        batch_dir.mkdir(parents=True, exist_ok=False)
        def promotion_preflight(items: list[dict], label: str):
            selected_path = batch_dir / f"formal_selected_{label}.jsonl"
            selected_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
                                     encoding="utf-8")
            command = [sys.executable, str(ROOT / "scripts/promote_active_checkpoint_323.py"),
                       "--selected", str(selected_path), "--output", str(batch_dir / label),
                       "--curation-label", "FORMAL_ACCEPTED_EXPANSION_1000"]
            probe = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=3600)
            return probe, command

        preflight, command = promotion_preflight(selected_rows, "batch")
        if preflight.returncode:
            # The promoter can detect an Evidence-ID collision or other
            # cross-candidate fault the curator cannot see. Isolate the bad
            # candidate(s) with read-only preflights; never rebuild per item.
            survivors: list[dict] = []
            for index, item in enumerate(selected_rows):
                probe, _ = promotion_preflight([*survivors, item], f"probe_{index:02d}")
                if probe.returncode:
                    results.append({"candidate_id": item["candidate_id"], "status": "PROMOTION_PREFLIGHT_ISOLATED_FAILURE",
                                    "batch_id": batch_id,
                                    "detail": probe.stderr[-1200:] or probe.stdout[-1200:],
                                    "active_modified": False})
                else:
                    survivors.append(item)
            selected_rows = survivors
            if not selected_rows or (apply and len(selected_rows) < 10):
                results.extend({"candidate_id": item["candidate_id"], "status": "WAIT_FOR_PROMOTION_BATCH_MIN_10",
                                "batch_id": batch_id, "active_modified": False} for item in selected_rows)
                return results
            preflight, command = promotion_preflight(selected_rows, "isolated_batch")
            if preflight.returncode:
                detail = preflight.stderr[-1200:] or preflight.stdout[-1200:]
                results.extend({"candidate_id": item["candidate_id"], "status": "BATCH_PREFLIGHT_FAILED",
                                "batch_id": batch_id, "detail": detail, "active_modified": False}
                               for item in selected_rows)
                return results
        if not apply:
            results.extend({"candidate_id": item["candidate_id"], "status": "BATCH_PREFLIGHT_PASS_NOT_APPLIED",
                            "batch_id": batch_id, "active_modified": False} for item in selected_rows)
            return results
        promoted = subprocess.run(command + ["--apply"], cwd=ROOT, capture_output=True, text=True, timeout=7200)
        status = "FORMAL_PROMOTED" if promoted.returncode == 0 else "BATCH_PROMOTION_APPLY_FAILED"
        results.extend({"candidate_id": item["candidate_id"], "status": status, "batch_id": batch_id,
                        "detail": promoted.stderr[-1200:] or promoted.stdout[-1200:],
                        "active_modified": promoted.returncode == 0} for item in selected_rows)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("snapshot", "run-batch", "run-loop", "promote-ready"))
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--prepare-source", action="store_true")
    parser.add_argument("--apply", action="store_true", help="Only for promote-ready; all existing Formal gates must pass")
    parser.add_argument("--poll-seconds", type=int, default=45)
    parser.add_argument("--max-cycles", type=int, default=0, help="0 means continuous until interrupted")
    args = parser.parse_args()
    maximum = 50 if args.command == "promote-ready" else 20
    if args.batch_size < 10 or args.batch_size > maximum:
        parser.error(f"--batch-size must be 10–{maximum}")
    rows = snapshot()
    summary = write_snapshot(rows, args.output_dir)
    if args.command == "run-batch":
        attempts = run_batch(rows, batch_size=args.batch_size, registry=args.registry, prepare_source=args.prepare_source)
        batch_path = args.output_dir / f"deep_read_batch_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        batch_path.write_text(json.dumps(attempts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary["batch_attempted"] = len(attempts)
        summary["batch_success"] = sum(item["deep_read_exit_code"] == 0 for item in attempts)
        summary["batch_report"] = str(batch_path.resolve())
        summary.update(write_snapshot(snapshot(), args.output_dir))
    elif args.command == "promote-ready":
        attempts = promote_ready(rows, output_dir=args.output_dir, apply=args.apply, batch_size=args.batch_size)
        report = args.output_dir / f"promotion_batch_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        report.write_text(json.dumps(attempts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary["promotion_attempted"] = len(attempts)
        summary["promotion_applied"] = sum(item["status"] == "FORMAL_PROMOTED" for item in attempts)
        summary["promotion_report"] = str(report.resolve())
    elif args.command == "run-loop":
        if args.poll_seconds < 5:
            parser.error("--poll-seconds must be >= 5")
        failed_this_process: set[str] = set()
        cycles = 0
        with FileLock(str(args.output_dir / "reading_lane.lock"), timeout=0):
            try:
                while args.max_cycles == 0 or cycles < args.max_cycles:
                    cycles += 1
                    rows = snapshot()
                    summary = write_snapshot(rows, args.output_dir)
                    attempts = run_batch(rows, batch_size=args.batch_size, registry=args.registry,
                                         prepare_source=args.prepare_source, excluded_ids=failed_this_process)
                    failed_this_process.update(item["candidate_id"] for item in attempts if item["deep_read_exit_code"] != 0)
                    if attempts:
                        batch_path = args.output_dir / f"deep_read_batch_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
                        batch_path.write_text(json.dumps(attempts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    (args.output_dir / "lane_heartbeat.json").write_text(
                        json.dumps({"at": datetime.now(timezone.utc).isoformat(), "cycle": cycles,
                                    "attempted": len(attempts), "failed": len(failed_this_process)}, ensure_ascii=False) + "\n",
                        encoding="utf-8")
                    if args.max_cycles and cycles >= args.max_cycles:
                        break
                    time.sleep(args.poll_seconds)
            except KeyboardInterrupt:
                pass
        summary = write_snapshot(snapshot(), args.output_dir)
        summary["cycles"] = cycles
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
