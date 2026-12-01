"""Non-destructive Stage-1 migration for TitaniumFatigueChat.

Dry-run performs analysis only.  A real run creates a timestamped backup,
copies legacy PDFs into the canonical ``paper/pdfs`` store, creates canonical
manifests, partitions legacy evidence, and migrates usable legacy RAG metadata.
No legacy PDF, CSV, JSON, or chunk file is deleted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_contracts import DATA_SCHEMA_VERSION, MigrationRecord
from src.stage1_store import (
    discover_pdf_files,
    ensure_stage1_dirs,
    load_paper_manifest,
    load_rag_index,
    normalize_doi,
    normalize_title,
    register_metadata_record,
    register_pdf_path,
    save_rag_index,
    sha256_file,
    stage1_paths,
    utc_now,
    validate_pdf_path,
    write_evidence_partitions,
)


BACKUP_FILES = (
    "data/candidate_papers.csv",
    "data/literature_database.csv",
    "data/evidence_snippets.csv",
    "data/paper_index.json",
    "data/chunks.jsonl",
    "paper/candidate_manifest.csv",
    "paper/corpus_manifest.csv",
    "paper/download_failures.csv",
    "paper/duplicate_records.csv",
    "paper/extraction_status.csv",
)

BACKUP_DIRS = (
    "data/chunks",
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temp.replace(path)


def _migration_event(
    logs: List[Dict[str, Any]],
    *,
    source_record: Dict[str, Any],
    target_record: Dict[str, Any],
    action: str,
    reason: str,
    status: str,
    error: str = "",
) -> None:
    logs.append(
        MigrationRecord(
            source_record=source_record,
            target_record=target_record,
            action=action,
            reason=reason,
            status=status,
            error=error,
            timestamp=utc_now(),
        ).to_dict()
    )


def analyze_stage1(root: Path) -> Dict[str, Any]:
    paths = stage1_paths(root)
    pdf_roots = (
        root / "papers",
        root / "paper",
        root / "early_papers",
        root / "followup_papers",
        root / "data" / "uploaded_papers",
    )
    pdfs = discover_pdf_files(pdf_roots, base_dir=root)
    valid = invalid = 0
    hashes: Dict[str, int] = {}
    for pdf in pdfs:
        info = validate_pdf_path(pdf)
        if info["pdf_valid"]:
            valid += 1
            digest = sha256_file(pdf)
            hashes[digest] = hashes.get(digest, 0) + 1
        else:
            invalid += 1

    candidate_rows = _read_csv(root / "data" / "candidate_papers.csv")
    literature_rows = _read_csv(root / "data" / "literature_database.csv")
    evidence_rows = _read_csv(root / "data" / "evidence_snippets.csv")
    legacy_index = _read_json(root / "data" / "paper_index.json", {})
    doi_counts: Dict[str, int] = {}
    for row in candidate_rows + literature_rows:
        doi = normalize_doi(row.get("doi", ""))
        if doi:
            doi_counts[doi] = doi_counts.get(doi, 0) + 1

    return {
        "root": str(root.resolve()),
        "data_version": DATA_SCHEMA_VERSION,
        "pdf_total": len(pdfs),
        "pdf_valid": valid,
        "pdf_invalid": invalid,
        "unique_pdf_hashes": len(hashes),
        "duplicate_pdf_hash_groups": sum(1 for count in hashes.values() if count > 1),
        "candidate_rows": len(candidate_rows),
        "literature_rows": len(literature_rows),
        "evidence_rows": len(evidence_rows),
        "legacy_chunks_jsonl": len(_read_jsonl(root / "data" / "chunks.jsonl")),
        "legacy_chunk_files": len(
            list((root / "data" / "chunks").glob("*.json"))
        )
        if (root / "data" / "chunks").exists()
        else 0,
        "legacy_rag_index_rows": len(legacy_index)
        if isinstance(legacy_index, dict)
        else 0,
        "duplicate_doi_groups": {
            doi: count for doi, count in doi_counts.items() if count > 1
        },
        "target_doi_count": doi_counts.get("10.1016/j.addma.2024.104534", 0),
    }


def create_backup(root: Path, timestamp: str, pdfs: Sequence[Path]) -> Path:
    backup_root = root / "data" / "backups" / f"stage1_{timestamp}"
    backup_root.mkdir(parents=True, exist_ok=False)
    for relative in BACKUP_FILES:
        source = root / relative
        if source.exists() and source.is_file():
            target = backup_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for relative in BACKUP_DIRS:
        source = root / relative
        if source.exists() and source.is_dir():
            target = backup_root / relative
            shutil.copytree(source, target)
    inventory = []
    for pdf in pdfs:
        try:
            inventory.append(
                {
                    "source_path": str(pdf.resolve()),
                    "file_size": pdf.stat().st_size,
                    "file_hash_sha256": sha256_file(pdf),
                }
            )
        except OSError as exc:
            inventory.append(
                {
                    "source_path": str(pdf),
                    "error": str(exc),
                }
            )
    (backup_root / "source_pdf_inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return backup_root


def _metadata_id(row: Dict[str, Any], prefix: str, index: int) -> str:
    return str(
        row.get("paper_id")
        or row.get("candidate_id")
        or f"{prefix}_{index:06d}"
    )


def _migrate_metadata(
    root: Path,
    logs: List[Dict[str, Any]],
) -> Dict[str, int]:
    stats = {"registered": 0, "duplicates": 0, "target_doi_links": 0}
    sources = (
        (
            "FORMAL_LIBRARY",
            "FORMAL",
            _read_csv(root / "data" / "literature_database.csv"),
        ),
        (
            "CANDIDATE_LIBRARY",
            "CANDIDATE",
            _read_csv(root / "data" / "candidate_papers.csv"),
        ),
    )
    for source_type, status, rows in sources:
        for index, row in enumerate(rows):
            source_id = _metadata_id(row, source_type, index)
            result = register_metadata_record(
                row,
                source_record_id=source_id,
                source_type=source_type,
                library_status=status,
                base_dir=root,
            )
            is_duplicate = result["status"] == "DUPLICATE"
            stats["duplicates" if is_duplicate else "registered"] += 1
            if (
                normalize_doi(row.get("doi", ""))
                == "10.1016/j.addma.2024.104534"
                and is_duplicate
            ):
                stats["target_doi_links"] += 1
            _migration_event(
                logs,
                source_record={
                    "source_type": source_type,
                    "source_record_id": source_id,
                    "doi": row.get("doi", ""),
                    "title": row.get("title", ""),
                },
                target_record=result,
                action="LINK_DUPLICATE"
                if is_duplicate
                else "REGISTER_METADATA",
                reason=result.get("match_level") or "new canonical identity",
                status="SUCCESS",
            )
    return stats


def _migrate_pdfs(
    root: Path,
    pdfs: Sequence[Path],
    logs: List[Dict[str, Any]],
) -> Dict[str, int]:
    stats = {"registered": 0, "duplicates": 0, "invalid": 0}
    canonical_root = (root / "paper" / "pdfs").resolve()
    for pdf in pdfs:
        # Canonical files may be present during an idempotent rerun.
        source_type = (
            "CANONICAL_EXISTING"
            if canonical_root in pdf.resolve().parents
            else "LEGACY_PDF"
        )
        try:
            result = register_pdf_path(
                pdf, source_type=source_type, base_dir=root
            )
        except Exception as exc:
            stats["invalid"] += 1
            _migration_event(
                logs,
                source_record={"source_path": str(pdf)},
                target_record={},
                action="REGISTER_PDF",
                reason="exception while registering PDF",
                status="FAILED",
                error=str(exc),
            )
            continue
        if not result.get("pdf_valid"):
            stats["invalid"] += 1
            status = "QUARANTINED_INVALID"
        elif result["status"] == "DUPLICATE":
            stats["duplicates"] += 1
            status = "LINKED_DUPLICATE"
        else:
            stats["registered"] += 1
            status = "SUCCESS"
        _migration_event(
            logs,
            source_record={"source_path": str(pdf)},
            target_record=result,
            action="COPY_TO_CANONICAL_PDF_STORE",
            reason="non-destructive canonical registration",
            status=status,
            error=result.get("error", ""),
        )
    return stats


def _resolve_manifest_paper(
    title: str,
    source_path: str,
    manifest: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    path = Path(source_path) if source_path else None
    if path and path.exists():
        try:
            digest = sha256_file(path)
            for row in manifest:
                if row.get("file_hash_sha256") == digest:
                    return row
        except OSError:
            pass
    normalized = normalize_title(title)
    if normalized:
        for row in manifest:
            if (
                normalize_title(row.get("title", "")) == normalized
                and row.get("pdf_valid")
                and Path(row.get("canonical_pdf_path", "")).exists()
            ):
                return row
    return None


def _migrate_legacy_rag(
    root: Path,
    logs: List[Dict[str, Any]],
) -> Dict[str, int]:
    paths = stage1_paths(root)
    manifest = load_paper_manifest(root)
    legacy_index = _read_json(root / "data" / "paper_index.json", {})
    if not isinstance(legacy_index, dict):
        legacy_index = {}
    canonical_index = load_rag_index(root)
    manual_rows: List[Dict[str, Any]] = []
    stats = {"ready": 0, "repaired": 0, "broken": 0, "chunks_migrated": 0}

    for legacy_id, item in legacy_index.items():
        if not isinstance(item, dict):
            continue
        old_path = str(item.get("path") or item.get("source_path") or "")
        old_exists = bool(old_path and Path(old_path).exists())
        paper = _resolve_manifest_paper(
            str(item.get("title") or ""), old_path, manifest
        )
        if not paper:
            stats["broken"] += 1
            broken = {
                "legacy_id": legacy_id,
                "title": item.get("title", ""),
                "source_path": old_path,
                "status": "BROKEN_PATH",
                "reason": "No hash/title match in canonical manifest",
                "created_at": utc_now(),
            }
            manual_rows.append(broken)
            canonical_index[f"LEGACY_{legacy_id}"] = {
                **broken,
                "n_chunks": 0,
                "rag_status": "BROKEN_PATH",
                "data_version": DATA_SCHEMA_VERSION,
            }
            _migration_event(
                logs,
                source_record={"legacy_id": legacy_id, **item},
                target_record=broken,
                action="ISOLATE_BROKEN_RAG_PATH",
                reason="legacy PDF path does not exist and cannot be resolved",
                status="NEEDS_MANUAL_REVIEW",
            )
            continue

        paper_id = paper["paper_id"]
        source_chunks = root / "data" / "chunks" / f"{legacy_id}.json"
        target_chunks = paths["rag_chunks_dir"] / f"{paper_id}.json"
        chunk_rows = _read_json(source_chunks, [])
        if isinstance(chunk_rows, list) and chunk_rows:
            migrated_chunks = []
            for index, chunk in enumerate(chunk_rows):
                if not isinstance(chunk, dict):
                    continue
                migrated_chunks.append(
                    {
                        **chunk,
                        "chunk_id": f"{paper_id}_{index:04d}",
                        "paper_id": paper_id,
                        "source_path": paper["canonical_pdf_path"],
                        "data_version": DATA_SCHEMA_VERSION,
                    }
                )
            if migrated_chunks and not target_chunks.exists():
                target_chunks.write_text(
                    json.dumps(migrated_chunks, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                stats["chunks_migrated"] += len(migrated_chunks)
        else:
            migrated_chunks = _read_json(target_chunks, [])
            if not isinstance(migrated_chunks, list):
                migrated_chunks = []

        canonical_index[paper_id] = {
            "paper_id": paper_id,
            "title": paper.get("title", ""),
            "canonical_pdf_path": paper["canonical_pdf_path"],
            "file_hash_sha256": paper.get("file_hash_sha256", ""),
            "chunk_path": str(target_chunks.resolve())
            if target_chunks.exists()
            else "",
            "n_chunks": len(migrated_chunks),
            "status": "READY_MIGRATED",
            "rag_status": "INDEXED_STAGE1"
            if migrated_chunks
            else "NOT_INDEXED",
            "data_version": DATA_SCHEMA_VERSION,
        }
        stats["ready"] += 1
        if not old_exists:
            stats["repaired"] += 1
        _migration_event(
            logs,
            source_record={"legacy_id": legacy_id, **item},
            target_record=canonical_index[paper_id],
            action="REPAIR_AND_MIGRATE_RAG_PATH"
            if not old_exists
            else "MIGRATE_RAG_PATH",
            reason="resolved by canonical hash/title identity",
            status="SUCCESS",
        )

    # Legacy JSONL chunks are migrated only when their source file resolves.
    jsonl_groups: Dict[str, List[Dict[str, Any]]] = {}
    for chunk in _read_jsonl(root / "data" / "chunks.jsonl"):
        key = str(chunk.get("file_hash") or chunk.get("source_file") or "unknown")
        jsonl_groups.setdefault(key, []).append(chunk)
    for key, chunks in jsonl_groups.items():
        source_file = str(chunks[0].get("source_file") or "")
        paper = next(
            (
                row
                for row in manifest
                if Path(row.get("canonical_pdf_path", "")).name == source_file
                or row.get("file_hash_sha256") == key
            ),
            None,
        )
        if not paper:
            stats["broken"] += 1
            manual_rows.append(
                {
                    "legacy_id": key,
                    "source_file": source_file,
                    "status": "BROKEN_PATH",
                    "reason": "chunks.jsonl source cannot be resolved",
                    "created_at": utc_now(),
                }
            )
            continue
        target = paths["rag_chunks_dir"] / f"{paper['paper_id']}.json"
        if not target.exists():
            migrated = [
                {
                    **chunk,
                    "paper_id": paper["paper_id"],
                    "source_path": paper["canonical_pdf_path"],
                    "data_version": DATA_SCHEMA_VERSION,
                }
                for chunk in chunks
            ]
            target.write_text(
                json.dumps(migrated, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            stats["chunks_migrated"] += len(migrated)

    save_rag_index(canonical_index, root)
    _write_jsonl(
        paths["manual_review_dir"] / "broken_rag_paths.jsonl", manual_rows
    )
    return stats


def migrate_stage1(
    root: Path,
    *,
    dry_run: bool,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    root = root.resolve()
    analysis = analyze_stage1(root)
    if dry_run:
        return {
            "status": "DRY_RUN_OK",
            "dry_run": True,
            "analysis": analysis,
            "serious_errors": [],
        }

    timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_roots = (
        root / "papers",
        root / "paper",
        root / "early_papers",
        root / "followup_papers",
        root / "data" / "uploaded_papers",
    )
    pdfs = discover_pdf_files(pdf_roots, base_dir=root)
    backup_dir = create_backup(root, timestamp, pdfs)
    ensure_stage1_dirs(root)
    logs: List[Dict[str, Any]] = []

    metadata_stats = _migrate_metadata(root, logs)
    pdf_stats = _migrate_pdfs(root, pdfs, logs)

    evidence_rows = _read_csv(root / "data" / "evidence_snippets.csv")
    evidence_stats = write_evidence_partitions(evidence_rows, root)
    _migration_event(
        logs,
        source_record={
            "path": str(root / "data" / "evidence_snippets.csv"),
            "row_count": len(evidence_rows),
        },
        target_record={
            "trusted_path": str(stage1_paths(root)["trusted_evidence"]),
            "quarantined_path": str(
                stage1_paths(root)["quarantined_evidence"]
            ),
            **evidence_stats,
        },
        action="PARTITION_EVIDENCE",
        reason="title-derived or invalid evidence cannot enter trusted queries",
        status="SUCCESS",
    )

    rag_stats = _migrate_legacy_rag(root, logs)
    migration_dir = root / "data" / "migrations"
    migration_dir.mkdir(parents=True, exist_ok=True)
    log_path = migration_dir / f"stage1_migration_{timestamp}.json"
    result = {
        "status": "MIGRATION_OK",
        "dry_run": False,
        "analysis": analysis,
        "backup_dir": str(backup_dir.resolve()),
        "migration_log": str(log_path.resolve()),
        "metadata": metadata_stats,
        "pdfs": pdf_stats,
        "evidence": evidence_stats,
        "rag": rag_stats,
        "events": logs,
        "data_version": DATA_SCHEMA_VERSION,
    }
    log_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help="Project root; defaults to the current TitaniumFatigueChat repo.",
    )
    parser.add_argument(
        "--timestamp",
        default=None,
        help="Optional deterministic timestamp for tests.",
    )
    args = parser.parse_args(argv)
    result = migrate_stage1(
        args.root, dry_run=args.dry_run, timestamp=args.timestamp
    )
    printable = dict(result)
    if "events" in printable:
        printable["event_count"] = len(printable["events"])
        printable.pop("events")
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    return 0 if result["status"] in {"DRY_RUN_OK", "MIGRATION_OK"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
