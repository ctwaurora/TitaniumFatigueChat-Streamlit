"""Collapse the local corpus to the final formal-RAG whitelist.

The command is deliberately fail-closed.  It validates every retained PDF before
changing data and uses the Windows Recycle Bin for files and directories that are
removed.  Run without ``--apply`` for a read-only plan.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.formal_pdf_protection import (
    authorize_destructive_action,
    load_formal_pdf_lock,
    validate_formal_pdf_locks,
)

class _FileOperation(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("wFunc", ctypes.c_uint),
        ("pFrom", ctypes.c_wchar_p),
        ("pTo", ctypes.c_wchar_p),
        ("fFlags", ctypes.c_ushort),
        ("fAnyOperationsAborted", ctypes.c_bool),
        ("hNameMappings", ctypes.c_void_p),
        ("lpszProgressTitle", ctypes.c_wchar_p),
    ]


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_path(value: Any, base_dir: Path) -> Path | None:
    if not value:
        return None
    path = Path(str(value)).resolve()
    try:
        path.relative_to(base_dir.resolve())
    except ValueError:
        return None
    return path


def send_to_recycle_bin(
    path: Path,
    *,
    base_dir: Path,
    allow_formal_delete: bool = False,
    reason: str = "",
    operator: str = "",
) -> bool:
    resolved = path.resolve()
    resolved.relative_to(base_dir.resolve())
    if resolved == base_dir.resolve() or not resolved.exists():
        return False
    authorize_destructive_action(
        resolved,
        base_dir=base_dir,
        action="RECYCLE",
        allow_formal_delete=allow_formal_delete,
        reason=reason,
        operator=operator,
    )
    operation = _FileOperation()
    operation.wFunc = 3  # FO_DELETE
    operation.pFrom = str(resolved) + "\0\0"
    operation.fFlags = 0x40 | 0x10 | 0x04 | 0x400  # ALLOWUNDO, silent/no UI
    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if result or operation.fAnyOperationsAborted:
        raise OSError(f"Recycle Bin operation failed for {resolved}: {result}")
    return True


def _filter_csv(path: Path, whitelist: set[str], evidence_ids: set[str]) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    kept: list[dict[str, Any]] = []
    for row in rows:
        paper_id = str(row.get("canonical_paper_id") or row.get("paper_id") or "")
        evidence_id = str(row.get("evidence_id") or "")
        if paper_id and paper_id not in whitelist:
            continue
        if evidence_id and evidence_ids and evidence_id not in evidence_ids:
            continue
        kept.append(row)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
    temporary.replace(path)
    return len(rows) - len(kept)


def _contains_any_id(path: Path, paper_ids: set[str]) -> bool:
    if path.suffix.lower() in {
        ".joblib", ".npy", ".npz", ".pkl", ".pdf", ".png", ".jpg", ".jpeg",
    }:
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return any(paper_id in text for paper_id in paper_ids)


def build_plan(base_dir: Path) -> dict[str, Any]:
    validate_formal_pdf_locks(base_dir)
    lock = load_formal_pdf_lock(base_dir)
    whitelist_payload = _read_json(
        base_dir / "data" / "system" / "formal_rag_whitelist.json", {}
    )
    locked_rows = [row for row in lock.get("documents") or [] if row.get("formal") is True]
    whitelist = (
        {str(row.get("document_id") or "") for row in locked_rows}
        if locked_rows
        else {str(value) for value in whitelist_payload.get("paper_ids") or []}
    )
    manifest = _read_jsonl(base_dir / "data" / "paper_manifest.jsonl")
    by_id = {str(row.get("paper_id") or ""): row for row in manifest}
    if not whitelist or set(by_id) < whitelist:
        raise RuntimeError("Formal whitelist is empty or references missing canonical rows")

    keep_pdf_paths: set[Path] = set()
    protected_sha: set[str] = set()
    missing_formal_pdfs: list[str] = []
    hash_mismatches: list[str] = []
    locked_by_id = {str(row.get("document_id") or ""): row for row in locked_rows}
    for paper_id in sorted(whitelist):
        row = by_id[paper_id]
        lock_row = locked_by_id.get(paper_id, {})
        path = _project_path(
            lock_row.get("canonical_path") or row.get("canonical_pdf_path"), base_dir
        )
        if path is None or not path.is_file():
            missing_formal_pdfs.append(paper_id)
            continue
        actual = _sha256(path)
        expected = str(
            lock_row.get("canonical_sha256") or row.get("file_hash_sha256") or ""
        ).lower()
        if expected and actual != expected:
            hash_mismatches.append(paper_id)
            continue
        keep_pdf_paths.add(path)
        protected_sha.add(actual)
    if missing_formal_pdfs or hash_mismatches:
        raise RuntimeError(
            "Formal PDF validation failed: "
            f"missing={len(missing_formal_pdfs)}, hash_mismatch={len(hash_mismatches)}"
        )

    project_pdfs = [
        path.resolve()
        for path in base_dir.rglob("*.pdf")
        if ".git" not in path.parts
    ]
    recycle_pdfs = [path for path in project_pdfs if path not in keep_pdf_paths]
    duplicate_protected_sha = sum(_sha256(path) in protected_sha for path in recycle_pdfs)
    non_whitelist = set(by_id) - whitelist
    return {
        "whitelist": whitelist,
        "manifest": manifest,
        "non_whitelist": non_whitelist,
        "keep_pdf_paths": keep_pdf_paths,
        "protected_sha": protected_sha,
        "project_pdfs": project_pdfs,
        "recycle_pdfs": recycle_pdfs,
        "duplicate_protected_sha": duplicate_protected_sha,
    }


def apply_plan(base_dir: Path, plan: dict[str, Any]) -> dict[str, Any]:
    whitelist: set[str] = plan["whitelist"]
    non_whitelist: set[str] = plan["non_whitelist"]
    authorized_removals = {
        str(value) for value in plan.get("authorized_removals", set())
    }
    existing_formal = {
        str(row.get("paper_id") or "")
        for row in plan["manifest"]
        if row.get("library_status") == "FORMAL"
        and row.get("pdf_valid") is True
    }
    prior_rag = {
        str(value)
        for value in _read_json(
            base_dir / "data" / "rag" / "manifest.json", {}
        ).get("paper_ids") or []
    }
    unexpectedly_removed = (
        (existing_formal | prior_rag) - whitelist - authorized_removals
    )
    if unexpectedly_removed:
        raise RuntimeError(
            "FORMAL_LIBRARY_SHRINK_BLOCKED:"
            + ",".join(sorted(unexpectedly_removed))
        )
    kept_manifest = []
    for row in plan["manifest"]:
        if str(row.get("paper_id") or "") not in whitelist:
            continue
        clean = dict(row)
        clean["library_status"] = "FORMAL"
        clean["formal_status"] = "FORMAL_INDEXED"
        clean["rag_status"] = "INDEXED_STAGE3_UNIFIED"
        clean["quarantine_reason"] = ""
        clean["linked_versions"] = []
        clean["canonical_id_aliases"] = []
        clean["duplicate_of"] = ""
        clean["duplicate_status"] = "UNIQUE"
        kept_manifest.append(clean)

    _atomic_jsonl(base_dir / "data" / "paper_manifest.jsonl", kept_manifest)
    old_pdf_rows = _read_jsonl(base_dir / "data" / "pdf_files.jsonl")
    old_by_hash = {
        str(row.get("file_hash_sha256") or ""): row for row in old_pdf_rows
        if row.get("file_hash_sha256")
    }
    pdf_rows = []
    for paper in kept_manifest:
        file_hash = str(paper.get("file_hash_sha256") or "")
        path = Path(str(paper.get("canonical_pdf_path") or ""))
        asset = dict(old_by_hash.get(file_hash) or {})
        asset.update(
            {
                "pdf_file_id": "PDF_" + file_hash[:20].upper(),
                "paper_id": paper["paper_id"],
                "file_hash_sha256": file_hash,
                "canonical_pdf_path": str(path.resolve()),
                "source_path": str(path.resolve()),
                "original_filename": path.name,
                "file_size": path.stat().st_size,
                "real_page_count": int(paper.get("real_page_count") or 0),
                "pdf_valid": True,
                "ingest_status": "REGISTERED",
                "duplicate_status": "UNIQUE",
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        pdf_rows.append(asset)
    _atomic_jsonl(base_dir / "data" / "pdf_files.jsonl", pdf_rows)
    _atomic_jsonl(base_dir / "data" / "duplicate_records.jsonl", [])

    evidence_path = base_dir / "data" / "evidence" / "trusted_evidence.csv"
    _filter_csv(evidence_path, whitelist, set())
    with evidence_path.open("r", encoding="utf-8-sig", newline="") as stream:
        evidence_ids = {
            str(row.get("evidence_id") or "")
            for row in csv.DictReader(stream)
            if row.get("evidence_id")
        }
    conditions = [
        row
        for row in _read_jsonl(
            base_dir / "data" / "evidence" / "condition_evidence_records.jsonl"
        )
        if str(row.get("canonical_paper_id") or row.get("paper_id") or "") in whitelist
        and (not row.get("evidence_id") or str(row.get("evidence_id")) in evidence_ids)
    ]
    _atomic_jsonl(
        base_dir / "data" / "evidence" / "condition_evidence_records.jsonl",
        conditions,
    )
    for filename in ("evidence_snippets.csv", "scientific_artifact_index.csv"):
        _filter_csv(base_dir / "data" / filename, whitelist, evidence_ids)

    recycle_targets: list[Path] = list(plan["recycle_pdfs"])
    deep_root = base_dir / "data" / "deep_read"
    recycle_targets.extend(
        path for path in deep_root.iterdir()
        if path.is_dir() and path.name not in whitelist
    )
    for directory in (
        base_dir / "data" / "backups",
        base_dir / "data" / "deep_read_aliases",
        base_dir / "data" / "manual_review",
        base_dir / "data" / "migrations",
        base_dir / "data" / "oa",
        base_dir / "data" / "tasks" / "full_library_deep_read",
        base_dir / "data" / "evidence" / "audit",
    ):
        if directory.exists():
            recycle_targets.extend(directory.iterdir())
    root_backups = base_dir / "backups"
    if root_backups.exists():
        recycle_targets.extend(root_backups.iterdir())

    stale_files = (
        "candidate_papers.csv", "auto_downloaded_papers.csv",
        "auto_missing_papers.csv", "download_status.csv", "downloaded_papers.csv",
        "manual_download_needed.csv", "missing_papers.csv", "search_results.csv",
        "chunks_None.json", "paper_index.json",
    )
    recycle_targets.extend(
        base_dir / "data" / filename
        for filename in stale_files
        if (base_dir / "data" / filename).exists()
    )
    chunks = base_dir / "data" / "chunks"
    if chunks.exists():
        recycle_targets.append(chunks)

    # Old reports and snapshots must not retain identities that no longer exist.
    protected_active_files = {
        (base_dir / "data" / "paper_manifest.jsonl").resolve(),
        (base_dir / "data" / "pdf_files.jsonl").resolve(),
        (base_dir / "data" / "duplicate_records.jsonl").resolve(),
        evidence_path.resolve(),
        (
            base_dir / "data" / "evidence" / "condition_evidence_records.jsonl"
        ).resolve(),
        (base_dir / "data" / "system" / "formal_rag_whitelist.json").resolve(),
        (base_dir / "data" / "rag" / "manifest.json").resolve(),
    }
    for root in (base_dir / "data", base_dir / "outputs"):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if (
                path.is_file()
                and path.resolve() not in protected_active_files
                and _contains_any_id(path, non_whitelist)
            ):
                recycle_targets.append(path)

    recycled: list[str] = []
    for path in sorted(set(recycle_targets), key=lambda value: len(value.parts), reverse=True):
        if not path.exists():
            continue
        # A parent may already have been recycled after a child was discovered.
        try:
            if send_to_recycle_bin(path, base_dir=base_dir):
                recycled.append(str(path))
        except FileNotFoundError:
            continue

    return {
        "formal_paper_count": len(kept_manifest),
        "removed_canonical_count": len(non_whitelist),
        "retained_pdf_count": len(plan["keep_pdf_paths"]),
        "recycled_pdf_count": len(plan["recycle_pdfs"]),
        "recycled_duplicate_formal_sha_count": plan["duplicate_protected_sha"],
        "recycle_operation_count": len(recycled),
        "recycle_bin_result": "SUCCESS",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=ROOT)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    base_dir = args.base_dir.resolve()
    plan = build_plan(base_dir)
    summary = {
        "mode": "apply" if args.apply else "dry-run",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "formal_paper_count": len(plan["whitelist"]),
        "non_formal_canonical_count": len(plan["non_whitelist"]),
        "project_pdf_count_before": len(plan["project_pdfs"]),
        "retained_primary_pdf_count": len(plan["keep_pdf_paths"]),
        "pdf_recycle_count": len(plan["recycle_pdfs"]),
        "duplicate_formal_sha_recycle_count": plan["duplicate_protected_sha"],
        "formal_missing_primary_pdf_count": 0,
        "formal_pdf_hash_mismatch_count": 0,
    }
    if args.apply:
        summary.update(apply_plan(base_dir, plan))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
