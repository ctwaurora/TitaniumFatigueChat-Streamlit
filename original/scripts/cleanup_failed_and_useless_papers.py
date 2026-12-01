"""Audit and remove explicitly useless papers without permanent deletion."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metadata_gate import atomic_jsonl, read_jsonl
from src.formal_pdf_protection import authorize_destructive_action, validate_formal_pdf_locks


DELETE_REASONS = {
    "PAPER_7FCE32A375AAF34A": "WRONG_ONE_PAGE_GUEST_EDITORIAL_PDF",
    "PAPER_4CCE5439679231E0": "EMPTY_UNVERIFIABLE_TITLE",
    "PAPER_FA03594A2B98738D": "UNVERIFIABLE_CONFERENCE_FRAGMENT",
    "PAPER_ACDC41BDBB12AA3A": "CORRUPTED_UNPARSABLE_METADATA",
    "PAPER_B485DE8D65A12A3D": "GENERIC_AM_MACHINE_LEARNING_OUT_OF_SCOPE",
    "PAPER_B08676348138B183": "GENERIC_AM_ALLOY_MACHINE_LEARNING_OUT_OF_SCOPE",
    "PAPER_7AAEBC6E802A0CFF": "PUBLISHER_HEADER_NOT_A_VERIFIED_TITLE",
    "PAPER_19AB4C688F5E6DB5": "THERMOPLASTIC_HYBRID_LAMINATE_OUT_OF_SCOPE",
}

RETAIN_SCOPE = {
    "PAPER_3730DE00D4F9AEF9": "CONTEXT",
    "PAPER_55E1CC8B68ACF68F": "CONTEXT",
    "PAPER_862AD0115013FDC5": "CONTEXT",
    "PAPER_E6DC46BBF1CB50B6": "CONTEXT",
    "PAPER_CD1EBEA6BE4B7112": "CONTEXT",
    "PAPER_09554846534144C7": "CONTEXT",
    "PAPER_AF82D01DADB10CF1": "CONTEXT",
    "PAPER_B3EAE34367724DB8": "CONTEXT",
    "PAPER_1464E5BBA010DDAB": "CORE",
}


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _safe_project_path(value: Any) -> Path | None:
    if not value:
        return None
    path = Path(str(value)).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError:
        return None
    return path


class _SHFileOpStruct(ctypes.Structure):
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


def send_to_recycle_bin(path: Path) -> None:
    resolved = path.resolve()
    resolved.relative_to(ROOT.resolve())
    if resolved == ROOT.resolve() or not resolved.exists():
        return
    authorize_destructive_action(resolved, base_dir=ROOT, action="CLEANUP_RECYCLE")
    operation = _SHFileOpStruct()
    operation.wFunc = 3  # FO_DELETE
    operation.pFrom = str(resolved) + "\0\0"
    operation.fFlags = 0x40 | 0x10 | 0x04 | 0x400  # ALLOWUNDO, no prompts/UI
    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if result or operation.fAnyOperationsAborted:
        raise OSError(f"Recycle Bin operation failed for {resolved}: {result}")


def _audit_rows(manifest: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_id = {str(row.get("paper_id") or ""): row for row in manifest}
    rag = _read_json(ROOT / "data/rag/manifest.json", {})
    protected = {str(value) for value in rag.get("paper_ids") or []}
    deleted = []
    retained = []
    for paper_id, reason in DELETE_REASONS.items():
        row = by_id.get(paper_id)
        if not row:
            continue
        deleted.append(
            {
                "paper_id": paper_id,
                "title": row.get("title") or "",
                "doi": row.get("doi") or "",
                "canonical_id": paper_id,
                "pdf_sha256": row.get("file_hash_sha256") or "",
                "failure_reason": reason,
                "pdf_valid": bool(row.get("pdf_valid")),
                "canonical_pdf_path": row.get("canonical_pdf_path") or "",
                "source_path": row.get("source_path") or "",
                "protected_formal_rag": paper_id in protected,
            }
        )
    for paper_id, scope in RETAIN_SCOPE.items():
        row = by_id.get(paper_id)
        if row:
            retained.append(
                {
                    "paper_id": paper_id,
                    "title": row.get("title") or "",
                    "new_scope": scope,
                    "reason": "RETAINED_FOR_TITANIUM_FATIGUE_BACKGROUND_VALUE",
                }
            )
    return deleted, retained


def _write_reports(deleted: list[dict[str, Any]], retained: list[dict[str, Any]], status: str, recycled: list[str]) -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": _now(),
        "status": status,
        "deleted_records": deleted,
        "deleted_record_count": len(deleted),
        "failed_pdf_count": sum(row["pdf_valid"] and "FAILED" in row["failure_reason"] for row in deleted),
        "retained_background_records": retained,
        "recycled_paths": recycled,
        "formal_rag_overlap_count": sum(row["protected_formal_rag"] for row in deleted),
    }
    (outputs / "deleted_failed_and_useless_papers.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fields = [
        "paper_id", "title", "doi", "canonical_id", "pdf_sha256",
        "failure_reason", "pdf_valid", "canonical_pdf_path", "source_path",
        "protected_formal_rag",
    ]
    with (outputs / "deleted_failed_and_useless_papers.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(deleted)
    lines = [
        "# 删除失败与无用文献审计", "", f"- 状态：**{status}**",
        f"- 删除记录：{len(deleted)}", f"- 正式RAG重叠：{payload['formal_rag_overlap_count']}",
        f"- 移入回收站路径：{len(recycled)}", "", "## 删除清单", "",
        "| canonical ID | 题名 | DOI | PDF SHA | 原因 |", "|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {row['paper_id']} | {str(row['title']).replace('|', '/')} | {row['doi']} | {row['pdf_sha256']} | {row['failure_reason']} |"
        for row in deleted
    )
    lines.extend(["", "## 保留为背景文献", ""])
    lines.extend(
        f"- `{row['paper_id']}` -> `{row['new_scope']}`：{row['title']}"
        for row in retained
    )
    (outputs / "deleted_failed_and_useless_papers.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _write_csv_without_ids(path: Path, targets: set[str]) -> None:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        rows = [
            row for row in reader
            if str(row.get("canonical_paper_id") or row.get("paper_id") or "") not in targets
        ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def apply_cleanup(manifest: list[dict[str, Any]], deleted: list[dict[str, Any]]) -> list[str]:
    targets = {row["paper_id"] for row in deleted}
    if any(row["protected_formal_rag"] for row in deleted):
        raise RuntimeError("Refusing to delete a formal RAG paper")
    backup = ROOT / "backups" / ("library_cleanup_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    backup.mkdir(parents=True, exist_ok=False)
    for relative in (
        "data/paper_manifest.jsonl", "data/pdf_files.jsonl",
        "data/duplicate_records.jsonl", "data/evidence/trusted_evidence.csv",
        "data/evidence/condition_evidence_records.jsonl",
        "data/tasks/full_library_deep_read/queue.json",
    ):
        source = ROOT / relative
        if source.exists():
            target = backup / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    kept = [row for row in manifest if str(row.get("paper_id") or "") not in targets]
    kept_paths = {
        str(path)
        for row in kept
        for value in (row.get("canonical_pdf_path"), row.get("source_path"))
        if (path := _safe_project_path(value)) is not None
    }
    recycle_targets: list[Path] = []
    for row in deleted:
        for value in (row["canonical_pdf_path"], row["source_path"]):
            path = _safe_project_path(value)
            if path and str(path) not in kept_paths and path.exists():
                recycle_targets.append(path)
        deep_dir = ROOT / "data" / "deep_read" / row["paper_id"]
        if deep_dir.exists():
            recycle_targets.append(deep_dir)
    unique_targets = list(dict.fromkeys(path.resolve() for path in recycle_targets))
    for path in unique_targets:
        send_to_recycle_bin(path)

    for row in kept:
        paper_id = str(row.get("paper_id") or "")
        if paper_id in RETAIN_SCOPE:
            row["domain_scope"] = RETAIN_SCOPE[paper_id]
            row["scope_reason"] = "RETAINED_TITANIUM_FATIGUE_BACKGROUND_VALUE"
            row["updated_at"] = _now()
    atomic_jsonl(ROOT / "data/paper_manifest.jsonl", kept)
    for relative in ("data/pdf_files.jsonl", "data/duplicate_records.jsonl"):
        path = ROOT / relative
        rows = read_jsonl(path)
        atomic_jsonl(
            path,
            [
                row for row in rows
                if not any(
                    str(row.get(key) or "") in targets
                    for key in ("paper_id", "duplicate_of", "source_record_id")
                )
            ],
        )
    _write_csv_without_ids(ROOT / "data/evidence/trusted_evidence.csv", targets)
    condition_path = ROOT / "data/evidence/condition_evidence_records.jsonl"
    if condition_path.exists():
        atomic_jsonl(
            condition_path,
            [
                row for row in read_jsonl(condition_path)
                if str(row.get("canonical_paper_id") or row.get("paper_id") or "") not in targets
            ],
        )
    queue_path = ROOT / "data/tasks/full_library_deep_read/queue.json"
    queue = _read_json(queue_path, {})
    queue["tasks"] = [
        row for row in queue.get("tasks") or []
        if str(row.get("canonical_paper_id") or "") not in targets
    ]
    queue_path.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return [str(path) for path in unique_targets]


def main() -> int:
    validate_formal_pdf_locks(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    manifest = read_jsonl(ROOT / "data/paper_manifest.jsonl")
    deleted, retained = _audit_rows(manifest)
    if len(deleted) != len(DELETE_REASONS):
        missing = sorted(set(DELETE_REASONS) - {row["paper_id"] for row in deleted})
        raise RuntimeError(f"Audit targets missing from manifest: {missing}")
    if any(row["protected_formal_rag"] for row in deleted):
        raise RuntimeError("Audit found a protected formal RAG overlap")
    recycled: list[str] = []
    status = "PRE_DELETE_AUDIT"
    if args.apply:
        recycled = apply_cleanup(manifest, deleted)
        status = "APPLIED_RECOVERABLE_RECYCLE_BIN"
    _write_reports(deleted, retained, status, recycled)
    print(json.dumps({"status": status, "delete_count": len(deleted), "retained_count": len(retained), "recycled_count": len(recycled)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
