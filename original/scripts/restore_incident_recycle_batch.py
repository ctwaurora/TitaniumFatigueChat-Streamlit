"""Restore only the formal-library files recycled during the OA incident."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
INCIDENT_LOCAL = datetime.fromisoformat("2026-08-04T03:56:00+08:00")


def _sid() -> str:
    output = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"], text=True)
    return output.strip().split(",")[-1].strip().strip('"')


def _decode_info(path: Path) -> dict[str, Any] | None:
    data = path.read_bytes()
    if len(data) < 28:
        return None
    version, size, filetime = struct.unpack_from("<QQQ", data, 0)
    if version >= 2:
        chars = struct.unpack_from("<I", data, 24)[0]
        original = data[28 : 28 + chars * 2].decode("utf-16-le", errors="strict").rstrip("\x00")
    else:
        original = data[24:].decode("utf-16-le", errors="ignore").split("\x00", 1)[0]
    deleted_utc = datetime.fromtimestamp((filetime - 116444736000000000) / 10_000_000, tz=timezone.utc)
    recycle_data = path.with_name("$R" + path.name[2:])
    return {
        "info_path": str(path),
        "recycle_path": str(recycle_data),
        "original_path": original,
        "size": size,
        "deleted_at": deleted_utc.astimezone().isoformat(timespec="seconds"),
        "deleted_timestamp": deleted_utc.timestamp(),
    }


def _selected(original: Path) -> bool:
    try:
        relative = original.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return False
    parts = relative.parts
    if len(parts) == 3 and parts[:2] == ("paper", "pdfs") and original.suffix.lower() == ".pdf":
        return True
    if len(parts) >= 3 and parts[:2] == ("data", "deep_read") and parts[2].startswith("PAPER_"):
        return True
    if relative.as_posix() in {
        "data/system/corpus_statistics.json",
        "outputs/pdf_rename_manifest.csv",
        "outputs/pdf_rename_manifest.json",
    }:
        return True
    return False


def discover() -> list[dict[str, Any]]:
    recycle_root = Path(r"C:\$Recycle.Bin") / _sid()
    threshold = INCIDENT_LOCAL.timestamp()
    candidates = []
    for info in recycle_root.glob("$I*"):
        try:
            row = _decode_info(info)
        except (OSError, UnicodeError, struct.error):
            continue
        if not row or row["deleted_timestamp"] < threshold:
            continue
        original = Path(row["original_path"])
        recycled = Path(row["recycle_path"])
        if _selected(original) and recycled.exists():
            row["kind"] = (
                "PDF" if original.suffix.lower() == ".pdf"
                else "DEEP_READ" if "deep_read" in original.parts
                else "METADATA"
            )
            candidates.append(row)
    rename_manifests = [
        row for row in candidates
        if Path(row["original_path"]).name == "pdf_rename_manifest.json"
    ]
    if rename_manifests:
        latest_manifest = max(rename_manifests, key=lambda row: row["deleted_timestamp"])
        manifest_path = Path(latest_manifest["recycle_path"])
    else:
        manifest_path = ROOT / "outputs" / "pdf_rename_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("FORMAL_RENAME_MANIFEST_NOT_FOUND_IN_INCIDENT_BATCH")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    formal_papers = payload.get("papers") or []
    formal_ids = {str(item.get("paper_id") or "") for item in formal_papers}
    formal_paths = {str(Path(str(item.get("new_path") or "")).resolve()).casefold() for item in formal_papers}
    if len(formal_ids) != 175 or len(formal_paths) != 175:
        raise RuntimeError(
            f"INCIDENT_FORMAL_WHITELIST_UNEXPECTED:ids={len(formal_ids)}:paths={len(formal_paths)}"
        )
    rows = []
    for row in candidates:
        original = Path(row["original_path"])
        if row["kind"] == "PDF" and str(original.resolve()).casefold() not in formal_paths:
            continue
        if row["kind"] == "DEEP_READ":
            relative = original.resolve().relative_to(ROOT.resolve())
            if len(relative.parts) < 3 or relative.parts[2] not in formal_ids:
                continue
        rows.append(row)
    # A few papers were downloaded again after the bad cleanup. Their later
    # failed artifacts have the same original path; restore the earliest
    # incident entry, which is the pre-incident formal deep-read directory.
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = row["original_path"].casefold()
        current = selected.get(key)
        if current is None or row["deleted_timestamp"] < current["deleted_timestamp"]:
            selected[key] = row
    return sorted(selected.values(), key=lambda row: row["original_path"].casefold())


def _backup_interrupted_state() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = ROOT / "backups" / f"interrupted_oa_incident_{stamp}"
    target.mkdir(parents=True, exist_ok=False)
    for relative in ("data/paper_manifest.jsonl", "data/pdf_files.jsonl"):
        source = ROOT / relative
        if source.exists():
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    for source in (ROOT / "paper" / "pdfs").glob("*.pdf"):
        destination = target / "paper" / "pdfs" / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    deep_root = ROOT / "data" / "deep_read"
    for source in deep_root.iterdir() if deep_root.exists() else []:
        if source.is_dir():
            destination = target / "data" / "deep_read" / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
    return target


def restore(rows: list[dict[str, Any]], *, create_backup: bool = True) -> dict[str, Any]:
    backup = _backup_interrupted_state() if create_backup else None
    restored = []
    skipped = []
    for row in rows:
        source = Path(row["recycle_path"])
        destination = Path(row["original_path"])
        if destination.exists():
            skipped.append(str(destination))
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        info = Path(row["info_path"])
        if info.exists():
            info.unlink()
        restored.append(str(destination))
    return {
        "backup_path": str(backup) if backup else "",
        "restored_count": len(restored),
        "skipped_existing_count": len(skipped),
        "restored": restored,
        "skipped": skipped,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--artifacts-only", action="store_true")
    args = parser.parse_args()
    rows = discover()
    if args.artifacts_only:
        rows = [row for row in rows if row["kind"] == "DEEP_READ"]
    by_kind = {kind: sum(row["kind"] == kind for row in rows) for kind in ("PDF", "DEEP_READ", "METADATA")}
    payload = {"mode": "apply" if args.apply else "dry-run", "selected_count": len(rows), "by_kind": by_kind}
    if args.apply:
        payload.update(restore(rows, create_backup=not args.artifacts_only))
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
