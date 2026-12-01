"""Move unlocked paper-readiness downloads out of the Formal PDF directory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.formal_pdf_protection import load_formal_pdf_lock, validate_formal_pdf_locks


PDF_ROOT = (ROOT / "paper/pdfs").resolve()
QUARANTINE_ROOT = (
    ROOT / "paper/quarantine/paper_readiness_finalization_20260810"
).resolve()
REPORT = ROOT / "outputs/paper_readiness_finalization/phase2_quarantine_actions.json"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _acquired_gate_by_id() -> dict[str, str]:
    path = ROOT / "outputs/paper_readiness_finalization/phase2_expansion/acquired_fulltexts.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {
            str(row.get("paper_id") or ""): str(row.get("quality_gate") or "")
            for row in csv.DictReader(handle)
            if row.get("paper_id")
        }


def plan_actions() -> list[dict[str, Any]]:
    validate_formal_pdf_locks(ROOT, require_lock=True)
    lock = load_formal_pdf_lock(ROOT)
    locked_paths = {
        Path(str(row.get("canonical_path") or "")).resolve()
        for row in lock.get("documents") or []
        if row.get("formal") is True and row.get("canonical_path")
    }
    manifest = _read_jsonl(ROOT / "data/paper_manifest.jsonl")
    by_path = {
        Path(str(row.get("canonical_pdf_path") or "")).resolve(): row
        for row in manifest
        if row.get("canonical_pdf_path")
    }
    gate_by_id = _acquired_gate_by_id()
    actions: list[dict[str, Any]] = []
    for source in sorted(PDF_ROOT.glob("*.pdf")):
        resolved = source.resolve()
        if resolved in locked_paths:
            continue
        resolved.relative_to(PDF_ROOT)
        record = by_path.get(resolved)
        if record is None:
            raise RuntimeError(f"UNLOCKED_PDF_WITHOUT_MANIFEST:{resolved}")
        paper_id = str(record.get("paper_id") or "")
        if record.get("library_status") == "FORMAL":
            raise RuntimeError(f"UNLOCKED_FORMAL_PDF_DENIED:{paper_id}:{resolved}")
        actual_hash = _sha256(resolved)
        expected_hash = str(record.get("file_hash_sha256") or "").lower()
        if not expected_hash or actual_hash != expected_hash:
            raise RuntimeError(f"UNLOCKED_PDF_HASH_MISMATCH:{paper_id}:{resolved}")
        gate = gate_by_id.get(paper_id, "NOT_LOGGED_AS_ACQUIRED")
        bucket = "pending_formal" if gate == "PASSED" else "failed_or_partial"
        destination = (QUARANTINE_ROOT / bucket / source.name).resolve()
        destination.relative_to(ROOT.resolve())
        actions.append(
            {
                "paper_id": paper_id,
                "source": str(resolved),
                "destination": str(destination),
                "sha256": actual_hash,
                "quality_gate": gate,
                "library_status": record.get("library_status"),
            }
        )
    return actions


def apply_actions(actions: list[dict[str, Any]]) -> None:
    manifest_path = ROOT / "data/paper_manifest.jsonl"
    assets_path = ROOT / "data/pdf_files.jsonl"
    manifest = _read_jsonl(manifest_path)
    assets = _read_jsonl(assets_path)
    destination_by_id: dict[str, str] = {}
    for action in actions:
        source = Path(action["source"]).resolve()
        destination = Path(action["destination"]).resolve()
        source.relative_to(PDF_ROOT)
        destination.relative_to(QUARANTINE_ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if _sha256(destination) != action["sha256"]:
                raise RuntimeError(f"QUARANTINE_COLLISION:{destination}")
            source.unlink()
        else:
            shutil.move(str(source), str(destination))
        destination_by_id[action["paper_id"]] = str(destination)
        status_path = ROOT / "data/deep_read" / action["paper_id"] / "extraction_status.json"
        if status_path.is_file():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            status["local_pdf_path"] = str(destination)
            status["source_pdf_path"] = str(destination)
            _write_json(status_path, status)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for row in manifest:
        paper_id = str(row.get("paper_id") or "")
        destination = destination_by_id.get(paper_id)
        if not destination:
            continue
        row["canonical_pdf_path"] = destination
        row["quarantine_reason"] = "PAPER_READINESS_NOT_PROMOTED"
        row["quarantined_at"] = timestamp
        row["updated_at"] = timestamp
    for row in assets:
        destination = destination_by_id.get(str(row.get("paper_id") or ""))
        if destination:
            row["canonical_pdf_path"] = destination
            row["updated_at"] = timestamp
    _write_jsonl(manifest_path, manifest)
    _write_jsonl(assets_path, assets)
    validate_formal_pdf_locks(ROOT, require_lock=True)
    remaining = [path for path in PDF_ROOT.glob("*.pdf") if path.resolve() not in {
        Path(str(row.get("canonical_path") or "")).resolve()
        for row in load_formal_pdf_lock(ROOT).get("documents") or []
        if row.get("canonical_path")
    }]
    if remaining:
        raise RuntimeError("UNLOCKED_PDFS_REMAIN:" + ",".join(map(str, remaining)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    actions = plan_actions()
    if args.apply:
        apply_actions(actions)
    payload = {
        "schema_version": "paper-readiness-quarantine-v1.0",
        "mode": "apply" if args.apply else "dry_run",
        "action_count": len(actions),
        "formal_pdf_count_after": len(list(PDF_ROOT.glob("*.pdf"))) if args.apply else None,
        "actions": actions,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    _write_json(REPORT, payload)
    print(json.dumps({key: value for key, value in payload.items() if key != "actions"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
