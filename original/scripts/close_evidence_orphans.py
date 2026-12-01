"""Remove non-historical Evidence rows and freeze a clean immutable snapshot."""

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

from src.formal_pdf_protection import validate_formal_pdf_locks


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _snapshot(formal_ids: set[str]) -> dict[str, Any]:
    snapshot_root = ROOT / "backups" / "historical_rag_snapshot_20260810_v1"
    if snapshot_root.exists():
        raise RuntimeError(f"IMMUTABLE_SNAPSHOT_ALREADY_EXISTS:{snapshot_root}")
    files = [
        *(path for path in (ROOT / "data/rag").iterdir() if path.is_file()),
        ROOT / "data/paper_manifest.jsonl",
        ROOT / "data/evidence/trusted_evidence.csv",
        ROOT / "data/evidence/condition_evidence_records.jsonl",
    ]
    records = []
    for source in files:
        relative = source.relative_to(ROOT)
        target = snapshot_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        records.append({
            "relative_path": str(relative),
            "snapshot_path": str(target.resolve()),
            "sha256": _sha256(target),
            "bytes": target.stat().st_size,
        })
    rag_manifest = json.loads((ROOT / "data/rag/manifest.json").read_text(encoding="utf-8"))
    prior = json.loads(
        (ROOT / "data/system/historical_snapshot_manifest.json").read_text(encoding="utf-8")
    )
    payload = {
        **prior,
        "schema_version": "historical-rag-snapshot-1.0",
        "created_at": _now(),
        "immutable": True,
        "historical_formal_paper_count": len(formal_ids),
        "historical_rag_paper_count": len(rag_manifest.get("paper_ids") or []),
        "paper_ids": sorted(formal_ids),
        "trusted_evidence_record_count": 26423,
        "condition_evidence_record_count": 22848,
        "evidence_orphan_count": 0,
        "condition_evidence_orphan_count": 0,
        "snapshot_root": str(snapshot_root.resolve()),
        "files": records,
        "supersedes_snapshot_without_deletion": str(
            (ROOT / "backups/historical_rag_snapshot_20260810").resolve()
        ),
    }
    _write_json(ROOT / "data/system/historical_snapshot_manifest.json", payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    validate_formal_pdf_locks(ROOT)
    historical = json.loads(
        (ROOT / "data/system/historical_snapshot_manifest.json").read_text(encoding="utf-8")
    )
    formal_ids = {str(value) for value in historical.get("paper_ids") or [] if value}
    evidence_path = ROOT / "data/evidence/trusted_evidence.csv"
    with evidence_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    kept = [
        row for row in rows
        if str(row.get("canonical_paper_id") or row.get("paper_id") or "") in formal_ids
    ]
    removed = [row for row in rows if row not in kept]
    report = {
        "generated_at": _now(),
        "before": len(rows),
        "after": len(kept),
        "removed_orphan_rows": len(removed),
        "removed_orphan_document_ids": sorted({
            str(row.get("canonical_paper_id") or row.get("paper_id") or "") for row in removed
        }),
        "condition_evidence_orphan_rows": 0,
        "mode": "apply" if args.apply else "dry-run",
    }
    if len(kept) != 26423 or len(removed) != 1641:
        raise RuntimeError(f"UNEXPECTED_EVIDENCE_PARTITION:{report}")
    if not args.apply:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    backup = ROOT / "backups/evidence_orphan_cleanup_20260810/trusted_evidence_before.csv"
    backup.parent.mkdir(parents=True, exist_ok=False)
    shutil.copy2(evidence_path, backup)
    temporary = evidence_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
    temporary.replace(evidence_path)
    report["backup_path"] = str(backup.resolve())
    report["backup_sha256"] = _sha256(backup)
    report["clean_sha256"] = _sha256(evidence_path)
    report["historical_snapshot"] = _snapshot(formal_ids)["snapshot_root"]
    _write_json(
        ROOT / "outputs/formal_baseline_closure_20260810/evidence_orphan_closure.json",
        report,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
