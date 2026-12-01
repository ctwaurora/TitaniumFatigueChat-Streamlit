"""Move this round's non-formal PDFs out of the formal watch directory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "literature_v1_expansion_20260809"
PDF_ROOT = (ROOT / "paper" / "pdfs").resolve()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    acquired_path = OUT / "acquired_fulltexts.csv"
    acquired = list(csv.DictReader(acquired_path.open("r", encoding="utf-8-sig", newline="")))
    manifest_path = ROOT / "data" / "paper_manifest.jsonl"
    assets_path = ROOT / "data" / "pdf_files.jsonl"
    manifest = _read_jsonl(manifest_path)
    assets = _read_jsonl(assets_path)
    by_id = {str(row.get("paper_id") or ""): row for row in manifest}
    formal_ids = {
        paper_id for paper_id, row in by_id.items()
        if row.get("library_status") == "FORMAL"
        and row.get("rag_status") == "INDEXED_STAGE3_UNIFIED"
    }
    actions = []
    for row in acquired:
        paper_id = str(row.get("paper_id") or "")
        if not paper_id or paper_id in formal_ids:
            continue
        record = by_id.get(paper_id) or {}
        status_path = ROOT / "data" / "deep_read" / paper_id / "extraction_status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
        source = Path(str(status.get("source_pdf_path") or record.get("canonical_pdf_path") or ""))
        if not source.is_file():
            continue
        resolved = source.resolve()
        try:
            resolved.relative_to(PDF_ROOT)
        except ValueError:
            continue
        actual_hash = _hash(resolved)
        expected_hash = str(row.get("file_hash_sha256") or "").lower()
        if expected_hash and actual_hash != expected_hash:
            raise RuntimeError(f"ACQUIRED_HASH_MISMATCH:{paper_id}")
        passed = str(row.get("quality_gate") or "") == "PASSED"
        bucket = "pending_formal" if passed else "failed"
        destination = (ROOT / "paper" / "quarantine" / "literature_v1_expansion_20260809" / bucket / resolved.name).resolve()
        try:
            destination.relative_to(ROOT.resolve())
        except ValueError as exc:
            raise RuntimeError("QUARANTINE_PATH_OUTSIDE_WORKSPACE") from exc
        actions.append({
            "paper_id": paper_id,
            "quality_gate": str(row.get("quality_gate") or ""),
            "source": str(resolved),
            "destination": str(destination),
            "sha256": actual_hash,
        })
    already_selected = {action["paper_id"] for action in actions}
    for paper_id, record in by_id.items():
        if not paper_id or paper_id in formal_ids or paper_id in already_selected:
            continue
        source = Path(str(record.get("canonical_pdf_path") or record.get("source_path") or ""))
        if not source.is_file():
            continue
        resolved = source.resolve()
        try:
            resolved.relative_to(PDF_ROOT)
        except ValueError:
            continue
        actual_hash = _hash(resolved)
        destination = (
            ROOT / "paper" / "quarantine" / "literature_v1_expansion_20260809"
            / "preexisting_nonformal" / resolved.name
        ).resolve()
        actions.append({
            "paper_id": paper_id,
            "quality_gate": "PREEXISTING_NONFORMAL",
            "source": str(resolved),
            "destination": str(destination),
            "sha256": actual_hash,
        })
    if args.apply:
        path_updates = {}
        for action in actions:
            source = Path(action["source"])
            destination = Path(action["destination"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if _hash(destination) != action["sha256"]:
                    raise RuntimeError(f"QUARANTINE_COLLISION:{destination}")
                source.unlink()
            else:
                shutil.move(str(source), str(destination))
            path_updates[action["paper_id"]] = str(destination)
            status_path = ROOT / "data" / "deep_read" / action["paper_id"] / "extraction_status.json"
            if status_path.is_file():
                status = json.loads(status_path.read_text(encoding="utf-8"))
                status["source_pdf_path"] = str(destination)
                temporary = status_path.with_suffix(status_path.suffix + ".tmp")
                temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                temporary.replace(status_path)
        for collection in (manifest, assets):
            for record in collection:
                destination = path_updates.get(str(record.get("paper_id") or ""))
                if not destination:
                    continue
                for key in ("canonical_pdf_path", "source_path"):
                    if key in record:
                        record[key] = destination
        _write_jsonl(manifest_path, manifest)
        _write_jsonl(assets_path, assets)
    report = {
        "mode": "apply" if args.apply else "dry_run",
        "action_count": len(actions),
        "pending_formal_count": sum(row["quality_gate"] == "PASSED" for row in actions),
        "failed_count": sum(row["quality_gate"] != "PASSED" for row in actions),
        "actions": actions,
    }
    (OUT / "quarantine_actions.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "actions"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
