"""Recycle only newly downloaded PDFs that are outside the formal RAG whitelist."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from scripts.finalize_formal_library import send_to_recycle_bin
from src.metadata_gate import atomic_jsonl, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "literature_expansion_20260806"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_path(value: str) -> Path | None:
    if not value:
        return None
    path = Path(value).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError:
        return None
    return path


def filter_jsonl(path: Path, targets: set[str]) -> int:
    if not path.exists():
        return 0
    rows = read_jsonl(path)
    kept = [
        row for row in rows
        if not any(str(row.get(key) or "") in targets for key in (
            "paper_id", "canonical_paper_id", "source_record_id", "duplicate_of"
        ))
    ]
    atomic_jsonl(path, kept)
    return len(rows) - len(kept)


def filter_csv(path: Path, targets: set[str]) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    kept = [
        row for row in rows
        if not any(str(row.get(key) or "") in targets for key in (
            "paper_id", "canonical_paper_id", "source_record_id", "duplicate_of"
        ))
    ]
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(kept)
    temp.replace(path)
    return len(rows) - len(kept)


def discover_targets() -> tuple[set[str], list[dict[str, object]], set[str]]:
    manifest_path = ROOT / "data/paper_manifest.jsonl"
    manifest = read_jsonl(manifest_path)
    rag = json.loads((ROOT / "data/rag/manifest.json").read_text(encoding="utf-8"))
    formal = {str(value) for value in rag.get("paper_ids") or []}
    records: list[dict[str, object]] = []
    targets: set[str] = set()
    referenced: set[Path] = set()
    for row in manifest:
        paper_id = str(row.get("paper_id") or "")
        path = safe_path(str(row.get("canonical_pdf_path") or ""))
        if path:
            referenced.add(path)
        if path and path.is_file() and paper_id not in formal:
            digest = sha256(path)
            records.append({"paper_id": paper_id, "title": row.get("title") or "", "path": str(path), "sha256": digest, "formal_sha_match": False})
            targets.add(paper_id)
    for path in sorted((ROOT / "paper/pdfs").glob("*.pdf")):
        if path.resolve() not in referenced:
            records.append({"paper_id": "ORPHAN_PDF", "title": "", "path": str(path.resolve()), "sha256": sha256(path), "formal_sha_match": False})
    formal_hashes = {
        str(row.get("file_hash_sha256") or "").lower()
        for row in manifest
        if str(row.get("paper_id") or "") in formal
    }
    for record in records:
        record["formal_sha_match"] = str(record["sha256"]).lower() in formal_hashes
    return targets, records, formal


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    targets, records, formal = discover_targets()
    if any(record["formal_sha_match"] for record in records):
        raise RuntimeError("FORMAL_PDF_HASH_COLLISION_BLOCKED")
    target_ids = {str(record["paper_id"]) for record in records if record["paper_id"] != "ORPHAN_PDF"}
    backup = ROOT / "backups" / ("literature_expansion_cleanup_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    if args.apply:
        backup.mkdir(parents=True, exist_ok=False)
        for relative in ("data/paper_manifest.jsonl", "data/pdf_files.jsonl", "data/duplicate_records.jsonl", "data/evidence/trusted_evidence.csv", "data/evidence/condition_evidence_records.jsonl"):
            source = ROOT / relative
            if source.exists():
                target = backup / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        for record in records:
            path = Path(str(record["path"]))
            if path.exists():
                send_to_recycle_bin(path, base_dir=ROOT)
            if record["paper_id"] != "ORPHAN_PDF":
                deep = ROOT / "data/deep_read" / str(record["paper_id"])
                if deep.exists():
                    send_to_recycle_bin(deep, base_dir=ROOT)
        manifest = [row for row in read_jsonl(ROOT / "data/paper_manifest.jsonl") if str(row.get("paper_id") or "") not in target_ids]
        atomic_jsonl(ROOT / "data/paper_manifest.jsonl", manifest)
        for relative in ("data/pdf_files.jsonl", "data/duplicate_records.jsonl", "data/evidence/condition_evidence_records.jsonl"):
            filter_jsonl(ROOT / relative, target_ids)
        for relative in ("data/evidence/trusted_evidence.csv", "data/evidence_snippets.csv", "data/scientific_artifact_index.csv"):
            filter_csv(ROOT / relative, target_ids)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "apply" if args.apply else "dry_run",
        "formal_rag_count_protected": len(formal),
        "target_pdf_count": len(records),
        "target_paper_count": len(target_ids),
        "targets": records,
        "recycle_bin": "SUCCESS" if args.apply else "NOT_RUN",
        "backup": str(backup) if args.apply else "",
    }
    (OUT / "nonformal_pdf_cleanup.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "nonformal_pdf_cleanup.md").write_text(
        "# 非正式 RAG PDF 清理\n\n"
        f"模式：{report['mode']}\n正式 RAG 白名单保护：{len(formal)} 篇\n"
        f"目标 PDF：{len(records)} 个；目标文献记录：{len(target_ids)} 条\n"
        f"回收站：{report['recycle_bin']}\n\n"
        "每个目标均已在执行前核验 SHA-256，不与正式 PDF 共用哈希。\n",
        encoding="utf-8",
    )
    print(json.dumps({"mode": report["mode"], "target_pdf_count": len(records), "target_paper_count": len(target_ids), "formal_rag_protected": len(formal)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
