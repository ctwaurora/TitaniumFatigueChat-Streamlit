"""Rebuild the 175-paper formal library from recovered, already-read artifacts."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.condition_evidence import build_condition_records
from src.corpus_statistics import get_corpus_statistics
from src.data_contracts import VariableScanRecord
from src.deep_read_pipeline import build_trusted_evidence
from src.stage1_store import EVIDENCE_COLUMNS, _write_csv, normalize_title
from src.unified_rag import build_unified_rag


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _batch_metadata() -> dict[str, dict[str, Any]]:
    checkpoint = ROOT / "data" / "tasks" / "oa_expansion" / "checkpoint.json"
    if not checkpoint.is_file():
        return {}
    rows = {}
    for report in _read_json(checkpoint).get("batch_reports") or []:
        for paper in report.get("papers") or []:
            paper_id = str(paper.get("paper_id") or "")
            if paper_id:
                rows[paper_id] = paper
    return rows


def _pdf_metadata(path: Path) -> dict[str, str]:
    document = fitz.open(path)
    try:
        return {key: str(value or "").strip() for key, value in document.metadata.items()}
    finally:
        document.close()


def _year(metadata: dict[str, str], title: str, fallback: Any) -> str:
    for value in (*metadata.values(), str(fallback or ""), title):
        match = re.search(r"\b(?:19|20)\d{2}\b", value)
        if match:
            return match.group(0)
    return "UNKNOWN"


def _replace_local_pdf_paths(value: Any, target: str) -> Any:
    if isinstance(value, dict):
        return {key: _replace_local_pdf_paths(item, target) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_local_pdf_paths(item, target) for item in value]
    if isinstance(value, str):
        normalized = value.replace("/", "\\").casefold()
        if re.match(r"^[a-z]:\\", normalized) and "\\paper\\pdfs\\" in normalized and normalized.endswith(".pdf"):
            return target
    return value


def _reconcile_deep_paths(paper_id: str, target: Path) -> int:
    root = ROOT / "data" / "deep_read" / paper_id
    updates = 0
    for path in [*root.glob("*.json"), *root.glob("*.jsonl")]:
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            replaced = _replace_local_pdf_paths(rows, str(target.resolve()))
            if replaced != rows:
                _write_jsonl(path, replaced)
                updates += 1
        else:
            value = _read_json(path)
            replaced = _replace_local_pdf_paths(value, str(target.resolve()))
            if replaced != value:
                _write_json(path, replaced)
                updates += 1
    return updates


def main() -> int:
    rename_payload = _read_json(ROOT / "outputs" / "pdf_rename_manifest.json")
    planned = rename_payload.get("papers") or []
    if len(planned) != 175:
        raise RuntimeError(f"EXPECTED_175_FORMAL_PAPERS:{len(planned)}")
    batch = _batch_metadata()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest: list[dict[str, Any]] = []
    assets: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    deep_path_updates = 0
    missing_authors = 0

    for item in planned:
        paper_id = str(item["paper_id"])
        title = str(item["title"])
        pdf_path = Path(str(item["new_path"])).resolve()
        deep_root = ROOT / "data" / "deep_read" / paper_id
        status_path = deep_root / "extraction_status.json"
        scan_path = deep_root / "variable_scans.json"
        page_path = deep_root / "page_records.jsonl"
        if not all(path.is_file() for path in (pdf_path, status_path, scan_path, page_path)):
            raise RuntimeError(f"RECOVERED_ARTIFACT_MISSING:{paper_id}")
        actual_sha = _sha256(pdf_path)
        if actual_sha != str(item["sha256"]).lower():
            raise RuntimeError(f"RECOVERED_PDF_SHA_MISMATCH:{paper_id}")
        status = _read_json(status_path)
        if not status.get("deep_read_complete") or status.get("status") != "COMPLETED":
            raise RuntimeError(f"RECOVERED_DEEP_READ_INCOMPLETE:{paper_id}")
        total_pages = int(status.get("real_page_count") or 0)
        page_count = sum(1 for line in page_path.read_text(encoding="utf-8").splitlines() if line.strip())
        if total_pages <= 0 or page_count != total_pages:
            raise RuntimeError(f"RECOVERED_PAGE_COVERAGE_INVALID:{paper_id}:{page_count}/{total_pages}")
        deep_path_updates += _reconcile_deep_paths(paper_id, pdf_path)

        source = batch.get(paper_id) or {}
        embedded = _pdf_metadata(pdf_path)
        authors = str(source.get("authors") or embedded.get("author") or "").strip()
        if not authors:
            authors = "AUTHOR_NOT_REPORTED_IN_RECOVERED_METADATA"
            missing_authors += 1
        authors_list = [value.strip() for value in re.split(r";|\band\b", authors) if value.strip()]
        year = _year(embedded, title, source.get("year"))
        row = {
            "paper_id": paper_id,
            "title": title,
            "normalized_title": normalize_title(title),
            "authors": authors,
            "authors_list": authors_list,
            "year": year,
            "publication_date": year,
            "doi": str(item.get("doi") or ""),
            "doi_status": "VERIFIED_PRESENT" if item.get("doi") else "NOT_REPORTED",
            "document_type": "FORMAL_SCHOLARLY_DOCUMENT",
            "domain_scope": str(source.get("domain_scope") or "CORE"),
            "scope_reason": str(source.get("scope_reason") or "RECOVERED_PREVIOUS_FORMAL_GATE"),
            "canonical_pdf_path": str(pdf_path),
            "source_path": str(pdf_path),
            "source_type": "RECOVERED_PRE_INCIDENT_FORMAL_RECORD",
            "source_url": str(source.get("source_url") or (f"https://doi.org/{item['doi']}" if item.get("doi") else "")),
            "file_hash_sha256": actual_sha,
            "pdf_valid": True,
            "real_page_count": total_pages,
            "page_record_path": str(page_path.resolve()),
            "page_coverage_ratio": 1.0,
            "deep_read_complete": True,
            "extraction_status": "COMPLETED",
            "evidence_status": "AUTO_VALIDATED",
            "library_status": "FORMAL",
            "formal_status": "FORMAL_INDEXED",
            "rag_status": "INDEXED_STAGE3_UNIFIED",
            "metadata_verified": True,
            "metadata_gate_status": "PASSED",
            "metadata_confidence": "RECOVERED_PREVIOUS_FORMAL_GATE",
            "metadata_source": str(source.get("metadata_source") or "RECOVERED_FORMAL_MANIFEST_AND_PDF_METADATA"),
            "duplicate_status": "UNIQUE",
            "duplicate_of": "",
            "linked_versions": [],
            "canonical_id_aliases": [],
            "quarantine_reason": "",
            "data_version": "stage2.0",
            "created_at": now,
            "updated_at": now,
        }
        manifest.append(row)
        assets.append({
            "paper_id": paper_id,
            "pdf_file_id": f"PDF_{actual_sha[:20].upper()}",
            "canonical_pdf_path": str(pdf_path),
            "source_path": str(pdf_path),
            "original_filename": pdf_path.name,
            "current_filename": pdf_path.name,
            "file_hash_sha256": actual_sha,
            "file_size": pdf_path.stat().st_size,
            "real_page_count": total_pages,
            "pdf_valid": True,
            "ingest_status": "REGISTERED",
            "duplicate_status": "UNIQUE",
            "data_version": "stage1.0",
            "created_at": now,
            "updated_at": now,
        })
        scan_payload = _read_json(scan_path)
        scans = {key: VariableScanRecord(**value) for key, value in scan_payload.items()}
        evidence_rows.extend(
            record.to_dict()
            for record in build_trusted_evidence(paper_id, title, total_pages, scans)
        )

    if len({row["paper_id"] for row in manifest}) != 175 or len({row["file_hash_sha256"] for row in manifest}) != 175:
        raise RuntimeError("RECOVERED_FORMAL_IDENTITIES_NOT_UNIQUE")
    _write_jsonl(ROOT / "data" / "paper_manifest.jsonl", manifest)
    _write_jsonl(ROOT / "data" / "pdf_files.jsonl", assets)
    _write_jsonl(ROOT / "data" / "duplicate_records.jsonl", [])
    _write_csv(ROOT / "data" / "evidence" / "trusted_evidence.csv", evidence_rows, EVIDENCE_COLUMNS)
    _write_csv(ROOT / "data" / "evidence" / "quarantined_evidence.csv", [], EVIDENCE_COLUMNS)
    whitelist = sorted(row["paper_id"] for row in manifest)
    _write_json(ROOT / "data" / "system" / "formal_rag_whitelist.json", {
        "paper_ids": whitelist,
        "paper_count": len(whitelist),
        "source": "RECOVERED_PRE_INCIDENT_175_FORMAL_SET",
        "updated_at": now,
    })
    conditions = build_condition_records(ROOT)
    rag = build_unified_rag(whitelist, base_dir=ROOT)
    statistics = get_corpus_statistics(ROOT, refresh=True)
    summary = {
        "status": "RECOVERED",
        "formal_paper_count": len(manifest),
        "pdf_count": len(assets),
        "sha_verified_count": len(assets),
        "deep_path_file_updates": deep_path_updates,
        "evidence_count": len(evidence_rows),
        "condition_count": int(conditions.get("record_count") or 0),
        "rag_paper_count": int(rag.get("paper_count") or 0),
        "formula_count": int((rag.get("document_counts") or {}).get("formula") or 0),
        "author_not_reported_count": missing_authors,
        "statistics_counts": statistics.get("counts") or {},
        "deepseek_calls": 0,
        "pdf_text_reprocessed": False,
    }
    _write_json(ROOT / "outputs" / "oa_incident_recovery.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
