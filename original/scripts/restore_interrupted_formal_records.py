"""Recover two formal records removed by an interrupted stale-whitelist run."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.finalize_formal_library import apply_plan, build_plan
from src.condition_evidence import build_condition_records
from src.corpus_statistics import get_corpus_statistics
from src.data_contracts import VariableScanRecord
from src.deep_read_pipeline import build_trusted_evidence
from src.stage1_store import upsert_trusted_evidence
from src.unified_rag import build_unified_rag


RECOVER = (
    {
        "paper_id": "PAPER_C0693734E4E912C2",
        "title": "On the mechanical behaviour of titanium alloy TiAl6V4 manufactured by selective laser melting: Fatigue resistance and crack growth performance",
        "authors_list": ["S. Leuders", "M. Thone", "A. Riemer", "T. Niendorf", "T. Troster", "H.A. Richard", "H.J. Maier"],
        "year": "2013",
        "doi": "10.1016/j.ijfatigue.2012.11.011",
        "journal": "International Journal of Fatigue",
        "document_type": "RESEARCH_ARTICLE",
        "domain_scope": "CORE",
        "scope_reason": "DIRECT_TI64_FATIGUE_AND_CRACK_GROWTH",
        "pdf_name": "PDF_7622035E484580ACD303.pdf",
        "sha256": "7622035e484580acd30398c2e961c550c05fd475abf4b77be9abab4f31c87ee1",
        "pages": 8,
    },
    {
        "paper_id": "PAPER_BAE4C732B7AC315F",
        "title": "Fatigue Behavior of Porous Ti-6Al-4V Made by Laser-Engineered Net Shaping",
        "authors_list": ["Nima Razavi", "Giancarlo G. Bordonaro", "Paolo Ferro", "Jan Torgersen", "Filippo Berto"],
        "year": "2018",
        "doi": "10.3390/ma11020284",
        "journal": "Materials",
        "document_type": "RESEARCH_ARTICLE",
        "domain_scope": "CORE",
        "scope_reason": "DIRECT_TI64_FATIGUE",
        "pdf_name": "PDF_F90111ED6204E0B609C3.pdf",
        "sha256": "f90111ed6204e0b609c3b942b72ce7601b2edc117be609cee6fa5ea5619e3463",
        "pages": 8,
    },
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temp.replace(path)


def _write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> int:
    manifest_path = ROOT / "data" / "paper_manifest.jsonl"
    pdf_path = ROOT / "data" / "pdf_files.jsonl"
    manifest = _read_jsonl(manifest_path)
    assets = _read_jsonl(pdf_path)
    by_id = {str(row.get("paper_id") or ""): row for row in manifest}
    asset_by_id = {str(row.get("paper_id") or ""): row for row in assets}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    recovered_evidence = 0

    for item in RECOVER:
        paper_id = item["paper_id"]
        canonical_pdf = (ROOT / "paper" / "pdfs" / item["pdf_name"]).resolve()
        deep_root = ROOT / "data" / "deep_read" / paper_id
        if not canonical_pdf.is_file() or not (deep_root / "extraction_status.json").is_file():
            raise RuntimeError(f"Missing recovered asset for {paper_id}")
        import hashlib

        actual_sha = hashlib.sha256(canonical_pdf.read_bytes()).hexdigest()
        if actual_sha != item["sha256"]:
            raise RuntimeError(f"Recovered PDF SHA mismatch for {paper_id}")
        authors = "; ".join(item["authors_list"])
        row = {
            "paper_id": paper_id,
            "title": item["title"],
            "normalized_title": " ".join(item["title"].casefold().replace("-", " ").split()),
            "authors": authors,
            "authors_list": item["authors_list"],
            "year": item["year"],
            "publication_date": item["year"],
            "publication_title": item["journal"],
            "doi": item["doi"],
            "doi_status": "VERIFIED_PRESENT",
            "document_type": item["document_type"],
            "domain_scope": item["domain_scope"],
            "scope_reason": item["scope_reason"],
            "canonical_pdf_path": str(canonical_pdf),
            "source_path": str(canonical_pdf),
            "source_type": "RECOVERED_ORIGINAL_FORMAL_RECORD",
            "source_url": f"https://doi.org/{item['doi']}",
            "file_hash_sha256": item["sha256"],
            "pdf_valid": True,
            "real_page_count": item["pages"],
            "page_record_path": str((deep_root / "page_records.jsonl").resolve()),
            "page_coverage_ratio": 1.0,
            "deep_read_complete": True,
            "extraction_status": "COMPLETED",
            "evidence_status": "AUTO_VALIDATED",
            "library_status": "FORMAL",
            "formal_status": "FORMAL_INDEXED",
            "rag_status": "INDEXED_STAGE3_UNIFIED",
            "metadata_verified": True,
            "metadata_gate_status": "PASSED",
            "metadata_confidence": "VERIFIED_API_PDF_MATCH",
            "metadata_source": "CROSSREF_AND_PDF_FRONT_MATTER",
            "metadata_sources": ["Crossref", "PDF_FRONT_MATTER"],
            "duplicate_status": "UNIQUE",
            "duplicate_of": "",
            "linked_versions": [],
            "canonical_id_aliases": [],
            "quarantine_reason": "",
            "data_version": "stage2.0",
            "created_at": now,
            "updated_at": now,
        }
        by_id[paper_id] = row
        asset_by_id[paper_id] = {
            "paper_id": paper_id,
            "pdf_file_id": f"PDF_{item['sha256'][:20].upper()}",
            "canonical_pdf_path": str(canonical_pdf),
            "source_path": str(canonical_pdf),
            "original_filename": item["pdf_name"],
            "file_hash_sha256": item["sha256"],
            "file_size": canonical_pdf.stat().st_size,
            "real_page_count": item["pages"],
            "pdf_valid": True,
            "ingest_status": "REGISTERED",
            "duplicate_status": "UNIQUE",
            "data_version": "stage1.0",
            "created_at": now,
            "updated_at": now,
        }

        scan_payload = json.loads((deep_root / "variable_scans.json").read_text(encoding="utf-8"))
        scans = {key: VariableScanRecord(**value) for key, value in scan_payload.items()}
        evidence = build_trusted_evidence(paper_id, item["title"], item["pages"], scans)
        result = upsert_trusted_evidence(
            [record.to_dict() for record in evidence],
            paper_id=paper_id,
            total_pages=item["pages"],
            title=item["title"],
            base_dir=ROOT,
        )
        recovered_evidence += int(result.get("record_count") or len(evidence))

    _write_jsonl(manifest_path, list(by_id.values()))
    _write_jsonl(pdf_path, list(asset_by_id.values()))
    formal = {
        paper_id for paper_id, row in by_id.items()
        if row.get("library_status") == "FORMAL"
        and row.get("rag_status") == "INDEXED_STAGE3_UNIFIED"
        and row.get("pdf_valid") is True
    }
    _write_json(ROOT / "data" / "system" / "formal_rag_whitelist.json", {
        "paper_ids": sorted(formal),
        "paper_count": len(formal),
        "source": "RECOVERED_DYNAMIC_FORMAL_WHITELIST",
        "updated_at": now,
    })
    cleanup = apply_plan(ROOT, build_plan(ROOT))
    conditions = build_condition_records(ROOT)
    rag = build_unified_rag(sorted(formal), base_dir=ROOT)
    stats = get_corpus_statistics(ROOT, refresh=True)
    summary = {
        "status": "RECOVERED",
        "recovered_paper_ids": [item["paper_id"] for item in RECOVER],
        "formal_count": len(formal),
        "recovered_evidence_count": recovered_evidence,
        "condition_record_count": conditions.get("condition_record_count"),
        "rag_paper_count": rag.get("paper_count"),
        "pdf_count": stats.get("counts", {}).get("pdf_file_count"),
        "cleanup": cleanup,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
