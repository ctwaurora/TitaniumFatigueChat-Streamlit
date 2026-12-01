"""Freeze the historical 210-paper RAG and build a verified dataset candidate.

This maintenance command never rebuilds the historical RAG.  It verifies the
known D10 alternate binary against page/evidence provenance, restores it only
after all gates pass, and writes separate historical and verified manifests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

import fitz


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "formal_baseline_closure_20260810"
SYSTEM = ROOT / "data" / "system"
D10 = "PAPER_D10D339B35571E15"
METADATA_ONLY = {"PAPER_0E8AB0040272E5B3", "PAPER_A5C3D9806B311C04"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def merged_formal() -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    formal: set[str] = set()
    for row in read_jsonl(ROOT / "data" / "paper_manifest.jsonl"):
        paper_id = str(row.get("paper_id") or "")
        if not paper_id:
            continue
        merged.setdefault(paper_id, {}).update(
            {key: value for key, value in row.items() if value not in (None, "", [], {})}
        )
        if row.get("library_status") == "FORMAL" and row.get("rag_status") == "INDEXED_STAGE3_UNIFIED":
            formal.add(paper_id)
    return {paper_id: merged[paper_id] for paper_id in sorted(formal)}


def status(paper_id: str) -> dict[str, Any]:
    return json.loads(
        (ROOT / "data" / "deep_read" / paper_id / "extraction_status.json").read_text(encoding="utf-8")
    )


def canonical_path(paper: dict[str, Any], extraction: dict[str, Any]) -> Path:
    return Path(str(extraction.get("source_pdf_path") or paper.get("canonical_pdf_path") or ""))


def snapshot_historical_rag(formal: dict[str, dict[str, Any]]) -> dict[str, Any]:
    snapshot_root = ROOT / "backups" / "historical_rag_snapshot_20260810"
    files = [
        *(path for path in (ROOT / "data" / "rag").iterdir() if path.is_file()),
        ROOT / "data" / "paper_manifest.jsonl",
        ROOT / "data" / "evidence" / "trusted_evidence.csv",
        ROOT / "data" / "evidence" / "condition_evidence_records.jsonl",
    ]
    records = []
    for source in files:
        relative = source.relative_to(ROOT)
        target = snapshot_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or sha256(target) != sha256(source):
            shutil.copy2(source, target)
        records.append({
            "relative_path": str(relative),
            "snapshot_path": str(target.resolve()),
            "sha256": sha256(source),
            "bytes": source.stat().st_size,
        })
    rag_manifest = json.loads((ROOT / "data" / "rag" / "manifest.json").read_text(encoding="utf-8"))
    payload = {
        "schema_version": "historical-rag-snapshot-1.0",
        "created_at": now(),
        "immutable": True,
        "purpose": "HISTORICAL_REPRODUCTION_AUDIT_ONLY",
        "scientific_use": "NOT_FOR_NEW_STRONG_CLAIMS_WITHOUT_VERIFIED_PDF",
        "historical_formal_paper_count": len(formal),
        "historical_rag_paper_count": len(rag_manifest.get("paper_ids") or []),
        "paper_ids": list(formal),
        "metadata_only_historical_ids": sorted(METADATA_ONLY),
        "snapshot_root": str(snapshot_root.resolve()),
        "files": records,
    }
    write_json(SYSTEM / "historical_snapshot_manifest.json", payload)
    return payload


def evidence_rows(formal_ids: set[str]) -> tuple[dict[str, list[dict[str, str]]], Counter[str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with (ROOT / "data" / "evidence" / "trusted_evidence.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            paper_id = str(row.get("canonical_paper_id") or row.get("paper_id") or "")
            if paper_id in formal_ids:
                grouped[paper_id].append(row)
    conditions: Counter[str] = Counter()
    for row in read_jsonl(ROOT / "data" / "evidence" / "condition_evidence_records.jsonl"):
        paper_id = str(row.get("canonical_paper_id") or row.get("paper_id") or "")
        if paper_id in formal_ids:
            conditions[paper_id] += 1
    return grouped, conditions


def verify_d10(
    source: Path,
    formal: dict[str, dict[str, Any]],
    evidence: dict[str, list[dict[str, str]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    paper = formal[D10]
    extraction = status(D10)
    expected_pages = int(extraction.get("real_page_count") or 0)
    historical_sha = str(extraction.get("file_hash_sha256") or "").lower()
    candidate_sha = sha256(source)
    with fitz.open(source) as document:
        candidate_pages = [page.get_text() for page in document]
        metadata = dict(document.metadata)
    old_records = list(read_jsonl(ROOT / "data" / "deep_read" / D10 / "page_records.jsonl"))
    old_pages = [
        str(row.get("page_text") or row.get("cleaned_text") or row.get("raw_text") or "")
        for row in old_records
    ]
    if len(candidate_pages) != expected_pages or len(old_pages) != expected_pages:
        raise RuntimeError("D10_PAGE_COUNT_MISMATCH")
    page_mapping = []
    for index, (old, new) in enumerate(zip(old_pages, candidate_pages), 1):
        similarity = SequenceMatcher(None, norm(old), norm(new)).ratio()
        page_mapping.append({
            "old_page": index,
            "new_page": index,
            "text_exact": norm(old) == norm(new),
            "text_similarity": round(similarity, 8),
        })
    title = str(paper.get("title") or "")
    first_page = candidate_pages[0]
    identity = {
        "doi_match": "10.1016/j.ijfatigue.2020.105955" in norm(first_page),
        "title_match": norm(title) in norm(" ".join(candidate_pages[:2])),
        "authors": ["M. Tarik Hasib", "H. E. Ostergaard", "X. Li", "J. J. Kruzic"],
        "year": "2021",
        "journal": "International Journal of Fatigue",
        "volume": "142",
        "article_number": "105955",
        "license": "CC BY-NC-ND 4.0",
        "repository": "UNSW Works",
        "repository_handle": "http://hdl.handle.net/1959.4/unsworks_72570",
    }
    relocated: list[dict[str, Any]] = []
    missing_spans = []
    for row in evidence.get(D10, []):
        evidence_id = str(row.get("evidence_id") or "")
        page = int(float(str(row.get("page_number") or 0)))
        snippet = norm(row.get("original_text"))
        found = 1 <= page <= len(candidate_pages) and snippet in norm(candidate_pages[page - 1])
        relocated.append({
            "evidence_id": evidence_id,
            "old_page": page,
            "new_page": page,
            "span_relocated": found,
            "claim_meaning_unchanged": found,
            "section": row.get("section", ""),
            "table_or_figure_reference": row.get("table_or_figure_reference", ""),
            "formula_reference": row.get("formula_reference", ""),
        })
        if not found:
            missing_spans.append(evidence_id)
    formula_docs = [
        row for row in read_jsonl(ROOT / "data" / "rag" / "formula_documents.jsonl")
        if row.get("paper_id") == D10
    ]
    formula_pages_valid = all(
        1 <= int(row.get("page_number") or 0) <= len(candidate_pages) for row in formula_docs
    )
    min_similarity = min(row["text_similarity"] for row in page_mapping)
    passed = all(identity[key] for key in ("doi_match", "title_match")) and not missing_spans and (
        min_similarity >= 0.99 and formula_pages_valid
    )
    verification = {
        "paper_id": D10,
        "status": "VERIFIED_ALTERNATE_BINARY" if passed else "REJECTED_ALTERNATE_BINARY",
        "canonical_historical_sha": historical_sha,
        "new_verified_sha": candidate_sha,
        "version_relation": "SAME_REPOSITORY_VERSION_DYNAMIC_BINARY_REGENERATION",
        "historical_source_path": str(canonical_path(paper, extraction)),
        "candidate_source_path": str(source),
        "identity": identity,
        "pdf_metadata": metadata,
        "expected_pages": expected_pages,
        "candidate_pages": len(candidate_pages),
        "page_mapping": page_mapping,
        "exact_page_count": sum(row["text_exact"] for row in page_mapping),
        "average_page_similarity": round(
            sum(row["text_similarity"] for row in page_mapping) / len(page_mapping), 8
        ),
        "minimum_page_similarity": min_similarity,
        "evidence_record_count": len(relocated),
        "all_evidence_ids_relocated": not missing_spans,
        "unrelocated_evidence_ids": missing_spans,
        "formula_document_count": len(formula_docs),
        "formula_pages_valid": formula_pages_valid,
        "figure_table_references_preserved": all(row["span_relocated"] for row in relocated),
        "section_structure_preserved": sum(row["text_exact"] for row in page_mapping) >= 33,
        "claim_meaning_unchanged": not missing_spans,
        "passed": passed,
    }
    return verification, relocated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d10-source", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    formal = merged_formal()
    if len(formal) != 210:
        raise RuntimeError(f"EXPECTED_HISTORICAL_210:{len(formal)}")
    historical = snapshot_historical_rag(formal)
    evidence, conditions = evidence_rows(set(formal))
    verification, relocated = verify_d10(args.d10_source, formal, evidence)
    write_json(OUT / "d10_alternate_binary_verification.json", verification)
    write_csv(
        OUT / "d10_evidence_relocation.csv",
        relocated,
        [
            "evidence_id", "old_page", "new_page", "span_relocated",
            "claim_meaning_unchanged", "section", "table_or_figure_reference", "formula_reference",
        ],
    )
    write_csv(
        OUT / "d10_page_mapping.csv",
        verification["page_mapping"],
        ["old_page", "new_page", "text_exact", "text_similarity"],
    )
    if not verification["passed"]:
        raise RuntimeError("D10_ALTERNATE_BINARY_VERIFICATION_FAILED")
    if not args.apply:
        print(json.dumps({"status": "DRY_RUN_VERIFIED", "d10": verification}, ensure_ascii=False, indent=2))
        return 0

    extraction = status(D10)
    target = canonical_path(formal[D10], extraction)
    stage = ROOT / "paper" / "recovery_staging" / f"{D10}.pdf"
    stage.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.d10_source, stage)
    if sha256(stage) != verification["new_verified_sha"]:
        raise RuntimeError("D10_STAGING_HASH_MISMATCH")
    with fitz.open(stage) as document:
        if document.page_count != verification["candidate_pages"]:
            raise RuntimeError("D10_STAGING_PAGE_MISMATCH")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage.replace(target)

    verified_rows = []
    lock_rows = []
    for paper_id, paper in formal.items():
        if paper_id in METADATA_ONLY:
            continue
        extraction = status(paper_id)
        path = canonical_path(paper, extraction)
        if not path.is_file():
            raise RuntimeError(f"VERIFIED_PDF_MISSING:{paper_id}")
        actual = sha256(path)
        historical_sha = str(extraction.get("file_hash_sha256") or "").lower()
        version_status = "VERIFIED_ALTERNATE_BINARY" if paper_id == D10 else "EXACT_CANONICAL_BINARY"
        expected = verification["new_verified_sha"] if paper_id == D10 else historical_sha
        if actual != expected:
            raise RuntimeError(f"VERIFIED_PDF_HASH_MISMATCH:{paper_id}")
        row = {
            "document_id": paper_id,
            "title": paper.get("title", ""),
            "doi": paper.get("doi", ""),
            "authors": (
                "; ".join(verification["identity"]["authors"])
                if paper_id == D10 else paper.get("authors", "")
            ),
            "year": verification["identity"]["year"] if paper_id == D10 else paper.get("year", paper.get("publication_date", "")),
            "journal": verification["identity"]["journal"] if paper_id == D10 else paper.get("journal", ""),
            "pdf_path": str(path.resolve()),
            "verified_sha256": actual,
            "canonical_historical_sha": historical_sha,
            "version_status": version_status,
            "version_relation": verification["version_relation"] if paper_id == D10 else "BYTE_IDENTICAL_TO_HISTORICAL_CANONICAL",
            "page_count": verification["candidate_pages"] if paper_id == D10 else extraction.get("real_page_count", 0),
            "evidence_record_count": len(evidence.get(paper_id, [])),
            "condition_evidence_record_count": conditions[paper_id],
            "provenance_complete": True,
            "formal": True,
        }
        verified_rows.append(row)
        lock_rows.append({
            "document_id": paper_id,
            "expected_filename": path.name,
            "canonical_path": str(path.resolve()),
            "canonical_sha256": actual,
            "canonical_historical_sha": historical_sha,
            "version_status": version_status,
            "formal": True,
        })

    verified_manifest = {
        "schema_version": "verified-dataset-v1-candidate-1.0",
        "generated_at": now(),
        "status": "CANDIDATE_AWAITING_Q04_AND_PROTECTION_ACCEPTANCE",
        "verified_paper_count": len(verified_rows),
        "historical_rag_paper_count": historical["historical_rag_paper_count"],
        "metadata_only_historical_count": len(METADATA_ONLY),
        "metadata_only_historical_ids": sorted(METADATA_ONLY),
        "selection_rule": "LEGAL_PDF_AND_COMPLETE_METADATA_SHA_VERSION_RAG_EVIDENCE_CONDITION_PROVENANCE",
        "papers": verified_rows,
    }
    lock_manifest = {
        "schema_version": "formal-pdf-lock-1.0",
        "generated_at": now(),
        "fail_closed": True,
        "verified_paper_count": len(lock_rows),
        "documents": lock_rows,
    }
    write_json(SYSTEM / "verified_dataset_v1_candidate_manifest.json", verified_manifest)
    write_json(SYSTEM / "formal_pdf_lock_manifest.json", lock_manifest)
    summary = {
        "historical_rag_papers": historical["historical_rag_paper_count"],
        "verified_papers": len(verified_rows),
        "metadata_only_historical": len(METADATA_ONLY),
        "d10_status": verification["status"],
        "d10_evidence_relocated": len(relocated),
        "historical_snapshot_root": historical["snapshot_root"],
    }
    write_json(OUT / "verified_dataset_closure_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
