"""Promote the verified 50-paper checkpoint into the single Active Corpus.

The migration is fail-closed and rollback-safe.  It appends only the selected
Stage-2 artifacts, keeps the existing 273 records intact, rebuilds the unified
RAG for all 323 documents, and writes an auditable checkpoint report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import os
import tempfile
import time
import io
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import fitz


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pdf_naming import safe_title_filename
from src.stage1_store import EVIDENCE_COLUMNS, normalize_doi, normalize_title


SELECTED = ROOT / "outputs/literature_expansion_v1_2/checkpoint_323/formal_selected_50.jsonl"
OUTPUT = ROOT / "outputs/literature_expansion_v1_2/checkpoint_323"
ACTIVE_PDF_DIR = ROOT / "paper/pdfs"
ACTIVE_DEEP_READ = ROOT / "data/deep_read"
PAPER_MANIFEST = ROOT / "data/paper_manifest.jsonl"
PDF_FILES = ROOT / "data/pdf_files.jsonl"
EVIDENCE = ROOT / "data/evidence/trusted_evidence.csv"
CONDITIONS = ROOT / "data/evidence/condition_evidence_records.jsonl"
ACTIVE_DATASET = ROOT / "data/system/active_formal_dataset_manifest.json"
ACTIVE_REGISTRY = ROOT / "data/system/active_formal_registry.jsonl"
ACTIVE_LOCK = ROOT / "data/system/active_formal_pdf_lock_manifest.json"
ACTIVE_POINTER = ROOT / "data/system/active_dataset_manifest.json"
WHITELIST = ROOT / "data/system/formal_rag_whitelist.json"
CORPUS_STATISTICS = ROOT / "data/system/corpus_statistics.json"
DEPLOYMENT_CONTRACT = ROOT / "config/deployment_contract.json"

BASELINE_TOTAL = 273
NEW_TOTAL = 50
TARGET_TOTAL = 323
ACTIVE_VERSION = "TitaniumFatigueChat-Active-Corpus-323"
PRIVATE_RAG_VERSION = "TitaniumFatigueChat-Private-RAG-Active-323"
CURATION_LABEL = "FORMAL_ACCEPTED_CHECKPOINT_323"
VERSION_STATUS = "ACTIVE_CORPUS_ACCEPTED_CHECKPOINT_323"
CACHED_PAGE_COUNTS: dict[str, tuple[int, str]] = {}


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"JSON_OBJECT_REQUIRED:{path}")
    return payload


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise RuntimeError(f"JSONL_OBJECT_REQUIRED:{path}:{line_number}")
        rows.append(value)
    return rows


def atomic_text(path: Path, content: str, *, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as stream:
            stream.write(content); stream.flush(); os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(name, path)
                return
            except PermissionError:
                if attempt == 4: raise
                time.sleep(.1 * 2**attempt)
    finally:
        if os.path.exists(name): os.unlink(name)


def write_json(path: Path, payload: Any) -> None:
    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in fieldnames})
    atomic_text(path, stream.getvalue(), encoding="utf-8-sig")


def page_count(path: Path) -> int:
    cached = CACHED_PAGE_COUNTS.get(str(path.resolve()))
    if cached is not None:
        pages, digest = cached
        if sha256(path) != digest:
            raise RuntimeError("CACHED_PAGE_PROOF_PDF_HASH_MISMATCH")
        return pages
    if path.read_bytes()[:5] != b"%PDF-":
        raise RuntimeError(f"INVALID_PDF_HEADER:{path}")
    with fitz.open(path) as document:
        for page_number in range(document.page_count):
            document.load_page(page_number)
        return int(document.page_count)


def matching_row(path: Path, key: str, value: str) -> dict[str, Any]:
    matches = [row for row in read_jsonl(path) if str(row.get(key) or "") == value]
    if len(matches) != 1:
        raise RuntimeError(f"EXPECTED_ONE_ROW:{path}:{key}:{value}:GOT_{len(matches)}")
    return dict(matches[0])


def deep_artifact_count(root: Path, filename: str) -> int:
    paths = [root / filename] if (root / filename).is_file() else list(root.glob(f"*/{filename}"))
    return sum(
        sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        for path in paths
    )


def replace_local_paths(value: Any, paper_id: str, target_pdf: Path, target_deep: Path) -> Any:
    if isinstance(value, dict):
        return {key: replace_local_paths(item, paper_id, target_pdf, target_deep) for key, item in value.items()}
    if isinstance(value, list):
        return [replace_local_paths(item, paper_id, target_pdf, target_deep) for item in value]
    if not isinstance(value, str):
        return value
    lowered = value.casefold()
    if paper_id.casefold() in lowered and "deep_read" in lowered:
        return str(target_deep / Path(value).name)
    if lowered.endswith(".pdf") and not re.match(r"^https?://", value, re.I):
        return str(target_pdf)
    return value


def copy_snapshot_file(relative: str, destination: Path) -> None:
    source = ROOT / relative
    if not source.exists():
        return
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)


def create_snapshot() -> Path:
    snapshot = ROOT / "backups/snapshots" / f"snapshot_active_{BASELINE_TOTAL}_pre_{TARGET_TOTAL}_{timestamp()}"
    snapshot.mkdir(parents=True, exist_ok=False)
    for relative in (
        "data/system",
        "data/rag",
        "data/paper_manifest.jsonl",
        "data/pdf_files.jsonl",
        "data/evidence/trusted_evidence.csv",
        "data/evidence/condition_evidence_records.jsonl",
        "config/deployment_contract.json",
    ):
        copy_snapshot_file(relative, snapshot)
    write_json(
        snapshot / "snapshot_manifest.json",
        {
            "schema_version": "tfc-corpus-snapshot-1.0",
            "label": f"ACTIVE_{BASELINE_TOTAL}_PRE_{TARGET_TOTAL}",
            "created_at": now(),
            "purpose": "ROLLBACK_AUDIT_REPRODUCIBILITY_ONLY",
            "not_a_runtime_dataset": True,
        },
    )
    return snapshot


def restore_snapshot(snapshot: Path, created_pdfs: list[Path], created_deep: list[Path]) -> None:
    for relative in ("data/system", "data/rag"):
        source = snapshot / relative
        target = ROOT / relative
        if source.exists():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
    for relative in (
        "data/paper_manifest.jsonl",
        "data/pdf_files.jsonl",
        "data/evidence/trusted_evidence.csv",
        "data/evidence/condition_evidence_records.jsonl",
        "config/deployment_contract.json",
    ):
        source = snapshot / relative
        if source.is_file():
            target = ROOT / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for path in created_pdfs:
        if path.is_file():
            path.unlink()
    for path in created_deep:
        if path.is_dir():
            shutil.rmtree(path)


def preflight(*, shadow_mode: bool = False, shadow_inputs: dict[str, dict] | None = None) -> dict[str, Any]:
    """Read-only release checks; V4 shadow never calls the promotion transaction."""
    if shadow_mode and shadow_inputs is None:
        raise ValueError("SHADOW_INPUTS_REQUIRED")
    selected = read_jsonl(SELECTED)
    registry = read_jsonl(ACTIVE_REGISTRY)
    dataset = read_json(ACTIVE_DATASET)
    lock = read_json(ACTIVE_LOCK)
    if len(selected) != NEW_TOTAL:
        raise RuntimeError(f"SELECTED_NOT_{NEW_TOTAL}:{len(selected)}")
    if len(registry) != BASELINE_TOTAL or len(dataset.get("papers") or []) != BASELINE_TOTAL:
        raise RuntimeError(f"ACTIVE_BASELINE_NOT_{BASELINE_TOTAL}")
    if len(lock.get("documents") or []) != BASELINE_TOTAL:
        raise RuntimeError(f"ACTIVE_LOCK_NOT_{BASELINE_TOTAL}")

    existing_ids = {str(row.get("document_id") or "") for row in registry}
    existing_dois = {normalize_doi(row.get("doi") or "") for row in registry if normalize_doi(row.get("doi") or "")}
    existing_titles = {normalize_title(row.get("title") or "") for row in registry}
    existing_hashes = {str(row.get("sha256") or "").lower() for row in registry}
    existing_evidence_fields, existing_evidence = read_csv(EVIDENCE)
    existing_evidence_ids = {str(row.get("evidence_id") or "") for row in existing_evidence}
    existing_conditions = read_jsonl(CONDITIONS)
    existing_condition_ids = {str(row.get("condition_evidence_id") or "") for row in existing_conditions}
    if existing_evidence_fields != EVIDENCE_COLUMNS:
        raise RuntimeError("ACTIVE_EVIDENCE_SCHEMA_MISMATCH")

    numbered = []
    for path in ACTIVE_PDF_DIR.glob("*.pdf"):
        match = re.match(r"^(\d{3,})_", path.name)
        if match:
            numbered.append(int(match.group(1)))
    next_number = max(numbered, default=0) + 1

    prepared = []
    seen = {"id": set(), "doi": set(), "title": set(), "sha": set(), "evidence": set(), "condition": set()}
    for offset, item in enumerate(selected):
        paper_id = str(item.get("document_id") or item.get("paper_id") or "")
        source_pdf = Path(str(item.get("file_path") or ""))
        workspace = Path(str(item.get("artifact_workspace") or ""))
        source_deep = workspace / "data/deep_read" / paper_id
        if not source_pdf.is_file() or not source_deep.is_dir():
            raise RuntimeError(f"SOURCE_ARTIFACT_MISSING:{paper_id}")
        if CURATION_LABEL == "FORMAL_ACCEPTED_EXPANSION_1000" or shadow_mode:
            provenance_path = Path(str(item.get("provenance_path") or ""))
            paper_card_path = Path(str(item.get("paper_card_path") or ""))
            if not provenance_path.is_file() or not paper_card_path.is_file():
                raise RuntimeError(f"PROVENANCE_OR_PAPER_CARD_MISSING:{paper_id}")
            provenance = read_json(provenance_path)
            if provenance.get("document_id") != paper_id or provenance.get("critical_conflicts"):
                raise RuntimeError(f"PROVENANCE_INVALID:{paper_id}")
            if shadow_mode:
                from scripts.formal_gate_semantics_v4 import RULE_VERSION as V4_RULE_VERSION
                from scripts.formal_mapping_v2 import evaluate_structured_mapping_gate
                shadow_root = Path(str(item.get("shadow_output_dir") or ""))
                if not shadow_root.is_dir() or shadow_root == provenance_path.parent:
                    raise RuntimeError(f"SHADOW_STATE_MISSING:{paper_id}")
                reading_state = read_json(shadow_root / "reading.json")
                science_state = read_json(shadow_root / "scientific_evidence.json")
                publication_state = read_json(shadow_root / "index_and_publication.json")
                digest_expected = str(item.get("sha256") or "").lower()
                if (reading_state.get("status") != "FULL_SOURCE_REVIEWED"
                        or reading_state.get("paper_id") != paper_id
                        or reading_state.get("pdf_sha256") != digest_expected
                        or reading_state.get("review_source_sha256") != digest_expected):
                    raise RuntimeError(f"SHADOW_READING_PROOF_INVALID:{paper_id}")
                science_gate = evaluate_structured_mapping_gate(
                    provenance_path.parent, digest_expected, paper_id,
                    rule_version=V4_RULE_VERSION, shadow_input=shadow_inputs.get(paper_id),
                    shadow_cache_dir=shadow_root.parent / "science_cache")
                if (not science_gate["pass"] or science_state.get("gate_pass") is not True
                        or science_state.get("paper_id") != paper_id
                        or science_state.get("pdf_sha256") != digest_expected
                        or science_state.get("input_sha256") != science_gate.get("input_sha256")
                        or item.get("shadow_input_sha256") != science_gate.get("input_sha256")):
                    raise RuntimeError(f"SHADOW_SCIENCE_PROOF_INVALID:{paper_id}")
                if (publication_state.get("status") != "RETRIEVAL_VERIFIED_PENDING_FORMAL_TRANSACTION"
                        or publication_state.get("paper_id") != paper_id
                        or publication_state.get("pdf_sha256") != digest_expected
                        or publication_state.get("active") is not False):
                    raise RuntimeError(f"SHADOW_RETRIEVAL_PENDING:{paper_id}")
                rag_report = provenance_path.parent / "staged_rag_report.json"
                if (not rag_report.is_file() or
                        publication_state.get("rag_report_sha256") != sha256(rag_report)):
                    raise RuntimeError(f"SHADOW_RETRIEVAL_PROOF_STALE:{paper_id}")
            elif (provenance_path.parent / "structured_mapping_proof_v2.json").is_file():
                from scripts.formal_mapping_v2 import evaluate_structured_mapping_gate
                science_gate = evaluate_structured_mapping_gate(
                    provenance_path.parent, str(item.get("sha256") or "").lower(), paper_id)
                if not science_gate["pass"]:
                    raise RuntimeError(
                        f"STRUCTURED_MAPPING_PROOF_STALE_OR_INVALID:{paper_id}:"
                        f"{science_gate['rule_version']}:{science_gate['reason']}"
                    )
            source_review_path = provenance_path.parent / "full_source_review.json"
            if source_review_path.is_file():
                source_review = read_json(source_review_path)
                if source_review.get("status") not in {"FULL_SOURCE_REVIEWED", "FULL_SOURCE_REVIEW_COMPLETE"}:
                    raise RuntimeError(f"FULL_SOURCE_REVIEW_REQUIRED:{paper_id}")
                if source_review.get("evidence_status") == "EVIDENCE_REPAIR_REQUIRED":
                    alignment_path = provenance_path.parent / "evidence_alignment_review.json"
                    alignment = read_json(alignment_path) if alignment_path.is_file() else {}
                    if (alignment.get("status") != "EVIDENCE_CONDITION_PROVENANCE_VERIFIED"
                            or alignment.get("source_sha256") != str(item.get("sha256") or "").lower()
                            or alignment.get("paper_id") != paper_id
                            or alignment.get("unresolved_issues")):
                        raise RuntimeError(f"EVIDENCE_REPAIR_UNRESOLVED:{paper_id}")
        digest = sha256(source_pdf)
        pages = page_count(source_pdf)
        doi = normalize_doi(item.get("doi") or item.get("DOI") or "")
        title = str(item.get("title") or "").strip()
        title_key = normalize_title(title)
        checks = {
            "id": paper_id not in existing_ids and paper_id not in seen["id"],
            "doi": not doi or (doi not in existing_dois and doi not in seen["doi"]),
            "title": title_key not in existing_titles and title_key not in seen["title"],
            "sha": digest not in existing_hashes and digest not in seen["sha"],
            "sha_match": digest == str(item.get("sha256") or "").lower(),
            "pages_match": pages == int(item.get("verified_page_count") or item.get("page_count") or 0),
            "curation_pass": item.get("curation_status") == (
                "SHADOW_CURATION_PASSED" if shadow_mode else CURATION_LABEL)
                and all((item.get("verification_checks") or {}).values()),
        }
        if not all(checks.values()):
            raise RuntimeError(f"SELECTED_GATE_FAILED:{paper_id}:{checks}")
        stage2 = matching_row(workspace / "data/paper_manifest.jsonl", "paper_id", paper_id)
        pdf_row = matching_row(workspace / "data/pdf_files.jsonl", "paper_id", paper_id)
        fields, workspace_evidence = read_csv(workspace / "data/evidence/trusted_evidence.csv")
        if fields != EVIDENCE_COLUMNS:
            raise RuntimeError(f"EVIDENCE_SCHEMA_MISMATCH:{paper_id}")
        evidence_rows = [row for row in workspace_evidence if str(row.get("paper_id") or "") == paper_id]
        condition_rows = [
            row for row in read_jsonl(workspace / "data/evidence/condition_evidence_records.jsonl")
            if str(row.get("canonical_paper_id") or row.get("paper_id") or "") == paper_id
        ]
        if len(evidence_rows) != int(item.get("verified_evidence_count") or 0):
            raise RuntimeError(f"EVIDENCE_COUNT_MISMATCH:{paper_id}")
        if len(condition_rows) != int(item.get("verified_condition_evidence_count") or 0):
            raise RuntimeError(f"CONDITION_COUNT_MISMATCH:{paper_id}")
        evidence_ids = {str(row.get("evidence_id") or "") for row in evidence_rows}
        condition_ids = {str(row.get("condition_evidence_id") or "") for row in condition_rows}
        if len(evidence_ids) != len(evidence_rows) or evidence_ids & existing_evidence_ids or evidence_ids & seen["evidence"]:
            raise RuntimeError(f"EVIDENCE_ID_COLLISION:{paper_id}")
        if len(condition_ids) != len(condition_rows) or condition_ids & existing_condition_ids or condition_ids & seen["condition"]:
            raise RuntimeError(f"CONDITION_ID_COLLISION:{paper_id}")
        number = next_number + offset
        filename = f"{number:03d}_{safe_title_filename(title)}.pdf"
        target_pdf = ACTIVE_PDF_DIR / filename
        if CACHED_PAGE_COUNTS:
            CACHED_PAGE_COUNTS[str(target_pdf.resolve())] = (pages, digest)
        if target_pdf.exists():
            raise RuntimeError(f"TARGET_FILENAME_COLLISION:{target_pdf}")
        prepared.append(
            {
                "item": item,
                "paper_id": paper_id,
                "title": title,
                "doi": doi,
                "sha256": digest,
                "page_count": pages,
                "workspace": workspace,
                "source_pdf": source_pdf,
                "source_deep": source_deep,
                "target_pdf": target_pdf,
                "filename": filename,
                "sequence": number,
                "stage2": stage2,
                "pdf_row": pdf_row,
                "evidence_rows": evidence_rows,
                "condition_rows": condition_rows,
            }
        )
        seen["id"].add(paper_id)
        if doi:
            seen["doi"].add(doi)
        seen["title"].add(title_key)
        seen["sha"].add(digest)
        seen["evidence"].update(evidence_ids)
        seen["condition"].update(condition_ids)

    return {
        "status": "PASS",
        "active_baseline": len(registry),
        "selected": len(prepared),
        "target": len(registry) + len(prepared),
        "first_sequence": prepared[0]["sequence"],
        "last_sequence": prepared[-1]["sequence"],
        "evidence_to_append": sum(len(row["evidence_rows"]) for row in prepared),
        "condition_to_append": sum(len(row["condition_rows"]) for row in prepared),
        "prepared": prepared,
    }


def apply_sources(
    prepared: list[dict[str, Any]], created_pdfs: list[Path], created_deep: list[Path]
) -> None:
    for index, row in enumerate(prepared, start=1):
        target_pdf = row["target_pdf"]
        target_deep = ACTIVE_DEEP_READ / row["paper_id"]
        if target_pdf.exists():
            raise RuntimeError(f"PDF_TARGET_EXISTS:{row['paper_id']}")
        if target_deep.exists():
            raise RuntimeError(f"DEEP_READ_TARGET_EXISTS:{row['paper_id']}")
        created_pdfs.append(target_pdf)
        shutil.copy2(row["source_pdf"], target_pdf)
        if sha256(target_pdf) != row["sha256"] or page_count(target_pdf) != row["page_count"]:
            raise RuntimeError(f"COPIED_PDF_INVALID:{row['paper_id']}")
        created_deep.append(target_deep)
        shutil.copytree(row["source_deep"], target_deep)
        if CURATION_LABEL == "FORMAL_ACCEPTED_EXPANSION_1000":
            shutil.copy2(Path(row["item"]["provenance_path"]), target_deep / "metadata_verification.json")
            shutil.copy2(Path(row["item"]["paper_card_path"]), target_deep / "paper_card.md")
            proof_source = Path(row["item"]["provenance_path"]).parent
            for name in ("full_source_review.json", "deep_read_report.json", "paper_card_compatibility_proof.json",
                         "paper_card_fulltext_review.json", "evidence_alignment_review.json",
                         "cached_provenance_remediation.json", "targeted_formal_remediation.json",
                         "structured_mapping_proof_v2.json", "bibliography_equivalence_v2.json",
                         "cached_condition_bundles_v2.json", "structured_mapping_result_v2.json"):
                if (proof_source / name).is_file():
                    shutil.copy2(proof_source / name, target_deep / name)
        for path in target_deep.rglob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            write_json(path, replace_local_paths(payload, row["paper_id"], target_pdf.resolve(), target_deep.resolve()))
        for path in target_deep.rglob("*.jsonl"):
            values = read_jsonl(path)
            write_jsonl(path, [replace_local_paths(value, row["paper_id"], target_pdf.resolve(), target_deep.resolve()) for value in values])
        if index % 10 == 0:
            print(f"copied formal sources: {index}/{len(prepared)}", flush=True)
    return None


def merge_runtime(prepared: list[dict[str, Any]]) -> dict[str, Any]:
    created_at = now()
    previous_pointer = read_json(ACTIVE_POINTER)
    manifest_rows = read_jsonl(PAPER_MANIFEST)
    pdf_rows = read_jsonl(PDF_FILES)
    existing_fields, evidence_rows = read_csv(EVIDENCE)
    condition_rows = read_jsonl(CONDITIONS)
    active_dataset = read_json(ACTIVE_DATASET)
    registry = read_jsonl(ACTIVE_REGISTRY)
    lock = read_json(ACTIVE_LOCK)

    for row in prepared:
        paper_id = row["paper_id"]
        target_pdf = row["target_pdf"].resolve()
        target_deep = (ACTIVE_DEEP_READ / paper_id).resolve()
        stage2 = replace_local_paths(dict(row["stage2"]), paper_id, target_pdf, target_deep)
        stage2.update(
            {
                "canonical_pdf_path": str(target_pdf),
                "source_pdf_path": str(target_pdf),
                "source_path": str(target_pdf),
                "page_record_path": str(target_deep / "page_records.jsonl"),
                "file_hash_sha256": row["sha256"],
                "real_page_count": row["page_count"],
                "library_status": "FORMAL",
                "formal_status": "FORMAL_INDEXED",
                "rag_status": "NOT_INDEXED",
                "pdf_valid": True,
                "deep_read_complete": True,
                "dataset_version": ACTIVE_VERSION,
                "evidence_tier": row["item"].get("final_tier") or "TIER3_CONVENTIONAL_TITANIUM",
                "updated_at": created_at,
            }
        )
        if CURATION_LABEL == "FORMAL_ACCEPTED_EXPANSION_1000":
            verified_meta = read_json(Path(row["item"]["provenance_path"]))
            stage2.update(metadata_verified=True, authors=verified_meta.get("authors"),
                          publication_date=str(verified_meta.get("year") or ""),
                          journal=verified_meta.get("journal"), paper_card_complete=True)
        if row["item"].get("domain_scope"):
            stage2["domain_scope"] = row["item"]["domain_scope"]
            stage2["scope_reason"] = row["item"].get("scope_reason") or "VERIFIED_PRIMARY_MATERIAL"
        manifest_rows.append(stage2)
        pdf_row = replace_local_paths(dict(row["pdf_row"]), paper_id, target_pdf, target_deep)
        pdf_row.update(
            {
                "canonical_pdf_path": str(target_pdf),
                "file_hash_sha256": row["sha256"],
                "file_size": target_pdf.stat().st_size,
                "real_page_count": row["page_count"],
                "pdf_valid": True,
                "updated_at": created_at,
            }
        )
        pdf_rows.append(pdf_row)
        evidence_rows.extend(row["evidence_rows"])
        condition_rows.extend(row["condition_rows"])

    write_jsonl(PAPER_MANIFEST, manifest_rows)
    write_jsonl(PDF_FILES, pdf_rows)
    write_csv(EVIDENCE, existing_fields, evidence_rows)
    write_jsonl(CONDITIONS, condition_rows)

    evidence_counts = Counter(str(row.get("paper_id") or "") for row in evidence_rows)
    condition_counts = Counter(
        str(row.get("canonical_paper_id") or row.get("paper_id") or "") for row in condition_rows
    )
    existing_papers = list(active_dataset.get("papers") or [])
    for paper in existing_papers:
        paper_id = str(paper.get("document_id") or "")
        paper["evidence_record_count"] = evidence_counts[paper_id]
        paper["condition_evidence_record_count"] = condition_counts[paper_id]

    new_papers = []
    new_registry = []
    new_locks = []
    for row in prepared:
        item = row["item"]
        stage2 = row["stage2"]
        paper_id = row["paper_id"]
        equation_count = deep_artifact_count(ACTIVE_DEEP_READ / paper_id, "equations.jsonl")
        paper = {
            "document_id": paper_id,
            "title": row["title"],
            "doi": row["doi"],
            "authors": stage2.get("authors") or "",
            "year": stage2.get("publication_date") or "UNKNOWN",
            "journal": stage2.get("journal") or "",
            "pdf_path": f"paper/pdfs/{row['filename']}",
            "verified_sha256": row["sha256"],
            "version_status": VERSION_STATUS,
            "version_relation": "PRIMARY",
            "page_count": row["page_count"],
            "evidence_record_count": evidence_counts[paper_id],
            "condition_evidence_record_count": condition_counts[paper_id],
            "provenance_complete": True,
            "formal": True,
            "formula_record_count": equation_count,
            "confirmed_formula_count": 0,
            "evidence_tier": item.get("final_tier") or "TIER3_CONVENTIONAL_TITANIUM",
            "tier_reason": "STRICT_TITANIUM_FATIGUE_FULLTEXT_AND_EVIDENCE_GATE",
            "publication_stage": item.get("publication_stage") or item.get("study_type") or item.get("document_type") or "UNKNOWN",
            "study_type": item.get("study_type") or item.get("document_type") or "UNKNOWN",
            "primary_material": item.get("primary_material") or "",
            "primary_process": item.get("primary_process") or "",
            "paper_card_path": str((ACTIVE_DEEP_READ / paper_id / "paper_card.md").resolve())
                if CURATION_LABEL == "FORMAL_ACCEPTED_EXPANSION_1000" else "",
            "metadata_verification_path": str((ACTIVE_DEEP_READ / paper_id / "metadata_verification.json").resolve())
                if CURATION_LABEL == "FORMAL_ACCEPTED_EXPANSION_1000" else "",
        }
        new_papers.append(paper)
        new_registry.append(
            {
                "document_id": paper_id,
                "title": row["title"],
                "doi": row["doi"],
                "authors": paper["authors"],
                "year": paper["year"],
                "tier": paper["evidence_tier"],
                "formal_status": "FORMAL_INDEXED",
                "rag_status": "INDEXED_STAGE3_UNIFIED",
                "fulltext_type": "PDF",
                "local_file_path": str(row["target_pdf"].resolve()),
                "sha256": row["sha256"],
                "page_count": row["page_count"],
                "dataset_version": ACTIVE_VERSION,
            }
        )
        new_locks.append(
            {
                "document_id": paper_id,
                "expected_filename": row["filename"],
                "canonical_path": str(row["target_pdf"].resolve()),
                "canonical_sha256": row["sha256"],
                "version_status": VERSION_STATUS,
                "formal": True,
            }
        )

    all_papers = existing_papers + new_papers
    if len(all_papers) != TARGET_TOTAL:
        raise RuntimeError(f"ACTIVE_PAPER_COUNT_NOT_{TARGET_TOTAL}:{len(all_papers)}")
    active_dataset.update(
        {
            "dataset_version": ACTIVE_VERSION,
            "generated_at": created_at,
            "status": "FORMAL_ACTIVE",
            "management_strategy": "SINGLE_ACTIVE_CORPUS",
            "verified_paper_count": TARGET_TOTAL,
            "papers": all_papers,
        }
    )
    write_json(ACTIVE_DATASET, active_dataset)
    for row in registry:
        row["dataset_version"] = ACTIVE_VERSION
    write_jsonl(ACTIVE_REGISTRY, registry + new_registry)
    lock.update(
        {
            "dataset_version": ACTIVE_VERSION,
            "generated_at": created_at,
            "verified_paper_count": TARGET_TOTAL,
            "documents": list(lock.get("documents") or []) + new_locks,
        }
    )
    write_json(ACTIVE_LOCK, lock)
    write_json(
        ROOT / "data/system/active_formal_pdf_lock.json",
        {"dataset_version": ACTIVE_VERSION, "manifest_path": "data/system/active_formal_pdf_lock_manifest.json"},
    )
    active_ids = [str(row["document_id"]) for row in registry + new_registry]
    write_json(
        WHITELIST,
        {"paper_ids": active_ids, "paper_count": TARGET_TOTAL, "source": "SINGLE_ACTIVE_CORPUS", "updated_at": created_at},
    )
    evidence_total = len(evidence_rows)
    condition_total = len(condition_rows)
    new_formula_count = sum(
        deep_artifact_count(ACTIVE_DEEP_READ / row["paper_id"], "equations.jsonl")
        for row in prepared
    )
    formula_total = int(previous_pointer.get("formula_candidate_count") or 0) + new_formula_count
    confirmed_formula_total = int(previous_pointer.get("formula_confirmed_count") or 0)
    write_json(
        ACTIVE_POINTER,
        {
            "schema_version": "active-dataset-contract-1.0",
            "status": "ACTIVE_MIGRATION",
            "product_version": "TitaniumFatigueChat",
            "dataset_version": ACTIVE_VERSION,
            "dataset_hash": sha256(ACTIVE_DATASET),
            "manifest_path": "data/system/active_formal_dataset_manifest.json",
            "paper_count": TARGET_TOTAL,
            "rag_count": BASELINE_TOTAL,
            "chunk_count": 0,
            "evidence_record_count": evidence_total,
            "condition_evidence_record_count": condition_total,
            "formula_candidate_count": formula_total,
            "formula_confirmed_count": confirmed_formula_total,
            "private_rag_version": PRIVATE_RAG_VERSION,
        },
    )
    return {
        "active_ids": active_ids,
        "evidence_total": evidence_total,
        "condition_total": condition_total,
        "formula_total": formula_total,
        "confirmed_formula_total": confirmed_formula_total,
        "new_formula_count": new_formula_count,
    }


def finalize(metadata: dict[str, Any], rag: dict[str, Any]) -> dict[str, Any]:
    created_at = now()
    chunk_count = int(rag.get("document_count") or 0)
    layer_counts = {key: int(value or 0) for key, value in (rag.get("document_counts") or {}).items()}
    if int(rag.get("paper_count") or 0) != TARGET_TOTAL:
        raise RuntimeError(f"RAG_PAPER_COUNT_NOT_{TARGET_TOTAL}:{rag.get('paper_count')}")
    counts = {
        "formal_indexed_count": TARGET_TOTAL,
        "rag_paper_count": TARGET_TOTAL,
        "pdf_file_count": TARGET_TOTAL,
        "unique_pdf_sha256_count": TARGET_TOTAL,
        "evidence_record_count": metadata["evidence_total"],
        "condition_evidence_record_count": metadata["condition_total"],
        "formula_record_count": metadata["formula_total"],
        "formula_rag_document_count": layer_counts.get("formula", 0),
        "rag_chunk_count": chunk_count,
        "page_document_count": layer_counts.get("page", 0),
        "section_document_count": layer_counts.get("section", 0),
    }
    statistics = {
        "schema_version": "corpus-statistics-single-active-1.0",
        "generated_at": created_at,
        "management_strategy": "SINGLE_ACTIVE_CORPUS",
        "counts": counts,
        "sources": {
            "active_registry": "data/system/active_formal_registry.jsonl",
            "active_dataset": "data/system/active_formal_dataset_manifest.json",
            "pdf_root": "paper/pdfs",
            "rag_manifest": "data/rag/manifest.json",
        },
        "signature": hashlib.sha256(json.dumps(counts, sort_keys=True).encode()).hexdigest(),
    }
    write_json(CORPUS_STATISTICS, statistics)
    contract = {
        "schema_version": "active-dataset-contract-1.0",
        "status": "ACTIVE",
        "product_version": "TitaniumFatigueChat",
        "dataset_version": ACTIVE_VERSION,
        "dataset_hash": sha256(ACTIVE_DATASET),
        "manifest_path": "data/system/active_formal_dataset_manifest.json",
        "paper_count": TARGET_TOTAL,
        "rag_count": TARGET_TOTAL,
        "chunk_count": chunk_count,
        "evidence_record_count": metadata["evidence_total"],
        "condition_evidence_record_count": metadata["condition_total"],
        "formula_candidate_count": metadata["formula_total"],
        "formula_confirmed_count": metadata["confirmed_formula_total"],
        "private_rag_version": PRIVATE_RAG_VERSION,
    }
    write_json(ACTIVE_POINTER, contract)
    write_json(
        DEPLOYMENT_CONTRACT,
        {
            "schema_version": "tfc-deployment-contract-1.0",
            "product_version": "TitaniumFatigueChat",
            "source_commit_policy": "RESOLVED_AT_EXPORT",
            "expected_dataset_version": ACTIVE_VERSION,
            "expected_private_rag_version": PRIVATE_RAG_VERSION,
            "expected_paper_count": TARGET_TOTAL,
            "expected_rag_count": TARGET_TOTAL,
            "expected_chunk_count": chunk_count,
            "mismatch_policy": "FAIL_CLOSED_WITH_VERSION_MISMATCH",
        },
    )
    return contract


def doi_rag_lookup(doi: str, registry: list[dict], base_dir: Path) -> set[str]:
    """Exact DOI -> verified canonical ID -> actual RAG document lookup.

    DOI is bibliographic identity, not scientific prose. The current vector/BM25
    payload indexes text, and often has no DOI text (historical typeset PDFs).
    Do not declare those papers missing merely because lexical DOI search fails.
    """
    identity_ids = {str(r.get("document_id")) for r in registry
                    if normalize_doi(r.get("doi") or "") == normalize_doi(doi)}
    if len(identity_ids) != 1:
        return set()
    database = base_dir / "data/rag/search_documents.sqlite3"
    connection = sqlite3.connect("file:" + str(database.resolve()).replace("\\", "/") + "?mode=ro", uri=True)
    try:
        return {paper_id for paper_id in identity_ids if connection.execute(
            "SELECT doc_id FROM documents WHERE json_extract(payload, '$.paper_id') = ? LIMIT 1",
            (paper_id,)).fetchone()}
    finally:
        connection.close()


def staged_rag_document_mapping(paper_id: str, base_dir: Path) -> dict[str, Any]:
    """Persist index/path/version diagnostics before a failed batch rolls back.

    This is diagnostic only; it cannot turn a retrieval miss into a PASS.
    """
    database = base_dir / "data/rag/search_documents.sqlite3"
    if not database.is_file():
        return {"chunk_count": 0, "source_pdf_paths": [], "pdf_hashes": [], "data_versions": []}
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        payloads = [json.loads(payload) for (payload,) in connection.execute(
            "SELECT payload FROM documents WHERE json_extract(payload, '$.paper_id') = ?", (paper_id,))]
    return {
        "chunk_count": len(payloads),
        "source_pdf_paths": sorted({str(p.get("source_pdf_path") or "") for p in payloads}),
        "pdf_hashes": sorted({str(p.get("file_hash_sha256") or "") for p in payloads}),
        "data_versions": sorted({str(p.get("data_version") or "") for p in payloads}),
    }


def retrieval_release_checks_pass(rows: list[dict[str, Any]]) -> bool:
    """Require the source/path diagnostics, not just a semantic hit, to pass.

    Scientific-policy thresholds and the existing title-vector test are unchanged.
    An index pointing at the wrong PDF cannot be released as verified.
    """
    required = (
        "title_pass", "doi_pass", "semantic_pass", "doi_retrieval_pass",
        "staged_index_path_matches", "staged_index_pdf_hash_matches",
        "staged_index_data_version_matches",
    )
    return bool(rows) and all(
        all(row.get(key) is True for key in required)
        and type(row.get("staged_index_chunk_count")) is int
        and row["staged_index_chunk_count"] > 0
        for row in rows
    )


def verify(prepared: list[dict[str, Any]], contract: dict[str, Any]) -> dict[str, Any]:
    from src.formal_library_page import _formal_rows
    from src.formal_pdf_protection import validate_formal_pdf_locks
    from src.unified_rag import _load_documents_by_ids, _vector_scores, retrieve_research_evidence

    lock_result = validate_formal_pdf_locks(ROOT, require_lock=True)
    registry = read_jsonl(ACTIVE_REGISTRY)
    rag_manifest = read_json(ROOT / "data/rag/manifest.json")
    formal_rows = _formal_rows(ROOT)
    physical = sorted(ACTIVE_PDF_DIR.glob("*.pdf"))
    hashes = [sha256(path) for path in physical]
    if not (len(registry) == len(formal_rows) == len(physical) == TARGET_TOTAL):
        raise RuntimeError(f"COUNT_PARITY_FAILED:{len(registry)}:{len(formal_rows)}:{len(physical)}")
    if len(set(hashes)) != TARGET_TOTAL:
        raise RuntimeError("ACTIVE_PDF_SHA_DUPLICATE")
    registry_ids = {str(row.get("document_id") or "") for row in registry}
    rag_ids = set(rag_manifest.get("paper_ids") or [])
    if registry_ids != rag_ids:
        raise RuntimeError("FORMAL_RAG_ID_MISMATCH")

    formal_by_id = {str(row.get("paper_id") or ""): row for row in formal_rows}
    retrieval = []
    for item in prepared:
        paper_id = item["paper_id"]
        formal = formal_by_id.get(paper_id, {})
        scores = _vector_scores(item["title"], ROOT)
        top_ids = [key for key, _ in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:1000]]
        documents = _load_documents_by_ids(ROOT, top_ids)
        by_doc = {str(row.get("doc_id") or ""): row for row in documents}
        ranks = [
            index + 1 for index, doc_id in enumerate(top_ids)
            if str(by_doc.get(doc_id, {}).get("paper_id") or "") == paper_id
        ]
        result = {
            "document_id": paper_id,
            "title_pass": normalize_title(formal.get("title") or "") == normalize_title(item["title"]),
            "doi_pass": (not item["doi"] or normalize_doi(formal.get("doi") or "") == item["doi"]),
            "semantic_pass": bool(ranks),
            "best_vector_rank": ranks[0] if ranks else None,
        }
        mapping = staged_rag_document_mapping(paper_id, ROOT)
        result["staged_index_chunk_count"] = mapping["chunk_count"]
        result["staged_index_path_matches"] = mapping["source_pdf_paths"] == [str(item["target_pdf"].resolve())]
        result["staged_index_pdf_hash_matches"] = mapping["pdf_hashes"] == [item["sha256"]]
        result["staged_index_data_versions"] = mapping["data_versions"]
        result["staged_index_data_version_matches"] = bool(rag_manifest.get("schema_version")) and (
            mapping["data_versions"] == [rag_manifest["schema_version"]]
        )
        result["rag_manifest_schema_version"] = rag_manifest.get("schema_version")
        result["semantic_query_type"] = "TITLE_VECTOR_LEGACY_DIAGNOSTIC"
        result["semantic_failure_class"] = (
            "INDEX_MISSING" if mapping["chunk_count"] < 1 else
            "PATH_OR_VERSION_MAPPING_FAILURE" if not result["staged_index_path_matches"] or
                                                 not result["staged_index_pdf_hash_matches"] or
                                                 not result["staged_index_data_version_matches"] else
            "INDEXED_BUT_TITLE_VECTOR_RANKING_MISS" if not ranks else "NONE"
        )
        # DOI must be an executed retrieval query, not merely metadata equality.
        doi_ids = doi_rag_lookup(item["doi"], registry, ROOT) if item["doi"] else set()
        result["doi_retrieval_pass"] = not item["doi"] or paper_id in doi_ids
        result["doi_retrieval_route"] = "VERIFIED_CANONICAL_DOI_TO_RAG_DOCUMENT_FK"
        retrieval.append(result)
    write_json(OUTPUT / "retrieval_verification.json", retrieval)
    if not retrieval_release_checks_pass(retrieval):
        raise RuntimeError("NEW_DOCUMENT_RETRIEVAL_FAILED")
    scientific_query = "孔隙尺寸如何影响疲劳寿命Nf？"
    scientific = retrieve_research_evidence(scientific_query, top_k=5, base_dir=ROOT)
    scientific_regression = {
        "question": scientific_query,
        "bm25_executed": bool(scientific.get("bm25_executed")),
        "vector_executed": bool(scientific.get("vector_executed")),
        "result_count": len(scientific.get("results") or []),
    }
    write_json(OUTPUT / "scientific_retrieval_regression.json", scientific_regression)
    if not (scientific_regression["bm25_executed"] and scientific_regression["vector_executed"]
            and scientific_regression["result_count"] > 0):
        raise RuntimeError("SCIENTIFIC_RETRIEVAL_REGRESSION_FAILED")
    return {
        "lock": lock_result,
        "counts": {
            "formal": len(registry),
            "pdf": len(physical),
            "unique_pdf_sha256": len(set(hashes)),
            "rag": len(rag_ids),
            "chunks": contract["chunk_count"],
            "evidence": contract["evidence_record_count"],
            "condition_evidence": contract["condition_evidence_record_count"],
            "formula_candidates": contract["formula_candidate_count"],
            "strict_confirmed": contract["formula_confirmed_count"],
        },
        "retrieval": {
            "tested": len(retrieval),
            "title_pass": sum(row["title_pass"] for row in retrieval),
            "doi_pass": sum(row["doi_pass"] for row in retrieval),
            "semantic_pass": sum(row["semantic_pass"] for row in retrieval),
            "details": retrieval,
        },
        "scientific_retrieval_regression": scientific_regression,
    }


def promote() -> dict[str, Any]:
    if CURATION_LABEL.startswith("SHADOW_"):
        raise RuntimeError("SHADOW_CURATION_CANNOT_BE_PROMOTED")
    from src.unified_rag import build_unified_rag

    check = preflight()
    print(json.dumps({key: value for key, value in check.items() if key != "prepared"}, ensure_ascii=False, indent=2), flush=True)
    snapshot = create_snapshot()
    created_pdfs: list[Path] = []
    created_deep: list[Path] = []
    try:
        apply_sources(check["prepared"], created_pdfs, created_deep)
        metadata = merge_runtime(check["prepared"])
        print(f"building unified RAG for {TARGET_TOTAL} documents", flush=True)
        rag = build_unified_rag(metadata["active_ids"], base_dir=ROOT, required_paper_ids=metadata["active_ids"])
        contract = finalize(metadata, rag)
        verification = verify(check["prepared"], contract)
    except Exception:
        print(f"promotion failed; restoring snapshot {snapshot}", flush=True)
        restore_snapshot(snapshot, created_pdfs, created_deep)
        raise

    mapping = [
        {
            "sequence": row["sequence"],
            "document_id": row["paper_id"],
            "title": row["title"],
            "doi": row["doi"],
            "filename": row["filename"],
            "absolute_path": str(row["target_pdf"].resolve()),
            "sha256": row["sha256"],
            "page_count": row["page_count"],
            "tier": row["item"].get("final_tier"),
            "evidence_count": len(row["evidence_rows"]),
            "condition_evidence_count": len(row["condition_rows"]),
        }
        for row in check["prepared"]
    ]
    write_jsonl(OUTPUT / f"promoted_{NEW_TOTAL}_mapping.jsonl", mapping)
    with (OUTPUT / f"promoted_{NEW_TOTAL}_mapping.csv.tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(mapping[0]))
        writer.writeheader()
        writer.writerows(mapping)
    (OUTPUT / f"promoted_{NEW_TOTAL}_mapping.csv.tmp").replace(OUTPUT / f"promoted_{NEW_TOTAL}_mapping.csv")
    report = {
        "schema_version": "tfc-active-checkpoint-promotion-1.0",
        "completed_at": now(),
        "status": "PASS",
        "old_active": BASELINE_TOTAL,
        "new_documents": NEW_TOTAL,
        "new_active": TARGET_TOTAL,
        "filename_sequence": {"first": check["first_sequence"], "last": check["last_sequence"]},
        "snapshot": str(snapshot.resolve()),
        "contract": contract,
        "rag": rag,
        "verification": verification,
        "mapping_jsonl": str((OUTPUT / f"promoted_{NEW_TOTAL}_mapping.jsonl").resolve()),
    }
    write_json(OUTPUT / "promotion_report.json", report)
    return report


def main() -> int:
    global SELECTED, OUTPUT, BASELINE_TOTAL, NEW_TOTAL, TARGET_TOTAL
    global ACTIVE_VERSION, PRIVATE_RAG_VERSION, CURATION_LABEL, VERSION_STATUS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Perform the checkpoint promotion")
    parser.add_argument("--selected", type=Path, help="Curated batch JSONL; omitted for the original 323 checkpoint")
    parser.add_argument("--output", type=Path, help="Private audit output directory")
    parser.add_argument("--curation-label", default="FORMAL_ACCEPTED_EXPANSION_1000")
    parser.add_argument("--cached-page-validation", action="store_true",
                        help="Use already curated SHA-bound page counts; no PDF re-extraction")
    args = parser.parse_args()
    if args.selected is not None:
        SELECTED = args.selected.resolve()
        OUTPUT = (args.output or SELECTED.parent).resolve()
        BASELINE_TOTAL = len(read_jsonl(ACTIVE_REGISTRY))
        NEW_TOTAL = len(read_jsonl(SELECTED))
        if NEW_TOTAL < 1:
            raise RuntimeError("EMPTY_CURATED_BATCH")
        TARGET_TOTAL = BASELINE_TOTAL + NEW_TOTAL
        ACTIVE_VERSION = f"TitaniumFatigueChat-Active-Corpus-{TARGET_TOTAL}"
        PRIVATE_RAG_VERSION = f"TitaniumFatigueChat-Private-RAG-Active-{TARGET_TOTAL}"
        CURATION_LABEL = args.curation_label
        VERSION_STATUS = "ACTIVE_CORPUS_ACCEPTED_EXPANSION_1000"
        if args.cached_page_validation:
            for item in read_jsonl(SELECTED):
                if not item.get("verification_checks") or not all(item["verification_checks"].values()):
                    raise RuntimeError("CACHED_PAGE_VALIDATION_REQUIRES_CURATED_PROOF")
                CACHED_PAGE_COUNTS[str(Path(item["file_path"]).resolve())] = (
                    int(item["verified_page_count"]), item["sha256"])
    result = promote() if args.apply else preflight()
    if "prepared" in result:
        result = {key: value for key, value in result.items() if key != "prepared"}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
