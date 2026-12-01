"""Transactionally promote isolated, double-gated v1.1 papers into the active corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.auto_oa_pipeline import evaluate_auto_rag_gate
from src.formal_pdf_protection import validate_formal_pdf_locks
from src.stage1_store import load_paper_manifest, stage1_paths
from src.unified_rag import build_unified_rag


OUTPUT = ROOT / "outputs/literature_expansion_v1_1/formal_promotion_round2"
ISOLATED = ROOT / "outputs/literature_expansion_v1_1/isolated_scientific_gate"
FULLTEXT_AUDIT = ROOT / "outputs/literature_expansion_v1_1/fulltext_gate/candidate_fulltext_audit.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _selection() -> list[dict[str, Any]]:
    screened = {
        (str(row["round"]), str(row["candidate_id"]))
        for row in _jsonl(FULLTEXT_AUDIT)
        if row.get("status") == "FULLTEXT_SCREENED"
    }
    passed = [
        row for row in _jsonl(ISOLATED / "gate_results.jsonl")
        if row.get("gate_passed") and (str(row["round"]), str(row["candidate_id"])) in screened
    ]
    # Keep the first 20-paper checkpoint at <=25% for every primary topic.
    surface = [row for row in passed if (row.get("topic") or ["UNKNOWN"])[0] == "surface"]
    other = [row for row in passed if (row.get("topic") or ["UNKNOWN"])[0] != "surface"]
    ordered = [*other, *surface[:4], *surface[4:]]
    return ordered


def _topic_snapshot(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter((row.get("topic") or ["UNKNOWN"])[0] for row in rows)
    total = len(rows)
    return {
        "paper_count": total,
        "primary_topic_counts": dict(sorted(counts.items())),
        "max_topic_share": max((count / total for count in counts.values()), default=0.0),
    }


def _copy_selected_artifacts(selected: list[dict[str, Any]]) -> dict[str, Any]:
    workspace = ISOLATED / "workspace"
    selected_ids = {str(row["paper_id"]) for row in selected}
    source_paths = stage1_paths(workspace)
    target_paths = stage1_paths(ROOT)
    target_paths["canonical_pdf_dir"].mkdir(parents=True, exist_ok=True)
    target_paths["deep_read_root"].mkdir(parents=True, exist_ok=True)

    isolated_manifest = {str(row.get("paper_id") or ""): row for row in load_paper_manifest(workspace)}
    main_manifest = load_paper_manifest(ROOT)
    main_by_id = {str(row.get("paper_id") or ""): row for row in main_manifest}
    copied_pdfs: list[str] = []
    copied_deep_read: list[str] = []
    for paper_id in selected_ids:
        source_row = dict(isolated_manifest[paper_id])
        source_pdf = Path(str(source_row["canonical_pdf_path"]))
        target_pdf = target_paths["canonical_pdf_dir"] / source_pdf.name
        if not target_pdf.is_file():
            shutil.copy2(source_pdf, target_pdf)
            copied_pdfs.append(str(target_pdf))
        if _sha256(target_pdf) != str(source_row.get("file_hash_sha256") or ""):
            raise RuntimeError(f"PROMOTION_PDF_SHA_MISMATCH:{paper_id}")
        source_deep = source_paths["deep_read_root"] / paper_id
        target_deep = target_paths["deep_read_root"] / paper_id
        if target_deep.exists():
            shutil.rmtree(target_deep)
        shutil.copytree(source_deep, target_deep)
        copied_deep_read.append(str(target_deep))
        source_row.update({
            "canonical_pdf_path": str(target_pdf.resolve()),
            "library_status": "FORMAL",
            "formal_status": "FORMAL_INDEXED",
            "rag_status": "PENDING_V1_1_REBUILD",
            "evidence_status": "AUTO_VALIDATED",
            "dataset_version": "TitaniumFatigueChat-v1.1",
            "updated_at": _now(),
        })
        gate_row = next(row for row in selected if row["paper_id"] == paper_id)
        source_row["evidence_tier"] = gate_row["tier"]
        source_row["tier_reason"] = "V1_1_LEGAL_OA_FULLTEXT_AND_SCIENTIFIC_GATE"
        source_row["tier_role_limit"] = "DIRECT_SUPPORT" if gate_row["tier"] == "TIER1_CORE_DIRECT" else "CONDITION_DEPENDENT"
        if paper_id in main_by_id:
            main_by_id[paper_id].update(source_row)
        else:
            main_manifest.append(source_row)
            main_by_id[paper_id] = source_row
    _write_jsonl(target_paths["paper_manifest"], main_manifest)

    isolated_pdf_rows = _jsonl(source_paths["pdf_files"])
    main_pdf_rows = _jsonl(target_paths["pdf_files"]) if target_paths["pdf_files"].is_file() else []
    existing_pdf_keys = {(str(row.get("paper_id") or ""), str(row.get("file_hash_sha256") or row.get("sha256") or "")) for row in main_pdf_rows}
    for row in isolated_pdf_rows:
        if str(row.get("paper_id") or "") not in selected_ids:
            continue
        value = dict(row)
        source_pdf = Path(str(value.get("canonical_pdf_path") or ""))
        value["canonical_pdf_path"] = str((target_paths["canonical_pdf_dir"] / source_pdf.name).resolve())
        key = (str(value.get("paper_id") or ""), str(value.get("file_hash_sha256") or value.get("sha256") or ""))
        if key not in existing_pdf_keys:
            main_pdf_rows.append(value)
            existing_pdf_keys.add(key)
    _write_jsonl(target_paths["pdf_files"], main_pdf_rows)

    source_evidence = workspace / "data/evidence/trusted_evidence.csv"
    target_evidence = ROOT / "data/evidence/trusted_evidence.csv"
    with source_evidence.open(encoding="utf-8-sig", newline="") as stream:
        source_reader = csv.DictReader(stream)
        source_fields = list(source_reader.fieldnames or [])
        selected_evidence = [row for row in source_reader if str(row.get("canonical_paper_id") or row.get("paper_id") or "") in selected_ids]
    with target_evidence.open(encoding="utf-8-sig", newline="") as stream:
        target_reader = csv.DictReader(stream)
        target_fields = list(target_reader.fieldnames or [])
        target_rows = list(target_reader)
    fields = list(dict.fromkeys([*target_fields, *source_fields]))
    evidence_ids = {str(row.get("evidence_id") or "") for row in target_rows}
    for row in selected_evidence:
        if str(row.get("evidence_id") or "") not in evidence_ids:
            target_rows.append(row)
            evidence_ids.add(str(row.get("evidence_id") or ""))
    temporary = target_evidence.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(target_rows)
    temporary.replace(target_evidence)

    source_conditions = _jsonl(workspace / "data/evidence/condition_evidence_records.jsonl")
    target_conditions_path = ROOT / "data/evidence/condition_evidence_records.jsonl"
    target_conditions = _jsonl(target_conditions_path)
    condition_ids = {str(row.get("evidence_id") or "") for row in target_conditions}
    selected_conditions = [row for row in source_conditions if str(row.get("canonical_paper_id") or "") in selected_ids]
    for row in selected_conditions:
        if str(row.get("evidence_id") or "") not in condition_ids:
            target_conditions.append(row)
            condition_ids.add(str(row.get("evidence_id") or ""))
    _write_jsonl(target_conditions_path, target_conditions)
    return {
        "copied_pdfs": copied_pdfs,
        "copied_deep_read": copied_deep_read,
        "selected_evidence_count": len(selected_evidence),
        "selected_condition_count": len(selected_conditions),
    }


def _update_formal_manifests(selected: list[dict[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    manifest_path = ROOT / "data/system/verified_dataset_v1_1_manifest.json"
    lock_path = ROOT / "data/system/formal_pdf_lock_manifest_v1_1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    existing_ids = {str(row.get("document_id") or "") for row in manifest["papers"]}
    manifest_records = {str(row.get("paper_id") or ""): row for row in load_paper_manifest(ROOT)}
    additions = []
    lock_additions = []
    for row in selected:
        paper_id = str(row["paper_id"])
        if paper_id in existing_ids:
            raise RuntimeError(f"FORMAL_DOCUMENT_ALREADY_PRESENT:{paper_id}")
        record = manifest_records[paper_id]
        pdf = Path(str(record["canonical_pdf_path"]))
        tier = str(row["tier"])
        addition = {
            "document_id": paper_id,
            "title": row["title"],
            "doi": row.get("DOI") or "",
            "authors": record.get("authors") or "",
            "year": record.get("publication_date") or "UNKNOWN",
            "pdf_path": pdf.relative_to(ROOT).as_posix(),
            "verified_sha256": _sha256(pdf),
            "page_count": int(record.get("real_page_count") or 0),
            "formal": True,
            "evidence_tier": tier,
            "tier_reason": "V1_1_LEGAL_OA_FULLTEXT_AND_SCIENTIFIC_GATE",
            "tier_role_limit": "DIRECT_SUPPORT" if tier == "TIER1_CORE_DIRECT" else "CONDITION_DEPENDENT",
            "version_status": "V1_1_FORMAL_ADDITION",
            "primary_topic": (row.get("topic") or ["UNKNOWN"])[0],
            "source_round": row["round"],
        }
        additions.append(addition)
        lock_additions.append({
            "document_id": paper_id,
            "expected_filename": pdf.name,
            "canonical_path": pdf.relative_to(ROOT).as_posix(),
            "canonical_sha256": addition["verified_sha256"],
            "version_status": "V1_1_FORMAL_ADDITION",
            "formal": True,
        })
    manifest["papers"].extend(additions)
    manifest["verified_paper_count"] = len(manifest["papers"])
    manifest["generated_at"] = _now()
    manifest["status"] = "FORMAL"
    lock["documents"].extend(lock_additions)
    lock["verified_paper_count"] = len(lock["documents"])
    lock["generated_at"] = _now()
    _write_json(manifest_path, manifest)
    _write_json(lock_path, lock)
    return [str(row["document_id"]) for row in manifest["papers"]], {"additions": additions, "lock_additions": lock_additions}


def _backup(paths: list[Path], backup_root: Path) -> dict[str, bool]:
    state: dict[str, bool] = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        target = backup_root / relative
        state[str(relative)] = path.exists()
        if path.is_dir():
            shutil.copytree(path, target)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    return state


def _restore(paths: list[Path], backup_root: Path, state: dict[str, bool]) -> None:
    for path in paths:
        relative = path.relative_to(ROOT)
        existed = bool(state.get(str(relative)))
        backup = backup_root / relative
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
        if not existed:
            continue
        if backup.is_dir():
            shutil.copytree(backup, path)
        elif backup.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    selected = _selection()
    report = {
        "selected_count": len(selected),
        "tier_counts": dict(Counter(row["tier"] for row in selected)),
        "topic_checkpoint_20": _topic_snapshot(selected[:20]),
        "topic_final": _topic_snapshot(selected),
        "applied": False,
    }
    if not selected:
        raise SystemExit("NO_DOUBLE_GATED_CANDIDATES")
    if report["topic_checkpoint_20"]["max_topic_share"] > 0.25 or report["topic_final"]["max_topic_share"] > 0.25:
        raise SystemExit("TOPIC_CONCENTRATION_GATE_FAILED")
    if not args.apply:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    OUTPUT.mkdir(parents=True, exist_ok=True)
    backup_root = OUTPUT / f"transaction_backup_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    mutable = [
        ROOT / "data/paper_manifest.jsonl",
        ROOT / "data/pdf_files.jsonl",
        ROOT / "data/evidence/trusted_evidence.csv",
        ROOT / "data/evidence/condition_evidence_records.jsonl",
        ROOT / "data/system/verified_dataset_v1_1_manifest.json",
        ROOT / "data/system/formal_pdf_lock_manifest_v1_1.json",
        ROOT / "data/rag",
    ]
    isolated_manifest = {
        str(row.get("paper_id") or ""): row
        for row in load_paper_manifest(ISOLATED / "workspace")
    }
    for row in selected:
        paper_id = str(row["paper_id"])
        source_pdf = Path(str(isolated_manifest[paper_id]["canonical_pdf_path"]))
        mutable.extend([
            ROOT / "paper/pdfs" / source_pdf.name,
            ROOT / "data/deep_read" / paper_id,
        ])
    backup_state = _backup(mutable, backup_root)
    _write_json(backup_root / "backup_state.json", backup_state)
    try:
        copied = _copy_selected_artifacts(selected)
        gate_failures = {}
        for row in selected:
            gate = evaluate_auto_rag_gate(str(row["paper_id"]), base_dir=ROOT)
            if not gate["passed"]:
                gate_failures[str(row["paper_id"])] = gate["reasons"]
        if gate_failures:
            raise RuntimeError("MAIN_WORKSPACE_GATE_MISMATCH:" + json.dumps(gate_failures, sort_keys=True))
        all_ids, formal = _update_formal_manifests(selected)
        lock_audit = validate_formal_pdf_locks(ROOT)
        if lock_audit["verified"] != len(all_ids):
            raise RuntimeError("FORMAL_LOCK_COUNT_MISMATCH")
        rag = build_unified_rag(all_ids, base_dir=ROOT, required_paper_ids=all_ids)
        manifest_rows = load_paper_manifest(ROOT)
        selected_ids = {str(row["paper_id"]) for row in selected}
        for row in manifest_rows:
            if str(row.get("paper_id") or "") in selected_ids:
                row["rag_status"] = "INDEXED_STAGE3_UNIFIED"
                row["formal_status"] = "FORMAL_INDEXED"
                row["library_status"] = "FORMAL"
        _write_jsonl(stage1_paths(ROOT)["paper_manifest"], manifest_rows)
        report.update({
            "applied": True,
            "formal_document_count": len(all_ids),
            "copied": copied,
            "formal_manifest": formal,
            "formal_lock": lock_audit,
            "rag": rag,
        })
        _write_json(OUTPUT / "promotion_report.json", report)
        failure_marker = OUTPUT / "promotion_failed.json"
        if failure_marker.is_file():
            failure_marker.unlink()
        print(json.dumps({
            "applied": True,
            "selected_count": len(selected),
            "formal_document_count": len(all_ids),
            "formal_lock_verified": lock_audit["verified"],
            "rag": rag,
        }, ensure_ascii=True, indent=2))
        return 0
    except Exception as exc:
        _restore(mutable, backup_root, backup_state)
        _write_json(OUTPUT / "promotion_failed.json", {
            "failed_at": _now(), "backup_root": str(backup_root),
            "restored": True, "error": f"{type(exc).__name__}:{str(exc)[:500]}",
        })
        raise


if __name__ == "__main__":
    raise SystemExit(main())
