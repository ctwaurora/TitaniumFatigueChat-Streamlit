"""Promote only explicitly enumerated, fully gated v1.1 candidate PDFs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.auto_oa_pipeline import evaluate_auto_rag_gate
from src.condition_evidence import NOT_REPORTED, extract_conditions
from src.stage1_store import load_paper_manifest, stage1_paths
from src.unified_rag import build_unified_rag

V1_IDS = ROOT / "data/system/verified_dataset_v1_candidate_manifest.json"
V11_MANIFEST = ROOT / "data/system/verified_dataset_v1_1_manifest.json"
V11_LOCK = ROOT / "data/system/formal_pdf_lock_manifest_v1_1.json"
CANDIDATES = {
    "PAPER_0ABF1B9CB910AF5C": ("TIER1_CORE_DIRECT", "PBF-LB Ti-6Al-4V XCT fatigue-initiating pore segmentation", "DIRECT_SUPPORT"),
    "PAPER_37E0201B6B64E973": ("TIER2_NEAR_DOMAIN", "EBM Ti-6Al-4V residual stress and internal-defect transfer evidence", "CONDITION_DEPENDENT"),
    "PAPER_CDD342CEDB9BDF96": ("TIER2_NEAR_DOMAIN", "SEBM Ti-6Al-4V HIP by machining-depth interaction", "CONDITION_DEPENDENT"),
}


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def append_conditions(new_ids: set[str]) -> int:
    evidence_path = ROOT / "data/evidence/trusted_evidence.csv"
    condition_path = ROOT / "data/evidence/condition_evidence_records.jsonl"
    existing_lines = condition_path.read_text(encoding="utf-8").splitlines() if condition_path.is_file() else []
    existing_ids = set()
    for line in existing_lines:
        try:
            existing_ids.add(str(json.loads(line).get("evidence_id") or ""))
        except json.JSONDecodeError:
            pass
    additions = []
    with evidence_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            paper_id = str(row.get("canonical_paper_id") or row.get("paper_id") or "")
            evidence_id = str(row.get("evidence_id") or "")
            if paper_id not in new_ids or not evidence_id or evidence_id in existing_ids:
                continue
            conditions = extract_conditions(str(row.get("original_text") or ""), row.get("experimental_conditions") or row.get("conditions"))
            additions.append({
                "condition_evidence_id": f"CE_{hashlib.sha256(evidence_id.encode()).hexdigest()[:20].upper()}",
                "evidence_id": evidence_id, "canonical_paper_id": paper_id,
                "claim": row.get("claim"), "original_text": row.get("original_text"),
                "page_number": row.get("page_number"), "section": row.get("section"),
                "evidence_role": row.get("evidence_role") or row.get("support_or_counter"),
                "directness": row.get("directness"), "source_hash": row.get("source_hash"),
                **conditions,
                "independent_variables": row.get("independent_variables") or NOT_REPORTED,
                "dependent_variables": row.get("dependent_variables") or NOT_REPORTED,
                "control_variables": row.get("control_variables") or NOT_REPORTED,
                "result_direction": row.get("result_direction") or NOT_REPORTED,
                "mechanism": row.get("mechanism") or NOT_REPORTED,
                "uncertainty": row.get("uncertainty") or NOT_REPORTED,
                "extraction_basis": "EXPLICIT_TEXT_RULE_OR_EXISTING_STRUCTURED_FIELD",
            })
    with condition_path.open("a", encoding="utf-8", newline="\n") as stream:
        for row in additions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(additions)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Required to mutate the active v1.1 dataset")
    args = parser.parse_args()
    rows = load_paper_manifest(ROOT)
    by_id = {str(row.get("paper_id") or ""): row for row in rows}
    gates = {paper_id: evaluate_auto_rag_gate(paper_id, base_dir=ROOT) for paper_id in CANDIDATES}
    failures = {paper_id: gate["reasons"] for paper_id, gate in gates.items() if not gate["passed"]}
    report = {"candidates": len(CANDIDATES), "gate_pass": len(CANDIDATES) - len(failures), "failures": failures, "applied": False}
    if failures or not args.apply:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if failures else 0

    for paper_id, (tier, reason, role_limit) in CANDIDATES.items():
        row = by_id[paper_id]
        row.update({
            "library_status": "FORMAL", "formal_status": "FORMAL_INDEXED",
            "rag_status": "PENDING_V1_1_REBUILD", "evidence_status": "AUTO_VALIDATED",
            "evidence_tier": tier, "tier_reason": reason, "tier_role_limit": role_limit,
            "dataset_version": "TitaniumFatigueChat-v1.1", "updated_at": now(),
        })

    v1 = json.loads(V1_IDS.read_text(encoding="utf-8"))
    v1_papers = [dict(row) for row in v1["papers"]]
    for row in v1_papers:
        row.setdefault("evidence_tier", "TIER1_CORE_DIRECT")
        row.setdefault("tier_reason", "V1_FROZEN_FORMAL_CORPUS")
    additions = []
    locks = []
    for paper_id in CANDIDATES:
        row = by_id[paper_id]
        pdf = Path(str(row.get("canonical_pdf_path") or ""))
        additions.append({
            "document_id": paper_id, "title": row.get("title"), "doi": row.get("doi"),
            "authors": row.get("authors"), "year": row.get("publication_date") or "UNKNOWN",
            "pdf_path": pdf.relative_to(ROOT).as_posix(), "verified_sha256": sha256(pdf), "page_count": int(row.get("real_page_count") or 0),
            "formal": True, "evidence_tier": row["evidence_tier"], "tier_reason": row["tier_reason"],
            "tier_role_limit": row["tier_role_limit"], "version_status": "V1_1_FORMAL_ADDITION",
        })
        locks.append({
            "document_id": paper_id, "expected_filename": pdf.name, "canonical_path": pdf.relative_to(ROOT).as_posix(),
            "canonical_sha256": sha256(pdf), "version_status": "V1_1_FORMAL_ADDITION", "formal": True,
        })
    v1_lock = json.loads((ROOT / "data/system/formal_pdf_lock_manifest.json").read_text(encoding="utf-8"))
    all_papers = v1_papers + additions
    write_json(V11_MANIFEST, {
        "schema_version": "verified-dataset-v1.1", "dataset_version": "TitaniumFatigueChat-v1.1",
        "parent_dataset": "TitaniumFatigueChat-v1.0", "parent_verified_paper_count": 208,
        "parent_dataset_sha256": "cbc925bcea27c4ced613adce5b670e8590b4a3bdd9d6b6a286dd29a79d96e62d",
        "generated_at": now(), "status": "FORMAL", "verified_paper_count": len(all_papers), "papers": all_papers,
    })
    write_json(V11_LOCK, {
        "schema_version": "formal-pdf-lock-1.1", "generated_at": now(), "fail_closed": True,
        "verified_paper_count": len(all_papers), "parent_lock": "data/system/formal_pdf_lock_manifest.json",
        "documents": [*v1_lock["documents"], *locks],
    })
    write_json(ROOT / "data/system/active_dataset_manifest.json", {"dataset_version": "TitaniumFatigueChat-v1.1", "manifest_path": "data/system/verified_dataset_v1_1_manifest.json"})
    write_json(ROOT / "data/system/active_formal_pdf_lock.json", {"dataset_version": "TitaniumFatigueChat-v1.1", "manifest_path": "data/system/formal_pdf_lock_manifest_v1_1.json"})
    write_jsonl(stage1_paths(ROOT)["paper_manifest"], rows)
    condition_added = append_conditions(set(CANDIDATES))
    status = build_unified_rag([str(row["document_id"]) for row in all_papers], base_dir=ROOT, required_paper_ids=[str(row["document_id"]) for row in all_papers])
    rows = load_paper_manifest(ROOT)
    for row in rows:
        if str(row.get("paper_id") or "") in CANDIDATES:
            row["formal_status"] = "FORMAL_INDEXED"
            row["library_status"] = "FORMAL"
            row["rag_status"] = "INDEXED_STAGE3_UNIFIED"
    write_jsonl(stage1_paths(ROOT)["paper_manifest"], rows)
    report.update({"applied": True, "formal_document_count": len(all_papers), "condition_records_added": condition_added, "rag": status})
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
