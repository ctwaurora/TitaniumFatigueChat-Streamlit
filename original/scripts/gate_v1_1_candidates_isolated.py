"""Run Evidence and Condition gates in an isolated v1.1 workspace."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.auto_oa_pipeline import evaluate_auto_rag_gate
from src.condition_evidence import NOT_REPORTED, extract_conditions
from src.oa_literature import ingest_verified_oa_bytes
from src.stage1_store import load_paper_manifest


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _append_conditions(workspace: Path, paper_id: str) -> int:
    evidence_path = workspace / "data/evidence/trusted_evidence.csv"
    condition_path = workspace / "data/evidence/condition_evidence_records.jsonl"
    condition_path.parent.mkdir(parents=True, exist_ok=True)
    existing: set[str] = set()
    if condition_path.is_file():
        for line in condition_path.read_text(encoding="utf-8").splitlines():
            try:
                existing.add(str(json.loads(line).get("evidence_id") or ""))
            except json.JSONDecodeError:
                continue
    additions: list[dict[str, Any]] = []
    if not evidence_path.is_file():
        return 0
    with evidence_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            row_paper_id = str(row.get("canonical_paper_id") or row.get("paper_id") or "")
            evidence_id = str(row.get("evidence_id") or "")
            if row_paper_id != paper_id or not evidence_id or evidence_id in existing:
                continue
            conditions = extract_conditions(
                str(row.get("original_text") or ""),
                row.get("experimental_conditions") or row.get("conditions"),
            )
            additions.append({
                "condition_evidence_id": f"CE_{hashlib.sha256(evidence_id.encode()).hexdigest()[:20].upper()}",
                "evidence_id": evidence_id,
                "canonical_paper_id": paper_id,
                "claim": row.get("claim"),
                "original_text": row.get("original_text"),
                "page_number": row.get("page_number"),
                "section": row.get("section"),
                "evidence_role": row.get("evidence_role") or row.get("support_or_counter"),
                "directness": row.get("directness"),
                "source_hash": row.get("source_hash"),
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
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return sum(
        str(json.loads(line).get("canonical_paper_id") or "") == paper_id
        for line in condition_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def _candidate_lookup() -> dict[tuple[str, str], dict[str, Any]]:
    sources = {
        "RECOVERY_350": ROOT / "outputs/literature_expansion_v1_1/candidate_recovery_round/candidate_registry_recovered.jsonl",
        "NEW_DISCOVERY": ROOT / "outputs/literature_expansion_v1_1/new_discovery_round/candidate_registry.jsonl",
    }
    return {
        (round_name, str(row.get("candidate_id") or "")): row
        for round_name, path in sources.items()
        for row in _jsonl(path)
    }


def _best_public_url(candidate: dict[str, Any]) -> str:
    direct = str(candidate.get("pdf_candidate_url") or "")
    if direct.startswith("https://"):
        return direct
    return next(
        (
            str(location.get("pdf_url") or "")
            for location in candidate.get("OA_locations") or []
            if str(location.get("pdf_url") or "").startswith("https://")
        ),
        "https://openalex.org/",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "outputs/literature_expansion_v1_1/fulltext_gate/candidate_fulltext_audit.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/literature_expansion_v1_1/isolated_scientific_gate")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    workspace = args.output / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "gate_results.jsonl"
    prior = _jsonl(result_path) if result_path.is_file() else []
    completed = {(row["round"], row["candidate_id"]) for row in prior}
    candidates = _candidate_lookup()
    rows = [row for row in _jsonl(args.audit) if row.get("status") == "FULLTEXT_SCREENED"]
    processed = len(prior)

    for row in rows:
        key = (str(row["round"]), str(row["candidate_id"]))
        if key in completed:
            continue
        candidate = candidates.get(key) or {}
        file_path = Path(str(row.get("local_candidate_file") or ""))
        result: dict[str, Any] = {
            "round": key[0],
            "candidate_id": key[1],
            "title": row.get("title") or "",
            "DOI": row.get("DOI") or "",
            "tier": row.get("tier") or "UNASSIGNED",
            "topic": row.get("topic") or [],
            "document_type": row.get("document_type") or "ORIGINAL_OR_OTHER",
            "sha256": row.get("sha256") or _sha256(file_path),
            "paper_id": "",
            "deep_read_complete": False,
            "evidence_count": 0,
            "direct_evidence_count": 0,
            "condition_evidence_count": 0,
            "gate_passed": False,
            "gate_reasons": [],
        }
        existing = next(
            (record for record in load_paper_manifest(workspace) if str(record.get("file_hash_sha256") or "") == result["sha256"]),
            None,
        )
        if existing:
            paper_id = str(existing.get("paper_id") or "")
            ingested = {"paper_id": paper_id, "status": str(existing.get("extraction_status") or "CACHED")}
        else:
            oa_candidate = {
                "title": str(row.get("title") or ""),
                "authors": "; ".join(str(value) for value in row.get("authors") or []),
                "year": str(row.get("year") or "UNKNOWN"),
                "date": str(row.get("year") or "UNKNOWN"),
                "doi": str(row.get("DOI") or ""),
                "pdf_url": _best_public_url(candidate),
                "metadata_source": ",".join(str(value) for value in row.get("source_database") or []),
                "oa_source": ",".join(str(value) for value in row.get("source_database") or []),
                "oa_status": str(row.get("oa_status") or "UNKNOWN"),
                "is_oa": True,
                "license": next(
                    (
                        str(value.get("license") or "")
                        for value in row.get("version_provenance") or []
                        if str(value.get("license") or "").upper() not in {"", "UNKNOWN"}
                    ),
                    "",
                ),
            }
            ingested = ingest_verified_oa_bytes(oa_candidate, file_path.read_bytes(), base_dir=workspace)
            paper_id = str(ingested.get("paper_id") or "")
        result["paper_id"] = paper_id
        result["deep_read_complete"] = bool((ingested.get("deep_read") or {}).get("deep_read_complete")) or ingested.get("status") == "DEEP_READ_COMPLETE"
        if not paper_id:
            result["gate_reasons"] = [str(ingested.get("failure_reason") or ingested.get("reason") or ingested.get("status") or "INGEST_FAILED")]
        else:
            condition_added = _append_conditions(workspace, paper_id)
            gate = evaluate_auto_rag_gate(paper_id, base_dir=workspace)
            result["deep_read_complete"] = bool(gate.get("sequential_scan_complete") and gate.get("variable_sweep_complete") and gate.get("missing_audit_complete"))
            result["evidence_count"] = int(gate.get("evidence_count") or 0)
            result["condition_evidence_count"] = condition_added
            result["gate_reasons"] = list(gate.get("reasons") or [])
            if result["evidence_count"] and condition_added != result["evidence_count"]:
                result["gate_reasons"].append("CONDITION_EXTRACTION_COVERAGE_MISMATCH")
            result["gate_reasons"] = list(dict.fromkeys(result["gate_reasons"]))
            result["gate_passed"] = bool(gate.get("passed")) and not result["gate_reasons"]
            manifest_record = next((value for value in load_paper_manifest(workspace) if value.get("paper_id") == paper_id), {})
            result["direct_evidence_count"] = int(manifest_record.get("direct_evidence_count") or ingested.get("direct_evidence_count") or 0)
        with result_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
        processed += 1
        print(
            f"SCIENTIFIC_GATE_PROGRESS {processed}/{len(rows)} pass={int(result['gate_passed'])} evidence={result['evidence_count']}",
            flush=True,
        )

    results = _jsonl(result_path)
    passed = [row for row in results if row.get("gate_passed")]
    summary = {
        "fulltext_screened_inputs": len(rows),
        "scientific_gate_processed": len(results),
        "scientific_gate_passed": len(passed),
        "scientific_gate_failed": len(results) - len(passed),
        "evidence_extracted": sum(int(row.get("evidence_count") or 0) for row in passed),
        "condition_evidence_extracted": sum(int(row.get("condition_evidence_count") or 0) for row in passed),
        "formal_accepted": 0,
        "formal_acceptance_performed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
