"""Freeze the 208-document Verified Dataset v1 after terminal gap auditing."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/system/verified_dataset_v1_candidate_manifest.json"
TARGET = ROOT / "data/system/verified_dataset_v1_manifest.json"
OUT = ROOT / "outputs/paper_readiness_finalization"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main() -> int:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    papers = list(source.get("papers") or [])
    failures = []
    locked = []
    for row in papers:
        path = Path(str(row.get("pdf_path") or ""))
        actual = _sha256(path) if path.is_file() else "MISSING"
        expected = str(row.get("verified_sha256") or "")
        if actual != expected:
            failures.append({"document_id": row.get("document_id"), "failure": "PDF_HASH_MISMATCH_OR_MISSING"})
        locked.append({
            "document_id": row.get("document_id"),
            "title": row.get("title"),
            "doi": row.get("doi"),
            "year": row.get("year"),
            "verified_sha256": expected,
            "evidence_record_count": row.get("evidence_record_count"),
            "condition_evidence_record_count": row.get("condition_evidence_record_count"),
            "formula_record_count": row.get("formula_record_count"),
        })
    acceptance = json.loads((OUT / "18_dual_flagship_real.json").read_text(encoding="utf-8"))
    gaps = json.loads((OUT / "17_final_gap_citation_chaining.json").read_text(encoding="utf-8"))
    dataset_passed = (
        len(papers) == 208
        and int(source.get("verified_paper_count") or source.get("document_count") or 0) == 208
        and not failures
        and gaps.get("all_gaps_frozen") is True
    )
    freeze_contract = {
        "dataset_version": "TitaniumFatigueChat-Verified-Dataset-v1.0",
        "document_count": 208,
        "evidence_record_count": source.get("evidence_record_count"),
        "condition_evidence_record_count": source.get("condition_evidence_record_count"),
        "formula_record_count": source.get("formula_record_count"),
        "source_candidate_contract_sha256": source.get("dataset_contract_sha256"),
        "documents": locked,
    }
    payload = {
        "schema_version": "verified-dataset-freeze-1.0",
        "status": "FROZEN" if dataset_passed else "FREEZE_FAILED",
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **freeze_contract,
        "dataset_contract_sha256": _canonical_hash(freeze_contract),
        "terminal_gap_audit": {
            "five_gaps_frozen_as_evidence_gap": bool(gaps.get("all_gaps_frozen")),
            "quantity_expansion": "STOPPED",
        },
        "deepseek_acceptance": {
            "scope": acceptance.get("validation_scope"),
            "passed": acceptance.get("passed"),
            "release_gate_only": True,
            "affects_dataset_integrity_freeze": False,
        },
        "pdf_hash_failures": failures,
    }
    TARGET.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "19_dataset_v1_freeze.md").write_text(
        "\n".join([
            "# Verified Dataset v1 freeze",
            "",
            f"- Status: **{payload['status']}**",
            "- Verified documents/PDFs: 208 / 208",
            f"- EvidenceRecords: {payload['evidence_record_count']}",
            f"- ConditionEvidenceRecords: {payload['condition_evidence_record_count']}",
            f"- FormulaRecords: {payload['formula_record_count']}",
            f"- Frozen contract SHA-256: `{payload['dataset_contract_sha256']}`",
            "- Terminal citation chaining: five gaps recorded as `EVIDENCE_GAP`; quantity expansion stopped.",
            f"- Real DeepSeek dual-flagship acceptance: {'PASS' if acceptance.get('passed') else 'FAIL'} "
            "(separate release gate; does not alter dataset integrity).",
        ]) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: payload[key] for key in ("status", "dataset_version", "document_count", "dataset_contract_sha256")}, indent=2))
    return 0 if dataset_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
