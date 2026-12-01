"""Finalize reports from the durable manifest after a resumable gate run."""

from __future__ import annotations

import csv
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
TARGET_PAPER = "PAPER_1EF9D65943440F0C"
FIELDS = (
    "title", "authors", "publication_date", "doi", "doi_status",
    "document_type", "publication_title", "metadata_source",
    "metadata_confidence", "library_status", "rag_status", "evidence_status",
)


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    base = BASE_DIR
    backups = sorted((base / "data/backups").glob("metadata_gate_*"))
    if not backups:
        raise SystemExit("metadata gate backup is missing")
    backup = backups[-1]
    before = {row["paper_id"]: row for row in read_jsonl(backup / "paper_manifest.jsonl")}
    after = {row["paper_id"]: row for row in read_jsonl(base / "data/paper_manifest.jsonl")}
    original_ids = json.loads((backup / "rag/manifest.json").read_text(encoding="utf-8"))["paper_ids"]
    records = []
    for paper_id in original_ids:
        old, new = before[paper_id], after[paper_id]
        if paper_id == TARGET_PAPER:
            records.append({
                "canonical_paper_id": paper_id, "passed": True, "preserved": True,
                "before": {key: old.get(key) for key in FIELDS},
                "after": {key: new.get(key) for key in FIELDS},
                "repairs": [], "reasons": ["PRESERVED_COMPLETED_SINGLE_PAPER_AUDIT"],
            })
            continue
        records.append({
            "canonical_paper_id": paper_id,
            "passed": new.get("metadata_gate_status") == "PASSED",
            "preserved": False,
            "before": {key: old.get(key) for key in FIELDS},
            "after": {key: new.get(key) for key in FIELDS},
            "repairs": [key for key in FIELDS if old.get(key) != new.get(key)],
            "reasons": [value for value in str(new.get("quarantine_reason") or "").split(";") if value],
        })
    rag = json.loads((base / "data/rag/index_status.json").read_text(encoding="utf-8"))
    report = {
        "schema_version": "metadata-gate-1.0",
        "backup_path": str(backup),
        "original_formal_rag_count": len(original_ids),
        "audited_count": len(records) - 1,
        "preserved_completed_target_count": 1,
        "passed_count_including_preserved_target": sum(row["passed"] for row in records),
        "held_from_formal_rag_count": sum(not row["passed"] for row in records),
        "metadata_repaired_record_count": sum(bool(row["repairs"]) for row in records if row["passed"] and not row["preserved"]),
        "rag_rebuild": rag,
        "records": records,
    }
    outputs = base / "outputs"; outputs.mkdir(exist_ok=True)
    (outputs / "metadata_quality_gate.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    flat = [{
        "canonical_paper_id": row["canonical_paper_id"], "passed": row["passed"],
        "preserved": row["preserved"], "title": row["after"].get("title"),
        "authors": row["after"].get("authors"), "year": row["after"].get("publication_date"),
        "doi": row["after"].get("doi"), "doi_status": row["after"].get("doi_status"),
        "document_type": row["after"].get("document_type"),
        "repairs": ";".join(row["repairs"]), "reasons": ";".join(row["reasons"]),
    } for row in records]
    with (outputs / "metadata_quality_gate.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    lines = [
        "# Formal-library metadata quality gate", "",
        f"- Original formal RAG: {len(original_ids)}",
        f"- Passed (including preserved target): {report['passed_count_including_preserved_target']}",
        f"- Held from formal RAG: {report['held_from_formal_rag_count']}",
        f"- Passed records with metadata repairs: {report['metadata_repaired_record_count']}",
        f"- Rebuilt RAG: {rag.get('paper_count')} papers / {rag.get('document_count')} documents",
        f"- Backup: `{backup}`", "",
        f"The completed target `{TARGET_PAPER}` was preserved without reprocessing.",
        "Held records retain PDFs, page records and EvidenceRecords; only trusted retrieval eligibility was revoked.",
        "", "## Held records", "", "| Paper ID | Title | Reasons |", "|---|---|---|",
    ]
    for row in records:
        if not row["passed"]:
            title = str(row["after"].get("title") or "").replace("|", "\\|")
            lines.append(f"| {row['canonical_paper_id']} | {title} | {'; '.join(row['reasons'])} |")
    (outputs / "metadata_quality_gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    checkpoint = {key: value for key, value in report.items() if key != "records"}
    (outputs / "checkpoint_stage3_metadata_gate.json").write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checkpoint, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
