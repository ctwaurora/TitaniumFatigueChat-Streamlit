from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.metadata_gate import run_metadata_gate
from src.unified_rag import build_unified_rag


PRESERVED_COMPLETED_AUDITS = {"PAPER_1EF9D65943440F0C"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    base = args.base_dir.resolve()
    manifest = json.loads((base / "data/rag/manifest.json").read_text(encoding="utf-8"))
    original_ids = list(manifest.get("paper_ids") or [])
    target_ids = [paper_id for paper_id in original_ids if paper_id not in PRESERVED_COMPLETED_AUDITS]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = base / "data/backups" / f"metadata_gate_{timestamp}"
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copy2(base / "data/paper_manifest.jsonl", backup / "paper_manifest.jsonl")
    shutil.copytree(base / "data/rag", backup / "rag")

    report = run_metadata_gate(base, target_ids, workers=args.workers)
    passed_ids = [row["canonical_paper_id"] for row in report["records"] if row["passed"]]
    passed_ids.extend(paper_id for paper_id in original_ids if paper_id in PRESERVED_COMPLETED_AUDITS)
    rag_status = build_unified_rag(passed_ids, base_dir=base)
    report["backup_path"] = str(backup)
    report["preserved_completed_audits"] = sorted(PRESERVED_COMPLETED_AUDITS & set(original_ids))
    report["rag_rebuild"] = rag_status

    outputs = base / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "metadata_quality_gate.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    flat_rows = []
    for row in report["records"]:
        flat_rows.append({
            "canonical_paper_id": row["canonical_paper_id"],
            "passed": row["passed"],
            "title_before": row["before"].get("title"),
            "title_after": row["after"].get("title"),
            "authors_before": row["before"].get("authors"),
            "authors_after": row["after"].get("authors"),
            "year_after": row["after"].get("publication_date"),
            "doi_after": row["after"].get("doi"),
            "doi_status": row["after"].get("doi_status"),
            "document_type": row["after"].get("document_type"),
            "repairs": ";".join(row["repairs"]),
            "reasons": ";".join(row["reasons"]),
        })
    with (outputs / "metadata_quality_gate.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0]) if flat_rows else ["canonical_paper_id"])
        writer.writeheader(); writer.writerows(flat_rows)
    lines = [
        "# Formal-library metadata quality gate",
        "",
        f"- Target formal RAG papers: {report['target_count']}",
        f"- Passed: {report['passed_count']}",
        f"- Held from formal RAG: {report['held_count']}",
        f"- Metadata records repaired: {report['metadata_repaired_count']}",
        f"- Rebuilt RAG paper count: {rag_status.get('paper_count')}",
        f"- Backup: `{backup}`",
        "",
        "A held record keeps its PDF, page records, EvidenceRecords and prior backups; only trusted-retrieval eligibility is revoked.",
        "",
        "## Held records",
        "",
        "| Paper ID | Title | Reasons |",
        "|---|---|---|",
    ]
    for row in report["records"]:
        if not row["passed"]:
            title = str(row["after"].get("title") or "").replace("|", "\\|")
            lines.append(f"| {row['canonical_paper_id']} | {title} | {'; '.join(row['reasons'])} |")
    (outputs / "metadata_quality_gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("target_count", "passed_count", "held_count", "metadata_repaired_count", "backup_path")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
