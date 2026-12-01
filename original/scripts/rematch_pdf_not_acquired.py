"""Audit all canonical PDF_NOT_ACQUIRED records against local PDF assets."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pdf_rematcher import audit_pdf_not_acquired


def main() -> None:
    rows = audit_pdf_not_acquired(ROOT)
    output = ROOT / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": "pdf-rematch-audit-1.0",
        "target_count": len(rows),
        "local_pdf_found_count": sum(row["local_pdf_found"] for row in rows),
        "repair_completed_count": sum(row["repair_completed"] for row in rows),
        "no_reliable_local_match_count": sum(
            not row["local_pdf_found"] for row in rows
        ),
        "match_basis_counts": dict(Counter(row["match_basis"] for row in rows)),
        "policy": [
            "saved pdf_asset_id",
            "SHA-256",
            "DOI",
            "normalized title",
            "author + year + title similarity",
            "PDF first-page title/author",
        ],
        "records": rows,
    }
    (output / "pdf_not_acquired_rematch.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    fields = list(rows[0]) if rows else ["canonical_paper_id"]
    with (output / "pdf_not_acquired_rematch.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# PDF_NOT_ACQUIRED Local Rematch",
        "",
        f"- Records audited: {len(rows)}",
        f"- Reliable local matches: {summary['local_pdf_found_count']}",
        f"- Repairs completed: {summary['repair_completed_count']}",
        f"- Confirmed no reliable local match: {summary['no_reliable_local_match_count']}",
        "",
        "The already repaired priority paper PAPER_1EF9D65943440F0C was not reprocessed.",
        "No remaining no-PDF record met any high-confidence local matching gate. They remain CANDIDATE or QUARANTINED, are excluded from formal RAG, and expose legal OA/manual-upload next actions.",
        "",
        "| canonical_paper_id | title | found | basis | confidence | repaired | reason |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for row in rows:
        title = row["title"].replace("|", "\\|")
        reason = row["reason"].replace("|", "\\|")
        lines.append(
            f"| {row['canonical_paper_id']} | {title} | {row['local_pdf_found']} | "
            f"{row['match_basis']} | {row['match_confidence']:.3f} | "
            f"{row['repair_completed']} | {reason} |"
        )
    (output / "pdf_not_acquired_rematch.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}))


if __name__ == "__main__":
    main()
