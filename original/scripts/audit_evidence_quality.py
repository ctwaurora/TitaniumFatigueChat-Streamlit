from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.evidence_quality import audit_evidence


def main() -> int:
    report = audit_evidence(BASE_DIR)
    outputs = BASE_DIR / "outputs"
    (outputs / "evidence_quality_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (outputs / "evidence_quality_audit.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["per_paper"][0]))
        writer.writeheader(); writer.writerows(report["per_paper"])
    lines = ["# Full-library EvidenceRecord quality audit", ""]
    for key in ("before_count", "after_trusted_count", "quarantined_count", "merged_source_count", "merged_record_count"):
        lines.append(f"- {key}: {report[key]}")
    lines.extend(["", "## Quarantine reasons", ""])
    for key, value in report["reject_reason_counts"].items(): lines.append(f"- {key}: {value}")
    lines.extend(["", "## Directness changes", ""])
    for key, value in report["directness_change_counts"].items(): lines.append(f"- {key}: {value}")
    (outputs / "evidence_quality_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    checkpoint = {key: value for key, value in report.items() if key != "per_paper"}
    (outputs / "checkpoint_stage4_evidence_quality.json").write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checkpoint, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
