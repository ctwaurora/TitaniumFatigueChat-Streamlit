from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path: sys.path.insert(0, str(BASE_DIR))
from src.condition_evidence import build_condition_records


def main() -> int:
    report = build_condition_records(BASE_DIR)
    outputs = BASE_DIR / "outputs"
    (outputs / "condition_evidence_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (outputs / "checkpoint_stage5_condition_evidence.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# ConditionEvidenceRecord coverage", "", f"- Records: {report['record_count']}", f"- Missing marker: {report['missing_value_marker']}", "", "| Field | Explicitly reported |", "|---|---:|"]
    lines.extend(f"| {key} | {value} |" for key, value in report["field_coverage"].items())
    (outputs / "condition_evidence_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
