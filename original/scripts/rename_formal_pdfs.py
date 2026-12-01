"""Rename formal PDFs once and emit a traceable manifest and report."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pdf_naming import build_rename_plan, execute_rename_plan, validate_rename_plan


def write_reports(plan: list[dict], result: dict, *, dry_run: bool) -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    csv_path = outputs / "pdf_rename_manifest.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(plan[0]) if plan else ["paper_id"])
        writer.writeheader()
        writer.writerows(plan)
    payload = {"dry_run": dry_run, "summary": result, "papers": plan}
    (outputs / "pdf_rename_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    markdown = [
        "# Formal PDF rename report",
        "",
        f"- Dry run: {dry_run}",
        f"- Formal PDFs: {len(plan)}",
        f"- Renamed: {result.get('renamed_count', 0)}",
        f"- SHA-256 verified: {result.get('verified_count', 0)}",
        f"- Failed: {sum(item.get('rename_status') == 'FAILED' for item in plan)}",
        "- Naming policy: one-time title sort, then append the next stable sequence number",
        "",
        "All file moves use an intermediate name in the same directory. Active manifest and watcher references are updated only after every move succeeds.",
    ]
    (outputs / "pdf_rename_report.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="perform the validated rename")
    args = parser.parse_args()
    plan = build_rename_plan(ROOT)
    result = (
        execute_rename_plan(ROOT, plan)
        if args.apply
        else {"renamed_count": 0, **validate_rename_plan(plan)}
    )
    write_reports(plan, result, dry_run=not args.apply)
    print(json.dumps({"dry_run": not args.apply, **result}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
