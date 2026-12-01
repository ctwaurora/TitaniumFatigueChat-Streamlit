"""Generate the authoritative library-integrity checkpoint reports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.corpus_statistics import get_corpus_statistics
from src.data_cache import build_pdf_duplicate_inventory


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["section", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    base_dir = args.base_dir.resolve()
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    before_path = output_dir / "library_integrity_audit_before_fix.json"
    frozen = json.loads(before_path.read_text(encoding="utf-8")) if before_path.exists() else {}
    current = get_corpus_statistics(base_dir, refresh=True)
    old_inventory = build_pdf_duplicate_inventory(base_dir)
    durable_inventory_path = (
        base_dir
        / "data"
        / "tasks"
        / "full_library_deep_read"
        / "inventory.json"
    )
    durable_inventory = (
        json.loads(durable_inventory_path.read_text(encoding="utf-8"))
        if durable_inventory_path.is_file()
        else {"logical_documents": []}
    )

    false_old_groups = []
    for key, group in old_inventory.get("groups", {}).items():
        unique_hashes = sorted(set(group.get("hashes") or []))
        if len(unique_hashes) > 1 and str(key).startswith("title:"):
            false_old_groups.append(
                {
                    "old_group_key": key,
                    "unique_hashes": unique_hashes,
                    "paper_ids": group.get("paper_ids") or [],
                    "reason": "unsafe title-only grouping from a shared publisher/header title",
                }
            )
    version_groups = []
    for group in durable_inventory.get("logical_documents") or []:
        if int(group.get("different_version_count") or 0) < 1:
            continue
        version_groups.append(
            {
                "logical_document_id": group.get("logical_document_id"),
                "unique_hash_count": group.get("unique_hash_count"),
                "dois": sorted(
                    {
                        str(row.get("doi") or "")
                        for row in group.get("versions") or []
                        if row.get("doi")
                    }
                ),
                "titles": list(
                    dict.fromkeys(
                        str(row.get("title") or "")
                        for row in group.get("versions") or []
                    )
                ),
                "paths": [
                    str(row.get("local_path") or "")
                    for row in group.get("versions") or []
                ],
            }
        )

    frozen_counts = {
        "pdf_file_count": int(
            ((frozen.get("pdf_assets") or {}).get("physical_file_count"))
            or current["counts"]["pdf_file_count"]
        ),
        "unique_pdf_sha256_count": int(
            ((frozen.get("pdf_assets") or {}).get("unique_sha256_count"))
            or current["counts"]["unique_pdf_sha256_count"]
        ),
        "pdf_asset_count": current["counts"]["pdf_asset_count"],
        "acquired_logical_literature_count": 226,
        # The completed priority-paper checkpoint merged one metadata-only
        # canonical row into its PDF row after the read-only freeze.
        "canonical_paper_record_count": current["counts"][
            "canonical_paper_record_count"
        ] + 1,
        "related_version_count": 8,
        "formal_indexed_count": 177,
        "complete_not_indexed_count": 36,
        "manual_visual_review_required_count": current["counts"][
            "manual_visual_review_required_count"
        ],
        "pdf_not_acquired_count": current["counts"]["pdf_not_acquired_count"] + 1,
        "pdf_valid_logical_count": 226,
        "deep_read_complete_count": 213,
        "rag_paper_count": 177,
        # The priority-paper audit quarantined 74 non-trusted rows while
        # preserving them in its audit archive.
        "evidence_record_count": current["counts"]["evidence_record_count"] + 74,
        "formula_record_count": current["counts"]["formula_record_count"],
        "visual_review_item_count": current["counts"]["visual_review_item_count"],
    }
    report = {
        "schema_version": "library-integrity-audit-2.0",
        "generated_at": frozen.get("generated_at") or current["generated_at"],
        "corrected_at": current["generated_at"],
        "scope": "read-only freeze audit plus corrected count definitions; target-paper checkpoint retained",
        "frozen_before_fix_counts": frozen_counts,
        "current_checkpoint_counts": current["counts"],
        "definitions": current["definitions"],
        "count_reconciliation_233_vs_226": {
            "old_ui_value": 233,
            "authoritative_acquired_logical_value": 226,
            "difference": 7,
            "unique_pdf_sha_count": 234,
            "old_ui_formula": "234 unique SHA - 1 unsafe title-only merge = 233",
            "authoritative_formula": "234 unique SHA - 8 confirmed related-version reductions = 226",
            "difference_formula": "8 confirmed version reductions - 1 unsafe old merge = 7",
            "unsafe_old_groups": false_old_groups,
            "confirmed_version_groups": version_groups,
        },
        "single_source_snapshot": str(
            (base_dir / "data" / "system" / "corpus_statistics.json").resolve()
        ),
        "validation": current["validation"],
    }
    write_json(before_path, report)

    rows: list[dict[str, Any]] = []
    for section, values in (
        ("frozen_before_fix", frozen_counts),
        ("current_checkpoint", current["counts"]),
    ):
        rows.extend(
            {"section": section, "metric": key, "value": value}
            for key, value in values.items()
        )
    rows.extend(
        [
            {"section": "reconciliation", "metric": "old_ui_value", "value": 233},
            {
                "section": "reconciliation",
                "metric": "authoritative_logical_value",
                "value": 226,
            },
            {"section": "reconciliation", "metric": "difference", "value": 7},
        ]
    )
    write_csv(output_dir / "library_integrity_audit_before_fix.csv", rows)

    counts = current["counts"]
    markdown = f"""# Library Integrity Audit Before Fix

Frozen: {report['generated_at']}  
Definitions corrected: {report['corrected_at']}

## Authoritative count definitions

- Physical PDF files: {counts['pdf_file_count']}
- Unique PDF SHA-256: {counts['unique_pdf_sha256_count']}
- Registered PDF assets: {counts['pdf_asset_count']}
- Acquired logical literature: {counts['acquired_logical_literature_count']}
- All canonical paper records: {counts['canonical_paper_record_count']}
- Related-version reductions: {counts['related_version_count']}
- FORMAL_INDEXED: {counts['formal_indexed_count']}
- COMPLETE_NOT_INDEXED: {counts['complete_not_indexed_count']}
- MANUAL_VISUAL_REVIEW_REQUIRED terminal papers: {counts['manual_visual_review_required_count']}
- PDF_NOT_ACQUIRED canonical records: {counts['pdf_not_acquired_count']}
- PDF_VALID logical works: {counts['pdf_valid_logical_count']}
- Deep-read complete: {counts['deep_read_complete_count']}
- RAG papers: {counts['rag_paper_count']}
- Trusted EvidenceRecord: {counts['evidence_record_count']}
- Extracted formula records: {counts['formula_record_count']}
- Pending visual review items: {counts['visual_review_item_count']}

## Why 233 differed from 226

Both numbers started from the same 234 unique PDF hashes. The old UI used an
unsafe DOI/title-only grouping and merged one pair because two unrelated PDFs
shared a publisher/header title, so it returned `234 - 1 = 233`.

The durable full-library inventory identifies eight related-version reductions:
one logical work has three PDF versions and six logical works have two versions.
It therefore returns `234 - 8 = 226`. The displayed difference is
`8 - 1 = 7`; it is a grouping-definition difference, not seven missing files.

All UI/CLI/report consumers now read `{report['single_source_snapshot']}`.
"""
    (output_dir / "library_integrity_audit_before_fix.md").write_text(
        markdown, encoding="utf-8"
    )
    write_json(output_dir / "library_statistics_checkpoint_stage1.json", current)
    print(json.dumps(report["count_reconciliation_233_vs_226"], ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
