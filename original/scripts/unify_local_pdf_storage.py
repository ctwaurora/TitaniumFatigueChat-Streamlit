"""Consolidate local PDFs without deleting or moving legacy sources."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.local_pdf_import import (
    inventory_local_pdfs,
    scan_and_import_local_pdfs,
)
from src.stage1_store import BASE_DIR


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--max-files", type=int)
    parser.add_argument(
        "--report-name",
        default="pdf_storage_unification_report.json",
    )
    args = parser.parse_args()
    if args.inventory_only:
        result = inventory_local_pdfs(args.base_dir)
    else:
        result = scan_and_import_local_pdfs(
            base_dir=args.base_dir,
            max_files=args.max_files,
            report_name=args.report_name,
        )
    # Keep the CLI usable under Windows GBK consoles even when PDF text
    # contains ligatures or uncommon Unicode characters.
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
