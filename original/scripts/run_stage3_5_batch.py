"""Run the bounded Stage-3.5 ten-paper corpus expansion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corpus_expansion import run_first_batch
from src.stage1_store import BASE_DIR


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=str(BASE_DIR))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    report = run_first_batch(
        base_dir=Path(args.base_dir).resolve(),
        force=args.force,
    )
    print(
        json.dumps(
            {
                "candidate_metadata_count": report["candidate_metadata_count"],
                "oa_pdf_candidate_count": report["oa_pdf_candidate_count"],
                "attempted_count": report["attempted_count"],
                "successfully_deep_read_count": report[
                    "successfully_deep_read_count"
                ],
                "successfully_indexed_count": report[
                    "successfully_indexed_count"
                ],
                "failed_count": report["failed_count"],
                "rag_added_counts": report["rag_added_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["successfully_indexed_count"] == 10 else 2


if __name__ == "__main__":
    raise SystemExit(main())
