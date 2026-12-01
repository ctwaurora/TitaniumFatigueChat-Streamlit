"""Generate the final Stage-3.5 acceptance report from actual artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corpus_expansion import build_stage35_acceptance_report
from src.stage1_store import BASE_DIR


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=str(BASE_DIR))
    parser.add_argument("--pytest-summary", required=True)
    parser.add_argument("--compileall-passed", action="store_true")
    parser.add_argument("--app-check-passed", action="store_true")
    args = parser.parse_args()
    report = build_stage35_acceptance_report(
        base_dir=Path(args.base_dir).resolve(),
        pytest_summary=args.pytest_summary,
        compileall_passed=args.compileall_passed,
        app_check_passed=args.app_check_passed,
    )
    print(json.dumps({
        "all_gates_passed": report["all_gates_passed"],
        "allow_expand_to_30": report["allow_expand_to_30"],
        "rag_added_document_counts": report["rag"]["added_document_counts"],
    }, ensure_ascii=False, indent=2))
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
