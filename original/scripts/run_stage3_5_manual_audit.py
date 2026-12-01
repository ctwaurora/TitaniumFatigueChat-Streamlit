"""Create or finalize the Stage-3.5 two-evidence-per-paper audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corpus_expansion import (
    create_manual_evidence_audit,
    finalize_manual_evidence_audit,
)
from src.stage1_store import BASE_DIR


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=str(BASE_DIR))
    parser.add_argument("--finalize-all-visible", action="store_true")
    args = parser.parse_args()
    base_dir = Path(args.base_dir).resolve()
    if args.finalize_all_visible:
        current = json.loads(
            (base_dir / "outputs" / "stage3_5" / "manual_evidence_audit.json")
            .read_text(encoding="utf-8")
        )
        audit = finalize_manual_evidence_audit(
            base_dir=base_dir,
            visually_verified_ids=[
                row["audit_id"] for row in current["samples"]
            ],
        )
    else:
        audit = create_manual_evidence_audit(base_dir=base_dir)
    print(json.dumps(audit["metrics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
