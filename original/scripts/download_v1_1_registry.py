"""Download and validate legal PDF candidates from a frozen discovery registry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_versioning import load_active_dataset_manifest
from src.literature_discovery import LiteratureDiscoveryManager, normalize_title
from src.literature_recovery import load_candidate_registry
from src.literature_sources.base import normalize_doi


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-downloads", type=int, default=200)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--max-locations", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audit_path = args.output / "download_attempts.in_progress.jsonl"
    rows = load_candidate_registry(args.registry)

    active = load_active_dataset_manifest(ROOT).get("papers") or []
    active_dois = {normalize_doi(row.get("doi")) for row in active if normalize_doi(row.get("doi"))}
    active_titles = {normalize_title(str(row.get("title") or "")) for row in active if normalize_title(str(row.get("title") or ""))}
    excluded = [
        row for row in rows
        if normalize_doi(row.DOI) in active_dois or normalize_title(row.title) in active_titles
    ]
    eligible_rows = [row for row in rows if row not in excluded]

    prior = []
    if audit_path.is_file():
        prior = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    completed_ids = {str(row.get("candidate_id") or "") for row in prior}
    count = len(prior)

    def record_attempt(value: dict) -> None:
        nonlocal count
        with audit_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        count += 1
        if count % 10 == 0:
            print(f"DOWNLOAD_PROGRESS {count}", flush=True)

    manager = LiteratureDiscoveryManager(sources=[])
    incoming = ROOT / "paper/incoming_v1_1" / args.output.name
    current = manager.stage_legal_pdfs(
        eligible_rows,
        incoming,
        max_downloads=args.max_downloads,
        timeout_seconds=args.timeout,
        max_locations_per_candidate=args.max_locations,
        skip_candidate_ids=completed_ids,
        on_attempt=record_attempt,
    )
    attempts = [*prior, *current]
    final_path = args.output / "download_attempts.jsonl"
    final_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in attempts),
        encoding="utf-8",
    )
    summary = {
        "input_candidates": len(rows),
        "excluded_existing_formal": len(excluded),
        "download_attempts": len(attempts),
        "pdf_validated": sum(row.get("status") == "PDF_VALIDATED" for row in attempts),
        "download_failed": sum(row.get("status") == "DOWNLOAD_FAILED" for row in attempts),
        "formal_accepted": 0,
        "formal_acceptance_performed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
