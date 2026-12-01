"""Re-resolve the existing 350 candidates through legal OA services."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.literature_discovery import LiteratureDiscoveryManager
from src.literature_recovery import CandidateRecoveryManager, load_candidate_registry, write_recovery_registry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT / "outputs/literature_expansion_v1_1/crossref_full_corpus/candidate_registry.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/literature_expansion_v1_1/candidate_recovery_round",
    )
    parser.add_argument("--max-downloads", type=int, default=150)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--download-only", action="store_true", help="Use the previously recovered registry without new API calls")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "outputs/literature_expansion_v1_1/source_cache"
    recovery = CandidateRecoveryManager(cache_dir=cache_dir)
    recovered_registry = args.output / "candidate_registry_recovered.jsonl"
    status_path = args.output / "recovery_status.jsonl"
    if args.download_only:
        if not recovered_registry.is_file() or not status_path.is_file():
            raise SystemExit("--download-only requires a completed recovery round")
        rows = load_candidate_registry(recovered_registry)
        statuses = [json.loads(line) for line in status_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = load_candidate_registry(args.registry)
        rows, statuses = recovery.recover(rows)
        write_recovery_registry(recovered_registry, rows)
    attempts = []
    if not args.dry_run:
        manager = LiteratureDiscoveryManager(sources=[], cache_dir=cache_dir)
        incremental_path = args.output / "download_attempts.in_progress.jsonl"
        completed_ids: set[str] = set()
        prior_attempts = []
        if incremental_path.is_file():
            prior_attempts = [json.loads(line) for line in incremental_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            completed_ids = {str(row.get("candidate_id") or "") for row in prior_attempts}

        def record_attempt(value: dict) -> None:
            with incremental_path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
            count = len(prior_attempts) + len(attempts) + 1
            if count % 10 == 0:
                print(f"DOWNLOAD_PROGRESS {count}", flush=True)

        attempts = manager.stage_legal_pdfs(
            rows,
            ROOT / "paper/incoming_v1_1",
            max_downloads=args.max_downloads,
            timeout_seconds=20.0,
            skip_candidate_ids=completed_ids,
            on_attempt=record_attempt,
        )
        attempts = [*prior_attempts, *attempts]
        attempt_by_id = {row["candidate_id"]: row for row in attempts}
        for status in statuses:
            attempt = attempt_by_id.get(status["candidate_id"])
            if attempt:
                status["download_status"] = attempt["status"]
                if attempt["status"] == "PDF_VALIDATED":
                    status["final_status"] = "PDF_VALIDATED"
    status_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in statuses),
        encoding="utf-8",
    )
    (args.output / "download_attempts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in attempts),
        encoding="utf-8",
    )
    summary = {
        "input_candidates": len(rows),
        "recovery_targets": len(statuses),
        "unpaywall_configured": recovery.unpaywall.configured,
        "new_oa_locations": sum(row["final_status"] in {"LEGAL_FULLTEXT_LOCATED", "PDF_VALIDATED"} for row in statuses),
        "pdf_validated": sum(row.get("status") == "PDF_VALIDATED" for row in attempts),
        "formal_accepted": 0,
        "formal_acceptance_performed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
