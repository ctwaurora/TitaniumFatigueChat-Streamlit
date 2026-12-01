"""Backoff-only supervisor for existing full-source retryable papers.

No discovery, download, Evidence repair, or Formal mutation. The reader's
OS file lock remains the single-instance authority. Manual cases are never
retried by this supervisor.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.local_state_io import atomic_write_json
OUT = ROOT / "paper/incoming/expansion_1000/adaptive_controller/reading_promotion_lane/new_unread_reading_lane"
LOCK = OUT / "full_source_retry_supervisor.lock"
HEARTBEAT = OUT / "full_source_retry_supervisor.json"
SERVICE_ERRORS = {
    "MODEL_SERVICE_ERROR", "UPSTREAM_SERVICE_ERROR", "RATE_LIMITED",
    "NETWORK_ERROR", "CONNECT_TIMEOUT", "READ_TIMEOUT", "PROXY_CONNECTION_ERROR",
}


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def retry_rows() -> list[dict]:
    path = OUT / "failed_retry_queue.jsonl"
    try:
        return [json.loads(line) for line in path.read_text(
            encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return []


def write_status(payload: dict) -> None:
    payload["at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(HEARTBEAT, payload, retries=8, newline=None)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        guard = FileLock(str(LOCK), timeout=0)
        guard.acquire()
    except Timeout:
        return 0
    try:
        while True:
            summary = read_json(OUT / "summary.json")
            rows = retry_rows()
            unread = int(summary.get("UNREAD_FULL_SOURCE") or 0)
            if not unread or not rows:
                write_status({"status": "NO_AUTOMATIC_RETRY_WORK", "unread": unread,
                              "retryable": len(rows)})
                return 0
            reasons = {str(row.get("reason") or "") for row in rows}
            if not reasons <= SERVICE_ERRORS:
                write_status({"status": "NON_SERVICE_FAILURES_REQUIRE_SEPARATE_FALLBACK",
                              "unread": unread, "retryable": len(rows),
                              "reason_counts": {reason: sum(r.get("reason") == reason for r in rows)
                                                for reason in sorted(reasons)}})
                return 0
            # Let transient provider errors cool down before reusing cached
            # PDF/review checkpoints. Never spin against the API.
            write_status({"status": "MODEL_SERVICE_BACKOFF", "retryable": len(rows),
                          "backoff_seconds": 900})
            time.sleep(900)
            command = [sys.executable, str(ROOT / "scripts/run_full_source_reader.py"),
                       "--batch-size", "25", "--retryable-only"]
            write_status({"status": "READER_RETRY_STARTED", "retryable": len(rows)})
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                    timeout=21600)
            run = read_json(OUT / "reader_run_summary.json")
            write_status({"status": "READER_RETRY_FINISHED",
                          "exit_code": result.returncode,
                          "reviewed": run.get("reviewed"),
                          "remaining_unread": run.get("remaining_unread"),
                          "stderr_tail": result.stderr[-250:]})
            if result.returncode not in (0, 3):
                return result.returncode
    finally:
        guard.release()


if __name__ == "__main__":
    raise SystemExit(main())
