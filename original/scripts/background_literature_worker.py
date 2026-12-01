"""Independent Stage-3 OA literature worker.

The worker survives browser/UI closure because it is a separate process.  It
cannot continue after the local computer is shut down; rerun it after startup
and it will resume from ``data/tasks/literature_tasks.jsonl`` checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.literature_tasks import (
    create_literature_task,
    process_literature_task,
    run_pending_tasks,
)


def _configure_utf8_console() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _print_task_summary(task: dict) -> None:
    summary = {
        key: task.get(key)
        for key in (
            "task_id",
            "task_type",
            "status",
            "candidate_count",
            "oa_candidate_count",
            "downloaded_count",
            "duplicate_rejected_count",
            "paywall_rejected_count",
            "deep_read_count",
            "indexed_count",
            "last_error",
        )
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


def main() -> int:
    _configure_utf8_console()
    parser = argparse.ArgumentParser(description="TitaniumFatigueChat OA worker")
    parser.add_argument("--query", default="")
    parser.add_argument("--task-id", default="")
    parser.add_argument("--max-papers", type=int, default=1, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--poll-interval", "--poll-seconds", dest="poll_interval", type=int, default=30
    )
    parser.add_argument("--base-dir", default=str(PROJECT_ROOT))
    args = parser.parse_args()
    base_dir = Path(args.base_dir).resolve()
    task_id = args.task_id
    if args.query:
        task_id = create_literature_task(
            args.query,
            max_papers=args.batch_size or args.max_papers,
            base_dir=base_dir,
        )["task_id"]
    if task_id:
        result = process_literature_task(task_id, base_dir=base_dir)
        _print_task_summary(result)
        return 1 if result.get("status") == "FAILED" else 0
    while True:
        results = run_pending_tasks(base_dir=base_dir, limit=1)
        if results:
            _print_task_summary(results[0])
            if args.once:
                return 1 if results[0].get("status") == "FAILED" else 0
        if args.once:
            return 0
        time.sleep(max(1, args.poll_interval))


if __name__ == "__main__":
    raise SystemExit(main())
