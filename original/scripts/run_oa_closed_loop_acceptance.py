"""Run one real manual OA top-up and write a compact acceptance report.

The run stops after the first newly indexed paper. Each task is constrained to
max_papers=1; no paywall bypass or browser automation is used.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_cache import (
    build_pdf_duplicate_inventory,
    get_canonical_literature_counts,
)
from src.interactive_modules import LiteratureSearchPlanner
from src.literature_tasks import (
    create_topup_task_from_evidence,
    get_task,
)
from src.oa_literature import oa_paths
from src.unified_rag import rag_paths


DEFAULT_QUERIES = [
    "L-PBF Ti-6Al-4V fatigue pore surface distance crack initiation",
    "laser powder bed fusion Ti-6Al-4V near surface defect fatigue crack initiation",
    "SLM Ti-6Al-4V pore location surface distance fatigue life open access",
]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _compact_download(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: row.get(key)
        for key in (
            "status",
            "paper_id",
            "title",
            "doi",
            "pdf_url",
            "license",
            "canonical_pdf_path",
            "file_hash_sha256",
            "real_page_count",
            "page_record_count",
            "evidence_count",
            "pdf_valid",
            "http",
            "completed_at",
        )
    }


def _write_markdown(report: Dict[str, Any], path: Path) -> None:
    before = report["before"]
    after = report["after"]
    run = report["attempts"][-1] if report["attempts"] else {}
    download = (report.get("new_downloads") or [{}])[-1]
    lines = [
        "# 自动OA文献补充闭环真实验收",
        "",
        f"- 时间：{report['generated_at']}",
        f"- 成功：{report['success']}",
        f"- task_id：{run.get('task_id', '')}",
        f"- worker退出码：{run.get('worker_exit_code', '')}",
        f"- 查询：{run.get('query', '')}",
        "",
        "## 验收前后计数",
        "",
        "| 指标 | 前 | 后 |",
        "|---|---:|---:|",
        f"| 本地PDF文件 | {before['local_pdf_file_count']} | {after['local_pdf_file_count']} |",
        f"| 唯一文献 | {before['unique_literature_count']} | {after['unique_literature_count']} |",
        f"| 深读完成 | {before['deep_read_complete_count']} | {after['deep_read_complete_count']} |",
        f"| 已索引 | {before['indexed_count']} | {after['indexed_count']} |",
        "",
        "## 新论文",
        "",
        f"- title：{download.get('title', '')}",
        f"- paper_id：{download.get('paper_id', '')}",
        f"- PDF：{download.get('canonical_pdf_path', '')}",
        f"- SHA-256：{download.get('file_hash_sha256', '')}",
        f"- HTTP：{(download.get('http') or {}).get('status_code', '')}",
        f"- Content-Type：{(download.get('http') or {}).get('content_type', '')}",
        f"- 真实页数/page_records：{download.get('real_page_count', 0)}/{download.get('page_record_count', 0)}",
        f"- EvidenceRecord：{download.get('evidence_count', 0)}",
        "",
        "## 数据源",
        "",
    ]
    for row in run.get("source_results") or []:
        lines.append(
            f"- {row.get('source')}: {row.get('status')}，"
            f"候选 {row.get('candidate_count', 0)}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Real one-paper OA closed-loop acceptance")
    parser.add_argument("--base-dir", default=str(PROJECT_ROOT))
    parser.add_argument("--query", action="append", default=[])
    args = parser.parse_args()
    base_dir = Path(args.base_dir).resolve()
    queries = args.query or DEFAULT_QUERIES
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    before = get_canonical_literature_counts(base_dir)
    download_log = oa_paths(base_dir)["download_log"]
    network_log = oa_paths(base_dir)["network_log"]
    download_start = len(_read_jsonl(download_log))
    network_start = len(_read_jsonl(network_log))
    attempts = []
    new_paper_ids: List[str] = []
    for query in queries:
        evidence = LiteratureSearchPlanner(base_dir=base_dir).analyze_question(query)
        task = create_topup_task_from_evidence(
            query,
            evidence,
            manual=True,
            source="real_acceptance",
            base_dir=base_dir,
        )
        command = [
            sys.executable,
            str(base_dir / "scripts" / "background_literature_worker.py"),
            "--task-id",
            task["task_id"],
            "--base-dir",
            str(base_dir),
            "--once",
        ]
        worker = subprocess.run(
            command,
            cwd=base_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
            check=False,
        )
        current = get_task(task["task_id"], base_dir=base_dir) or task
        summary = dict((current.get("checkpoint") or {}).get("result_summary") or {})
        attempts.append(
            {
                "task_id": task["task_id"],
                "query": query,
                "evidence_status_before": evidence.get("evidence_status"),
                "manual_override": True,
                "max_papers": 1,
                "worker_exit_code": worker.returncode,
                "worker_stdout": worker.stdout[-2000:],
                "worker_stderr": worker.stderr[-2000:],
                "task_status": current.get("status"),
                "candidate_count": current.get("candidate_count", 0),
                "oa_candidate_count": current.get("oa_candidate_count", 0),
                "downloaded_count": current.get("downloaded_count", 0),
                "duplicate_rejected_count": current.get(
                    "duplicate_rejected_count", 0
                ),
                "paywall_rejected_count": current.get(
                    "paywall_rejected_count", 0
                ),
                "deep_read_count": current.get("deep_read_count", 0),
                "indexed_count": current.get("indexed_count", 0),
                "checkpoint": current.get("checkpoint") or {},
                "source_results": summary.get("source_results") or [],
                "last_error": current.get("last_error") or "",
            }
        )
        new_paper_ids.extend(summary.get("new_paper_ids") or [])
        # Never attempt a second query after one PDF has been downloaded,
        # even if a later deep-read/index phase fails.
        if current.get("indexed_count", 0) >= 1 or current.get(
            "downloaded_count", 0
        ) >= 1:
            break

    after = get_canonical_literature_counts(base_dir)
    new_downloads = [
        _compact_download(row)
        for row in _read_jsonl(download_log)[download_start:]
        if row.get("paper_id") in set(new_paper_ids)
    ]
    rag_manifest = {}
    manifest_path = rag_paths(base_dir)["manifest"]
    if manifest_path.exists():
        rag_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    duplicate_inventory = build_pdf_duplicate_inventory(base_dir)
    duplicate_output = {
        key: value
        for key, value in duplicate_inventory.items()
        if key not in {"groups", "hash_to_group"}
    }
    (output_dir / "OA_PDF_DUPLICATE_INVENTORY.json").write_text(
        json.dumps(duplicate_output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    success = bool(
        new_downloads
        and attempts[-1]["worker_exit_code"] == 0
        and attempts[-1]["indexed_count"] == 1
        and after["indexed_count"] == before["indexed_count"] + 1
        and new_downloads[-1].get("pdf_valid")
        and new_downloads[-1].get("real_page_count")
        == new_downloads[-1].get("page_record_count")
        and new_downloads[-1].get("evidence_count", 0) > 0
        and new_downloads[-1].get("paper_id") in (rag_manifest.get("paper_ids") or [])
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "query_limit": len(queries),
        "new_pdf_limit": 1,
        "before": before,
        "attempts": attempts,
        "new_downloads": new_downloads,
        "network_events": _read_jsonl(network_log)[network_start:],
        "after": after,
        "cache_invalidated": any(
            (row.get("checkpoint") or {})
            .get("result_summary", {})
            .get("cache_invalidated")
            for row in attempts
        ),
        "page_statistics_updated": after != before,
        "success": success,
        "scope": "one-paper real OA acceptance; no deployment, benchmark, or bulk expansion",
    }
    json_path = output_dir / "OA_CLOSED_LOOP_ACCEPTANCE.json"
    md_path = output_dir / "OA_CLOSED_LOOP_ACCEPTANCE.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_markdown(report, md_path)
    print(
        json.dumps(
            {
                "success": success,
                "report": str(json_path),
                "attempts": len(attempts),
                "new_paper_ids": new_paper_ids,
            },
            ensure_ascii=False,
        )
    )
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
