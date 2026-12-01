"""Run and report the five fixed Stage-3 retrieval pilot questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from src.stage1_store import BASE_DIR
from src.unified_rag import answer_research_question, rag_paths


QUESTIONS = (
    "孔隙尺寸如何影响疲劳寿命Nf？",
    "距表面距离如何影响裂纹起裂位置？",
    "as-built与machined状态下主导机制有什么不同？",
    "哪些证据反驳“近表面孔隙始终更危险”？",
    "Paris公式中的C和m在什么条件下可比较？",
)


def collect(base_dir: Path) -> List[Dict[str, Any]]:
    return [
        answer_research_question(question, top_k=10, base_dir=base_dir)
        for question in QUESTIONS
    ]


def summary(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "question": row["question"],
        "retrieved_papers": row["retrieved_papers"],
        "supporting_evidence": len(row["supporting_evidence"]),
        "counter_evidence": len(row["counter_evidence"]),
        "condition_dependent_evidence": len(
            row["condition_dependent_evidence"]
        ),
        "duplicate_removed": row["duplicate_removed"],
        "page_traceability_rate": row["page_traceability_rate"],
        "evidence_sufficiency": row["evidence_sufficiency"],
        "whether_oa_topup_triggered": row["whether_oa_topup_triggered"],
    }


def write_final_report(
    base_dir: Path,
    before: List[Dict[str, Any]],
    after: List[Dict[str, Any]],
    *,
    trigger_index: int,
    oa_result: Dict[str, Any],
) -> Dict[str, Any]:
    after[trigger_index]["whether_oa_topup_triggered"] = True
    manifest = json.loads(
        rag_paths(base_dir)["manifest"].read_text(encoding="utf-8")
    )
    report = {
        "stage": "3-pilot",
        "trigger_question": QUESTIONS[trigger_index],
        "trigger_message": "当前本地证据不足，正在检索开放获取文献。",
        "before": [summary(row) for row in before],
        "oa_result": oa_result,
        "after": [summary(row) for row in after],
        "index_manifest": manifest,
    }
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage3_pilot_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Stage 3 unified RAG pilot",
        "",
        f"- OA trigger question: {QUESTIONS[trigger_index]}",
        f"- Trigger message: {report['trigger_message']}",
        f"- Indexed papers after top-up: {len(manifest.get('paper_ids', []))}",
        f"- Indexed documents after top-up: {sum(manifest.get('document_counts', {}).values())}",
        "",
        "| # | Question | Papers | Support | Counter | Conditional | Dedup | Trace | Sufficiency | OA |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for index, row in enumerate(report["after"], 1):
        lines.append(
            f"| {index} | {row['question']} | {len(row['retrieved_papers'])} | "
            f"{row['supporting_evidence']} | {row['counter_evidence']} | "
            f"{row['condition_dependent_evidence']} | {row['duplicate_removed']} | "
            f"{row['page_traceability_rate']:.2f} | "
            f"{row['evidence_sufficiency']['status']} | "
            f"{row['whether_oa_topup_triggered']} |"
        )
    lines.extend(
        [
            "",
            "## OA top-up",
            "",
            f"- Title: {oa_result.get('title', '')}",
            f"- DOI: {oa_result.get('doi', '')}",
            f"- License: {oa_result.get('license', '')}",
            f"- Paper ID: {oa_result.get('paper_id', '')}",
            f"- PDF: {oa_result.get('canonical_pdf_path', '')}",
            f"- Deep read complete: {bool((oa_result.get('deep_read') or {}).get('deep_read_complete'))}",
        ]
    )
    (output_dir / "stage3_pilot_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument("--base-dir", default=str(BASE_DIR))
    parser.add_argument("--trigger-index", type=int, default=1)
    parser.add_argument(
        "--oa-result",
        default="outputs/stage3_oa_pilot_result.json",
    )
    args = parser.parse_args()
    base_dir = Path(args.base_dir).resolve()
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = collect(base_dir)
    if args.phase == "before":
        (output_dir / "stage3_pilot_before.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps([summary(row) for row in rows], ensure_ascii=False, indent=2))
        return 0
    before = json.loads(
        (output_dir / "stage3_pilot_before.json").read_text(encoding="utf-8")
    )
    oa_payload = json.loads(
        (base_dir / args.oa_result).read_text(encoding="utf-8")
    )
    (output_dir / "stage3_pilot_after.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = write_final_report(
        base_dir,
        before,
        rows,
        trigger_index=args.trigger_index,
        oa_result=oa_payload.get("result") or oa_payload,
    )
    print(json.dumps(report["after"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
