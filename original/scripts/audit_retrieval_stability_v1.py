"""Run the frozen ten-question retrieval stability benchmark."""

from __future__ import annotations

import itertools
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.smart_search import clear_smart_search_cache
from src.unified_rag import answer_research_question


QUESTIONS = [
    ("Q01", "L-PBF Ti-6Al-4V缺陷尺寸如何影响疲劳寿命？"),
    ("Q02", "L-PBF Ti-6Al-4V中HIP与as-built、machined表面状态如何共同影响疲劳？"),
    ("Q03", "L-PBF Ti-6Al-4V循环残余应力松弛如何影响疲劳裂纹扩展？"),
    ("Q04", "L-PBF Ti-6Al-4V中，缺陷尺寸和缺陷距表面距离如何共同影响疲劳裂纹起裂位置与疲劳寿命？"),
    ("Q05", "Ti-6Al-4V微观短裂纹如何向长裂纹扩展行为转变？"),
    ("Q06", "应力比R如何影响Ti-6Al-4V裂纹扩展阈值与da/dN？"),
    ("Q07", "控制表面和缺陷后，L-PBF Ti-6Al-4V建造方向是否仍显著影响疲劳寿命？"),
    ("Q08", "Ti-6Al-4V从HCF到VHCF时为何可能从表面起裂转向内部起裂？"),
    ("Q09", "machined与polished表面如何改变L-PBF Ti-6Al-4V近表面缺陷的起裂竞争？"),
    ("Q10", "Paris、Walker与Murakami模型分别适合回答哪些Ti-6Al-4V疲劳问题？"),
]
OUT = ROOT / "outputs/paper_readiness_finalization"


def _jaccard(left: list[str], right: list[str]) -> float:
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if a or b else 1.0


def _pairwise(values: list[list[str]]) -> float:
    pairs = list(itertools.combinations(values, 2))
    return statistics.mean(_jaccard(left, right) for left, right in pairs) if pairs else 1.0


def _ids(rows: list[dict[str, Any]], key: str, limit: int) -> list[str]:
    return [str(row.get(key) or "") for row in rows[:limit] if row.get(key)]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for question_id, question in QUESTIONS:
        runs = []
        for _ in range(10):
            clear_smart_search_cache()
            result = answer_research_question(question, top_k=20, base_dir=ROOT)
            bundle = list(result.get("selected_evidence_bundle") or [])
            direct = [row for row in bundle if row.get("verified_evidence_role") == "DIRECT_SUPPORT"]
            runs.append({
                "top5_documents": _ids(bundle, "paper_id", 5),
                "top10_documents": _ids(bundle, "paper_id", 10),
                "top10_evidence": _ids(bundle, "doc_id", 10),
                "top3_direct": _ids(direct, "doc_id", 3),
                "roles": [str(row.get("verified_evidence_role") or "") for row in bundle[:10]],
            })
        baseline_direct = set(runs[0]["top3_direct"])
        direct_retention = [
            len(baseline_direct & set(run["top3_direct"])) / len(baseline_direct)
            if baseline_direct else 1.0
            for run in runs[1:]
        ]
        role_consistency = [
            float(Counter(run["roles"]) == Counter(runs[0]["roles"]))
            for run in runs[1:]
        ]
        results.append({
            "question_id": question_id,
            "question": question,
            "top5_document_jaccard": round(_pairwise([run["top5_documents"] for run in runs]), 4),
            "top10_document_jaccard": round(_pairwise([run["top10_documents"] for run in runs]), 4),
            "top10_evidence_jaccard": round(_pairwise([run["top10_evidence"] for run in runs]), 4),
            "top3_direct_evidence_retention": round(statistics.mean(direct_retention), 4),
            "evidence_role_consistency": round(statistics.mean(role_consistency), 4),
            "runs": 10,
        })
        print(json.dumps(results[-1], ensure_ascii=True), flush=True)

    aggregate = {
        key: round(statistics.mean(row[key] for row in results), 4)
        for key in (
            "top5_document_jaccard", "top10_document_jaccard",
            "top10_evidence_jaccard", "top3_direct_evidence_retention",
            "evidence_role_consistency",
        )
    }
    payload = {"schema_version": "retrieval-stability-v1", "questions": results, "aggregate": aggregate}
    (OUT / "retrieval_stability_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Retrieval stability report",
        "",
        "Each frozen question was retrieved ten times with caches cleared between runs.",
        "",
        "| Question | Top-5 doc Jaccard | Top-10 doc Jaccard | Top-10 Evidence Jaccard | Top-3 direct retention | Role consistency |",
        "|---|---:|---:|---:|---:|---:|",
        *[
            f"| {row['question_id']} | {row['top5_document_jaccard']:.4f} | {row['top10_document_jaccard']:.4f} | "
            f"{row['top10_evidence_jaccard']:.4f} | {row['top3_direct_evidence_retention']:.4f} | {row['evidence_role_consistency']:.4f} |"
            for row in results
        ],
        "",
        f"Aggregate Top-10 Document Jaccard: **{aggregate['top10_document_jaccard']:.4f}**",
        f"Aggregate Top-10 Evidence Jaccard: **{aggregate['top10_evidence_jaccard']:.4f}**",
        "",
        "Stable tie-break: final score (descending), document_id (ascending), Evidence ID (ascending).",
    ]
    (OUT / "08_retrieval_stability_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"aggregate": aggregate}, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
