"""Run deterministic topic-routing and retrieval-bias regression checks."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research_topics import identify_topics, query_mentions_pores
from src.unified_rag import expand_question, retrieve_research_evidence


CASES = (
    ("残余应力如何影响Ti-6Al-4V短裂纹扩展？", {"RESIDUAL_STRESS", "SHORT_CRACK"}, False),
    ("α片层宽度与da/dN有什么关系？", {"MICROSTRUCTURE", "CRACK_PROPAGATION"}, False),
    ("热处理如何改变α′马氏体及疲劳性能？", {"HEAT_TREATMENT", "MICROSTRUCTURE"}, False),
    ("建造方向导致的疲劳各向异性来自哪些机制？", {"BUILD_ORIENTATION"}, False),
    ("应力比如何影响裂纹闭合与ΔKeff？", {"FATIGUE_LOADING", "CRACK_PROPAGATION"}, False),
    ("HIP以后微观组织粗化是否可能抵消部分疲劳收益？", {"HIP", "MICROSTRUCTURE"}, False),
    ("喷丸产生的压缩残余应力如何影响疲劳寿命？", {"SURFACE_CONDITION", "RESIDUAL_STRESS"}, False),
    ("HCF与VHCF的裂纹起裂机制有何区别？", {"HCF_VHCF", "CRACK_INITIATION"}, False),
    ("温度和环境如何影响Ti-6Al-4V裂纹扩展？", {"ENVIRONMENT", "CRACK_PROPAGATION"}, False),
    ("比较不同Paris类裂纹扩展模型。", {"FORMULA_MODEL", "CRACK_PROPAGATION"}, False),
    ("孔隙尺寸和距表面距离如何影响L-PBF Ti-6Al-4V疲劳寿命？", {"DEFECT"}, True),
)


def run() -> list[dict]:
    rows = []
    for query, expected, pore_query in CASES:
        started = time.perf_counter()
        topics = set(identify_topics(query))
        expanded = expand_question(query)
        result = retrieve_research_evidence(query, top_k=12, base_dir=ROOT)
        top = result.get("results") or []
        unsolicited = sum(float(item.get("unsolicited_pore_penalty") or 0) > 0 for item in top)
        expansion_has_pore = query_mentions_pores(expanded)
        passed = expected.issubset(topics) and (pore_query == query_mentions_pores(query))
        if not pore_query:
            passed = passed and not expansion_has_pore
        rows.append({
            "query": query,
            "expected_topics": ",".join(sorted(expected)),
            "identified_topics": ",".join(sorted(topics)),
            "pore_query": pore_query,
            "expanded_with_pore_terms": expansion_has_pore,
            "retrieved_count": len(top),
            "penalized_pore_documents": unsolicited,
            "top_paper_ids": ",".join(dict.fromkeys(str(item.get("paper_id") or "") for item in top[:5])),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "passed": passed,
        })
    return rows


def main() -> int:
    rows = run()
    outputs = ROOT / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    with (outputs / "topic_bias_regression.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "case_count": len(rows),
        "passed_count": sum(row["passed"] for row in rows),
        "failed_count": sum(not row["passed"] for row in rows),
        "non_pore_expansion_failures": sum(not row["pore_query"] and row["expanded_with_pore_terms"] for row in rows),
        "true_pore_case_passed": bool(rows[-1]["passed"]),
        "rows": rows,
    }
    (outputs / "topic_bias_regression.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    markdown = [
        "# Topic bias regression",
        "",
        f"- Passed: {summary['passed_count']}/{summary['case_count']}",
        f"- Non-pore queries expanded with pore terms: {summary['non_pore_expansion_failures']}",
        f"- True pore query retained: {summary['true_pore_case_passed']}",
        "",
        "| Query | Topics | Pore expansion | Results | Time (s) | Passed |",
        "|---|---|---:|---:|---:|---:|",
    ]
    markdown.extend(
        f"| {row['query']} | {row['identified_topics']} | {row['expanded_with_pore_terms']} | {row['retrieved_count']} | {row['elapsed_seconds']} | {row['passed']} |"
        for row in rows
    )
    (outputs / "topic_bias_regression.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, ensure_ascii=False))
    return 0 if summary["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
