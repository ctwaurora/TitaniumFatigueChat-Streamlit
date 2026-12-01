"""Run deterministic research-generation regression gates without LLM calls."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from src.smart_search import resolve_question_entities, run_smart_search, validate_generated_answer


OUTPUT_DIR = BASE_DIR / "outputs"
GOLDEN = [
    "残余应力对疲劳寿命有什么影响？",
    "HIP处理是否改变疲劳寿命？",
    "微观组织如何影响裂纹扩展速率？",
    "建造方向对疲劳寿命的影响？",
    "表面粗糙度和内部孔隙哪个更主导疲劳失效？",
    "短裂纹和长裂纹公式如何比较？",
    "Paris公式中C和m如何比较？",
    "热处理对疲劳寿命的研究空白是什么？",
    "如何设计实验验证表面粗糙度对疲劳寿命的影响？",
    "应力比R如何改变Paris裂纹扩展参数？",
]
REAL = [
    "L-PBF Ti-6Al-4V中表面粗糙度对疲劳极限的影响？",
    "近表面孔隙与内部孔隙的疲劳起裂位置是否不同？",
    "应力幅和疲劳寿命能否用Basquin模型比较？",
    "残余应力与建造方向是否存在交互作用？",
    "微观组织和短裂纹扩展的边界条件是什么？",
    "HIP后孔隙尺寸与疲劳寿命关系是否仍存在？",
    "如何用micro-CT和SEM验证孔隙主导起裂？",
    "研究空白：应力比对短裂纹和长裂纹模型的影响？",
    "实验方案：比较as-built和machined表面状态？",
    "公式解释：Murakami sqrt-area模型能否预测疲劳极限？",
]
MODULES = (
    "research_analysis",
    "research_gap",
    "hypothesis_generation",
    "experiment_design",
)


def run_case(question: str, module: str) -> dict:
    entities = resolve_question_entities(question)
    result = run_smart_search(question, base_dir=BASE_DIR, use_llm=False, top_k=8, module=module)
    answer = result["answer"]
    gate = validate_generated_answer(answer, question, module)
    skill_output = result.get("skill_output") or {}
    specificity_gate = result.get("diagnostics", {}).get("specificity_gate") or {}
    low_quality_blocked = "未通过科研真实性门禁" in answer
    return {
        "question": question,
        "module": module,
        "entities": entities,
        "passed": (
            gate["passed"]
            and "## 文献证据" in answer
            and bool((result.get("skill_output") or {}).get("skill_name"))
        ),
        "gate": gate,
        "elapsed_seconds": result.get("diagnostics", {}).get("total_elapsed_seconds"),
        "answer_chars": len(answer),
        "scope_guard": result.get("diagnostics", {}).get("scope_guard_prevented_unsolicited_porosity", False),
        "skill_name": skill_output.get("skill_name"),
        "skill_gate_passed": bool((skill_output.get("quality_gate") or {}).get("passed")),
        "scientific_answer_gate": specificity_gate,
        "low_quality_blocked": low_quality_blocked,
    }


def main() -> int:
    rows = []
    for question in GOLDEN:
        rows.append(run_case(question, "research_analysis"))
    for question, module in zip(REAL, (MODULES * 3)[: len(REAL)]):
        rows.append(run_case(question, module))
    passed = sum(1 for row in rows if row["passed"])
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "golden_cases": len(GOLDEN),
        "real_cases": len(REAL),
        "passed": passed,
        "total": len(rows),
        "all_passed": passed == len(rows),
        "cases": rows,
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "research_generation_golden_regression.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "research_generation_golden_regression.md").write_text(
        "# 科研生成黄金回归\n\n"
        f"- 黄金样例：{len(GOLDEN)}\n- 真实问题：{len(REAL)}\n"
        f"- 通过：{passed}/{len(rows)}\n- 总体门禁：{'PASS' if payload['all_passed'] else 'FAIL'}\n\n"
        + "\n".join(
            f"- [{'PASS' if row['passed'] else 'FAIL'}] {row['module']}：{row['question']}"
            for row in rows
        )
        + "\n",
        encoding="utf-8",
    )
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
