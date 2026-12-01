"""Run the fixed Q04 question through all four real DeepSeek-backed Skills."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.smart_search import clear_smart_search_cache, run_smart_search


OUTPUT_DIR = ROOT / "outputs" / "gate_regression_audit"
QUESTION = "L-PBF Ti-6Al-4V中，缺陷尺寸和缺陷距表面距离如何共同影响疲劳裂纹起裂位置与疲劳寿命？"
MODULES = (
    ("scientific_analysis", "research_analysis"),
    ("research_gap", "research_gap"),
    ("hypothesis_generation", "hypothesis_generation"),
    ("experiment_design", "experiment_design"),
)
EXPECTED_STATES = {
    "scientific_analysis": {"DIRECT_EVIDENCE_SYNTHESIS", "CONDITIONAL_SYNTHESIS"},
    "research_gap": {"CANDIDATE_EVIDENCE_GAP", "CONDITION_COVERAGE_GAP"},
    "hypothesis_generation": {"EVIDENCE_ANCHORED_HYPOTHESIS", "PROVISIONAL_TESTABLE_HYPOTHESIS"},
    "experiment_design": {"EVIDENCE_SUPPORTED_DESIGN", "PROVISIONAL_FALSIFICATION_DESIGN"},
}


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = []
    for label, module in MODULES:
        clear_smart_search_cache()
        result = run_smart_search(
            QUESTION,
            base_dir=ROOT,
            use_llm=True,
            top_k=12,
            module=module,
        )
        diagnostics = result.get("diagnostics") or {}
        quality = diagnostics.get("specificity_gate") or {}
        state = str(diagnostics.get("generation_status") or quality.get("state") or "")
        runs.append({
            "skill": label,
            "module": module,
            "state": state,
            "expected_state": state in EXPECTED_STATES[label],
            "completion_class": diagnostics.get("completion_class"),
            "llm_executed": bool(diagnostics.get("llm_executed")),
            "llm_call_count": diagnostics.get("llm_call_count"),
            "llm_elapsed_seconds": diagnostics.get("llm_elapsed_seconds"),
            "total_elapsed_seconds": diagnostics.get("total_elapsed_seconds"),
            "model_error_category": diagnostics.get("model_error_category"),
            "scientific_failures": quality.get("scientific_failures") or [],
            "format_failures": quality.get("format_failures") or [],
            "traceable_evidence_ids": (quality.get("schema_repair") or {}).get("traceable_evidence_ids") or [],
            "outbound_evidence": diagnostics.get("outbound_evidence") or {},
            "answer": result.get("answer") or "",
        })

    passed = all(
        row["expected_state"]
        and row["llm_executed"]
        and row["completion_class"] == "VALID_SCIENTIFIC_OUTPUT"
        for row in runs
    )
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "question": QUESTION,
        "passed": passed,
        "runs": runs,
    }
    (OUTPUT_DIR / "q04_real_run.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Q04 四 Skill 真实回归",
        "",
        f"- 问题：{QUESTION}",
        f"- 总体结果：{'PASS' if passed else 'FAIL'}",
        "",
        "| Skill | 状态 | 模型调用 | 调用次数 | 总耗时（秒） | 科学失败 | 格式提示 |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for row in runs:
        lines.append(
            f"| {row['skill']} | {row['state']} | {row['llm_executed']} | "
            f"{row['llm_call_count']} | {row['total_elapsed_seconds']} | "
            f"{'; '.join(row['scientific_failures']) or '无'} | "
            f"{'; '.join(row['format_failures']) or '无'} |"
        )
    for row in runs:
        lines.extend([
            "",
            f"## {row['skill']}：{row['state']}",
            "",
            row["answer"],
        ])
    (OUTPUT_DIR / "q04_real_run.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "runs": [{k: v for k, v in row.items() if k != "answer"} for row in runs]}, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
