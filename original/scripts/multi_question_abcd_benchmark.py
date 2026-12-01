"""Ten-question A/B/C/D benchmark using one model and output budget."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from scripts.multi_question_quality_acceptance import MODULES, QUESTIONS
from src.api_keys import get_deepseek_settings
from src.deepseek_client import DeepSeekClient, DeepSeekRequestError
from src.smart_search import run_smart_search


MAX_TOKENS = 1600
MODES = (
    "A_GENERIC_LLM",
    "B_SIMPLE_CONTEXT",
    "C_ORDINARY_RAG",
    "D_FOUR_SKILL_CONDITIONAL_COUNTER",
)


def _compact(row: dict[str, Any], include_identity: bool = True) -> str:
    prefix = ""
    if include_identity:
        prefix = f"[{row.get('doc_id') or row.get('evidence_id')}|p.{row.get('page_number')}|{row.get('section')}] "
    return prefix + str(row.get("original_text") or "")[:700]


def _call(client: DeepSeekClient, prompt: str) -> tuple[str, float, dict[str, int], str]:
    started = time.perf_counter()
    before = client.usage_snapshot()
    answer = ""
    error = ""
    try:
        answer = client.chat(
            [
                {"role": "system", "content": "你是材料疲劳科研助手。禁止虚构文献、页码、系数和阈值。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=MAX_TOKENS,
            timeout=22,
            connect_timeout=5,
            max_retries=0,
        )
    except (DeepSeekRequestError, OSError, ValueError) as exc:
        error = f"{type(exc).__name__}:{exc}"
    after = client.usage_snapshot()
    usage = {key: int(after.get(key, 0) - before.get(key, 0)) for key in after}
    return answer, round(time.perf_counter() - started, 4), usage, error


def _metrics(
    answer: str,
    *,
    required_terms: tuple[str, ...],
    evidence_rows: list[dict[str, Any]],
    latency: float,
    usage: dict[str, int],
    error: str,
) -> dict[str, Any]:
    known = {str(row.get("doc_id") or row.get("evidence_id")): str(row.get("page_number") or "") for row in evidence_rows}
    cited = set(re.findall(r"\b(?:EV|COND_EV)_[A-Z0-9_]+\b", answer))
    pairs = re.findall(r"((?:EV|COND_EV)_[A-Z0-9_]+)[^\n]{0,50}?(?:p\.|页码[：:]?)\s*(\d+)", answer, re.I)
    valid = cited & set(known)
    page_accuracy = mean([known.get(evidence_id) == page for evidence_id, page in pairs]) if pairs else 0.0
    term_coverage = sum(term.casefold() in answer.casefold() for term in required_terms) / len(required_terms)
    condition_terms = ("材料", "表面", "热处理", "应力比", "频率", "温度", "环境", "疲劳阶段")
    condition_coverage = sum(term in answer for term in condition_terms) / len(condition_terms)
    counter = float(any(term in answer for term in ("反向", "反证", "相反", "条件依赖", "冲突")))
    formula = float(any(term in answer for term in ("适用条件", "不能直接比较", "不可直接", "单位")))
    falsifiable = float(any(term in answer for term in ("证伪", "推翻", "无法复现", "置信区间")))
    experiment = sum(term in answer for term in ("自变量", "因变量", "控制变量", "分组", "样本", "加载", "表征")) / 7
    return {
        "status": "FAILED" if error else "COMPLETED",
        "question_relevance": term_coverage,
        "variable_specificity": term_coverage,
        "experimental_condition_completeness": condition_coverage,
        "counter_evidence_coverage": counter,
        "citation_authenticity": len(valid) / len(cited) if cited else 0.0,
        "page_number_accuracy": page_accuracy,
        "research_gap_false_positive_risk": 1.0 if "研究空白" in answer and not counter else 0.0,
        "hypothesis_falsifiability": falsifiable,
        "formula_applicability": formula,
        "experiment_design_completeness": experiment,
        "unsupported_claim_ratio": 1.0 - (len(valid) / max(1, len(cited))) if answer else 1.0,
        "expert_blind_score": None,
        "expert_blind_status": "PENDING_INDEPENDENT_RATING",
        "latency_seconds": latency,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "error": error,
    }


def _prompts(question: str, evidence: dict[str, list[dict[str, Any]]], skill_answers: dict[str, str]) -> dict[str, str]:
    support = evidence["support"]
    counter = evidence["counter"]
    conditional = evidence["conditional"]
    simple = "\n".join(_compact(row, include_identity=False) for row in support[:3])
    ordinary = "\n".join(_compact(row) for row in support[:10])
    full_evidence = "\n".join(
        ["[SUPPORT] " + _compact(row) for row in support[:6]]
        + ["[COUNTER] " + _compact(row) for row in counter[:5]]
        + ["[CONDITION_DEPENDENT] " + _compact(row) for row in conditional[:5]]
    )
    skill_block = "\n\n".join(
        f"[{module}]\n{answer.split('## 文献证据', 1)[0][:1800]}"
        for module, answer in skill_answers.items()
    )
    shared = "输出完整中文科研回答；区分事实、机制、推断和未知项，不得报告证据数量。"
    return {
        "A_GENERIC_LLM": f"{shared}\n问题：{question}",
        "B_SIMPLE_CONTEXT": f"{shared}\n问题：{question}\n简单文献上下文（无结构化证据角色）：\n{simple}",
        "C_ORDINARY_RAG": f"{shared}\n问题：{question}\n普通RAG证据；仅引用其中存在的Evidence ID和页码：\n{ordinary}",
        "D_FOUR_SKILL_CONDITIONAL_COUNTER": (
            f"{shared}\n问题：{question}\n四个独立Skill结果如下；必须重新核对后方原始证据，不能无条件继承Skill文本：\n"
            f"{skill_block}\n支持、反向和条件依赖证据：\n{full_evidence}\n关键结论紧邻Evidence ID和页码。"
        ),
    }


def main() -> int:
    settings = get_deepseek_settings()
    if not settings.configured:
        raise SystemExit("DeepSeek is not configured")
    client = DeepSeekClient(settings)
    runs = []
    for question_id, topic, question, required_terms in QUESTIONS:
        skill_answers = {}
        primary_result = None
        for module, _label in MODULES:
            result = run_smart_search(question, base_dir=BASE_DIR, use_llm=False, top_k=10, module=module)
            skill_answers[module] = result["answer"]
            primary_result = primary_result or result
        research = (primary_result or {}).get("research_result") or {}
        evidence = {
            "support": research.get("supporting_evidence") or [],
            "counter": research.get("counter_evidence") or [],
            "conditional": research.get("condition_dependent_evidence") or [],
        }
        all_evidence = evidence["support"] + evidence["counter"] + evidence["conditional"]
        prompts = _prompts(question, evidence, skill_answers)
        for mode in MODES:
            answer, latency, usage, error = _call(client, prompts[mode])
            runs.append({
                "question_id": question_id,
                "topic": topic,
                "question": question,
                "mode": mode,
                "model": settings.model,
                "max_tokens": MAX_TOKENS,
                "answer": answer,
                "metrics": _metrics(
                    answer,
                    required_terms=required_terms,
                    evidence_rows=all_evidence,
                    latency=latency,
                    usage=usage,
                    error=error,
                ),
            })
        print(f"{question_id}: " + ", ".join(f"{row['mode']}={row['metrics']['status']}" for row in runs[-4:]), flush=True)

    summary = {}
    for mode in MODES:
        selected = [row["metrics"] for row in runs if row["mode"] == mode]
        completed = [row for row in selected if row["status"] == "COMPLETED"]
        numeric = (
            "question_relevance", "variable_specificity", "experimental_condition_completeness",
            "counter_evidence_coverage", "citation_authenticity", "page_number_accuracy",
            "research_gap_false_positive_risk", "hypothesis_falsifiability", "formula_applicability",
            "experiment_design_completeness", "unsupported_claim_ratio", "latency_seconds", "total_tokens",
        )
        summary[mode] = {
            "completed": len(completed),
            "failed": len(selected) - len(completed),
            **{f"mean_{key}": round(mean(row[key] for row in completed), 4) if completed else None for key in numeric},
        }
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": settings.model,
        "same_output_max_tokens": MAX_TOKENS,
        "question_count": len(QUESTIONS),
        "run_count": len(runs),
        "expert_blind_rating": "PENDING_INDEPENDENT_RATING",
        "runs": runs,
        "summary": summary,
    }
    outputs = BASE_DIR / "outputs"
    json_path = outputs / "multi_question_abcd_benchmark.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# 多问题 A/B/C/D 对照", "", f"- 模型：{settings.model}",
        f"- 统一输出上限：{MAX_TOKENS}", f"- 问题：{len(QUESTIONS)}", f"- 调用：{len(runs)}", "",
        "| 组别 | 完成 | 失败 | 相关性 | 条件完整 | 反证覆盖 | 引文真实性 | 页码正确 | 可证伪 | 公式适用 | 实验完整 | 延迟(s) | Token |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, row in summary.items():
        def value(key: str) -> str:
            item = row.get(key)
            return "N/A" if item is None else f"{item:.3f}"
        lines.append(
            f"| {mode} | {row['completed']} | {row['failed']} | {value('mean_question_relevance')} | "
            f"{value('mean_experimental_condition_completeness')} | {value('mean_counter_evidence_coverage')} | "
            f"{value('mean_citation_authenticity')} | {value('mean_page_number_accuracy')} | "
            f"{value('mean_hypothesis_falsifiability')} | {value('mean_formula_applicability')} | "
            f"{value('mean_experiment_design_completeness')} | {value('mean_latency_seconds')} | {value('mean_total_tokens')} |"
        )
    lines.extend(["", "专家盲评字段保留为 PENDING_INDEPENDENT_RATING；本脚本不以系统自评分冒充专家评分。"])
    (outputs / "multi_question_abcd_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if all(row["failed"] == 0 for row in summary.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
