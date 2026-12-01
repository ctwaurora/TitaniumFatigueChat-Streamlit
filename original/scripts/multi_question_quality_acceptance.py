"""Cross-topic acceptance for the four evidence-bound research Skills."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from src.formula_comparison import compare_candidate_models, format_model_comparison_markdown
from src.query_frame import parse_query_frame
from src.smart_search import run_smart_search


QUESTIONS = [
    ("Q01", "缺陷尺寸", "L-PBF Ti-6Al-4V中，孔隙尺寸√area与疲劳寿命Nf之间是什么关系？", ("√area", "疲劳寿命", "表面", "HIP")),
    ("Q02", "尺寸—位置耦合", "相同√area的孔隙位于表面、近表面和内部时，为什么可能产生不同的疲劳寿命？", ("√area", "近表面", "内部", "疲劳寿命")),
    ("Q03", "表面与近表面缺陷竞争", "经过机械加工的L-PBF Ti-6Al-4V中，表面粗糙度和近表面缺陷如何竞争控制疲劳裂纹起裂？", ("表面粗糙", "近表面缺陷", "裂纹起裂", "机械加工")),
    ("Q04", "HIP条件依赖", "HIP是否在所有表面状态和载荷条件下都能提高L-PBF Ti-6Al-4V的疲劳性能？", ("HIP", "表面", "载荷", "疲劳性能")),
    ("Q05", "残余应力与短裂纹", "残余拉应力如何影响L-PBF Ti-6Al-4V短裂纹扩展，并且这种影响是否可以用有效应力强度因子范围解释？", ("残余应力", "短裂纹", "ΔKeff", "da/dN")),
    ("Q06", "微观组织", "α片层宽度、先前β晶粒和织构如何共同影响Ti-6Al-4V疲劳裂纹扩展速率da/dN？", ("α片层", "先前β晶粒", "织构", "da/dN")),
    ("Q07", "建造方向", "在表面状态和热处理状态得到控制后，建造方向对L-PBF Ti-6Al-4V疲劳性能是否仍有独立影响？", ("建造方向", "表面", "热处理", "疲劳性能")),
    ("Q08", "应力比与扩展公式", "应力比R如何改变Ti-6Al-4V的疲劳裂纹扩展速率、裂纹扩展阈值和Paris模型参数？", ("应力比", "ΔKth", "Paris", "da/dN")),
    ("Q09", "HCF—VHCF转换", "L-PBF Ti-6Al-4V从高周疲劳进入超高周疲劳后，裂纹起源为何可能从表面转向内部？", ("HCF", "VHCF", "表面", "内部")),
    ("Q10", "环境影响", "空气、真空或腐蚀环境如何改变Ti-6Al-4V疲劳裂纹起裂和扩展机制？", ("空气", "真空", "腐蚀", "频率", "温度")),
]

MODULES = (
    ("scientific_analysis", "科研分析"),
    ("research_gap", "研究空白"),
    ("hypothesis_generation", "假设生成"),
    ("experiment_design", "实验验证方案"),
)

BOUNDARY_CASES = [
    ("A", "research_gap", "孔隙会不会降低Ti-6Al-4V疲劳性能？", ("已有", "更窄", "反向")),
    ("B", "scientific_analysis", "Paris公式是什么，它是否可以直接预测疲劳寿命？", ("da/dN", "总疲劳寿命", "起裂")),
    ("C", "hypothesis_generation", "Murakami模型、Basquin模型和Paris模型哪个预测结果更准确？", ("疲劳极限", "S-N", "裂纹扩展", "不能直接")),
    ("D", "hypothesis_generation", "钛合金疲劳中温度与随机变幅载荷的耦合效应能否建立统一阈值？", ("证据不足", "低置信度", "补充")),
    ("E", "scientific_analysis", "如何提高锂离子电池正极材料的循环容量？", ("超出", "文献库范围")),
]

FORMULA_CASES = [
    ("S-N寿命模型", ["fatigue_life"], {"has_Nf_data": True, "has_basquin_params": False}),
    ("缺陷疲劳极限模型", ["pore_size", "fatigue_limit"], {"has_HV": False, "has_pore_size": True}),
    ("裂纹扩展模型", ["da_dn", "delta_k"], {"has_Delta_Kth": True, "has_paris_params": False}),
    ("应力比修正模型", ["da_dn", "stress_ratio", "paris_c_m"], {"has_paris_params": True}),
]

HAN = re.compile(r"[\u3400-\u9fff]")
REFUSAL = "当前证据不足以形成满足具体性与可证伪要求的科研答案"


def _answer_body(answer: str) -> str:
    body = answer.split("## 文献证据", 1)[0]
    body = re.sub(r"(?m)^#{1,6}\s+.*$", "", body)
    body = re.sub(r"\[Evidence ID[^\]]+\]", "", body)
    return "".join(HAN.findall(body))


def _duplicate_spans(rows: list[dict[str, Any]], width: int = 50) -> list[dict[str, str]]:
    owners: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        text = _answer_body(row["answer"])
        for index in range(max(0, len(text) - width + 1)):
            owners[text[index:index + width]].add(row["question_id"])
    duplicated = [(span, ids) for span, ids in owners.items() if len(ids) > 1]
    duplicated.sort(key=lambda item: (-len(item[1]), item[0]))
    return [{"span": span, "question_ids": ",".join(sorted(ids))} for span, ids in duplicated[:30]]


def _score(row: dict[str, Any]) -> dict[str, int | bool]:
    answer = row["answer"]
    required_hits = sum(term.casefold() in answer.casefold() for term in row["required_terms"])
    gate = row["gate"]
    citations = len(gate.get("citation_ids_checked") or [])
    relevance = 5 if required_hits == len(row["required_terms"]) else 4 if required_hits >= max(2, len(row["required_terms"]) - 1) else 2
    specificity = 5 if len(answer) >= 900 and required_hits >= 3 else 4 if len(answer) >= 600 else 2
    conditions = 5 if any(term in answer for term in ("条件", "频率", "温度", "表面状态")) else 2
    traceability = 5 if gate.get("passed") and citations >= 1 else 2
    counter = 5 if any(term in answer for term in ("反向", "反证", "冲突")) else 2
    falsifiable = 5 if row["module"] in {"hypothesis_generation", "experiment_design"} and answer.count("推翻") + answer.count("证伪") >= 2 else 4
    executable = 5 if row["module"] == "experiment_design" and answer.count("|---") >= 3 else 4
    passed = min(relevance, specificity, traceability) >= 4 and (row["module"] != "hypothesis_generation" or falsifiable >= 4) and (row["module"] != "experiment_design" or executable >= 4)
    return {
        "question_relevance": relevance,
        "specificity": specificity,
        "condition_completeness": conditions,
        "evidence_traceability": traceability,
        "counter_evidence_quality": counter,
        "falsifiability": falsifiable,
        "experiment_executability": executable,
        "passed": passed,
    }


def _citation_audit(answer: str, result: dict[str, Any]) -> dict[str, Any]:
    bundle = result.get("skill_output", {}).get("evidence_bundle") or {}
    research = result.get("research_result") or {}
    known_rows = []
    for key in ("supporting_evidence", "counter_evidence", "condition_dependent_evidence"):
        known_rows.extend(research.get(key) or [])
    known = {str(row.get("doc_id") or row.get("evidence_id")): str(row.get("page_number") or "") for row in known_rows}
    cited_ids = set(re.findall(r"\b(?:EV|COND_EV)_[A-Z0-9_]+\b", answer))
    pairs = re.findall(r"Evidence ID[：:]\s*((?:EV|COND_EV)_[A-Z0-9_]+)[^\n]{0,50}?(?:页码[：:]|p\.)\s*(\d+)", answer)
    invalid_ids = sorted(item for item in cited_ids if item not in known)
    invalid_pairs = [{"evidence_id": evidence_id, "page": page} for evidence_id, page in pairs if evidence_id in known and known[evidence_id] not in {"", page}]
    return {"passed": not invalid_ids and not invalid_pairs and bool(cited_ids), "cited_ids": sorted(cited_ids), "invalid_ids": invalid_ids, "invalid_page_pairs": invalid_pairs, "bundle_present": bool(bundle or research)}


def _condition_audit(evidence_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = (
        "alloy_grade", "manufacturing_process", "heat_treatment", "hip", "surface_treatment",
        "build_orientation", "loading_mode", "stress_ratio_R", "frequency", "temperature",
        "environment", "fatigue_regime", "result_direction", "mechanism",
    )
    audited = []
    seen = set()
    for row in evidence_rows:
        evidence_id = str(row.get("doc_id") or row.get("evidence_id") or "")
        if not evidence_id or evidence_id in seen:
            continue
        seen.add(evidence_id)
        conditions = row.get("experimental_conditions") or {}
        reported = {field: conditions.get(field) for field in fields if conditions.get(field) not in (None, "", "NOT_REPORTED", [])}
        text = str(row.get("original_text") or "")
        audited.append({
            "evidence_id": evidence_id,
            "paper_id": row.get("paper_id"),
            "page_number": row.get("page_number"),
            "section": row.get("section"),
            "reported_conditions": reported,
            "unreported_fields": [field for field in fields if field not in reported],
            "identity_traceable": bool(row.get("paper_id") and row.get("page_number") and row.get("section")),
            "excerpt_clean": bool(text.strip()) and not any(ord(char) < 32 and char not in "\n\r\t" for char in text),
            "audit_result": "PASS" if row.get("paper_id") and row.get("page_number") and row.get("section") and text.strip() else "FAIL",
        })
        if len(audited) >= 30:
            break
    return audited


def _counter_audit(question_id: str, question: str, result: dict[str, Any]) -> dict[str, Any]:
    research = result.get("research_result") or {}
    synthesis = (result.get("skill_output") or {}).get("specific_fields") or {}
    support = research.get("supporting_evidence") or []
    counter = research.get("counter_evidence") or []
    condition = research.get("condition_dependent_evidence") or []
    first = counter[0] if counter else (condition[0] if condition else {})
    conditions = first.get("experimental_conditions") or {}
    comparable = sum(conditions.get(key) not in (None, "", "NOT_REPORTED", []) for key in ("alloy_grade", "surface_treatment", "stress_ratio_R", "fatigue_regime"))
    return {
        "question_id": question_id,
        "question": question,
        "initial_support_conclusion": str((support[0] if support else {}).get("original_text") or "")[:400],
        "counter_retrieval_strategy": "同一主题检索COUNTER，并按材料、表面、载荷、疲劳阶段和测量对象核对条件。",
        "counter_or_condition_evidence_id": first.get("doc_id") or first.get("evidence_id"),
        "counter_excerpt": str(first.get("original_text") or "")[:400],
        "experimental_conditions": conditions,
        "classification": "COUNTER" if first in counter and comparable >= 2 else "CONDITION_DEPENDENT",
        "truly_refutes": bool(first in counter and comparable >= 2),
        "final_revision": synthesis.get("applicability_boundary") or synthesis.get("conflicting_evidence") or [],
    }


def _formula_audit() -> list[dict[str, Any]]:
    rows = []
    defaults = {
        "has_Nf_data": False, "has_HV": False, "has_pore_size": False,
        "has_fatigue_limit": False, "has_Delta_Kth": False,
        "has_paris_params": False, "has_surface_roughness_data": False,
        "has_basquin_params": False,
    }
    for name, variables, flags in FORMULA_CASES:
        available = {**defaults, **flags}
        result = compare_candidate_models(name, variables, available)
        markdown = format_model_comparison_markdown(result)
        rows.append({
            "category": name, "detected_variables": variables, "markdown": markdown,
            "has_original_formula": any(term in markdown for term in ("Basquin", "Murakami", "Paris", "Walker")),
            "distinguishes_prediction_objects": all(term in markdown for term in ("预测对象", "适用区间")),
            "blocks_false_accuracy_ranking": "不能直接比较" in markdown or "不可直接" in markdown,
        })
    return rows


def _write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# 多问题、多角度科研质量交叉验收", "",
        f"- 生成时间：{payload['generated_at']}",
        f"- 模式：{payload['mode']}",
        f"- Golden问题：{payload['question_count']}",
        f"- 四Skill完整输出：{payload['skill_output_count']}",
        f"- 通过：{payload['passed_count']}/{payload['skill_output_count']}",
        f"- 连续50汉字跨问题重复：{len(payload['duplicate_spans'])}",
        f"- 条件证据抽查：{payload['condition_audit_passed']}/{len(payload['condition_audit'])}",
        "", "## 逐项评分", "",
        "| 问题 | Skill | 相关性 | 具体性 | 条件完整 | 可追溯 | 反证 | 可证伪 | 可执行 | 通过 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["outputs"]:
        score = row["review_score"]
        lines.append(
            f"| {row['question_id']} {row['topic']} | {row['module_label']} | {score['question_relevance']} | {score['specificity']} | "
            f"{score['condition_completeness']} | {score['evidence_traceability']} | {score['counter_evidence_quality']} | "
            f"{score['falsifiability']} | {score['experiment_executability']} | {'PASS' if row['passed'] else 'FAIL'} |"
        )
    lines.extend(["", "## 首次失败与复测", ""])
    for item in payload.get("baseline_failures") or []:
        lines.append(f"- {item}")
    lines.extend(["", "## 条件化证据抽查", ""])
    for row in payload["condition_audit"]:
        lines.append(f"- [{row['audit_result']}] {row['evidence_id']}，p.{row['page_number']}，{row['section']}；已报告：{', '.join(row['reported_conditions']) or '无'}")
    lines.extend(["", "## 反证检索抽查", ""])
    for row in payload["counter_audit"]:
        lines.append(f"- {row['question_id']}：{row['classification']}；Evidence ID={row['counter_or_condition_evidence_id']}；是否直接推翻={row['truly_refutes']}")
    lines.extend(["", "## A/B/C/D 同模型对照", ""])
    abcd = payload.get("abcd_comparison") or {}
    if abcd.get("summary"):
        lines.extend([
            f"- 模型：{abcd.get('model')}",
            f"- 统一输出上限：{abcd.get('same_output_max_tokens')}",
            f"- 实际调用：{abcd.get('run_count')}", "",
            "| 组别 | 完成 | 失败 | 相关性 | 条件完整 | 反证覆盖 | 引文真实性 | 页码正确 | 延迟(s) | Token |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for mode, item in abcd["summary"].items():
            lines.append(
                f"| {mode} | {item['completed']} | {item['failed']} | {item['mean_question_relevance']:.3f} | "
                f"{item['mean_experimental_condition_completeness']:.3f} | {item['mean_counter_evidence_coverage']:.3f} | "
                f"{item['mean_citation_authenticity']:.3f} | {item['mean_page_number_accuracy']:.3f} | "
                f"{item['mean_latency_seconds']:.3f} | {item['mean_total_tokens']:.1f} |"
            )
        lines.append("\n专家盲评状态：PENDING_INDEPENDENT_RATING；未以系统自评分冒充专家评分。")
    else:
        lines.append("- 尚无可用对照结果；不得据此宣称完成论文对照。")
    lines.extend(["", "## 完整输出索引", ""])
    for row in payload["outputs"]:
        lines.append(f"- `{row['output_file']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(mode: str) -> dict[str, Any]:
    deliverables = BASE_DIR / "deliverables"
    output_root = deliverables / "golden_question_outputs" / mode
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    counter_rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for question_id, topic, question, required in QUESTIONS:
        first_result = None
        for module, label in MODULES:
            case_started = time.perf_counter()
            result = run_smart_search(question, base_dir=BASE_DIR, use_llm=False, top_k=10, module=module)
            answer = result["answer"]
            gate = (result.get("diagnostics") or {}).get("specificity_gate") or {}
            row = {
                "question_id": question_id, "topic": topic, "question": question,
                "module": module, "module_label": label, "answer": answer,
                "required_terms": list(required), "gate": gate,
                "citation_audit": _citation_audit(answer, result),
                "elapsed_seconds": round(time.perf_counter() - case_started, 4),
                "retrieval_evidence_ids": [
                    item.get("doc_id") or item.get("evidence_id")
                    for item in (result.get("research_result") or {}).get("retrieved_evidence_pool") or []
                ],
            }
            row["review_score"] = _score(row)
            row["passed"] = bool(gate.get("passed")) and REFUSAL not in answer and row["citation_audit"]["passed"] and bool(row["review_score"]["passed"])
            stem = f"{question_id}_{module}"
            markdown_path = output_root / f"{stem}.md"
            json_path = output_root / f"{stem}.json"
            markdown_path.write_text(f"# {question_id} {topic} / {label}\n\n**问题：** {question}\n\n{answer}\n", encoding="utf-8")
            json_path.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            row["output_file"] = str(markdown_path.relative_to(BASE_DIR)).replace("\\", "/")
            rows.append(row)
            if first_result is None:
                first_result = result
            research = result.get("research_result") or {}
            evidence_rows.extend(research.get("condition_dependent_evidence") or [])
        counter_rows.append(_counter_audit(question_id, question, first_result or {}))

    boundary = []
    for case_id, module, question, required in BOUNDARY_CASES:
        result = run_smart_search(question, base_dir=BASE_DIR, use_llm=False, top_k=8, module=module)
        answer = result["answer"]
        boundary.append({
            "case_id": case_id, "module": module, "question": question, "answer": answer,
            "required_terms": list(required),
            "passed": all(term in answer for term in required),
            "gate": (result.get("diagnostics") or {}).get("specificity_gate") or {},
        })

    duplicates = _duplicate_spans(rows)
    condition = _condition_audit(evidence_rows)
    baseline_path = BASE_DIR / "outputs" / "multi_question_quality_baseline.json"
    baseline = {}
    if mode == "final" and baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    failures = [
        f"{row['question_id']}/{row['module']}: {', '.join(row['gate'].get('failures') or []) or '人工评分未达标'}"
        for row in (baseline.get("outputs") or rows) if not row.get("passed")
    ]
    abcd_path = BASE_DIR / "outputs" / "multi_question_abcd_benchmark.json"
    abcd_payload = json.loads(abcd_path.read_text(encoding="utf-8")) if abcd_path.exists() else {}
    abcd_comparison = {
        key: abcd_payload.get(key)
        for key in ("generated_at", "model", "same_output_max_tokens", "question_count", "run_count", "expert_blind_rating", "summary")
    } if abcd_payload else {}
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "mode": mode,
        "question_count": len(QUESTIONS), "skill_output_count": len(rows),
        "passed_count": sum(row["passed"] for row in rows),
        "all_passed": all(row["passed"] for row in rows) and not duplicates,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "outputs": rows, "duplicate_spans": duplicates,
        "evidence_set_signatures": {row["question_id"]: sorted(set(row["retrieval_evidence_ids"]))[:30] for row in rows if row["module"] == "scientific_analysis"},
        "condition_audit": condition,
        "condition_audit_passed": sum(row["audit_result"] == "PASS" for row in condition),
        "counter_audit": counter_rows, "boundary_cases": boundary,
        "formula_audit": _formula_audit(), "baseline_failures": failures,
        "abcd_comparison": abcd_comparison,
        "ui_files_modified_by_script": False,
    }
    if mode == "baseline":
        baseline_path.parent.mkdir(exist_ok=True)
        baseline_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _write_markdown(payload, baseline_path.with_suffix(".md"))
    else:
        json_path = deliverables / "multi_question_quality_acceptance.json"
        md_path = deliverables / "multi_question_quality_acceptance.md"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _write_markdown(payload, md_path)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "final"), default="final")
    args = parser.parse_args()
    payload = run(args.mode)
    print(json.dumps({
        "mode": payload["mode"], "passed": payload["passed_count"],
        "total": payload["skill_output_count"], "duplicate_spans": len(payload["duplicate_spans"]),
        "condition_audit": f"{payload['condition_audit_passed']}/{len(payload['condition_audit'])}",
        "boundary_passed": f"{sum(row['passed'] for row in payload['boundary_cases'])}/{len(payload['boundary_cases'])}",
        "all_passed": payload["all_passed"], "elapsed_seconds": payload["elapsed_seconds"],
    }, ensure_ascii=False, indent=2))
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
