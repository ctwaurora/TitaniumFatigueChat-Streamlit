from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path: sys.path.insert(0, str(BASE_DIR))

from src.api_keys import get_deepseek_settings
from src.deepseek_client import DeepSeekClient, DeepSeekRequestError
from src.research_skills.contracts import SkillInput
from src.research_skills.router import run_skill_chain
from src.unified_rag import retrieve_research_evidence


QUESTION = "在L-PBF Ti-6Al-4V中，表面粗糙度与近表面孔隙在不同缺陷尺寸、缺陷距表面距离、应力比、疲劳区间及后处理条件下，何时发生裂纹起裂主导机制转换？"
MAX_TOKENS = 1800


def compact_reference(row):
    return f"[{row.get('evidence_id') or row.get('doc_id')}|{row.get('title')}|p.{row.get('page_number')}|{row.get('section')}] {row.get('original_text')}"


def call(client, prompt):
    start = time.perf_counter(); error = ""; answer = ""
    before = client.usage_snapshot()
    try:
        answer = client.chat([
            {"role": "system", "content": "你是材料疲劳科研助手。输出长度受限，禁止虚构来源。"},
            {"role": "user", "content": prompt},
        ], temperature=0.1, max_tokens=MAX_TOKENS, timeout=25, connect_timeout=5, max_retries=2)
    except DeepSeekRequestError as exc:
        error = f"{type(exc).__name__}:{exc}"
    after = client.usage_snapshot()
    usage = {key: after.get(key, 0) - before.get(key, 0) for key in after}
    return answer, round(time.perf_counter() - start, 4), usage, error


def score(mode, answer, valid_evidence, page_by_evidence, relevant_count, latency, usage, error):
    cited = set(re.findall(r"EV_(?:MERGED_)?[A-Z0-9_]+", answer))
    valid = cited & valid_evidence
    citation_auth = len(valid) / len(cited) if cited else 0.0
    page_mentions = re.findall(r"(EV_(?:MERGED_)?[A-Z0-9_]+)[^\n]{0,40}?(?:p\.?|页码[:：]?\s*)(\d+)", answer, re.I)
    page_correct = sum(page_by_evidence.get(ev) == int(page) for ev, page in page_mentions) / len(page_mentions) if page_mentions else 0.0
    lower = answer.casefold()
    variables = ["roughness", "pore", "distance", "stress ratio", "hcf", "vhcf", "hip", "heat treatment", "crack initiation"]
    condition_complete = sum(term in lower for term in variables) / len(variables)
    return {
        "mode": mode,
        "status": "FAILED" if error else "COMPLETED",
        "literature_recall_accuracy": min(1.0, len(valid) / max(1, relevant_count)),
        "citation_authenticity": citation_auth,
        "page_number_accuracy": page_correct,
        "evidence_id_traceability": len(valid) / max(1, len(cited)) if cited else 0.0,
        "experimental_condition_completeness": condition_complete,
        "support_evidence_coverage": float("support" in lower or "支持" in answer),
        "counter_evidence_coverage": float(any(term in lower for term in ("counter", "contrary", "反向", "反证", "相反"))),
        "literature_conflict_identification": float("conflict" in lower or "冲突" in answer),
        "formula_applicability_accuracy": float(any(term in lower for term in ("applicability", "适用", "不可直接比较", "not comparable"))),
        "research_gap_false_positive_risk": 0.0 if ("检索遗漏" in answer or "counter" in lower or "反证" in answer) else 1.0,
        "hypothesis_falsifiability": float(any(term in lower for term in ("falsif", "推翻", "证伪"))),
        "experiment_variable_completeness": sum(term in answer for term in ("自变量", "因变量", "控制变量")) / 3,
        "experiment_design_executability": float(any(term in answer for term in ("样本", "分组", "加载", "表征"))),
        "unsupported_claim_ratio": 1.0 - citation_auth if answer else 1.0,
        # Independent experts must supply this value; the system never self-rates it.
        "expert_blind_score": None,
        "expert_blind_status": "PENDING_INDEPENDENT_RATING",
        "latency_seconds": latency,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "error": error,
    }


def main() -> int:
    settings = get_deepseek_settings()
    if not settings.configured: raise SystemExit("DEEPSEEK_API_KEY is required for four-arm benchmark")
    validation = json.loads((BASE_DIR / "outputs/specific_research_question_validation.json").read_text(encoding="utf-8"))
    workflow = validation["system_validation"]
    retrieval = retrieve_research_evidence(QUESTION, top_k=20, base_dir=BASE_DIR)
    selected = (workflow["supporting_evidence"][:8] + workflow["reverse_evidence_retrieval"]["results"][:6] + workflow["condition_dependent_evidence"][:6])
    evidence_text = "\n".join(compact_reference(row) for row in selected)
    summaries = {}
    for row in workflow["evidence_matrix"]:
        summaries.setdefault(row["title"], []).append(str(row.get("claim") or row.get("original_text") or ""))
    summary_text = "\n".join(f"{title}: {' '.join(values[:3])}" for title, values in list(summaries.items())[:20])
    compact_system = json.dumps({
        "support": workflow["supporting_evidence"][:8],
        "counter": workflow["reverse_evidence_retrieval"]["results"][:8],
        "conditional": workflow["condition_dependent_evidence"][:8],
        "gaps": workflow["research_gaps"], "hypotheses": workflow["hypotheses"],
        "experiment": workflow["experiment_designs"], "dominance_map": workflow["condition_mechanism_dominance_map"],
        "formula_policy": workflow["formula_comparison"]["missing_parameter_policy"],
    }, ensure_ascii=False)
    support_rows = list(workflow["supporting_evidence"][:8])
    counter_rows = list(workflow["reverse_evidence_retrieval"]["results"][:8])
    conditional_rows = list(workflow["condition_dependent_evidence"][:8])
    entities = {
        "specific": True,
        "independent_label": "表面粗糙度与近表面孔隙竞争",
        "dependent_label": "裂纹起裂主导机制",
    }

    def skill_payload(*, include_counter_and_conditions):
        counters = counter_rows if include_counter_and_conditions else []
        conditional = conditional_rows if include_counter_and_conditions else []
        retrieved_rows = support_rows + counters + conditional
        value = SkillInput(
            user_query=QUESTION,
            parsed_entities=entities,
            retrieved_evidence=retrieved_rows,
            condition_evidence=[row for row in retrieved_rows if row.get("experimental_conditions")],
            formula_records=[row for row in retrieved_rows if row.get("formula") or row.get("equation")],
            support_evidence=support_rows,
            counter_evidence=counters,
            condition_dependent_evidence=conditional,
            dataset_version="benchmark-validation-snapshot",
        )
        return json.dumps([output.as_dict() for output in run_skill_chain(value)], ensure_ascii=False)

    four_skill_payload = skill_payload(include_counter_and_conditions=False)
    full_four_skill_payload = skill_payload(include_counter_and_conditions=True)
    prompts = {
        "A_GENERIC_SINGLE_PROMPT": f"直接回答下列问题，不提供任何本地文献上下文。\n{QUESTION}",
        "B_ORDINARY_RAG": f"依据检索证据回答，引用Evidence ID与页码。\n问题：{QUESTION}\n证据：\n{evidence_text}",
        "C_FOUR_SKILL_SYSTEM": f"依据四个独立Skill的结构化输出回答；不得扩展原始证据。\n问题：{QUESTION}\nSkill输出：\n{four_skill_payload}",
        "D_FULL_FOUR_SKILL_CONDITIONAL_COUNTER": f"依据四个独立Skill、条件化证据和反证检索输出完整结果；每项引用Evidence ID与页码，不得造数值边界。\n问题：{QUESTION}\nSkill输出：\n{full_four_skill_payload}\n完整系统核对：\n{compact_system}",
    }
    client = DeepSeekClient(settings)
    valid_evidence = {row["evidence_id"] for row in workflow["evidence_matrix"] if row.get("evidence_id")}
    page_by = {row["evidence_id"]: int(row["page_number"]) for row in workflow["evidence_matrix"] if row.get("evidence_id")}
    existing = {}
    output_json = BASE_DIR / "outputs/research_workflow_benchmark.json"
    if os.environ.get("BENCHMARK_RETRY_FAILED") == "1" and output_json.exists():
        existing = {row["mode"]: row for row in json.loads(output_json.read_text(encoding="utf-8")).get("runs", [])}
    runs = []
    for mode, prompt in prompts.items():
        if mode in existing and existing[mode].get("metrics", {}).get("status") == "COMPLETED":
            runs.append(existing[mode]); continue
        answer, latency, usage, error = call(client, prompt)
        metrics = score(mode, answer, valid_evidence, page_by, validation["relevant_paper_count"], latency, usage, error)
        runs.append({"mode": mode, "model": settings.model, "max_tokens": MAX_TOKENS, "question": QUESTION, "answer": answer, "metrics": metrics})
    report = {
        "question": QUESTION, "model": settings.model, "same_max_tokens": MAX_TOKENS,
        "evaluation_method": "deterministic provenance/field checks plus independent blinded expert form; no self-LLM judging",
        "runs": runs,
    }
    outputs = BASE_DIR / "outputs"
    (outputs / "research_workflow_benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    flat = [run["metrics"] for run in runs]
    with (outputs / "research_workflow_benchmark.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    lines = ["# Four-arm research workflow benchmark", "", f"- Model: {settings.model}", f"- Same output limit: {MAX_TOKENS}", "", "| Mode | Status | Citation authenticity | Page accuracy | Conditions | Counter | Falsifiable | Latency s | Tokens |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in flat:
        lines.append(f"| {row['mode']} | {row['status']} | {row['citation_authenticity']:.2f} | {row['page_number_accuracy']:.2f} | {row['experimental_condition_completeness']:.2f} | {row['counter_evidence_coverage']:.2f} | {row['hypothesis_falsifiability']:.2f} | {row['latency_seconds']:.2f} | {row['total_tokens']} |")
    lines.extend(["", "Automatic metrics are deterministic checks. The workbook supplies the required independent anonymous expert evaluation."])
    (outputs / "research_workflow_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rating = {"question": QUESTION, "model": settings.model, "modes": [run["mode"] for run in runs], "criteria": [key for key in flat[0] if key not in {"mode", "status", "latency_seconds", "prompt_tokens", "completion_tokens", "total_tokens", "error"}]}
    (outputs / "benchmark_rating_rows.json").write_text(json.dumps(rating, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"statuses": {row['mode']: row['status'] for row in flat}, "latencies": {row['mode']: row['latency_seconds'] for row in flat}, "tokens": {row['mode']: row['total_tokens'] for row in flat}}, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
