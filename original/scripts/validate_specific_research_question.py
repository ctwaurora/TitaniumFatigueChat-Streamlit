from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path: sys.path.insert(0, str(BASE_DIR))

from src.research_reasoning import run_selected_research_workflow
from src.unified_rag import retrieve_research_evidence


QUESTION = "在L-PBF Ti-6Al-4V中，表面粗糙度与近表面孔隙在不同缺陷尺寸、缺陷距表面距离、应力比、疲劳区间及后处理条件下，何时发生裂纹起裂主导机制转换？"


def reference_line(row):
    return f"- {row.get('title')} — `{row.get('evidence_id')}`，p.{row.get('page_number')}，{row.get('section')}：{row.get('original_text')}"


def main() -> int:
    rag_ids = json.loads((BASE_DIR / "data/rag/manifest.json").read_text(encoding="utf-8"))["paper_ids"]
    retrieval = retrieve_research_evidence(QUESTION, top_k=100, base_dir=BASE_DIR)
    relevant_ids = []
    for row in retrieval["results"]:
        paper_id = row.get("paper_id")
        if paper_id and paper_id not in relevant_ids: relevant_ids.append(paper_id)
    demo_ids = relevant_ids[:5]
    demo = run_selected_research_workflow(demo_ids, question=QUESTION, base_dir=BASE_DIR)
    workflow = run_selected_research_workflow(relevant_ids, question=QUESTION, base_dir=BASE_DIR)
    report = {
        "question": QUESTION,
        "initial_formal_library_claimed_by_user": 177,
        "metadata_gated_formal_rag_count": len(rag_ids),
        "relevant_paper_ids": relevant_ids,
        "relevant_paper_count": len(relevant_ids),
        "five_paper_ui_demonstration": {
            "selected_paper_ids": demo_ids,
            "status": demo["status"],
            "evidence_count": len(demo["evidence_matrix"]),
            "research_gaps": demo["research_gaps"],
            "hypotheses": demo["hypotheses"],
            "experiment_designs": demo["experiment_designs"],
            "reverse_evidence_retrieval": demo["reverse_evidence_retrieval"],
        },
        "system_validation": workflow,
        "output_index": {
            "relevant_literature": "system_validation.evidence_matrix.title",
            "condition_evidence_matrix": "system_validation.condition_matrix",
            "support_counter_condition": "system_validation.supporting_evidence / reverse_evidence_retrieval / condition_dependent_evidence",
            "formula_and_parameters": "system_validation.formula_comparison",
            "transition_and_map": "system_validation.condition_mechanism_dominance_map",
            "gaps_hypotheses_experiments": "system_validation.research_gaps / hypotheses / experiment_designs",
        },
    }
    outputs = BASE_DIR / "outputs"
    (outputs / "specific_research_question_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Specific research-question system validation", "", f"**Question:** {QUESTION}", "",
        f"- Initial formal corpus before metadata gate: 177",
        f"- Current metadata-gated formal RAG: {len(rag_ids)}",
        f"- Retrieved relevant papers: {len(relevant_ids)}",
        f"- Five-paper multi-select demo: {len(demo_ids)}",
        f"- Dominance map type: {workflow['condition_mechanism_dominance_map']['map_type']}",
        f"- Reverse evidence retrieval completed: {workflow['reverse_evidence_retrieval']['completed']}", "",
        "## Supporting evidence", "",
        *[reference_line(row) for row in workflow["supporting_evidence"][:15]], "",
        "## Counter/reverse evidence", "",
        *[reference_line(row) for row in workflow["reverse_evidence_retrieval"]["results"][:15]], "",
        "## Research gap", "", json.dumps(workflow["research_gaps"], ensure_ascii=False, indent=2), "",
        "## Falsifiable hypothesis", "", json.dumps(workflow["hypotheses"], ensure_ascii=False, indent=2), "",
        "## Experiment design", "", json.dumps(workflow["experiment_designs"], ensure_ascii=False, indent=2),
    ]
    (outputs / "specific_research_question_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    checkpoint = {
        "status": workflow["status"], "formal_rag_count": len(rag_ids),
        "relevant_paper_count": len(relevant_ids), "demo_selected_count": len(demo_ids),
        "evidence_count": len(workflow["evidence_matrix"]),
        "counter_retrieval_completed": workflow["reverse_evidence_retrieval"]["completed"],
        "dominance_map_type": workflow["condition_mechanism_dominance_map"]["map_type"],
        "formula_count": workflow["formula_comparison"]["formula_count"],
    }
    (outputs / "checkpoint_stages9_14_research_workflow.json").write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checkpoint, ensure_ascii=False, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
