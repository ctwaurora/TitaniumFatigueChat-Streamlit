"""Run real DeepSeek four-Skill acceptance for sparse Q04 and rich Q08."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.smart_search import clear_smart_search_cache, run_smart_search


OUT = ROOT / "outputs/paper_readiness_finalization"
FLAGSHIPS = (
    (
        "Q04",
        "EVIDENCE_SPARSE",
        "L-PBF Ti-6Al-4V中，缺陷尺寸和缺陷距表面距离如何共同影响疲劳裂纹起裂位置与疲劳寿命？",
    ),
    (
        "Q08",
        "EVIDENCE_RICH",
        "Ti-6Al-4V从HCF到VHCF时为何可能从表面起裂转向内部起裂？",
    ),
)
MODULES = (
    ("scientific_analysis", "research_analysis"),
    ("research_gap", "research_gap"),
    ("hypothesis_generation", "hypothesis_generation"),
    ("experiment_design", "experiment_design"),
)


def _manifest_safe(path_text: str) -> bool:
    if not path_text:
        return False
    payload = json.loads(Path(path_text).read_text(encoding="utf-8"))
    calls = payload.get("calls") or []
    return bool(calls) and all(
        row.get("policy") == "MINIMAL_OUTBOUND_EVIDENCE"
        and row.get("contains_full_pdf") is False
        and row.get("contains_full_page") is False
        and row.get("contains_local_path") is False
        and row.get("contains_api_key") is False
        for row in calls
    )


def _state_ok(question_id: str, skill: str, state: str) -> bool:
    sparse = {
        "scientific_analysis": {"DIRECT_EVIDENCE_SYNTHESIS", "CONDITIONAL_SYNTHESIS"},
        "research_gap": {"CANDIDATE_EVIDENCE_GAP", "CONDITION_COVERAGE_GAP"},
        "hypothesis_generation": {"EVIDENCE_ANCHORED_HYPOTHESIS", "PROVISIONAL_TESTABLE_HYPOTHESIS"},
        "experiment_design": {"PROVISIONAL_FALSIFICATION_DESIGN"},
    }
    rich = {
        "scientific_analysis": {"DIRECT_EVIDENCE_SYNTHESIS", "CONDITIONAL_SYNTHESIS"},
        "research_gap": {
            "TOPIC_SUBSTANTIALLY_RESOLVED", "INSUFFICIENT_FOR_GAP_ASSESSMENT",
            "CANDIDATE_EVIDENCE_GAP", "CONDITION_COVERAGE_GAP",
        },
        "hypothesis_generation": {"EVIDENCE_ANCHORED_HYPOTHESIS", "PROVISIONAL_TESTABLE_HYPOTHESIS"},
        "experiment_design": {
            "EVIDENCE_SUPPORTED_DESIGN", "PROVISIONAL_FALSIFICATION_DESIGN",
            "MINIMAL_VALIDATION_DESIGN",
        },
    }
    return state in (sparse if question_id == "Q04" else rich)[skill]


def _metrics_ok(module: str, evaluation: dict[str, Any]) -> bool:
    gate = evaluation.get("gate") or {}
    if "passed" in gate:
        return bool(gate["passed"])
    metrics = evaluation.get("metrics") or {}
    if module == "research_analysis":
        return (
            float(metrics.get("claim_evidence_alignment", 0)) >= 0.9
            and float(metrics.get("condition_match", 0)) >= 0.75
            and float(metrics.get("unsupported_factual_claim_rate", 1)) <= 0.1
        )
    if module == "research_gap":
        return (
            float(metrics.get("evidence_coverage", 0)) >= 0.8
            and float(metrics.get("gap_validity", 0)) >= 0.5
            and float(metrics.get("false_gap_risk", 1)) <= 0.5
        )
    if module == "hypothesis_generation":
        return all(float(metrics.get(key, 0)) >= 0.75 for key in (
            "premise_grounding", "evidence_consistency", "falsifiability", "novelty"
        ))
    if module == "experiment_design":
        return (
            all(float(metrics.get(key, 0)) >= 0.75 for key in (
                "evidence_grounded_methods_parameters", "feasibility",
                "confounder_control", "falsification_criteria",
            ))
            and float(metrics.get("unsupported_parameter_rate", 1)) <= 0.1
        )
    return False


def _load_json(path_text: str) -> dict[str, Any]:
    if not path_text:
        return {}
    try:
        return json.loads(Path(path_text).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _failure_classification(
    *, state: str, state_accepted: bool, diagnostics: dict[str, Any], evaluation: dict[str, Any]
) -> list[str]:
    """Classify failures without collapsing every rejection into evidence scarcity."""
    categories: list[str] = []
    quality = diagnostics.get("specificity_gate") or {}
    scientific = [str(item) for item in quality.get("scientific_failures") or []]
    format_failures = [str(item) for item in quality.get("format_failures") or []]
    metric_failures = [str(item) for item in (evaluation.get("gate") or {}).get("failures") or []]
    if any("unsupported_numeric" in item or "fabricated" in item for item in scientific + metric_failures):
        categories.append("A_MODEL_OUTPUT_SCIENTIFIC_FAILURE")
    if any("condition" in item or "evidence_role_mismatch" in item for item in scientific):
        categories.append("B_RETRIEVAL_CONDITION_FAILURE")
    if any("claim_" in item and "unsupported_numeric" not in item for item in scientific):
        categories.append("C_CLAIM_CLASSIFICATION_FAILURE")
    if metric_failures or (not state_accepted and state not in {
        "OUTPUT_INVALID", "NO_JUSTIFIED_HYPOTHESIS", "DESIGN_NOT_JUSTIFIED",
        "INSUFFICIENT_FOR_CONCLUSION", "INSUFFICIENT_FOR_GAP_ASSESSMENT",
    }):
        categories.append("D_GATE_LOGIC_MISMATCH")
    if (not state_accepted or state == "OUTPUT_INVALID") and any(
        token in item
        for item in format_failures + scientific
        for token in ("query_entity_missing", "measurable_", "unparseable", "missing_section")
    ):
        categories.append("E_FORMAT/PARSER_FAILURE")
    if state in {
        "INSUFFICIENT_FOR_CONCLUSION", "INSUFFICIENT_FOR_GAP_ASSESSMENT",
        "NO_JUSTIFIED_HYPOTHESIS", "DESIGN_NOT_JUSTIFIED",
    }:
        categories.append("F_TRUE_EVIDENCE_INSUFFICIENCY")
    if state == "OUTPUT_INVALID" and not categories:
        categories.append("A_MODEL_OUTPUT_SCIENTIFIC_FAILURE")
    return list(dict.fromkeys(categories))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="Local preflight only")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    for question_id, flagship_type, question in FLAGSHIPS:
        for skill, module in MODULES:
            clear_smart_search_cache()
            result = run_smart_search(
                question,
                base_dir=ROOT,
                use_llm=not args.no_llm,
                top_k=12,
                module=module,
            )
            diagnostics = result.get("diagnostics") or {}
            state = str(diagnostics.get("generation_status") or "")
            outbound = diagnostics.get("outbound_evidence") or {}
            manifest_path = str(outbound.get("manifest_path") or "")
            real = not args.no_llm
            evaluation = diagnostics.get("skill_scientific_evaluation") or {}
            snapshot_ref = diagnostics.get("run_snapshot") or {}
            snapshot = _load_json(str(snapshot_ref.get("snapshot_path") or ""))
            outbound_manifest = _load_json(manifest_path)
            quality = diagnostics.get("specificity_gate") or {}
            claim_audit = (
                ((diagnostics.get("claim_guard") or {}).get("after") or {})
                or quality.get("claim_verification")
                or {}
            )
            state_accepted = _state_ok(question_id, skill, state)
            row = {
                "question_id": question_id,
                "flagship_type": flagship_type,
                "question": question,
                "skill": skill,
                "module": module,
                "state": state,
                "state_accepted": state_accepted,
                "completion_class": diagnostics.get("completion_class"),
                "llm_executed": bool(diagnostics.get("llm_executed")),
                "llm_call_count": diagnostics.get("llm_call_count"),
                "model_error_category": diagnostics.get("model_error_category"),
                "outbound_evidence": outbound,
                "outbound_manifest_safe": _manifest_safe(manifest_path) if real else "NOT_APPLICABLE_LOCAL_PREFLIGHT",
                "skill_scientific_evaluation": evaluation,
                "skill_metrics_accepted": _metrics_ok(module, evaluation),
                "run_id": snapshot.get("run_id") or snapshot_ref.get("run_id"),
                "dataset_hash": snapshot.get("dataset_contract_sha256"),
                "source_commit": snapshot.get("git_commit"),
                "prompt_version": snapshot.get("prompt_version"),
                "prompt_hash": snapshot.get("prompt_hash"),
                "prompt_template_hash": snapshot.get("prompt_template_hash"),
                "retrieval_config_hash": snapshot.get("retrieval_config_hash"),
                "experiment_config_hash": snapshot.get("experiment_config_hash"),
                "gate_config_hash": snapshot.get("gate_config_hash"),
                "model_config": snapshot.get("model_config") or {},
                "retrieved_evidence_ids": snapshot.get("evidence_ids") or [],
                "outbound_evidence_manifest": outbound_manifest,
                "raw_model_output": snapshot.get("raw_model_output") or "",
                "all_model_outputs": diagnostics.get("model_outputs") or [],
                "final_output_source": diagnostics.get("final_output_source"),
                "parsed_claims": claim_audit.get("claims") or [],
                "claim_types": [
                    item.get("claim_category") for item in claim_audit.get("claims") or []
                ],
                "quality_gate": quality,
                "run_snapshot": snapshot_ref,
                "final_output": result.get("answer") or "",
            }
            row["failure_classification"] = _failure_classification(
                state=state,
                state_accepted=state_accepted,
                diagnostics=diagnostics,
                evaluation=evaluation,
            )
            runs.append(row)
            print(json.dumps({
                "question_id": row["question_id"],
                "skill": row["skill"],
                "state": row["state"],
                "state_accepted": row["state_accepted"],
                "skill_metrics_accepted": row["skill_metrics_accepted"],
                "llm_call_count": row["llm_call_count"],
                "failure_classification": row["failure_classification"],
                "run_id": row["run_id"],
            }, ensure_ascii=False), flush=True)

    real = not args.no_llm
    passed = all(
        row["state_accepted"]
        and row["skill_metrics_accepted"]
        and row["completion_class"] == "VALID_SCIENTIFIC_OUTPUT"
        and (row["llm_executed"] and row["outbound_manifest_safe"] if real else True)
        for row in runs
    )
    q04_states = {row["skill"]: row["state"] for row in runs if row["question_id"] == "Q04"}
    q04_chain = [
        q04_states.get("research_gap"),
        q04_states.get("hypothesis_generation"),
        q04_states.get("experiment_design"),
    ]
    payload = {
        "schema_version": "dual-flagship-deepseek-acceptance-1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "validation_scope": "REAL_DEEPSEEK" if real else "LOCAL_PREFLIGHT",
        "passed": passed,
        "q04_required_chain": [
            "CANDIDATE_EVIDENCE_GAP",
            "EVIDENCE_ANCHORED_HYPOTHESIS",
            "PROVISIONAL_FALSIFICATION_DESIGN",
        ],
        "q04_actual_chain": q04_chain,
        "runs": runs,
    }
    suffix = "real" if real else "preflight"
    (OUT / f"18_dual_flagship_{suffix}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        f"# Dual flagship {'real DeepSeek acceptance' if real else 'local preflight'}",
        "",
        f"Overall: **{'PASS' if passed else 'FAIL'}**",
        "",
        "| Flagship | Skill | State | LLM | Outbound manifest | Skill metrics |",
        "|---|---|---|---:|---|---|",
        *[
            f"| {row['question_id']} ({row['flagship_type']}) | {row['skill']} | `{row['state']}` | "
            f"{row['llm_executed']} | {row['outbound_manifest_safe']} | "
            f"`{json.dumps((row['skill_scientific_evaluation'] or {}).get('metrics') or {}, ensure_ascii=False)}` |"
            for row in runs
        ],
    ]
    (OUT / f"18_dual_flagship_{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
