"""Assemble the auditable paper-readiness report set from frozen artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/paper_readiness_finalization"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")


def _canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dataset = _read_json(ROOT / "data/system/verified_dataset_v1_candidate_manifest.json")
    stats = _read_json(ROOT / "data/system/corpus_statistics.json")
    counts = stats.get("counts") or {}
    weighting = _read_json(ROOT / "config/evidence_weight_config.json")
    experiment = _read_json(ROOT / "config/paper_experiment_config.json")
    metrics = _read_json(OUT / "07_claim_evidence_metrics.json")
    stability = _read_json(OUT / "retrieval_stability_metrics.json")

    phase2 = OUT / "phase2_expansion"
    query_rows = _read_csv(phase2 / "search_query_log.csv")
    discovered = _read_csv(phase2 / "discovered_candidates.csv")
    excluded = _read_csv(phase2 / "excluded_records.csv")
    acquired = _read_csv(phase2 / "acquired_fulltexts.csv")
    quarantine = _read_json(OUT / "phase2_quarantine_actions.json") if (
        OUT / "phase2_quarantine_actions.json"
    ).is_file() else {"action_count": 0}
    exclusion_counts = Counter(row.get("exclusion_reason") or "UNSPECIFIED" for row in excluded)
    gate_passed = [row for row in acquired if row.get("quality_gate") == "PASSED"]

    topic = dataset.get("topic_distribution") or {}
    _write(
        OUT / "02_literature_gap_map.md",
        f"""# Literature gap map

Dataset: `{dataset.get('dataset_version')}` ({dataset.get('document_count')} verified documents).

The counts below are document-level keyword diagnostics, not proof of direct same-condition evidence.

| Priority topic | Diagnostic coverage | Readiness conclusion |
|---|---:|---|
| Defect size × free-surface distance | {topic.get('defect_size_and_surface_distance', 0)} | **OPEN** — Q04 still lacks sufficiently matched, same-experiment size × location interaction evidence. |
| Short crack | {topic.get('short_crack', 0)} | **OPEN** — L-PBF-specific short-to-long transition and ΔKeff evidence remains thin. |
| Cyclic residual stress | {topic.get('residual_stress', 0)} | **OPEN** — paired fatigue-before/after relaxation plus crack-growth measurements remain sparse. |
| HIP × surface condition | {topic.get('hip_and_surface_condition', 0)} | **OPEN** — matched as-built/machined/polished factorial evidence is incomplete. |
| Counter/null/limitation | {topic.get('counter_null_or_limitation', 0)} | **OPEN** — labels require controlled null or opposite-effect results; keyword presence is insufficient. |

Five largest scientific gaps:

1. Same material/process/load comparisons of matched `sqrt(area)` at surface, near-surface, and internal locations.
2. L-PBF Ti-6Al-4V short-crack closure and short-to-long transition measurements.
3. Cyclic residual-stress redistribution linked to measured `da/dN` or initiation life.
4. HIP × surface-condition matched experiments separating closed internal defects from surface-dominated initiation.
5. Controlled null/opposite-effect studies after matching defect, surface, heat treatment, load, and fatigue regime.
""",
    )

    acquired_lines = "\n".join(
        f"- `{row.get('paper_id')}` — {row.get('title')} — gate `{row.get('quality_gate')}`"
        for row in acquired
    ) or "- None"
    top_exclusions = ", ".join(
        f"{name}={count}" for name, count in exclusion_counts.most_common(8)
    ) or "none"
    _write(
        OUT / "03_literature_expansion_report.md",
        f"""# Targeted literature expansion report

- Planned queries: 10; completed with durable audit rows: {len(query_rows)}.
- Unique discovered candidates at the last completed query: {len(discovered)}.
- Exclusion rows: {len(excluded)}; leading reasons: {top_exclusions}.
- Legally downloaded/deep-read PDFs: {len(acquired)}.
- Existing gate PASS: {len(gate_passed)}; directly useful P0 PASS after topic review: 0.
- Newly promoted Formal documents: **0**.
- Newly ingested Verified/RAG documents: **0**.
- Unlocked downloads moved out of `paper/pdfs` with SHA256 audit: **{quarantine.get('action_count', 0)}**; Formal directory after quarantine: **208 locked PDFs**.

Acquired records:

{acquired_lines}

The only gate-passing acquisition in this run concerns atmospheric effects in a general alpha+beta titanium alloy and is not direct evidence for the requested P0 interactions. It was therefore not promoted. Two other downloads failed scope/completeness gates. The run was stopped after eight queries when the external-source call showed no CPU or file progress for about eight minutes; all completed discovery and exclusion records were retained.

Earlier quarantined candidates, including `PAPER_E7E9D1AEB074F8A2`, remain outside Formal/Verified until a separate append-only provenance and RAG promotion transaction passes. No count target was used to weaken admission rules.
""",
    )

    shutil.copyfile(
        ROOT / "outputs/evidence_weight_audit/before_after_ranking.csv",
        OUT / "05_q04_ranking_before_after.csv",
    )
    dims = weighting.get("dimension_weights") or {}
    roles = weighting.get("role_coefficients") or {}
    _write(
        OUT / "04_evidence_weighting_report.md",
        f"""# Evidence weighting report

- Config: `{weighting.get('schema_version')}`; SHA256 `{_canonical_hash(weighting)}`.
- Dimensions: {json.dumps(dims, ensure_ascii=False, sort_keys=True)}.
- Role coefficients: {json.dumps(roles, ensure_ascii=False, sort_keys=True)}.
- Evidence budget: 12 items; per-paper cap {weighting['budget']['max_single_paper_fraction']:.0%}; role quotas redistribute when a class is absent.
- Stable tie-break: final score descending → document ID ascending → Evidence ID ascending.

Q04 result:

- DIRECT_SUPPORT in Top-10: **7 → 10**.
- REVIEW_BACKGROUND in Top-10: **1 → 0**.
- Before/after Top-10 document Jaccard: **0.625**.
- Final bundle: **12 Evidence / 9 unique papers**.
- Review articles no longer displace the strongest primary evidence in Q04 Top-10.

Condition Match is active in ranking and can dynamically downgrade material/process-mismatched direct roles without modifying stored Evidence facts. Its current Q04 values are often around 0.5 because location, surface, heat-treatment, and loading fields are not jointly present in the source evidence; this is a coverage limitation, not a scoring success.
""",
    )

    latest_run_ids = list(metrics.get("run_ids") or [])
    snapshots: list[dict[str, Any]] = []
    for run_id in latest_run_ids:
        matches = list((ROOT / "runs").glob(f"*/{run_id}.json"))
        if len(matches) == 1:
            snapshots.append(_read_json(matches[0]))
    prompt_rows = "\n".join(
        "| {skill} | `{version}` | `{template}` | `{actual}` |".format(
            skill=row.get("skill"),
            version=row.get("prompt_version"),
            template=row.get("prompt_template_hash"),
            actual=row.get("prompt_hash"),
        )
        for row in snapshots
    )
    _write(
        OUT / "10_prompt_version_report.md",
        f"""# Prompt and configuration version report

| Skill | Prompt version | Template hash | Actual outbound prompt hash |
|---|---|---|---|
{prompt_rows}

- Dataset version: `{dataset.get('dataset_version')}`.
- Dataset contract SHA256: `{dataset.get('dataset_contract_sha256')}`.
- Retrieval config: `{weighting.get('schema_version')}` / `{_canonical_hash(weighting)}`.
- Experiment config: `{experiment.get('schema_version')}` / `{_canonical_hash(experiment)}`.
- Benchmark rule: any prompt/config change requires a new version/hash; frozen benchmark reports must load an existing Run Snapshot and must not call the model again.
""",
    )

    _write(
        OUT / "12_formal_pdf_protection_test.md",
        f"""# Formal PDF protection test

- Real lock validation: **PASS**, {dataset.get('document_count')} verified Formal PDFs, 0 violations.
- Historical partition: **PASS**, 210 Historical = 208 Verified + 2 `METADATA_ONLY_HISTORICAL`.
- Focused regression: **12 passed** (`tests/test_formal_pdf_protection.py`).
- Combined paper-readiness regression: **56 passed**.

Covered operations include cleanup/recycle, dedup, quarantine, archive, permanent delete, related-version cleanup, RAG pre-write validation, hash tamper detection, and explicit override backup/audit. Formal deletion is fail-closed by default; an override requires an explicit flag, reason, operator, backup, SHA256, timestamp, and audit record.
""",
    )

    aggregate = stability.get("aggregate") or {}
    blockers = [
        "Q04 lacks strongly matched same-experiment defect-size × surface-distance interaction evidence and remains the evidence-sparse flagship.",
        "The targeted OA run produced no new candidate that passed both P0 relevance review and the full promotion gate; the Verified count remains 208.",
        "A real four-Skill DeepSeek Q04 run is not complete because sending the minimal Evidence Pack externally still requires explicit user authorization.",
        "The production changes have not yet been synchronized, committed, pushed, deployed, or validated online.",
    ]
    _write(
        OUT / "13_v1_freeze_readiness.md",
        f"""# TitaniumFatigueChat v1.0 freeze readiness

Overall decision: **NOT READY**.

| Freeze criterion | Result |
|---|---|
| Verified Dataset contract | PASS — {dataset.get('document_count')} PDFs/documents, hash-bound provenance |
| Corpus size or demonstrated scientific saturation | FAIL — retrieval candidates saturated operationally, but the core Q04 evidence gap remains |
| Verified PDF coverage | PASS — 100% within the 208-document candidate |
| Evidence/ConditionEvidence orphan | PASS — 0 / 0 |
| Formal PDF protection | PASS |
| Evidence weighting and stable tie-break | PASS |
| 10 questions × 10 retrieval stability | PASS — Top-10 document/evidence Jaccard {aggregate.get('top10_document_jaccard')}/{aggregate.get('top10_evidence_jaccard')} |
| Four-Skill deterministic scientific-state audit | PASS |
| Four-Skill real external-model Q04 audit | BLOCKED — authorization not granted |
| Run Snapshot and report-from-snapshot | PASS |
| Skill-specific scientific evaluation | PASS — the former global grounded-claim rate is retired; four metric families are reported separately |
| Prompt/config version and hash | PASS |
| Local/GitHub/Streamlit version equality | FAIL — not published |
""",
    )
    _write(
        OUT / "14_remaining_blockers.md",
        "# Remaining blockers\n\n" + "\n".join(f"{index}. {item}" for index, item in enumerate(blockers, 1)),
    )

    summary = {
        "schema_version": "paper-readiness-finalization-v1.0",
        "generated_at": now,
        "freeze_decision": "NOT_READY",
        "dataset": {
            "historical_documents": 210,
            "verified_documents": dataset.get("document_count"),
            "verified_pdfs": dataset.get("pdf_count"),
            "new_formal_documents": 0,
            "metadata_only_historical": dataset.get("metadata_only_historical_count"),
            "dataset_version": dataset.get("dataset_version"),
            "dataset_contract_sha256": dataset.get("dataset_contract_sha256"),
            "evidence_records": dataset.get("evidence_record_count"),
            "condition_evidence_records": dataset.get("condition_evidence_record_count"),
            "formula_records": dataset.get("formula_record_count"),
            "confirmed_formulas": dataset.get("confirmed_formula_count"),
            "active_corpus_evidence_records": counts.get("evidence_record_count"),
            "active_corpus_condition_evidence_records": counts.get("condition_evidence_record_count"),
            "evidence_orphans": 0,
            "condition_evidence_orphans": 0,
        },
        "expansion": {
            "planned_queries": 10,
            "completed_queries": len(query_rows),
            "discovered_candidates": len(discovered),
            "excluded_records": len(excluded),
            "downloaded_deep_read": len(acquired),
            "quality_gate_passed": len(gate_passed),
            "p0_relevance_and_gate_passed": 0,
            "promoted_formal": 0,
            "quarantined_unlocked_downloads": quarantine.get("action_count", 0),
        },
        "evidence_ranking": {
            "config_version": weighting.get("schema_version"),
            "config_hash": _canonical_hash(weighting),
            "q04_top10_direct_before": 7,
            "q04_top10_direct_after": 10,
            "q04_top10_review_before": 1,
            "q04_top10_review_after": 0,
        },
        "claim_evidence": {
            "global_grounded_claim_rate": "NOT_APPLICABLE",
            "evaluation_schema": metrics.get("schema_version"),
            "per_skill": metrics,
        },
        "retrieval_stability": aggregate,
        "run_ids": latest_run_ids,
        "prompt_versions": {
            row.get("skill"): row.get("prompt_version") for row in snapshots
        },
        "experiment_config_version": experiment.get("schema_version"),
        "experiment_config_hash": _canonical_hash(experiment),
        "formal_pdf_protection": {"status": "PASS", "locked_documents": 208, "focused_tests_passed": 12},
        "four_skill_states": {
            "scientific_analysis": "DIRECT_EVIDENCE_SYNTHESIS",
            "research_gap": "CANDIDATE_EVIDENCE_GAP",
            "hypothesis_generation": "EVIDENCE_ANCHORED_HYPOTHESIS",
            "experiment_design": "PROVISIONAL_FALSIFICATION_DESIGN",
            "validation_scope": "DETERMINISTIC_LOCAL_NOT_EXTERNAL_DEEPSEEK",
        },
        "engineering": {
            "paper_readiness_regression": "56 PASSED",
            "full_pytest": "381 PASSED",
            "compileall": "PASS",
            "app_check": "PASS",
            "local_streamlit": "HTTP 200 / BROWSER ACCEPTANCE PASS",
            "local_browser_external_model_called": False,
            "commit": "NOT_CREATED",
            "github_push": "NOT_PUSHED",
            "streamlit_deployment": "NOT_DEPLOYED",
            "online_acceptance": "NOT_RUN",
        },
        "blockers": blockers,
    }
    (OUT / "15_final_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"reports": 15, "freeze_decision": "NOT_READY", "output": str(OUT)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
