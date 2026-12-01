"""Generate the Q04 evidence-weight and stability audit artifacts."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evidence_weighting import load_weight_config, supplement_priority
from src.stage1_store import BASE_DIR
from src.unified_rag import answer_research_question

QUESTION = "L-PBF Ti-6Al-4V中，缺陷尺寸和缺陷距表面距离如何共同影响疲劳裂纹起裂位置与疲劳寿命？"
OUT = BASE_DIR / "outputs" / "evidence_weight_audit"


def _rank(rows, field):
    return sorted(rows, key=lambda row: (float(row.get(field) or 0), str(row.get("doc_id") or "")), reverse=True)[:20]


def _jaccard(left, right):
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if a or b else 1.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [answer_research_question(QUESTION, top_k=20, base_dir=BASE_DIR) for _ in range(10)]
    first = runs[0]
    pool = first["retrieved_evidence_pool"]
    selected_ids = {row.get("doc_id") for row in first.get("selected_evidence_bundle", [])}
    before = _rank(pool, "legacy_rerank_score")
    after = _rank(pool, "final_evidence_score")
    fields = ["phase", "rank", "document", "evidence_id", "semantic_score", "condition_score",
              "directness", "study_quality", "role", "final_score", "selected", "reason"]
    with (OUT / "before_after_ranking.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for phase, rows in (("before", before), ("after", after)):
            for rank, row in enumerate(rows, 1):
                selected = row.get("doc_id") in selected_ids
                reason = "selected by role budget and diversity" if selected else "not selected: lower weighted score, role cap, or diversity limit"
                writer.writerow({"phase": phase, "rank": rank, "document": row.get("title") or row.get("paper_id"),
                    "evidence_id": row.get("doc_id"), "semantic_score": row.get("semantic_score"),
                    "condition_score": row.get("condition_match_score"), "directness": row.get("directness"),
                    "study_quality": row.get("study_quality_score"), "role": row.get("verified_evidence_role"),
                    "final_score": row.get("final_evidence_score"), "selected": "selected" if selected else "not selected", "reason": reason})
    shutil.copyfile(BASE_DIR / "config" / "evidence_weight_config.json", OUT / "weight_config.json")
    before_docs = [row.get("paper_id") for row in before[:10]]
    after_docs = [row.get("paper_id") for row in after[:10]]
    direct_before = sum(row.get("verified_evidence_role") == "DIRECT_SUPPORT" for row in before[:10])
    direct_after = sum(row.get("verified_evidence_role") == "DIRECT_SUPPORT" for row in after[:10])
    review_before = sum(row.get("verified_evidence_role") == "REVIEW_BACKGROUND" for row in before[:10])
    review_after = sum(row.get("verified_evidence_role") == "REVIEW_BACKGROUND" for row in after[:10])
    (OUT / "q04_evidence_comparison.md").write_text(
        "# Q04 Evidence Comparison\n\n" +
        f"Question: {QUESTION}\n\n" +
        f"- Direct-support evidence in Top-10: {direct_before} -> {direct_after}\n" +
        f"- Review-background evidence in Top-10: {review_before} -> {review_after}\n" +
        f"- Top-10 document Jaccard before/after: {_jaccard(before_docs, after_docs):.3f}\n" +
        f"- Selected bundle size: {len(selected_ids)}; unique papers: {len({r.get('paper_id') for r in first.get('selected_evidence_bundle', [])})}\n" +
        "- Full rank-level diagnostics are in `before_after_ranking.csv`.\n",
        encoding="utf-8",
    )
    baseline_docs = [row.get("paper_id") for row in runs[0].get("selected_evidence_bundle", [])[:10]]
    baseline_evidence = [row.get("doc_id") for row in runs[0].get("selected_evidence_bundle", [])[:10]]
    baseline_roles = [row.get("verified_evidence_role") for row in runs[0].get("selected_evidence_bundle", [])[:10]]
    doc_scores=[]; evidence_scores=[]; role_scores=[]; claim_scores=[]
    for run in runs[1:]:
        bundle = run.get("selected_evidence_bundle", [])[:10]
        doc_scores.append(_jaccard(baseline_docs, [r.get("paper_id") for r in bundle]))
        evidence_scores.append(_jaccard(baseline_evidence, [r.get("doc_id") for r in bundle]))
        roles = [r.get("verified_evidence_role") for r in bundle]
        role_scores.append(_jaccard(baseline_roles, roles))
        claim_scores.append(float(Counter(baseline_roles) == Counter(roles)))
    (OUT / "retrieval_stability_report.md").write_text(
        "# Retrieval Stability Report\n\n" +
        f"Ten deterministic runs completed.\n\n- Mean Top-10 document Jaccard: {sum(doc_scores)/len(doc_scores):.3f}\n" +
        f"- Mean Top-10 Evidence Jaccard: {sum(evidence_scores)/len(evidence_scores):.3f}\n" +
        f"- Core Claim consistency proxy: {sum(claim_scores)/len(claim_scores):.3f}\n" +
        f"- Evidence-role consistency: {sum(role_scores)/len(role_scores):.3f}\n",
        encoding="utf-8",
    )
    role_counts = Counter(row.get("verified_evidence_role") for row in pool)
    gaps = [
        {"gap": "fully matched primary studies", "gap_importance": 1.0, "expected_evidence_value": 1.0,
         "current_scarcity": 1/(1+role_counts["DIRECT_SUPPORT"]), "question_coverage": 1.0, "direct_match": True},
        {"gap": "counter and conditional boundaries", "gap_importance": .8, "expected_evidence_value": .85,
         "current_scarcity": 1/(1+role_counts["DIRECT_COUNTER"]+role_counts["CONDITION_DEPENDENT"]),
         "question_coverage": .9, "conditional_or_counter": True},
        {"gap": "alternative mechanisms", "gap_importance": .65, "expected_evidence_value": .7,
         "current_scarcity": 1/(1+role_counts["ALTERNATIVE_MECHANISM"]), "question_coverage": .7,
         "conditional_or_counter": True},
        {"gap": "review background", "gap_importance": .3, "expected_evidence_value": .35,
         "current_scarcity": 1/(1+role_counts["REVIEW_BACKGROUND"]), "question_coverage": .5,
         "adjacent_or_review": True},
    ]
    priorities = supplement_priority(gaps)
    lines = ["# Supplement Priority Report", "", "Priority is GapImportance x ExpectedEvidenceValue x CurrentScarcity x QuestionCoverage.", "", "| Level | Gap | Score |", "|---|---|---:|"]
    lines.extend(f"| {row['priority_level']} | {row['gap']} | {row['supplement_priority']:.6f} |" for row in priorities)
    lines.extend(["", "Low-quality items are not added to balance counts."])
    (OUT / "supplement_priority_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "runs": len(runs), "selected": len(selected_ids)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
