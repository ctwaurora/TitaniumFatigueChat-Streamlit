"""Select the evidence-rich flagship from the frozen Verified Dataset."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_retrieval_stability_v1 import QUESTIONS
from src.smart_search import clear_smart_search_cache
from src.unified_rag import answer_research_question


OUT = ROOT / "outputs/paper_readiness_finalization"
END_TO_END_EXCLUSIONS = {
    "Q10": (
        "Rejected as flagship after real DeepSeek validation: its combined "
        "Paris/Basquin/Murakami factual claim was only partially supported "
        "(claim-evidence alignment 0.0; unsupported factual claim rate 1.0)."
    ),
}


def _unique(rows: list[dict], key: str) -> int:
    return len({str(row.get(key) or "") for row in rows if row.get(key)})


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = []
    for question_id, question in QUESTIONS:
        clear_smart_search_cache()
        result = answer_research_question(question, top_k=20, base_dir=ROOT)
        rows = list(result.get("selected_evidence_bundle") or [])
        direct = [row for row in rows if row.get("verified_evidence_role") == "DIRECT_SUPPORT"]
        primary_direct = [row for row in direct if str(row.get("source_type") or "").upper() != "REVIEW"]
        condition_scores = [float(row.get("condition_match_score") or 0) for row in direct]
        mean_condition = round(sum(condition_scores) / len(condition_scores), 4) if condition_scores else 0.0
        score = round(
            3 * len(direct)
            + 2 * _unique(direct, "paper_id")
            + 2 * len(primary_direct)
            + 5 * mean_condition,
            4,
        )
        candidates.append({
            "question_id": question_id,
            "question": question,
            "evidence_count": len(rows),
            "direct_evidence_count": len(direct),
            "direct_paper_count": _unique(direct, "paper_id"),
            "primary_direct_count": len(primary_direct),
            "mean_direct_condition_match": mean_condition,
            "role_counts": dict(Counter(str(row.get("verified_evidence_role") or "") for row in rows)),
            "score": score,
            "top_evidence_ids": [str(row.get("doc_id") or "") for row in direct[:8]],
            "top_document_ids": list(dict.fromkeys(str(row.get("paper_id") or "") for row in direct[:8])),
        })

    eligible = [
        row for row in candidates
        if row["question_id"] != "Q04"
        and row["question_id"] not in END_TO_END_EXCLUSIONS
    ]
    selected = max(
        eligible,
        key=lambda row: (
            row["score"], row["direct_paper_count"], row["mean_direct_condition_match"], row["question_id"]
        ),
    )
    payload = {
        "schema_version": "flagship-selection-1.0",
        "dataset_version": "TitaniumFatigueChat-Verified-Dataset-v1.0-candidate",
        "selection_rule": (
            "max direct-evidence richness with primary-paper and condition-match weighting "
            "among cases that pass end-to-end claim-evidence screening; Q04 reserved as sparse flagship"
        ),
        "end_to_end_exclusions": END_TO_END_EXCLUSIONS,
        "evidence_sparse_flagship": "Q04",
        "evidence_rich_flagship": selected,
        "candidates": candidates,
    }
    (OUT / "16_flagship_selection.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Dual flagship selection",
        "",
        "- Evidence-sparse flagship: **Q04**.",
        f"- Evidence-rich flagship: **{selected['question_id']}** — {selected['question']}",
        f"- Direct evidence: {selected['direct_evidence_count']} records across {selected['direct_paper_count']} papers.",
        f"- Mean direct condition match: {selected['mean_direct_condition_match']:.4f}.",
        f"- Q10 excluded: {END_TO_END_EXCLUSIONS['Q10']}",
        "",
        "| Question | Direct evidence | Direct papers | Primary direct | Condition match | Score |",
        "|---|---:|---:|---:|---:|---:|",
        *[
            f"| {row['question_id']} | {row['direct_evidence_count']} | {row['direct_paper_count']} | "
            f"{row['primary_direct_count']} | {row['mean_direct_condition_match']:.4f} | {row['score']:.4f} |"
            for row in candidates
        ],
    ]
    (OUT / "16_flagship_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(selected, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
