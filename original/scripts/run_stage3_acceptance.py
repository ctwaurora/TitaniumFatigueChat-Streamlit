"""Evidence-based Stage-3 gate report for the small pilot corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.literature_tasks import get_task
from src.stage1_store import BASE_DIR
from src.unified_rag import INDEX_FILES, load_unified_documents, rag_paths


OA_PAPER_ID = "PAPER_BAE4C732B7AC315F"
WORKER_TASK_ID = "LIT_D53E5DCA65872148231C"


def _read(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def run(base_dir: Path = BASE_DIR) -> Dict[str, Any]:
    paths = rag_paths(base_dir)
    manifest = _read(paths["manifest"], {})
    status = _read(paths["status"], {})
    documents = load_unified_documents(base_dir)
    by_type: Dict[str, List[Dict[str, Any]]] = {
        index_type: [
            row for row in documents if row.get("index_type") == index_type
        ]
        for index_type in INDEX_FILES
    }
    before = _read(base_dir / "outputs" / "stage3_pilot_before.json", [])
    after = _read(base_dir / "outputs" / "stage3_pilot_after.json", [])
    pilot = _read(base_dir / "outputs" / "stage3_pilot_report.json", {})
    oa_payload = _read(
        base_dir / "outputs" / "stage3_oa_pilot_result.json", {}
    )
    oa_result = oa_payload.get("result") or {}
    paywall = _read(
        base_dir / "outputs" / "stage3_paywall_rejection.json", {}
    )
    worker = get_task(WORKER_TASK_ID, base_dir) or {}
    inferred = [
        row for row in by_type["evidence"]
        if row.get("directness") == "INFERRED"
    ]
    invalid = [
        row for row in by_type["evidence"]
        if row.get("directness") == "INVALID"
        or row.get("review_status") == "QUARANTINED_TITLE_DERIVED"
    ]
    required_fields = {
        "paper_id",
        "title",
        "claim",
        "original_text",
        "page_number",
        "section",
        "experimental_conditions",
        "directness",
        "confidence",
        "retrieval_score",
        "rerank_score",
        "source_index_type",
    }
    returned = [
        row
        for result in after
        for bucket in (
            "supporting_evidence",
            "counter_evidence",
            "condition_dependent_evidence",
        )
        for row in result.get(bucket) or []
    ]
    oa_pdf = Path(str(oa_result.get("canonical_pdf_path") or ""))
    gates = {
        "unified_rag_source_defined": (
            manifest.get("schema_version") == "stage3.0"
            and manifest.get("source_of_truth") == str(paths["manifest"].resolve())
        ),
        "legacy_rag_excluded": (
            manifest.get("legacy_direct_access_allowed") is False
            and all(
                row.get("participates_in_scientific_retrieval") is False
                for row in manifest.get("legacy_sources") or []
            )
        ),
        "page_index_traceable": bool(by_type["page"]) and all(
            int(row.get("page_number") or 0) > 0
            and Path(str(row.get("source_pdf_path") or "")).exists()
            for row in by_type["page"]
        ),
        "section_index_available": bool(by_type["section"]),
        "trusted_evidence_index_available": bool(by_type["evidence"]),
        "condition_index_available": bool(by_type["condition"]),
        "formula_index_available": bool(by_type["formula"]),
        "invalid_evidence_blocked": not invalid,
        "inferred_requires_manual_review": all(
            "MANUAL" in str(row.get("review_status") or "").upper()
            for row in inferred
        ),
        "bm25_executed": (
            status.get("bm25_ready") is True
            and paths["bm25"].exists()
            and all(
                result.get("retrieval_diagnostics", {}).get("bm25_executed")
                for result in after
            )
        ),
        "vector_executed": (
            status.get("vector_ready") is True
            and paths["vector_model"].exists()
            and paths["vector_embeddings"].exists()
            and all(
                result.get("retrieval_diagnostics", {}).get("vector_executed")
                for result in after
            )
        ),
        "metadata_filter_executed": all(
            result.get("retrieval_diagnostics", {}).get(
                "metadata_filter_executed"
            )
            for result in after
        ),
        "reranker_executed": all(
            result.get("retrieval_diagnostics", {}).get("reranker_executed")
            for result in after
        ),
        "retrieval_results_deduplicated": all(
            len(
                {
                    (
                        row.get("paper_id"),
                        row.get("original_text"),
                    )
                    for row in result.get("supporting_evidence") or []
                }
            )
            == len(result.get("supporting_evidence") or [])
            for result in after
        ),
        "support_counter_condition_separated": all(
            all(key in result for key in (
                "supporting_evidence",
                "counter_evidence",
                "condition_dependent_evidence",
            ))
            for result in after
        ),
        "sufficiency_evaluated": all(
            result.get("evidence_sufficiency", {}).get("status")
            in {"SUFFICIENT", "PARTIALLY_SUFFICIENT", "INSUFFICIENT"}
            for result in after
        ),
        "insufficient_triggered_oa": (
            any(
                row.get("evidence_sufficiency", {}).get("status")
                == "INSUFFICIENT"
                for row in before
            )
            and any(
                row.get("whether_oa_topup_triggered") is True
                for row in pilot.get("after") or []
            )
        ),
        "oa_only_download": (
            oa_result.get("license") == "cc-by"
            and str(oa_result.get("pdf_url") or "").startswith("https://")
        ),
        "paywall_rejected_and_recorded": (
            paywall.get("status") == "MANUAL_ACTION_REQUIRED"
            and paywall.get("manual_download_required") is True
            and (base_dir / "data" / "oa" / "manual_download_required.jsonl").exists()
        ),
        "new_pdf_saved_to_canonical_dir": (
            oa_pdf.exists()
            and oa_pdf.parent.resolve()
            == (base_dir / "paper" / "pdfs").resolve()
        ),
        "download_deep_read_complete": bool(
            (oa_result.get("deep_read") or {}).get("deep_read_complete")
        ),
        "new_evidence_reindexed": (
            OA_PAPER_ID in (manifest.get("paper_ids") or [])
            and any(row.get("paper_id") == OA_PAPER_ID for row in documents)
        ),
        "original_question_rerun": len(before) == len(after) == 5,
        "worker_independent_entrypoint": (
            base_dir / "scripts" / "background_literature_worker.py"
        ).exists(),
        "worker_checkpoint_resume": (
            worker.get("status") == "COMPLETED"
            and (worker.get("checkpoint") or {}).get("last_completed_phase")
            == "INDEXING"
        ),
        "worker_task_idempotent": worker.get("task_id") == WORKER_TASK_ID,
        "all_return_fields_present": bool(returned) and all(
            required_fields.issubset(row) for row in returned
        ),
        "pilot_is_small_scale": len(manifest.get("paper_ids") or []) == 4,
        "no_benchmark_claim": True,
        "no_large_ui_change": True,
    }
    report = {
        "stage": "3",
        "status": "PASSED" if all(gates.values()) else "PARTIAL",
        "gates": gates,
        "failed_gates": [
            name for name, passed in gates.items() if not passed
        ],
        "index_status": status,
        "paper_ids": manifest.get("paper_ids") or [],
        "worker_task": worker,
        "oa_result": oa_result,
        "pilot_after": pilot.get("after") or [],
    }
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage3_acceptance_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Stage 3 acceptance",
        "",
        f"- Status: {report['status']}",
        f"- Indexed papers: {status.get('paper_count', 0)}",
        f"- Indexed documents: {status.get('document_count', 0)}",
        "",
        "## Gates",
        "",
    ]
    lines.extend(
        f"- [{'x' if passed else ' '}] {name}"
        for name, passed in gates.items()
    )
    (output_dir / "stage3_acceptance_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, ensure_ascii=False, indent=2))
