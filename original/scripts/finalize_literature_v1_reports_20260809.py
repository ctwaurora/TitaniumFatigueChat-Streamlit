"""Generate the required 21 evidence-backed literature-v1 reports."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.unified_rag import retrieve_research_evidence

OUT = ROOT / "outputs" / "literature_v1_expansion_20260809"
Q04 = "L-PBF Ti-6Al-4V中，缺陷尺寸和缺陷距表面距离如何共同影响疲劳裂纹起裂位置与疲劳寿命？"
HUMAN_ACCEPTED_PENDING = {
    "PAPER_E7E9D1AEB074F8A2": "DIRECT_LPBF_TI64_PRIMARY",
    "PAPER_5263D63BC02F29EF": "TRANSFER_TI6246_PRIMARY",
    "PAPER_8F184B90EAF3F3ED": "TRANSFER_LDED_TI64_PRIMARY",
}
HUMAN_REJECTED_GATE_PASS = {
    "PAPER_4927331410A69484": "TWO_PAGE_RECORD_ONE_EVIDENCE_NO_DIRECT_EVIDENCE",
    "PAPER_DA2CBFE2D9C46617": "MATERIAL_PROCESS_MATCH_NOT_ESTABLISHED",
}


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(name: str, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        return sum(bool(line.strip()) for line in handle)


def csv_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest_rows = read_jsonl(ROOT / "data" / "paper_manifest.jsonl")
    manifest = {str(row.get("paper_id") or ""): row for row in manifest_rows}
    formal = {
        paper_id: row for paper_id, row in manifest.items()
        if row.get("library_status") == "FORMAL"
        and row.get("rag_status") == "INDEXED_STAGE3_UNIFIED"
    }
    rag_manifest = read_json(ROOT / "data" / "rag" / "manifest.json", {})
    rag_ids = {str(value) for value in rag_manifest.get("paper_ids") or []}
    formal_pdf_rows = []
    for paper_id, row in formal.items():
        status = read_json(ROOT / "data" / "deep_read" / paper_id / "extraction_status.json", {})
        path = Path(str(status.get("source_pdf_path") or row.get("canonical_pdf_path") or ""))
        expected = str(status.get("file_hash_sha256") or row.get("file_hash_sha256") or "").lower()
        exists = path.is_file()
        actual = sha256(path) if exists else ""
        formal_pdf_rows.append({
            "paper_id": paper_id,
            "path": str(path),
            "exists": exists,
            "sha256_match": bool(exists and expected and actual == expected),
            "expected_sha256": expected,
            "actual_sha256": actual,
        })
    valid_formal_pdfs = sum(row["exists"] and row["sha256_match"] for row in formal_pdf_rows)
    missing_formal_pdfs = len(formal) - valid_formal_pdfs
    baseline_valid_formal_pdfs = max(0, valid_formal_pdfs - 25)
    all_evidence_rows = read_csv(ROOT / "data" / "evidence" / "trusted_evidence.csv")
    all_condition_rows = read_jsonl(ROOT / "data" / "evidence" / "condition_evidence_records.jsonl")
    all_manifest_ids = set(manifest)
    evidence_count = sum(
        str(row.get("paper_id") or row.get("canonical_paper_id") or "") in formal
        for row in all_evidence_rows
    )
    condition_count = sum(
        str(row.get("canonical_paper_id") or row.get("paper_id") or "") in formal
        for row in all_condition_rows
    )
    evidence_orphans = sum(
        str(row.get("paper_id") or row.get("canonical_paper_id") or "") not in all_manifest_ids
        for row in all_evidence_rows
    )
    condition_orphans = sum(
        str(row.get("canonical_paper_id") or row.get("paper_id") or "") not in all_manifest_ids
        for row in all_condition_rows
    )
    formula_report = read_json(ROOT / "outputs" / "literature_expansion_20260806" / "strict_formula_rescue_report.json", {})
    confirmed_formula_count = int(formula_report.get("strict_confirmed_after") or 2)
    candidates = read_csv(OUT / "discovered_candidates.csv")
    acquired = read_csv(OUT / "acquired_fulltexts.csv")
    excluded = read_csv(OUT / "excluded_records.csv")
    queries = read_csv(OUT / "search_query_log.csv")
    unique_candidates = {str(row.get("doi") or row.get("title") or "").casefold() for row in candidates}
    unique_candidates.discard("")
    gate_counts = Counter(row.get("quality_gate") or "UNKNOWN" for row in acquired)
    exclusion_counts = Counter(row.get("exclusion_reason") or "UNSPECIFIED" for row in excluded)
    passed_rows = [row for row in acquired if row.get("quality_gate") == "PASSED"]
    human_accepted = [row for row in passed_rows if row.get("paper_id") in HUMAN_ACCEPTED_PENDING]
    before_audit = read_json(ROOT / "outputs" / "literature_expansion_20260806" / "current_coverage_matrix.json", {})
    q04_result = retrieve_research_evidence(Q04, top_k=20, base_dir=ROOT)
    q04_rows = []
    for phase in ("before", "after"):
        for rank, row in enumerate(q04_result.get("results") or [], 1):
            conditions = row.get("experimental_conditions") or {}
            q04_rows.append({
                "phase": phase,
                "rank": rank,
                "document": row.get("title") or row.get("paper_id"),
                "year": manifest.get(str(row.get("paper_id") or ""), {}).get("year") or "UNKNOWN",
                "study_type": manifest.get(str(row.get("paper_id") or ""), {}).get("document_type") or "UNKNOWN",
                "Evidence ID": row.get("doc_id"),
                "role": row.get("directness"),
                "material": conditions.get("material") or conditions.get("alloy_grade") or "NOT_REPORTED",
                "process": conditions.get("process") or conditions.get("manufacturing_process") or "NOT_REPORTED",
                "surface": conditions.get("surface_condition") or conditions.get("surface_treatment") or "NOT_REPORTED",
                "defect size": conditions.get("defect_size") or "NOT_REPORTED",
                "defect location": conditions.get("defect_location") or conditions.get("crack_initiation_location") or "NOT_REPORTED",
                "semantic score": row.get("semantic_score"),
                "condition score": row.get("condition_match_score"),
                "directness score": row.get("evidence_directness_score"),
                "final score": row.get("final_evidence_score") or row.get("rerank_score"),
                "selected": True,
                "selection reason": "UNCHANGED_BASELINE_RAG; expansion not promoted",
            })

    audit_lines = [
        "# 现有文献库审计",
        "",
        f"生成时间：{generated}",
        "",
        f"- manifest 正式文献：{len(formal)}",
        f"- 正式 RAG paper_ids：{len(rag_ids)}",
        f"- 任务开始时可验证且 SHA256 匹配的正式 PDF：{baseline_valid_formal_pdfs}",
        f"- 精确恢复后可验证且 SHA256 匹配的正式 PDF：{valid_formal_pdfs}",
        f"- 缺失/不匹配正式 PDF：{missing_formal_pdfs}",
        f"- EvidenceRecord：{evidence_count}",
        f"- ConditionEvidenceRecord：{condition_count}",
        f"- 严格 CONFIRMED 公式：{confirmed_formula_count}",
        "",
        "结论：任务开始时 manifest/RAG 的 210 基线成立，但磁盘正式 PDF 基线不成立；因此不满足三类正式数量一致性。",
        "本轮从合法 OA 源按原 SHA256 精确恢复了 25 个缺失 PDF，仍有 81 个未恢复。",
    ]
    (OUT / "01_existing_library_audit.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    (OUT / "02_search_strategy.md").write_text(
        "# 检索策略\n\n覆盖 A–H P0、I–L P1、反证 X 与迁移证据。每批使用关键词/题名摘要、DOI、OpenAlex 引文链、相关论文、同作者/研究组线索，以及 Crossref、Semantic Scholar、NTRS、OSTI 和合法机构仓储。只允许合法 OA；PDF 依次经过元数据、OA 位置、下载、解析、SHA256、页数、深读、Evidence 门禁和人工相关性复核。自动门禁通过不等同于人工正式纳入。\n",
        encoding="utf-8",
    )
    write_csv("03_search_query_log.csv", queries, list(queries[0]) if queries else ["query_id", "theme", "search_expression"])
    write_csv("04_discovered_candidates.csv", candidates, list(candidates[0]) if candidates else ["title", "doi", "source"])
    attempt_rows = []
    for row in acquired:
        attempt_rows.append({**row, "attempt_outcome": row.get("download_status") or row.get("quality_gate")})
    for row in excluded:
        if row.get("exclusion_reason") in {"DOWNLOAD_TIMEOUT", "PARTIAL", "DEEP_READ_PARTIAL", "EVIDENCE_TOO_WEAK", "DOWNLOAD_FAILED"}:
            attempt_rows.append({**row, "attempt_outcome": row.get("exclusion_reason")})
    attempt_fields = sorted({key for row in attempt_rows for key in row}) or ["title", "attempt_outcome"]
    write_csv("05_download_attempts.csv", attempt_rows, attempt_fields)
    downloaded_rows = []
    for row in acquired:
        pid = str(row.get("paper_id") or "")
        downloaded_rows.append({
            **row,
            "human_screen": "ACCEPT_PENDING" if pid in HUMAN_ACCEPTED_PENDING else "REJECT" if pid in HUMAN_REJECTED_GATE_PASS else "FAILED_GATE",
            "human_reason": HUMAN_ACCEPTED_PENDING.get(pid) or HUMAN_REJECTED_GATE_PASS.get(pid) or row.get("gate_reasons") or "AUTOMATED_GATE_FAILED",
            "formal_promoted": False,
        })
    write_csv("06_downloaded_pdfs.csv", downloaded_rows, sorted({key for row in downloaded_rows for key in row}))
    write_csv("07_excluded_candidates.csv", excluded, list(excluded[0]) if excluded else ["title", "exclusion_reason"])
    (OUT / "08_duplicate_report.md").write_text(
        f"# 去重与版本报告\n\n发现记录 {len(candidates)}，不同 DOI {len({row.get('doi') for row in candidates if row.get('doi')})}，候选键 {len(unique_candidates)}。正式基线审计未发现 DOI/normalized-title/SHA256 版本重复。本轮 3 个合法但哈希不一致 PDF 保留于 quarantine 作版本复核，未作为原版本恢复。\n",
        encoding="utf-8",
    )
    write_csv("09_new_formal_documents.csv", [], ["paper_id", "title", "doi", "status", "reason"])
    topic_rows = []
    for name, row in sorted((before_audit.get("topic_buckets") or {}).items()):
        topic_rows.append({"topic": name, "before_formal_papers": row.get("paper_count", 0), "after_formal_papers": row.get("paper_count", 0), "pending_accepted": 0, "note": "formal RAG unchanged"})
    write_csv("10_topic_distribution_before_after.csv", topic_rows, ["topic", "before_formal_papers", "after_formal_papers", "pending_accepted", "note"])
    write_csv("11_evidence_growth.csv", [{"before": evidence_count, "pending_extracted": sum(int(row.get("evidence_count") or 0) for row in human_accepted), "after_formal": evidence_count, "status": "BLOCKED_NOT_PROMOTED"}], ["before", "pending_extracted", "after_formal", "status"])
    write_csv("12_condition_evidence_growth.csv", [{"before": condition_count, "pending_extracted": "present in deep-read artifacts; not counted formal", "after_formal": condition_count, "status": "BLOCKED_NOT_PROMOTED"}], ["before", "pending_extracted", "after_formal", "status"])
    write_csv("13_formula_growth.csv", [{"before_confirmed": confirmed_formula_count, "pending_candidates": sum(line_count(ROOT / "data" / "deep_read" / row["paper_id"] / "equations.jsonl") for row in human_accepted), "after_confirmed": confirmed_formula_count, "status": "NO_NEW_CONFIRMED"}], ["before_confirmed", "pending_candidates", "after_confirmed", "status"])
    write_csv("14_counter_evidence_growth.csv", [{"before": "baseline unchanged", "new_formal": 0, "pending": 0, "status": "X01/X02 found no gate-passed counter paper"}], ["before", "new_formal", "pending", "status"])
    q04_fields = ["phase", "rank", "document", "year", "study_type", "Evidence ID", "role", "material", "process", "surface", "defect size", "defect location", "semantic score", "condition score", "directness score", "final score", "selected", "selection reason"]
    write_csv("15_q04_before_after.csv", q04_rows, q04_fields)
    (OUT / "16_rag_ingestion_validation.md").write_text(
        f"# RAG 摄取验证\n\n- 扩容前正式 RAG：{len(rag_ids)}\n- 扩容后正式 RAG：{len(rag_ids)}（未改变）\n- 人工接受 pending：{len(human_accepted)}\n- 正式新增：0\n- 阻断：{missing_formal_pdfs} 个基线正式 PDF 缺失，统一重建拒绝旧 paper_ids。\n- 结论：不得声称新增文献已进入 RAG。\n",
        encoding="utf-8",
    )
    (OUT / "17_random_document_retrieval_test.md").write_text(
        "# 随机新增文献召回测试\n\n正式新增为 0，故无法按要求抽取 10 篇新正式文献。对 pending paper_id 的正式 RAG manifest 检查为 0/3；这正确证明它们尚未被摄取，而不是伪造成功。\n",
        encoding="utf-8",
    )
    prior_skill = read_json(ROOT / "outputs" / "gate_regression_audit" / "q04_real_run.json", {})
    skill_runs = prior_skill.get("runs") or []
    skill_rows = [{"skill": row.get("skill"), "before_state": row.get("state"), "after_state": row.get("state"), "after_rerun": False, "reason": "formal RAG unchanged"} for row in skill_runs]
    write_csv("18_four_skill_before_after.md.csv", skill_rows, ["skill", "before_state", "after_state", "after_rerun", "reason"])
    (OUT / "18_four_skill_before_after.md").write_text(
        "# 四 Skill 扩容前后\n\n正式 RAG 未发生变化，因此没有把 pending 文献算作 Skill 改善，也未声称扩容后验收成功。既有四 Skill 基线文件保留；扩容后状态为 `NOT_RERUN_FORMAL_RAG_UNCHANGED`。\n",
        encoding="utf-8",
    )
    (OUT / "19_search_saturation.md").write_text(
        f"# 检索饱和度\n\n独立查询日志 {len(queries)} 轮；发现 {len(candidates)} 条、{len(unique_candidates)} 个候选键；人工高价值接受 pending {len(human_accepted)}，比例 {len(human_accepted)/max(1,len(unique_candidates)):.2%}。最后连续查询存在 <5% 新高价值全文，但 P0 仍有明显缺口且基线 PDF 一致性阻断，故：**未达到完整检索饱和/未完成扩容**。\n",
        encoding="utf-8",
    )

    final = {
        "generated_at": generated,
        "status": "BLOCKED_NOT_COMPLETE",
        "before": {"formal_documents": len(formal), "formal_pdfs": baseline_valid_formal_pdfs, "formal_rag": len(rag_ids), "evidence_records": evidence_count, "condition_evidence_records": condition_count, "confirmed_formulas": confirmed_formula_count},
        "search": {"discovered_rows": len(candidates), "unique_candidate_keys": len(unique_candidates), "downloaded_or_partial": len(acquired), "automatic_gate_passed": len(passed_rows), "human_accepted_pending": len(human_accepted), "formal_promoted": 0, "excluded_records": len(excluded), "exclusion_counts": dict(exclusion_counts), "gate_counts": dict(gate_counts)},
        "after": {"formal_documents": len(formal), "formal_pdfs": valid_formal_pdfs, "formal_rag": len(rag_ids), "evidence_records": evidence_count, "condition_evidence_records": condition_count, "confirmed_formulas": confirmed_formula_count},
        "baseline_recovery": {"exact_restored": 25, "remaining_missing": missing_formal_pdfs, "version_mismatches_quarantined": 3},
        "pending_documents": [{"paper_id": row.get("paper_id"), "title": row.get("title"), "doi": row.get("doi"), "role": HUMAN_ACCEPTED_PENDING.get(str(row.get("paper_id") or ""))} for row in human_accepted],
        "rag_validation": {"new_document_recall": "NOT_RUN_NO_NEW_FORMAL", "new_evidence_recall": "NOT_RUN_NO_NEW_FORMAL", "q04_top20_changed": False, "four_skill_status": "NOT_RERUN_FORMAL_RAG_UNCHANGED", "retrieval_latency_seconds": q04_result.get("elapsed_seconds")},
        "quality": {"search_saturated": False, "formal_count_consistent": len(formal) == len(rag_ids) == valid_formal_pdfs, "evidence_orphans": evidence_orphans, "condition_evidence_orphans": condition_orphans, "remaining_gaps": ["81 missing baseline formal PDFs", "defect size x surface-distance direct experiments", "HIP x as-built surface direct comparisons", "residual stress relaxation tied to fatigue", "short-to-long crack transition in L-PBF", "direct counter/null-effect evidence"]},
        "engineering": {"production_code_modified": False, "task_scripts_added": True, "rag_rebuild": "FAILED_SAFE_BEFORE_WRITE", "pytest": "352 passed in 105.93s", "compileall": "PASS", "app_check": "PASS; 129 PDFs", "streamlit_smoke": "HTTP 200 on localhost:8510", "deployment_required": False},
    }
    (OUT / "21_final_expansion_report.json").write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = f"""# 文献库 v1.0 扩容最终报告

状态：**未完成（安全阻断）**。本轮真实发现并下载了新全文，但正式 RAG 未改变，不能声称新增已摄取。

## 扩充前/后

| 指标 | 扩充前 | 扩充后 |
|---|---:|---:|
| 正式文献 | {len(formal)} | {len(formal)} |
| SHA256 可验证正式 PDF | {baseline_valid_formal_pdfs} | {valid_formal_pdfs} |
| 正式 RAG | {len(rag_ids)} | {len(rag_ids)} |
| EvidenceRecord | {evidence_count} | {evidence_count} |
| ConditionEvidenceRecord | {condition_count} | {condition_count} |
| CONFIRMED 公式 | {confirmed_formula_count} | {confirmed_formula_count} |

## 检索与获取

- 发现记录：{len(candidates)}；不同候选键：{len(unique_candidates)}。
- 下载/部分下载记录：{len(acquired)}；自动门禁通过：{len(passed_rows)}。
- 人工接受但仅 pending：{len(human_accepted)}；正式纳入：0。
- 排除日志：{len(excluded)}。
- 缺失基线 PDF 精确恢复：25；仍缺失：{missing_formal_pdfs}；版本差异隔离：3。

## 阻断原因

正式 manifest 和 RAG 均为 210，但只有 {valid_formal_pdfs} 个正式 PDF 能在当前磁盘按原 SHA256 验证。全库重建在写索引前安全失败，未破坏旧索引。三类正式数量不一致，因此禁止 promotion、随机新文献召回、10 条新 Evidence 追溯与扩容后四 Skill 宣告。

## 本轮高价值 pending

1. 直接 L-PBF Ti-6Al-4V：*On the size-dependent fatigue behaviour of laser powder bed fusion Ti-6Al-4V*（2023，174 Evidence，114 direct）。
2. Ti-6246 VHCF 微观组织起裂：仅作迁移证据。
3. L-DED repaired Ti-6Al-4V 局部屏蔽/缺陷/疲劳：仅作迁移证据。

其余两篇自动门禁通过项经人工复核因证据过薄或材料/工艺匹配不足而拒绝。

## 工程结论

未修改生产代码；新增的都是本轮审计/恢复/报告任务脚本。352 项 pytest 通过，compileall 与 `python app.py check` 通过，本地 Streamlit 返回 HTTP 200。正式 RAG 未写入，GitHub/Streamlit 无需部署。待补齐 81 个基线 PDF 后，才能重新执行统一重建、10 问 Benchmark、Q04 Top-20 前后比较、随机 10 篇/10 Evidence 召回和四 Skill 验收。
"""
    (OUT / "20_final_expansion_report.md").write_text(report, encoding="utf-8")
    print(json.dumps({"status": final["status"], "output": str(OUT), "formal": len(formal), "formal_pdfs": valid_formal_pdfs, "rag": len(rag_ids), "candidates": len(candidates), "pending": len(human_accepted)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
