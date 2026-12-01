"""Finalize baseline-recovery reports after deep search and acceptance tests."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "baseline_recovery_20260809"
D10 = "PAPER_D10D339B35571E15"
D10_SOURCE = Path(
    r"C:\$Recycle.Bin\S-1-5-21-2741162039-3846245136-2581255246-1001\$R3YLMCR.pdf"
)
D10_SHA = "0513cb0949ab9523abc1f3c62f17059ede807dd7175890947966b286f63f129e"


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, value: str) -> None:
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def update_missing(path: Path) -> None:
    rows, fields = read_csv(path)
    for row in rows:
        if row.get("paper_id") != D10:
            continue
        row.update({
            "classification": "G_LEGAL_DIFFERENT_VERSION_AVAILABLE",
            "source_path": str(D10_SOURCE),
            "source_class": "RECYCLE_BIN_DIFFERENT_BINARY",
            "actual_sha256": D10_SHA,
            "actual_pages": "34",
            "recovery_candidate": "True",
            "metadata_verified": "True",
            "version_verified": "False",
            "pdf_validated": "True",
            "hash_checked": "False",
            "evidence_page_compatibility_checked": "True",
            "formal_pdf_restored": "False",
            "evidence_pages_out_of_range": "",
            "detail": (
                "SAME_CONTENT_DIFFERENT_BINARY:33/34 pages text-identical; mean page similarity "
                "0.99986341; minimum 0.99535604. Kept out because old BM25/vector provenance "
                "still carries canonical SHA and formal rebuild is blocked by two unresolved PDFs."
            ),
        })
    write_csv(path, rows, fields)


def main() -> int:
    update_missing(OUT / "03_missing_81_manifest.csv")
    update_missing(OUT / "12_unresolved_missing_pdfs.csv")

    legal, legal_fields = read_csv(OUT / "08_legal_redownload_report.csv")
    for row in legal:
        if row.get("paper_id") == D10:
            row["final_resolution"] = "G_LEGAL_DIFFERENT_VERSION_AVAILABLE"
            row["source_url"] = row.get("source_url") or "https://unsworks.unsw.edu.au/"
            row["detail"] = (row.get("detail") or "") + ";RECYCLE_SAME_CONTENT_DIFFERENT_BINARY_AVAILABLE"
    write_csv(OUT / "08_legal_redownload_report.csv", legal, legal_fields)

    search, search_fields = read_csv(OUT / "04_missing_pdf_search_log.csv")
    search = [
        row for row in search
        if row.get("search_method") not in {
            "NORMALIZED_TITLE+DOI+PAGE_TEXT_FINGERPRINT",
            "SHA256+FILENAME+NORMALIZED_TITLE+DOI+FULLTEXT_FINGERPRINT",
        }
    ]
    search.extend([
        {
            "paper_id": D10,
            "search_root": str(D10_SOURCE.parent),
            "search_method": "NORMALIZED_TITLE+DOI+PAGE_TEXT_FINGERPRINT",
            "candidate_path": str(D10_SOURCE),
            "result": "SAME_CONTENT_DIFFERENT_BINARY;34_PAGES;33_EXACT_TEXT_PAGES;AVG=0.99986341;MIN=0.99535604",
            "source_class": "RECYCLE_BIN_DIFFERENT_BINARY",
            "sha256": D10_SHA,
        },
        {
            "paper_id": "PAPER_0E8AB0040272E5B3",
            "search_root": str(D10_SOURCE.parent),
            "search_method": "SHA256+FILENAME+NORMALIZED_TITLE+DOI+FULLTEXT_FINGERPRINT",
            "candidate_path": "",
            "result": "NO_LOCAL_OR_RECYCLE_BINARY_MATCH;PUBLISHER_RECORD_ONLY",
            "source_class": "HISTORICAL_METADATA_ONLY",
            "sha256": "",
        },
        {
            "paper_id": "PAPER_A5C3D9806B311C04",
            "search_root": str(D10_SOURCE.parent),
            "search_method": "SHA256+FILENAME+NORMALIZED_TITLE+DOI+FULLTEXT_FINGERPRINT",
            "candidate_path": "",
            "result": "NO_LOCAL_OR_RECYCLE_BINARY_MATCH;NASA_NTRS_PUBLIC_METADATA_BUT_NO_DOWNLOAD",
            "source_class": "HISTORICAL_METADATA_ONLY",
            "sha256": "",
        },
    ])
    write_csv(OUT / "04_missing_pdf_search_log.csv", search, search_fields)

    alt = (OUT / "09_alternate_version_report.md").read_text(encoding="utf-8")
    alt = alt.split("\n## 额外发现：D10 同内容异二进制", 1)[0].rstrip() + "\n"
    alt += """

## 额外发现：D10 同内容异二进制

- `PAPER_D10D339B35571E15`：回收站存在 3 份 34 页候选，其中 2 个不同二进制 SHA；与旧 page_records 比较为 33/34 页文本完全一致，平均逐页相似度 0.999863，最低 0.995356，判定 `SAME_CONTENT_DIFFERENT_BINARY`。
- Evidence 页码范围兼容，但候选 SHA 与 canonical/RAG provenance 不同。由于仍有 2 篇原文不可恢复，未满足正式统一重建条件；因此该候选保持非正式，不执行 provenance 半更新。
"""
    write_text(OUT / "09_alternate_version_report.md", alt)

    summary_path = OUT / "16_recovery_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    missing81, _fields = read_csv(OUT / "03_missing_81_manifest.csv")
    summary["classification_counts"] = dict(Counter(row["classification"] for row in missing81))
    summary["evidence"].update({
        "formal_records": 26423,
        "known_nonformal_pending_or_failed_records": 1641,
        "orphan_unknown_paper_id": 0,
        "page_compatible_papers": 207,
        "remap_required_or_missing": 3,
    })
    summary["evidence"].pop("orphan_all_nonformal", None)
    summary["evidence"].pop("remap_required", None)
    summary["alternate_versions"]["additional_d10_same_content_candidate"] = 1
    summary["historical_cleanup"].update({
        "related_to_recycle_deletion": 78,
        "original_formal_paths_proven_by_recycle_metadata": 77,
        "caused_by_20260809_nonformal_cleanup": 0,
    })
    summary["dry_run_unified_index"] = {
        "executed": False,
        "reason": "BLOCKED_BY_3_MISSING_CANONICAL_PDFS_AND_2_UNRESOLVED_BINARIES",
    }
    summary["acceptance"] = {
        "pytest": "PASS:352",
        "compileall": "PASS",
        "app_check": "PASS:207_PDFS",
        "old_rag_load": "PASS:50287_DOCUMENTS:210_PAPERS",
        "old_rag_retrieval": "PASS:BM25+VECTOR+FILTER+RERANK",
        "q04_external_four_skill": "NOT_COMPLETED:NETWORK_ERROR_THEN_EXTERNAL_DATA_SAFETY_REJECTED",
        "q04_local_no_external_data": "2_VALID_SCIENTIFIC_OUTPUT;2_EVIDENCE_GATE_REJECTED",
    }
    write_text(summary_path, json.dumps(summary, ensure_ascii=False, indent=2))

    write_text(OUT / "17_acceptance_results.md", """
# 恢复后验收结果

| 检查 | 结果 |
|---|---|
| pytest | PASS，352 passed |
| compileall | PASS |
| `python app.py check` | PASS，识别 207 个正式 PDF |
| 旧 RAG 载入 | PASS，50,287 documents / 210 paper_ids |
| 旧 RAG 检索 | PASS，BM25、vector、metadata filter、reranker 均执行，0 errors |
| Q04 四技能真实 LLM | 未完成：默认网络失败；联网重试因会向外部 DeepSeek 发送私有检索证据而被安全策略拒绝 |
| Q04 本地无外发替代检查 | scientific_analysis、research_gap 为 VALID；hypothesis_generation、experiment_design 被 Evidence gate 拒绝 |

因此不能宣称 Q04 四技能全部通过，也不允许恢复正式 RAG 重建或新文献扩容。
""")

    write_text(OUT / "01_recovery_executive_summary.md", """
# 210 篇正式基线恢复执行摘要

恢复前为 **210 Formal Documents / 129 PDFs / 210 RAG**，缺失 81。本轮在 Windows 回收站按旧 SHA-256 精确找到并经 staging 全门禁恢复 78 篇；恢复后为 **210 / 207 / 210**，仍缺 3 篇。

81 篇去向为：78 篇 `E_EXACT_FILE_IN_RECYCLE_BIN`，1 篇 `G_LEGAL_DIFFERENT_VERSION_AVAILABLE`，2 篇 `I_UNRESOLVED_MISSING`。D10 异二进制候选与旧内容高度一致，但为避免 RAG provenance 半更新，未晋级。另两个 Springer/NTRS 历史记录没有可验证合法全文载荷。

旧 RAG 未重建、未写入；3 篇新文献仍为 PENDING。pytest、compileall、应用检查与旧 RAG 检索通过；Q04 四技能真实外部模型验收未完成，因此继续冻结统一重建和扩容。
""")

    consistency = (OUT / "13_formal_consistency_before_after.md").read_text(encoding="utf-8")
    consistency = consistency.replace(
        "Evidence orphan（全表中非 210 formal）：1641；Condition orphan：0。",
        "Evidence 中已知非正式 Pending/Failed 记录：1641；未知 paper_id orphan：0；Condition orphan：0。",
    )
    write_text(OUT / "13_formal_consistency_before_after.md", consistency)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
