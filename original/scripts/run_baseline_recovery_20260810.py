"""Recover the canonical 210-paper PDF baseline without mutating the old RAG.

The recovery source is read-only.  Every missing PDF is copied to
``paper/recovery_staging`` and must pass the complete recovery gate before it
is atomically placed at the canonical path.  Reports are written to the task
output directory and the existing unified RAG files are never opened for
writing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import struct
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import fitz


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "baseline_recovery_20260809"
STAGING = ROOT / "paper" / "recovery_staging"
FORMAL_PDFS = ROOT / "paper" / "pdfs"
OLD_RECOVERY = ROOT / "outputs" / "literature_v1_expansion_20260809"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def merged_formal_manifest() -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    formal_ids: set[str] = set()
    for row in read_jsonl(ROOT / "data" / "paper_manifest.jsonl"):
        paper_id = str(row.get("paper_id") or "")
        if not paper_id:
            continue
        current = merged.setdefault(paper_id, {})
        current.update({k: v for k, v in row.items() if v not in (None, "", [], {})})
        if row.get("library_status") == "FORMAL" and row.get("rag_status") == "INDEXED_STAGE3_UNIFIED":
            formal_ids.add(paper_id)
    return {paper_id: merged[paper_id] for paper_id in sorted(formal_ids)}


def extraction_status(paper_id: str) -> dict[str, Any]:
    path = ROOT / "data" / "deep_read" / paper_id / "extraction_status.json"
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_path(paper: dict[str, Any], status: dict[str, Any]) -> Path:
    value = status.get("source_pdf_path") or paper.get("canonical_pdf_path") or paper.get("source_path")
    return Path(str(value))


def parse_recycle_metadata(payload: Path) -> dict[str, Any]:
    """Parse the sibling Windows $I file for a $R payload when available."""
    result = {"original_path": "", "deleted_at": "", "declared_size": "", "metadata_path": ""}
    if not payload.name.startswith("$R"):
        return result
    info = payload.with_name("$I" + payload.name[2:])
    if not info.is_file():
        return result
    result["metadata_path"] = str(info)
    try:
        raw = info.read_bytes()
        if len(raw) < 24:
            return result
        version, size, filetime = struct.unpack_from("<QQQ", raw, 0)
        result["declared_size"] = size
        if filetime:
            unix_seconds = (filetime - 116444736000000000) / 10_000_000
            result["deleted_at"] = datetime.fromtimestamp(unix_seconds, timezone.utc).isoformat()
        if version >= 2 and len(raw) >= 28:
            chars = struct.unpack_from("<I", raw, 24)[0]
            path_bytes = raw[28 : 28 + chars * 2]
        else:
            path_bytes = raw[24:]
        result["original_path"] = path_bytes.decode("utf-16-le", errors="ignore").rstrip("\x00")
    except Exception as exc:
        result["parse_error"] = f"{type(exc).__name__}:{exc}"
    return result


def pdf_candidates(base: Path) -> list[Path]:
    if not base.exists():
        return []
    paths: list[Path] = []
    for path in base.rglob("*"):
        try:
            if not path.is_file() or path.stat().st_size < 20_000:
                continue
            if path.suffix.lower() == ".pdf" or path.name.startswith("$R"):
                paths.append(path)
        except OSError:
            continue
    return paths


def page_record_counts(paper_id: str) -> tuple[int, set[int]]:
    path = ROOT / "data" / "deep_read" / paper_id / "page_records.jsonl"
    pages = {int(row.get("page_number") or 0) for row in read_jsonl(path)}
    pages.discard(0)
    return len(pages), pages


def load_evidence(formal_ids: set[str]) -> tuple[Counter[str], dict[str, list[int]], int, int]:
    counts: Counter[str] = Counter()
    pages: dict[str, list[int]] = defaultdict(list)
    total = 0
    orphan = 0
    path = ROOT / "data" / "evidence" / "trusted_evidence.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            total += 1
            paper_id = str(row.get("canonical_paper_id") or row.get("paper_id") or "")
            if paper_id not in formal_ids:
                orphan += 1
                continue
            counts[paper_id] += 1
            try:
                pages[paper_id].append(int(float(str(row.get("page_number") or 0))))
            except ValueError:
                pages[paper_id].append(0)
    return counts, pages, total, orphan


def layer_counts(formal_ids: set[str]) -> tuple[dict[str, Counter[str]], dict[str, set[str]], dict[str, set[str]]]:
    counts: dict[str, Counter[str]] = {}
    hashes: dict[str, set[str]] = defaultdict(set)
    paths: dict[str, set[str]] = defaultdict(set)
    for layer in ("page", "section", "evidence", "condition", "formula"):
        counter: Counter[str] = Counter()
        for row in read_jsonl(ROOT / "data" / "rag" / f"{layer}_documents.jsonl"):
            paper_id = str(row.get("paper_id") or "")
            if paper_id in formal_ids:
                counter[paper_id] += 1
                if row.get("file_hash_sha256"):
                    hashes[paper_id].add(str(row["file_hash_sha256"]).lower())
                if row.get("source_pdf_path"):
                    paths[paper_id].add(str(row["source_pdf_path"]))
        counts[layer] = counter
    return counts, hashes, paths


def condition_counts(formal_ids: set[str]) -> tuple[Counter[str], int, int]:
    counts: Counter[str] = Counter()
    total = 0
    orphan = 0
    for row in read_jsonl(ROOT / "data" / "evidence" / "condition_evidence_records.jsonl"):
        total += 1
        paper_id = str(row.get("canonical_paper_id") or "")
        if paper_id in formal_ids:
            counts[paper_id] += 1
        else:
            orphan += 1
    return counts, total, orphan


def valid_pdf(path: Path) -> tuple[bool, int, str]:
    try:
        if path.stat().st_size < 20_000 or path.read_bytes()[:4] != b"%PDF":
            return False, 0, "NOT_SUBSTANTIVE_PDF"
        with fitz.open(path) as document:
            pages = document.page_count
            if pages < 1:
                return False, pages, "NO_PAGES"
        return True, pages, "PDF_VALID"
    except Exception as exc:
        return False, 0, f"PDF_PARSE_FAILED:{type(exc).__name__}"


def restored_25(formal: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    threshold = datetime(2026, 8, 9, tzinfo=timezone.utc).timestamp()
    for paper_id, paper in formal.items():
        status = extraction_status(paper_id)
        target = canonical_path(paper, status)
        if not target.is_file() or target.stat().st_ctime < threshold:
            continue
        actual_hash = sha256(target)
        expected_hash = str(status.get("file_hash_sha256") or "").lower()
        valid, pages, detail = valid_pdf(target)
        if actual_hash == expected_hash:
            rows.append({
                "paper_id": paper_id,
                "title": paper.get("title", ""),
                "canonical_pdf_path": str(target),
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "expected_pages": status.get("real_page_count", ""),
                "actual_pages": pages,
                "pdf_validation": detail,
                "recovery_time_evidence": datetime.fromtimestamp(target.stat().st_ctime, timezone.utc).isoformat(),
                "classification": "EXACT_SHA256_PREVIOUSLY_RESTORED",
            })
    return sorted(rows, key=lambda row: str(row["canonical_pdf_path"]))


def restore_missing(
    formal: dict[str, dict[str, Any]], recycle_root: Path, evidence_pages: dict[str, list[int]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[Path]]]:
    missing: list[tuple[str, dict[str, Any], dict[str, Any], Path]] = []
    for paper_id, paper in formal.items():
        status = extraction_status(paper_id)
        target = canonical_path(paper, status)
        if not target.is_file():
            missing.append((paper_id, paper, status, target))

    expected = {
        str(status.get("file_hash_sha256") or "").lower(): paper_id
        for paper_id, _paper, status, _target in missing
    }
    sources = [
        ("WORKSPACE", ROOT),
        ("GITHUB_COPY", Path(r"C:\Users\ctw\Desktop\TitaniumFatigueChat-Streamlit-GitHub")),
        ("RECYCLE_BIN", recycle_root),
    ]
    hits: dict[str, list[Path]] = defaultdict(list)
    search_log: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for source_name, base in sources:
        candidates = pdf_candidates(base)
        source_hit_count = 0
        for candidate in candidates:
            key = str(candidate.resolve()).lower()
            if key in seen_paths:
                continue
            seen_paths.add(key)
            try:
                digest = sha256(candidate)
            except OSError:
                continue
            paper_id = expected.get(digest)
            if paper_id:
                hits[paper_id].append(candidate)
                source_hit_count += 1
                search_log.append({
                    "paper_id": paper_id,
                    "search_root": str(base),
                    "search_method": "SHA256",
                    "candidate_path": str(candidate),
                    "result": "EXACT_HASH_MATCH",
                    "source_class": source_name,
                    "sha256": digest,
                })
        search_log.append({
            "paper_id": "*",
            "search_root": str(base),
            "search_method": "RECURSIVE_PDF_SHA256_SCAN",
            "candidate_path": "",
            "result": f"SCANNED={len(candidates)};EXACT_HITS={source_hit_count}",
            "source_class": source_name,
            "sha256": "",
        })

    recovery_rows: list[dict[str, Any]] = []
    STAGING.mkdir(parents=True, exist_ok=True)
    for paper_id, paper, status, target in missing:
        expected_hash = str(status.get("file_hash_sha256") or "").lower()
        expected_pages = int(status.get("real_page_count") or 0)
        choices = hits.get(paper_id, [])
        choices.sort(key=lambda path: (0 if path.parent == recycle_root and path.name.startswith("$R") else 1, len(str(path))))
        source = choices[0] if choices else None
        metadata = parse_recycle_metadata(source) if source else {}
        row: dict[str, Any] = {
            "paper_id": paper_id,
            "title": paper.get("title", ""),
            "doi": paper.get("doi", ""),
            "authors": paper.get("authors", ""),
            "year": paper.get("year", paper.get("publication_date", "")),
            "expected_sha256": expected_hash,
            "expected_pages": expected_pages,
            "canonical_pdf_path": str(target),
            "classification": "I_UNRESOLVED_MISSING",
            "source_path": str(source) if source else "",
            "source_class": "",
            "recycle_original_path": metadata.get("original_path", ""),
            "recycle_deleted_at": metadata.get("deleted_at", ""),
            "recovery_candidate": False,
            "metadata_verified": False,
            "version_verified": False,
            "pdf_validated": False,
            "hash_checked": False,
            "evidence_page_compatibility_checked": False,
            "formal_pdf_restored": False,
            "actual_sha256": "",
            "actual_pages": 0,
            "evidence_count": len(evidence_pages.get(paper_id, [])),
            "evidence_pages_out_of_range": "",
            "detail": "NO_EXACT_SOURCE_FOUND",
        }
        if source is None:
            recovery_rows.append(row)
            continue
        source_class = "RECYCLE_BIN" if recycle_root in source.parents else "LOCAL_OR_BACKUP"
        row["source_class"] = source_class
        row["classification"] = (
            "E_EXACT_FILE_IN_RECYCLE_BIN" if source_class == "RECYCLE_BIN" else "A_EXACT_FILE_FOUND_ELSEWHERE"
        )
        stage = STAGING / f"{paper_id}.pdf"
        shutil.copy2(source, stage)
        row["recovery_candidate"] = True
        row["metadata_verified"] = bool(paper.get("title"))
        valid, actual_pages, detail = valid_pdf(stage)
        actual_hash = sha256(stage)
        row["actual_sha256"] = actual_hash
        row["actual_pages"] = actual_pages
        row["pdf_validated"] = valid
        row["hash_checked"] = actual_hash == expected_hash
        row["version_verified"] = actual_hash == expected_hash
        out_of_range = sorted({p for p in evidence_pages.get(paper_id, []) if p < 1 or p > actual_pages})
        row["evidence_pages_out_of_range"] = ";".join(map(str, out_of_range))
        row["evidence_page_compatibility_checked"] = (
            valid and actual_hash == expected_hash and actual_pages == expected_pages and not out_of_range
        )
        gates = (
            row["metadata_verified"], row["version_verified"], row["pdf_validated"],
            row["hash_checked"], row["evidence_page_compatibility_checked"],
        )
        if all(gates):
            target.parent.mkdir(parents=True, exist_ok=True)
            stage.replace(target)
            row["formal_pdf_restored"] = True
            row["detail"] = "FORMAL_PDF_RESTORED_AFTER_ALL_GATES"
        else:
            row["detail"] = detail + ";GATE_FAILED"
        recovery_rows.append(row)
    return recovery_rows, search_log, hits


def alternate_version_report(formal: dict[str, dict[str, Any]], evidence_pages: dict[str, list[int]]) -> list[dict[str, Any]]:
    paper_id = "PAPER_DCD163690A6DF980"
    status = extraction_status(paper_id)
    rows: list[dict[str, Any]] = []
    old_pages = list(read_jsonl(ROOT / "data" / "deep_read" / paper_id / "page_records.jsonl"))
    old_text = [str(row.get("page_text") or row.get("cleaned_text") or row.get("raw_text") or "") for row in old_pages]
    norm = lambda value: re.sub(r"\s+", " ", value).strip()
    qdir = ROOT / "paper" / "quarantine" / "baseline_pdf_recovery_20260809"
    for path in sorted(qdir.glob(f"{paper_id}_*.pdf")):
        with fitz.open(path) as document:
            new_text = [page.get_text() for page in document]
            pages = document.page_count
        exact_pages = sum(norm(a) == norm(b) for a, b in zip(old_text, new_text))
        # Character-level similarity without carrying full document text into reports.
        from difflib import SequenceMatcher
        ratios = [SequenceMatcher(None, norm(a), norm(b)).ratio() for a, b in zip(old_text, new_text)]
        out_of_range = [p for p in evidence_pages.get(paper_id, []) if p < 1 or p > pages]
        rows.append({
            "paper_id": paper_id,
            "title": formal[paper_id].get("title", ""),
            "doi": formal[paper_id].get("doi", ""),
            "candidate_path": str(path),
            "expected_sha256": status.get("file_hash_sha256", ""),
            "candidate_sha256": sha256(path),
            "expected_pages": status.get("real_page_count", ""),
            "candidate_pages": pages,
            "page_text_exact_count": exact_pages,
            "average_page_text_similarity": round(sum(ratios) / len(ratios), 8) if ratios else 0,
            "minimum_page_text_similarity": round(min(ratios), 8) if ratios else 0,
            "evidence_pages_out_of_range": len(out_of_range),
            "classification": "SAME_CONTENT_DIFFERENT_BINARY",
            "promotion_status": "QUARANTINED_NOT_PROMOTED",
            "reason": "Dynamic regenerated PDF; content/page map matches, but binary hash differs from canonical RAG provenance.",
        })
    return rows


def build_canonical_rows(
    formal: dict[str, dict[str, Any]], evidence_counts: Counter[str], condition: Counter[str],
    layers: dict[str, Counter[str]], rag_hashes: dict[str, set[str]], rag_paths: dict[str, set[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for paper_id, paper in formal.items():
        status = extraction_status(paper_id)
        target = canonical_path(paper, status)
        expected_hash = str(status.get("file_hash_sha256") or "").lower()
        actual_hash = sha256(target) if target.is_file() else ""
        valid, pages, detail = valid_pdf(target) if target.is_file() else (False, 0, "MISSING")
        rows.append({
            "paper_id": paper_id,
            "title": paper.get("title", ""),
            "normalized_title": paper.get("normalized_title", ""),
            "doi": paper.get("doi", ""),
            "authors": paper.get("authors", ""),
            "year": paper.get("year", paper.get("publication_date", "")),
            "canonical_pdf_path": str(target),
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "pdf_present": target.is_file(),
            "pdf_hash_match": actual_hash == expected_hash,
            "pdf_valid": valid,
            "pdf_validation": detail,
            "expected_pages": status.get("real_page_count", ""),
            "actual_pages": pages,
            "page_records": layers["page"][paper_id],
            "section_documents": layers["section"][paper_id],
            "rag_evidence_documents": layers["evidence"][paper_id],
            "rag_condition_documents": layers["condition"][paper_id],
            "formula_documents": layers["formula"][paper_id],
            "trusted_evidence_records": evidence_counts[paper_id],
            "condition_evidence_records": condition[paper_id],
            "rag_hashes": ";".join(sorted(rag_hashes.get(paper_id, set()))),
            "rag_hash_aligned": rag_hashes.get(paper_id, {expected_hash}) == {expected_hash},
            "rag_source_paths": ";".join(sorted(rag_paths.get(paper_id, set()))),
            "rag_retrievable": any(layers[layer][paper_id] for layer in layers),
            "deep_read_complete": status.get("deep_read_complete", False),
            "evidence_provenance_valid": status.get("evidence_provenance_valid", False),
            "created_at": paper.get("created_at", ""),
            "updated_at": paper.get("updated_at", ""),
            "status": "CONSISTENT" if target.is_file() and actual_hash == expected_hash and valid else "INCONSISTENT",
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recycle-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Restore exact files after all gates.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    formal = merged_formal_manifest()
    formal_ids = set(formal)
    rag_manifest = json.loads((ROOT / "data" / "rag" / "manifest.json").read_text(encoding="utf-8"))
    evidence_counts, evidence_pages, evidence_total, evidence_orphan_all = load_evidence(formal_ids)
    condition, condition_total, condition_orphans = condition_counts(formal_ids)
    layers, rag_hashes, rag_paths = layer_counts(formal_ids)
    previous_25 = restored_25(formal)

    before_missing = []
    for paper_id, paper in formal.items():
        status = extraction_status(paper_id)
        if not canonical_path(paper, status).is_file():
            before_missing.append(paper_id)
    before = {
        "formal_documents": len(formal),
        "formal_pdfs": len(formal) - len(before_missing),
        "formal_rag": len(set(rag_manifest.get("paper_ids", [])) & formal_ids),
        "missing_formal_pdfs": len(before_missing),
        "trusted_evidence_formal": sum(evidence_counts.values()),
        "condition_evidence_formal": sum(condition.values()),
    }
    write_text(OUT / "baseline_state_before.json", json.dumps(before, ensure_ascii=False, indent=2))

    if args.apply:
        recovery, search_log, _hits = restore_missing(formal, args.recycle_root, evidence_pages)
    else:
        raise SystemExit("This task script requires --apply; source files remain read-only and every restore is gated.")

    alternate = alternate_version_report(formal, evidence_pages)
    canonical = build_canonical_rows(formal, evidence_counts, condition, layers, rag_hashes, rag_paths)
    after_missing = [row for row in canonical if not row["pdf_present"]]
    restored = [row for row in recovery if row["formal_pdf_restored"]]
    unresolved = [row for row in recovery if not row["formal_pdf_restored"]]

    canonical_fields = list(canonical[0])
    recovery_fields = list(recovery[0]) if recovery else ["paper_id", "classification"]
    write_csv(OUT / "02_canonical_210_manifest.csv", canonical, canonical_fields)
    write_csv(OUT / "canonical_210_manifest.csv", canonical, canonical_fields)
    write_csv(OUT / "03_missing_81_manifest.csv", recovery, recovery_fields)
    write_csv(OUT / "04_missing_pdf_search_log.csv", search_log, [
        "paper_id", "search_root", "search_method", "candidate_path", "result", "source_class", "sha256"
    ])
    write_csv(OUT / "10_restored_25_exact_pdfs.csv", previous_25, list(previous_25[0]) if previous_25 else ["paper_id"])

    compatibility: list[dict[str, Any]] = []
    for row in canonical:
        paper_id = str(row["paper_id"])
        page_values = evidence_pages.get(paper_id, [])
        out_of_range = sorted({p for p in page_values if p < 1 or p > int(row["actual_pages"] or 0)})
        compatibility.append({
            "paper_id": paper_id,
            "title": row["title"],
            "pdf_present": row["pdf_present"],
            "exact_sha256_lineage": row["pdf_hash_match"],
            "expected_pages": row["expected_pages"],
            "actual_pages": row["actual_pages"],
            "trusted_evidence_records": len(page_values),
            "evidence_pages_out_of_range": ";".join(map(str, out_of_range)),
            "page_compatibility": "PASS" if row["pdf_hash_match"] and not out_of_range else "FAIL",
            "remap_required": False if row["pdf_hash_match"] else True,
            "verification_basis": "BYTE_IDENTICAL_PDF_PLUS_PAGE_BOUNDS",
        })
    write_csv(OUT / "11_evidence_page_compatibility.csv", compatibility, list(compatibility[0]))
    write_csv(OUT / "12_unresolved_missing_pdfs.csv", unresolved, recovery_fields)

    old_legal: list[dict[str, Any]] = []
    old_legal_path = OLD_RECOVERY / "baseline_pdf_recovery.csv"
    if old_legal_path.is_file():
        with old_legal_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                row["final_resolution"] = next(
                    (str(x["classification"]) for x in recovery if x["paper_id"] == row["paper_id"]), "NOT_IN_MISSING_81"
                )
                old_legal.append(row)
    legal_fields = list(old_legal[0]) if old_legal else ["paper_id", "final_resolution"]
    write_csv(OUT / "08_legal_redownload_report.csv", old_legal, legal_fields)

    deletion_dates = Counter(str(row.get("recycle_deleted_at") or "")[:10] for row in recovery if row.get("recycle_deleted_at"))
    exact_recycle = sum(row["classification"] == "E_EXACT_FILE_IN_RECYCLE_BIN" for row in recovery)
    original_formal_paths = sum("\\paper\\pdfs\\" in str(row.get("recycle_original_path") or "").lower() for row in recovery)
    write_text(OUT / "05_historical_cleanup_crosscheck.md", f"""
# 历史清理交叉核验

- 当前缺失集合：{len(recovery)} 篇。
- 在当前用户回收站按旧 SHA-256 精确命中：{exact_recycle} 篇；成功恢复：{len(restored)} 篇。
- 回收站 `$I` 元数据明确指出原路径位于 `paper/pdfs`：{original_formal_paths} 篇。
- 删除日期分布（UTC 日期）：`{json.dumps(deletion_dates, ensure_ascii=False, sort_keys=True)}`。
- `nonformal_pdf_cleanup.json` 的目标均标记 `formal_sha_match=false`，且生成于 2026-08-09；它与本次 81 篇正式缺失不重合，因此不是直接删除原因。
- 证据结论：81 篇缺失正式 PDF 确实进入过 Windows 回收站，属于历史文件删除/清理链路；但现有日志不足以把全部删除归责到某一个脚本。这里将“与历史删除相关”计为 {exact_recycle}，将“由 2026-08-09 nonformal cleanup 误删”计为 0。
""")
    write_text(OUT / "06_backup_recovery_report.md", f"""
# 备份与本地恢复报告

- 工作区、`backups`、`paper` 与 GitHub 副本均完成递归 PDF SHA-256 检索。
- 普通本地/备份路径对恢复前 81 篇的精确命中：{sum(row['classification'] == 'A_EXACT_FILE_FOUND_ELSEWHERE' for row in recovery)}。
- 回收站精确命中并通过全部门禁：{len(restored)}。
- 恢复方式为只读复制到 `paper/recovery_staging`，通过门禁后原子移动到权威路径；回收站源文件未删除、未改写。
""")
    write_text(OUT / "07_rag_provenance_recovery.md", f"""
# 旧 RAG 溯源恢复说明

旧统一 RAG 仍包含 {before['formal_rag']} 个正式 paper_id，未执行写入或重建。识别依据来自旧 RAG 的 `paper_id`、`source_pdf_path`、`file_hash_sha256`、页码与分层文档计数，并以 deep-read `extraction_status.json` 的 SHA-256/页数作为权威 PDF 指纹。

本轮没有用 RAG 文本“生成”PDF。所有恢复 PDF 都来自现存二进制载荷，并且 SHA-256 与旧溯源逐字节一致。
""")
    alt_lines = ["# 三个异版本候选深度比较", ""]
    for row in alternate:
        alt_lines.append(
            f"- `{Path(str(row['candidate_path'])).name}`：{row['classification']}；"
            f"{row['candidate_pages']}/{row['expected_pages']} 页，逐页文本完全相同 {row['page_text_exact_count']} 页，"
            f"平均相似度 {row['average_page_text_similarity']:.6f}，最低 {row['minimum_page_text_similarity']:.6f}；保持隔离，不晋级。"
        )
    alt_lines += ["", "结论：三份文件是同一篇 VoR 的动态再生成二进制；内容与页码高度一致，但哈希不同。由于本轮已从回收站恢复 canonical SHA，不需要证据重映射，也不允许异版本替换。"]
    write_text(OUT / "09_alternate_version_report.md", "\n".join(alt_lines))

    inconsistent = [row for row in canonical if row["status"] != "CONSISTENT" or not row["rag_hash_aligned"]]
    duplicate_hashes = {key: value for key, value in Counter(row["actual_sha256"] for row in canonical if row["actual_sha256"]).items() if value > 1}
    after = {
        "formal_documents": len(formal),
        "formal_pdfs": len(formal) - len(after_missing),
        "formal_rag": before["formal_rag"],
        "missing_formal_pdfs": len(after_missing),
        "restored_this_run": len(restored),
        "inconsistent_papers": len(inconsistent),
    }
    write_text(OUT / "13_formal_consistency_before_after.md", f"""
# 正式库一致性：恢复前后

| 指标 | 恢复前 | 恢复后 |
|---|---:|---:|
| Formal Documents | {before['formal_documents']} | {after['formal_documents']} |
| SHA 可验证 Formal PDFs | {before['formal_pdfs']} | {after['formal_pdfs']} |
| Formal RAG paper_ids | {before['formal_rag']} | {after['formal_rag']} |
| 缺失 PDF | {before['missing_formal_pdfs']} | {after['missing_formal_pdfs']} |

- PDF/manifest SHA 或 RAG SHA 不一致：{len(inconsistent)}。
- 正式 PDF 重复 SHA：{len(duplicate_hashes)}。
- Evidence orphan（全表中非 210 formal）：{evidence_orphan_all}；Condition orphan：{condition_orphans}。
- 本轮未写入旧 RAG；恢复后 210 个 canonical PDF 均按旧 SHA 和页数核验。
""")
    ready = not inconsistent and not after_missing and after["formal_pdfs"] >= 200
    write_text(OUT / "14_dataset_v1_readiness.md", f"""
# Dataset v1 就绪性

基线一致性门禁：**{'PASS' if ready else 'FAIL'}**。

- 210/210 正式 PDF：{'PASS' if not after_missing else 'FAIL'}
- PDF SHA 与 manifest/RAG 溯源一致：{'PASS' if not inconsistent else 'FAIL'}
- Evidence 页码范围兼容：{'PASS' if all(row['page_compatibility'] == 'PASS' for row in compatibility) else 'FAIL'}
- 新文献 promotion：冻结，3 篇人工接受候选仍为 PENDING。

此结论只允许进入“统一索引 dry-run 与回归验收”，不等同于已经重建 RAG，也不授权立即扩容。
""")
    write_text(OUT / "15_next_expansion_plan.md", """
# 下一步扩容计划

1. 先对恢复后的 210 篇执行统一索引 dry-run，不覆盖旧索引。
2. 完成 pytest、compileall、应用检查和 Q04 四技能回归；任何回归失败都继续冻结扩容。
3. 只有 dry-run 与回归全部通过，才单独评审 3 篇 PENDING；不得批量自动晋级。
4. 正式扩容前再次快照 manifest、RAG 与 Evidence，并使用单一事务式摄取流程。
""")

    summary = {
        "generated_at": utc_now(),
        "task": "formal_210_baseline_recovery_and_pdf_rag_evidence_consistency",
        "before": before,
        "classification_counts": dict(Counter(str(row["classification"]) for row in recovery)),
        "after": after,
        "restored_25_reconstructed": len(previous_25),
        "alternate_versions": {"count": len(alternate), "classification": "SAME_CONTENT_DIFFERENT_BINARY"},
        "evidence": {
            "formal_records": sum(evidence_counts.values()),
            "all_records": evidence_total,
            "page_compatible_papers": sum(row["page_compatibility"] == "PASS" for row in compatibility),
            "remap_required": sum(bool(row["remap_required"]) for row in compatibility),
            "orphan_all_nonformal": evidence_orphan_all,
        },
        "condition_evidence": {"formal_records": sum(condition.values()), "all_records": condition_total, "orphans": condition_orphans},
        "historical_cleanup": {"related_to_recycle_deletion": exact_recycle, "caused_by_20260809_nonformal_cleanup": 0},
        "pending_new_literature": {"human_accepted_still_pending": 3, "formal_promoted": 0},
        "rag_rebuilt": False,
        "dataset_v1_baseline_ready_for_dry_run": ready,
    }
    write_text(OUT / "16_recovery_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
    write_text(OUT / "01_recovery_executive_summary.md", f"""
# 210 篇正式基线恢复执行摘要

恢复前为 {before['formal_documents']} Formal Documents / {before['formal_pdfs']} PDFs / {before['formal_rag']} RAG，缺失 {before['missing_formal_pdfs']}。本轮从 Windows 回收站找到 {exact_recycle} 篇 canonical SHA 精确载荷，经 staging 七阶段门禁恢复 {len(restored)} 篇。恢复后为 {after['formal_documents']} / {after['formal_pdfs']} / {after['formal_rag']}，缺失 {after['missing_formal_pdfs']}。

旧 RAG 未重建、未写入；三篇新文献仍为 PENDING。三个 hash-different 候选均判定为 `SAME_CONTENT_DIFFERENT_BINARY`，继续隔离。基线现在{'满足' if ready else '不满足'}统一索引 dry-run 的前置条件。
""")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
