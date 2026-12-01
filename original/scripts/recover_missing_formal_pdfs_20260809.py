"""Recover missing formal PDFs from legal OpenAlex OA locations.

Only a byte-identical PDF (saved SHA-256, page count and PDF structure) is
restored to its canonical formal path.  Legal but non-identical versions are
quarantined for explicit version review and never contaminate ``paper/pdfs``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import requests
import fitz

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.literature_expansion_20260806.expand_literature import (
    _openalex_candidates_from_works,
)
from src.oa_literature import (
    USER_AGENT,
    _request_with_resilience,
    normalize_doi,
    oa_download_allowed,
)
from src.stage1_store import load_paper_manifest


OUT = ROOT / "outputs" / "literature_v1_expansion_20260809"
QUARANTINE = ROOT / "paper" / "quarantine" / "baseline_pdf_recovery_20260809"


def _safe(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)[:100].strip("_") or "record"


def _status(paper_id: str) -> dict[str, Any]:
    path = ROOT / "data" / "deep_read" / paper_id / "extraction_status.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _locations(doi: str, session: requests.Session) -> list[dict[str, Any]]:
    response, _meta = _request_with_resilience(
        "get",
        f"https://api.openalex.org/works/https://doi.org/{normalize_doi(doi)}",
        source="OpenAlex-baseline-recovery",
        session=session,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout=20,
        max_attempts=1,
    )
    return _openalex_candidates_from_works([response.json()], "OpenAlex-baseline-recovery")


def _validate_pdf(content: bytes) -> tuple[bool, int, str]:
    if len(content) < 20_000 or not content.startswith(b"%PDF"):
        return False, 0, "NOT_A_SUBSTANTIVE_PDF"
    temporary = QUARANTINE / "_validation.tmp.pdf"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_bytes(content)
    try:
        with fitz.open(temporary) as document:
            pages = int(document.page_count)
        return pages >= 2, pages, "PDF_VALID" if pages >= 2 else "TOO_FEW_PAGES"
    except Exception as exc:
        return False, 0, f"PDF_PARSE_FAILED:{type(exc).__name__}"
    finally:
        temporary.unlink(missing_ok=True)


def recover(limit: int) -> list[dict[str, Any]]:
    rows = []
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    merged: dict[str, dict[str, Any]] = {}
    formal_ids: set[str] = set()
    for raw in load_paper_manifest(ROOT):
        paper_id = str(raw.get("paper_id") or "")
        if not paper_id:
            continue
        current = merged.setdefault(paper_id, {})
        for key, value in raw.items():
            if value not in (None, "", [], {}):
                current[key] = value
        if (
            raw.get("library_status") == "FORMAL"
            and raw.get("rag_status") == "INDEXED_STAGE3_UNIFIED"
        ):
            formal_ids.add(paper_id)
    formal = [merged[paper_id] for paper_id in sorted(formal_ids)]
    missing = []
    for paper in formal:
        status = _status(str(paper.get("paper_id") or ""))
        target = Path(str(status.get("source_pdf_path") or paper.get("canonical_pdf_path") or ""))
        if target and not target.is_file():
            missing.append((paper, status, target))
    for paper, status, target in missing[:limit or None]:
        paper_id = str(paper.get("paper_id") or "")
        doi = normalize_doi(str(paper.get("doi") or ""))
        expected_hash = str(status.get("file_hash_sha256") or paper.get("file_hash_sha256") or "").lower()
        expected_pages = int(status.get("real_page_count") or paper.get("real_page_count") or 0)
        result: dict[str, Any] = {
            "paper_id": paper_id,
            "title": str(paper.get("title") or ""),
            "doi": doi,
            "expected_sha256": expected_hash,
            "expected_pages": expected_pages,
            "target_path": str(target),
            "status": "NO_DOI",
            "attempted_urls": 0,
            "source_url": "",
            "actual_sha256": "",
            "actual_pages": 0,
            "detail": "",
        }
        if not doi:
            rows.append(result)
            continue
        try:
            candidates = _locations(doi, session)
        except Exception as exc:
            result["status"] = "METADATA_LOOKUP_FAILED"
            result["detail"] = f"{type(exc).__name__}:{exc}"[:300]
            rows.append(result)
            continue
        seen_urls = set()
        for candidate in candidates:
            url = str(candidate.get("pdf_url") or "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            allowed, reason = oa_download_allowed(candidate)
            if not allowed:
                result["detail"] = reason
                continue
            result["attempted_urls"] += 1
            try:
                response, _meta = _request_with_resilience(
                    "get",
                    url,
                    source="OA-baseline-recovery",
                    session=session,
                    timeout=30,
                    max_attempts=1,
                    allow_redirects=True,
                )
                content = response.content
            except Exception as exc:
                result["status"] = "DOWNLOAD_FAILED"
                result["detail"] = f"{type(exc).__name__}:{exc}"[:300]
                continue
            valid, pages, validation = _validate_pdf(content)
            actual_hash = hashlib.sha256(content).hexdigest()
            result.update({
                "source_url": url,
                "actual_sha256": actual_hash,
                "actual_pages": pages,
                "detail": validation,
            })
            if not valid:
                result["status"] = "PDF_INVALID"
                continue
            if actual_hash == expected_hash and (not expected_pages or pages == expected_pages):
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix + ".recovery.tmp")
                temporary.write_bytes(content)
                temporary.replace(target)
                result["status"] = "RESTORED_EXACT"
                break
            quarantine = QUARANTINE / f"{_safe(paper_id)}_{actual_hash[:16]}.pdf"
            quarantine.parent.mkdir(parents=True, exist_ok=True)
            if not quarantine.exists():
                quarantine.write_bytes(content)
            result["status"] = "LEGAL_VERSION_MISMATCH_QUARANTINED"
        rows.append(result)
        print(json.dumps({
            "paper_id": paper_id,
            "status": result["status"],
            "attempted_urls": result["attempted_urls"],
        }, ensure_ascii=False), flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = recover(args.limit)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "baseline_pdf_recovery.csv"
    fields = list(rows[0]) if rows else ["paper_id", "status"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "attempted": len(rows),
        "restored_exact": sum(row["status"] == "RESTORED_EXACT" for row in rows),
        "version_mismatch_quarantined": sum(row["status"] == "LEGAL_VERSION_MISMATCH_QUARANTINED" for row in rows),
        "remaining_missing_formal_pdfs": sum(
            not Path(str(_status(str(row.get("paper_id") or "")).get("source_pdf_path") or "")).is_file()
            for row in {str(row.get("paper_id") or ""): row for row in load_paper_manifest(ROOT)}.values()
            if row.get("library_status") == "FORMAL"
            and row.get("rag_status") == "INDEXED_STAGE3_UNIFIED"
        ),
        "report": str(path),
    }
    (OUT / "baseline_pdf_recovery.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
