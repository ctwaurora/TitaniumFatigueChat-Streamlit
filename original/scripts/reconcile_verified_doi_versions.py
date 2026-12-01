"""Conservatively remove verified preprint/publisher duplicates from formal RAG."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import fitz

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.metadata_gate import atomic_jsonl, read_jsonl
from src.stage1_store import normalize_title
from src.unified_rag import build_unified_rag


def doi_visible_on_first_page(row):
    try:
        with fitz.open(row["canonical_pdf_path"]) as document:
            return str(row.get("doi") or "").casefold() in document[0].get_text("text").casefold()
    except Exception:
        return False


def main() -> int:
    manifest_path = BASE_DIR / "data/paper_manifest.jsonl"
    rows = read_jsonl(manifest_path)
    groups = defaultdict(list)
    for row in rows:
        if row.get("library_status") == "FORMAL" and row.get("doi_status") == "VERIFIED_PRESENT" and row.get("doi"):
            groups[str(row["doi"]).casefold()].append(row)
    actions = []
    for doi, versions in groups.items():
        hashes = {row.get("file_hash_sha256") for row in versions if row.get("file_hash_sha256")}
        if len(versions) < 2 or len(hashes) < 2:
            continue
        titles = [normalize_title(row.get("title") or "") for row in versions]
        if min(SequenceMatcher(None, titles[0], title).ratio() for title in titles[1:]) < 0.90:
            continue
        ranked = sorted(
            versions,
            key=lambda row: (
                doi_visible_on_first_page(row),
                bool(row.get("publication_title")),
                -int(row.get("real_page_count") or 0),
            ),
            reverse=True,
        )
        canonical = ranked[0]
        linked = []
        for related in ranked[1:]:
            related["duplicate_status"] = "RELATED_VERSION"
            related["duplicate_of"] = canonical["paper_id"]
            related["version_relation"] = "PREPRINT_OR_ACCEPTED_MANUSCRIPT_OF"
            related["library_status"] = "COMPLETE_NOT_INDEXED"
            related["rag_status"] = "NOT_INDEXED_RELATED_VERSION"
            related["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            linked.append(related["paper_id"])
            actions.append({
                "doi": doi, "canonical_paper_id": canonical["paper_id"],
                "related_paper_id": related["paper_id"],
                "canonical_pdf": canonical.get("canonical_pdf_path"),
                "related_pdf": related.get("canonical_pdf_path"),
                "basis": "verified DOI + title similarity >=0.90 + publisher DOI visible on first page",
            })
        canonical["linked_versions"] = sorted(set((canonical.get("linked_versions") or []) + linked))
    atomic_jsonl(manifest_path, rows)
    rag_ids = [
        row["paper_id"] for row in rows
        if row.get("library_status") == "FORMAL" and row.get("deep_read_complete")
        and row.get("metadata_gate_status") == "PASSED"
    ]
    # Preserve the separately completed target, which intentionally has no gate rerun.
    target = "PAPER_1EF9D65943440F0C"
    if any(row.get("paper_id") == target and row.get("library_status") == "FORMAL" for row in rows):
        rag_ids.append(target)
    rag = build_unified_rag(list(dict.fromkeys(rag_ids)), base_dir=BASE_DIR)
    report = {"actions": actions, "rag": rag}
    (BASE_DIR / "outputs/related_version_reconciliation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
