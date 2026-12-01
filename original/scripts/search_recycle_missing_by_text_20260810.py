"""Read-only title/DOI fingerprint search for unresolved recycle-bin PDFs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parents[1]


def norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recycle-root", type=Path, required=True)
    args = parser.parse_args()
    unresolved = ROOT / "outputs" / "baseline_recovery_20260809" / "12_unresolved_missing_pdfs.csv"
    with unresolved.open(encoding="utf-8-sig", newline="") as handle:
        targets = list(csv.DictReader(handle))
    old_text_by_id = {}
    for target in targets:
        paper_id = str(target.get("paper_id") or "")
        page_path = ROOT / "data" / "deep_read" / paper_id / "page_records.jsonl"
        pieces = []
        if page_path.is_file():
            with page_path.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    pieces.append(str(row.get("page_text") or row.get("cleaned_text") or row.get("raw_text") or ""))
        old_text_by_id[paper_id] = norm(" ".join(pieces))
    results = []
    candidates = []
    for path in args.recycle_root.rglob("*"):
        try:
            if path.is_file() and 20_000 < path.stat().st_size < 150_000_000 and (
                path.suffix.lower() == ".pdf" or path.name.startswith("$R")
            ):
                candidates.append(path)
        except OSError:
            pass
    for index, path in enumerate(candidates, 1):
        try:
            with fitz.open(path) as document:
                pages = document.page_count
                relevant = [target for target in targets if int(target.get("expected_pages") or 0) == pages]
                if not relevant:
                    continue
                text = " ".join(document[p].get_text() for p in range(document.page_count))
        except Exception:
            continue
        normalized = norm(text[:50_000])
        for target in targets:
            title = norm(str(target.get("title") or ""))
            doi = norm(str(target.get("doi") or ""))
            title_prefix = " ".join(title.split()[:12])
            contained = title in normalized or title_prefix in normalized
            doi_found = bool(doi and doi in normalized)
            old_text = old_text_by_id.get(str(target.get("paper_id") or ""), "")
            old_tokens = set(old_text.split())
            new_tokens = set(normalized.split())
            token_containment = len(old_tokens & new_tokens) / max(1, len(old_tokens))
            # Compare the title with the best same-length prefix windows.
            words = normalized.split()
            size = max(4, len(title.split()))
            best = 0.0
            for start in range(0, min(len(words), 1200), max(1, size // 3)):
                window = " ".join(words[start : start + size + 4])
                best = max(best, SequenceMatcher(None, title, window).ratio())
            if contained or doi_found or best >= 0.72 or token_containment >= 0.72:
                results.append({
                    "paper_id": target.get("paper_id", ""),
                    "title": target.get("title", ""),
                    "doi": target.get("doi", ""),
                    "candidate_path": str(path),
                    "candidate_pages": pages,
                    "title_contained": contained,
                    "doi_found": doi_found,
                    "best_title_similarity": round(best, 6),
                    "old_text_token_containment": round(token_containment, 6),
                })
    output = {
        "pdfs_scanned": len(candidates),
        "targets": len(targets),
        "matches": sorted(results, key=lambda row: (row["paper_id"], -row["best_title_similarity"])),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
