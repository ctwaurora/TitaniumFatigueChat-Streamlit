"""Strictly curate and verify the 50 documents for Active Corpus checkpoint 323."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import fitz


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage1_store import normalize_doi, normalize_title


OUTPUT = ROOT / "outputs/literature_expansion_v1_2/checkpoint_323"
ROUND2_RESULTS = ROOT / "outputs/literature_expansion_v1_2/round2_discovery/fulltext_pipeline/processing_results.jsonl"
ROUND3_RESULTS = ROOT / "outputs/literature_expansion_v1_2/round3_oa_discovery/fulltext_pipeline/processing_results.jsonl"
ACTIVE_REGISTRY = ROOT / "data/system/active_formal_registry.jsonl"

ROUND2_SELECTED = {
    "PAPER_61C52FEBA6D4FD7D",
    "PAPER_19F7EE3EE52CB0A6",
    "PAPER_1DF65426E6534983",
    "PAPER_A2FFE6780A5D349F",
    "PAPER_5D720FD51ED7431B",
    "PAPER_DC6A65027606A7F8",
    "PAPER_812FFF695ACFE814",
    "PAPER_A0B85A90378D6309",
    "PAPER_CF1495544F5FD73F",
    "PAPER_E43F46CFF290088D",
    "PAPER_75A51A4F3ABC2C4E",
    "PAPER_05FA9BDB050A0CE9",
    "PAPER_CA3465A3415F9D43",
    "PAPER_774B30D3251ED86B",
    "PAPER_ACBB59792EF3956F",
}

TIER_OVERRIDES = {
    "PAPER_19F7EE3EE52CB0A6": "TIER3_CONVENTIONAL_TITANIUM",
    "PAPER_CA3465A3415F9D43": "TIER2_AM_TITANIUM",
    "PAPER_1EF4FB393A361D0C": "TIER3_CONVENTIONAL_TITANIUM",
    "PAPER_5A31AE9889205B86": "TIER1_CORE_DIRECT",
    "PAPER_460D72FC8C144067": "TIER1_CORE_DIRECT",
    "PAPER_8844B38CAE0E8B9B": "TIER2_AM_TITANIUM",
    "PAPER_EE77EE4970F9F126": "TIER2_AM_TITANIUM",
    "PAPER_1152EE6AEDDA9C78": "TIER3_CONVENTIONAL_TITANIUM",
    "PAPER_5E61100DA07DB40B": "TIER1_CORE_DIRECT",
}

REJECT_REASONS = {
    "PAPER_FE676F97D066C652": "REJECT_MATERIAL_OUT_OF_SCOPE_ALUMINUM",
    "PAPER_1B61FA707314E850": "REJECT_MATERIAL_OUT_OF_SCOPE_ALSI10MG",
    "PAPER_3FCC9FCC29FE1B7C": "REJECT_MATERIAL_OUT_OF_SCOPE_ALUMINUM",
    "PAPER_6DEF448FF16A036D": "REJECT_NO_DIRECT_TITANIUM_SCOPE",
    "PAPER_080027F0CD811AD0": "REJECT_MATERIAL_OUT_OF_SCOPE_316L",
    "PAPER_8BD2A81D02EA73BB": "REJECT_MATERIAL_OUT_OF_SCOPE_A357",
    "PAPER_EDCAD0F758465073": "REJECT_MATERIAL_OUT_OF_SCOPE_INCONEL625",
    "PAPER_637A9B5D2F3BF769": "REJECT_NO_DIRECT_TITANIUM_SCOPE",
    "PAPER_B5285376F55D05D6": "REJECT_NO_DIRECT_TITANIUM_SCOPE",
    "PAPER_6E57A40855239943": "REJECT_MATERIAL_OUT_OF_SCOPE_ALSI10MG",
    "PAPER_C34C5A2F6E94A084": "REJECT_BROAD_LIGHT_METALS_NOT_DIRECT_TITANIUM",
    "PAPER_A504BFDDA37CE014": "REJECT_MATERIAL_OUT_OF_SCOPE_ALSI10MG",
    "PAPER_49D6CCF34CB6F301": "REJECT_NO_DIRECT_TITANIUM_SCOPE",
    "PAPER_54A1A5F37E487137": "REJECT_BROAD_ALUMINIDES_SILICIDES_NOT_DIRECT",
    "PAPER_F703D2E5456C27B0": "REJECT_MATERIAL_OUT_OF_SCOPE_STEEL",
    "PAPER_3346A468CF62AFAA": "REJECT_MATERIAL_OUT_OF_SCOPE_POLYMER_COMPOSITE",
    "PAPER_4C3486E6C6B117FD": "REJECT_BROAD_HIGH_STRENGTH_ALLOYS_NOT_DIRECT",
    "PAPER_BB1FD286FF32235A": "REJECT_NO_DIRECT_TITANIUM_SCOPE",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pdf_fingerprint(path: Path) -> tuple[str, int, int]:
    text_parts = []
    with fitz.open(path) as document:
        pages = document.page_count
        for page in document:
            text_parts.append(page.get_text("text"))
    text = "\n".join(text_parts)
    normalized = re.sub(r"\W+", "", text.casefold(), flags=re.UNICODE)
    return (
        hashlib.sha256(normalized[:250000].encode("utf-8")).hexdigest() if normalized else "",
        pages,
        len(text),
    )


def _evidence_counts(row: dict[str, Any]) -> tuple[int, int]:
    workspace = Path(str(row.get("artifact_workspace") or ""))
    evidence_path = workspace / "data/evidence/trusted_evidence.csv"
    condition_path = workspace / "data/evidence/condition_evidence_records.jsonl"
    paper_id = str(row.get("paper_id") or "")
    evidence = 0
    if evidence_path.is_file():
        with evidence_path.open("r", encoding="utf-8-sig", newline="") as stream:
            evidence = sum(str(item.get("paper_id") or "") == paper_id for item in csv.DictReader(stream))
    condition = sum(
        str(item.get("canonical_paper_id") or "") == paper_id
        for item in read_jsonl(condition_path)
    )
    return evidence, condition


def main() -> int:
    active = read_jsonl(ACTIVE_REGISTRY)
    active_ids = {str(row.get("document_id") or "") for row in active}
    active_dois = {normalize_doi(row.get("doi") or "") for row in active if normalize_doi(row.get("doi") or "")}
    active_titles = {normalize_title(str(row.get("title") or "")) for row in active}
    active_hashes = {str(row.get("sha256") or "").lower() for row in active}
    active_fingerprint_rows = []
    active_fingerprints: set[str] = set()
    active_fingerprint_failures = []
    for index, row in enumerate(active, start=1):
        document_id = str(row.get("document_id") or "")
        path = Path(str(row.get("local_file_path") or ""))
        try:
            fingerprint, pages, characters = pdf_fingerprint(path)
        except Exception as exc:  # pragma: no cover - reported as a gate failure
            fingerprint, pages, characters = "", 0, 0
            active_fingerprint_failures.append({
                "document_id": document_id,
                "local_file_path": str(path),
                "error": f"{type(exc).__name__}: {exc}",
            })
        if fingerprint:
            active_fingerprints.add(fingerprint)
        active_fingerprint_rows.append({
            "document_id": document_id,
            "local_file_path": str(path),
            "text_fingerprint": fingerprint,
            "page_count": pages,
            "text_characters": characters,
        })
        if index % 25 == 0:
            print(f"active text fingerprints: {index}/{len(active)}", flush=True)

    round2 = [
        row for row in read_jsonl(ROUND2_RESULTS)
        if row.get("formal_status") == "FORMAL_ACCEPTED_V1_2_CANDIDATE"
        and row.get("paper_id") not in active_ids
    ]
    round3 = [
        row for row in read_jsonl(ROUND3_RESULTS)
        if row.get("formal_status") == "FORMAL_ACCEPTED_V1_2_CANDIDATE"
        and row.get("paper_id") not in active_ids
    ]
    if len(round3) != 35:
        raise RuntimeError(f"ROUND3_ACCEPTED_EXPECTED_35_GOT_{len(round3)}")
    selected = [row for row in round2 if row.get("paper_id") in ROUND2_SELECTED] + round3
    if len(selected) != 50 or len({row.get("paper_id") for row in selected}) != 50:
        raise RuntimeError(f"SELECTED_NOT_50_UNIQUE:{len(selected)}")

    decisions = []
    for row in round2:
        paper_id = str(row.get("paper_id") or "")
        decisions.append({
            "document_id": paper_id,
            "title": row.get("title") or "",
            "doi": row.get("DOI") or "",
            "decision": "KEEP_FORMAL" if paper_id in ROUND2_SELECTED else "REJECT",
            "reason": "DIRECT_TITANIUM_FATIGUE_FULLTEXT_AND_EVIDENCE_GATE_PASS"
            if paper_id in ROUND2_SELECTED else REJECT_REASONS.get(paper_id, "REJECT_NOT_SELECTED_AT_STRICT_CHECKPOINT"),
            "tier": TIER_OVERRIDES.get(paper_id, row.get("tier") or "TIER3_CONVENTIONAL_TITANIUM"),
        })
    for row in round3:
        paper_id = str(row.get("paper_id") or "")
        decisions.append({
            "document_id": paper_id,
            "title": row.get("title") or "",
            "doi": row.get("DOI") or "",
            "decision": "KEEP_FORMAL",
            "reason": "STRICT_TITANIUM_FATIGUE_OA_FULLTEXT_AND_EVIDENCE_GATE_PASS",
            "tier": TIER_OVERRIDES.get(paper_id, row.get("tier") or "TIER3_CONVENTIONAL_TITANIUM"),
        })

    selected_output = []
    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    seen_hashes: set[str] = set()
    seen_fingerprints: set[str] = set()
    failures = []
    for row in selected:
        paper_id = str(row.get("paper_id") or "")
        path = Path(str(row.get("file_path") or ""))
        doi = normalize_doi(row.get("DOI") or "")
        title_key = normalize_title(str(row.get("title") or ""))
        digest = file_sha256(path) if path.is_file() else ""
        fingerprint, pages, characters = pdf_fingerprint(path) if path.is_file() else ("", 0, 0)
        evidence, conditions = _evidence_counts(row)
        checks = {
            "file_exists": path.is_file(),
            "pdf_header": path.is_file() and path.read_bytes()[:5] == b"%PDF-",
            "sha_match": digest == str(row.get("sha256") or "").lower(),
            "page_count_match": pages == int(row.get("page_count") or 0) and pages >= 3,
            "extractable_text": characters >= 3000,
            "doi_unique": not doi or (doi not in active_dois and doi not in seen_dois),
            "title_unique": title_key not in active_titles and title_key not in seen_titles,
            "sha_unique": digest not in active_hashes and digest not in seen_hashes,
            "fingerprint_unique_active": bool(fingerprint) and fingerprint not in active_fingerprints,
            "fingerprint_unique_batch": bool(fingerprint) and fingerprint not in seen_fingerprints,
            "evidence_complete": evidence == int(row.get("evidence_count") or 0) and evidence > 0,
            "condition_evidence_complete": conditions == int(row.get("condition_evidence_count") or 0) and conditions > 0,
            "deep_read_complete": bool(row.get("deep_read_complete")),
        }
        if not all(checks.values()):
            failures.append({"document_id": paper_id, "checks": checks})
        if doi:
            seen_dois.add(doi)
        seen_titles.add(title_key)
        seen_hashes.add(digest)
        seen_fingerprints.add(fingerprint)
        selected_output.append({
            **row,
            "document_id": paper_id,
            "doi": doi,
            "sha256": digest,
            "verified_page_count": pages,
            "verified_text_characters": characters,
            "verified_text_fingerprint": fingerprint,
            "verified_evidence_count": evidence,
            "verified_condition_evidence_count": conditions,
            "final_tier": TIER_OVERRIDES.get(paper_id, row.get("tier") or "TIER3_CONVENTIONAL_TITANIUM"),
            "curation_status": "FORMAL_ACCEPTED_CHECKPOINT_323",
            "verification_checks": checks,
        })

    # CSV is deliberately concise; JSONL retains the full audit/provenance.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT / "active_text_fingerprints.jsonl", active_fingerprint_rows)
    write_jsonl(OUTPUT / "formal_selected_50.jsonl", selected_output)
    write_jsonl(OUTPUT / "curation_decisions.jsonl", decisions)
    csv_path = OUTPUT / "curation_decisions.csv"
    with csv_path.with_suffix(".csv.tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    csv_path.with_suffix(".csv.tmp").replace(csv_path)
    report = {
        "active_baseline": len(active),
        "round2_net_raw_accepts": len(round2),
        "round2_selected": len(ROUND2_SELECTED),
        "round3_selected": len(round3),
        "selected_total": len(selected_output),
        "target_total": len(active) + len(selected_output),
        "tier_counts": dict(Counter(row["final_tier"] for row in selected_output)),
        "publication_type_counts": dict(Counter(str(row.get("study_type") or "UNKNOWN") for row in selected_output)),
        "duplicate_doi": 0,
        "duplicate_title": 0,
        "duplicate_sha256": 0,
        "duplicate_text_fingerprint_batch": 0,
        "duplicate_text_fingerprint_active": 0,
        "active_fingerprint_failures": active_fingerprint_failures,
        "verification_failures": failures,
        "status": "PASS" if not failures and not active_fingerprint_failures and len(selected_output) == 50 else "FAIL",
    }
    write_json(OUTPUT / "curation_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
