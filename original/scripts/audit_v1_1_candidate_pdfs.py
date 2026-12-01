"""Audit downloaded v1.1 PDFs before any formal-corpus mutation."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import fitz

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset_versioning import load_active_dataset_manifest
from src.literature_discovery import normalize_title
from src.literature_sources.base import normalize_doi
from src.stage1_store import title_similarity, validate_pdf_bytes


STOPWORDS = {
    "about", "after", "alloy", "analysis", "based", "behavior", "behaviour", "effect", "effects",
    "fatigue", "from", "manufactured", "manufacturing", "material", "materials", "properties", "study",
    "their", "titanium", "using", "with",
}
TI64_PATTERN = re.compile(r"ti\s*[-–—]?\s*6\s*al\s*[-–—]?\s*4\s*v|ti6al4v|ti64|\btc4\b", re.I)
TITANIUM_PATTERN = re.compile(r"titanium|\bti[-–— ]?6al[-–— ]?4v\b|\bti64\b|\btc4\b", re.I)
FATIGUE_PATTERN = re.compile(r"fatigue|crack growth|crack propagation|da\s*/\s*dn|\bhcf\b|\bvhcf\b|paris regime|stress[- ]life", re.I)
LPBF_PATTERN = re.compile(r"l[- ]?pbf|lpbf|pbf[-–— ]?lb/?m|laser powder bed|selective laser melting|\bslm\b", re.I)
NEAR_PATTERN = re.compile(r"electron beam|\bebm\b|\bsebm\b|directed energy|\bded\b|waam|additive manufactur", re.I)
MECHANICS_PATTERN = re.compile(r"short crack|small crack|crack closure|delta\s*k|Δk|threshold|paris|kitagawa|el haddad|murakami|residual stress", re.I)
CENTRAL_TITLE_PATTERN = re.compile(
    r"fatigue|dwell fatigue|fatigue crack|crack growth|crack propagation|short crack|small crack|"
    r"fatigue limit|high cycle|very high cycle|\bhcf\b|\bvhcf\b|kitagawa|el haddad|paris regime",
    re.I,
)
CENTRAL_TEXT_PATTERN = re.compile(
    r"fatigue|fatigue crack|crack growth|crack propagation|short crack|small crack|"
    r"fatigue limit|high cycle|very high cycle|\bhcf\b|\bvhcf\b",
    re.I,
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _title_identity(title: str, text: str) -> tuple[float, int]:
    tokens = {
        token for token in re.findall(r"[a-z0-9]+", title.casefold())
        if len(token) >= 4 and token not in STOPWORDS
    }
    if not tokens:
        return 0.0, 0
    haystack = set(re.findall(r"[a-z0-9]+", text.casefold()))
    matched = len(tokens & haystack)
    return matched / len(tokens), matched


def _scope_ok(tier: str, text: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not TITANIUM_PATTERN.search(text):
        reasons.append("FULLTEXT_TITANIUM_SCOPE_MISSING")
    if not FATIGUE_PATTERN.search(text):
        reasons.append("FULLTEXT_FATIGUE_SCOPE_MISSING")
    if tier == "TIER1_CORE_DIRECT":
        if not TI64_PATTERN.search(text):
            reasons.append("TIER1_TI64_MISSING")
        if not LPBF_PATTERN.search(text):
            reasons.append("TIER1_LPBF_MISSING")
    elif tier == "TIER2_NEAR_DOMAIN":
        if not TI64_PATTERN.search(text):
            reasons.append("TIER2_TI64_MISSING")
        if not NEAR_PATTERN.search(text):
            reasons.append("TIER2_AM_PROCESS_MISSING")
    elif tier == "TIER3_FOUNDATIONAL_MECHANICS":
        if not TI64_PATTERN.search(text):
            reasons.append("TIER3_TI64_MISSING")
        if not MECHANICS_PATTERN.search(text):
            reasons.append("TIER3_MECHANICS_MISSING")
    else:
        reasons.append("OUT_OF_SCOPE_TIER")
    return not reasons, reasons


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/literature_expansion_v1_1/fulltext_gate")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rounds = [
        (
            "RECOVERY_350",
            ROOT / "outputs/literature_expansion_v1_1/candidate_recovery_round/candidate_registry_recovered.jsonl",
            ROOT / "outputs/literature_expansion_v1_1/candidate_recovery_round/download_attempts.jsonl",
            ROOT / "paper/incoming_v1_1",
        ),
        (
            "NEW_DISCOVERY",
            ROOT / "outputs/literature_expansion_v1_1/new_discovery_round/candidate_registry.jsonl",
            ROOT / "outputs/literature_expansion_v1_1/new_discovery_downloads/download_attempts.jsonl",
            ROOT / "paper/incoming_v1_1/new_discovery_downloads",
        ),
    ]
    active = load_active_dataset_manifest(ROOT).get("papers") or []
    active_hashes = {str(row.get("verified_sha256") or "").casefold() for row in active}
    active_dois = {normalize_doi(row.get("doi")) for row in active if normalize_doi(row.get("doi"))}
    active_titles = [str(row.get("title") or "") for row in active]

    records: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    seen_dois: dict[str, str] = {}
    seen_titles: dict[str, str] = {}
    for round_name, registry_path, attempts_path, incoming in rounds:
        candidates = {str(row.get("candidate_id") or ""): row for row in _jsonl(registry_path)}
        attempts = _jsonl(attempts_path)
        for attempt in attempts:
            if attempt.get("status") != "PDF_VALIDATED":
                continue
            candidate_id = str(attempt.get("candidate_id") or "")
            candidate = candidates.get(candidate_id) or {}
            path = incoming / str(attempt.get("local_candidate_file") or "")
            record: dict[str, Any] = {
                "round": round_name,
                "candidate_id": candidate_id,
                "title": str(candidate.get("title") or ""),
                "DOI": normalize_doi(candidate.get("DOI")),
                "tier": str(candidate.get("tier_candidate") or "UNASSIGNED"),
                "topic": list(candidate.get("topic") or []),
                "authors": list(candidate.get("authors") or []),
                "year": str(candidate.get("year") or "UNKNOWN"),
                "journal": str(candidate.get("journal") or "UNKNOWN"),
                "source_database": list(candidate.get("source_database") or []),
                "oa_status": str(candidate.get("OA_status") or "UNKNOWN"),
                "version_provenance": list(candidate.get("version_provenance") or []),
                "local_candidate_file": str(path),
                "sha256": "",
                "page_count": 0,
                "text_characters": 0,
                "title_token_match_ratio": 0.0,
                "title_token_matches": 0,
                "doi_found_in_fulltext": False,
                "fatigue_centrality_front_hits": 0,
                "fatigue_centrality_conclusion_hits": 0,
                "document_type": "REVIEW" if "review" in str(candidate.get("title") or "").casefold() else "ORIGINAL_OR_OTHER",
                "status": "REJECTED",
                "reasons": [],
            }
            reasons: list[str] = []
            if not path.is_file():
                reasons.append("CANDIDATE_FILE_MISSING")
                record["reasons"] = reasons
                records.append(record)
                continue
            digest = _sha256(path)
            record["sha256"] = digest
            if digest in active_hashes:
                reasons.append("HASH_DUPLICATE_ACTIVE_FORMAL")
            if digest in seen_hashes:
                reasons.append(f"HASH_DUPLICATE_CANDIDATE:{seen_hashes[digest]}")
            else:
                seen_hashes[digest] = f"{round_name}:{candidate_id}"
            if record["DOI"] and record["DOI"] in active_dois:
                reasons.append("DOI_DUPLICATE_ACTIVE_FORMAL")
            if record["DOI"] and record["DOI"] in seen_dois:
                reasons.append(f"DOI_DUPLICATE_CANDIDATE:{seen_dois[record['DOI']]}")
            elif record["DOI"]:
                seen_dois[record["DOI"]] = f"{round_name}:{candidate_id}"
            if record["title"] and any(title_similarity(record["title"], title) >= 0.94 for title in active_titles):
                reasons.append("TITLE_DUPLICATE_ACTIVE_FORMAL")
            normalized_candidate_title = normalize_title(record["title"])
            if normalized_candidate_title and normalized_candidate_title in seen_titles:
                reasons.append(f"TITLE_DUPLICATE_CANDIDATE:{seen_titles[normalized_candidate_title]}")
            elif normalized_candidate_title:
                seen_titles[normalized_candidate_title] = f"{round_name}:{candidate_id}"
            validation = validate_pdf_bytes(path.read_bytes())
            if not validation.get("pdf_valid"):
                reasons.append(f"PDF_DEEP_VALIDATION_FAILED:{validation.get('error') or 'UNKNOWN'}")
            try:
                with fitz.open(path) as document:
                    record["page_count"] = len(document)
                    page_texts = [page.get_text("text") for page in document]
            except Exception as exc:
                reasons.append(f"PDF_PARSE_FAILED:{type(exc).__name__}")
                page_texts = []
            fulltext = "\n".join(page_texts)
            record["text_characters"] = len(fulltext)
            if len(fulltext) < 2000:
                reasons.append("FULLTEXT_TOO_SPARSE")
            identity_text = "\n".join(page_texts[:5])
            ratio, matches = _title_identity(record["title"], identity_text)
            record["title_token_match_ratio"] = round(ratio, 4)
            record["title_token_matches"] = matches
            doi_token = record["DOI"].casefold()
            compact_text = re.sub(r"\s+", "", fulltext.casefold())
            record["doi_found_in_fulltext"] = bool(doi_token and doi_token in compact_text)
            min_ratio = 0.7 if matches < 4 else 0.55
            if not record["doi_found_in_fulltext"] and (matches < 2 or ratio < min_ratio):
                reasons.append("METADATA_PDF_IDENTITY_MISMATCH")
            front_text = "\n".join(page_texts[:4])
            conclusion_text = "\n".join(page_texts[-5:])
            front_hits = len(CENTRAL_TEXT_PATTERN.findall(front_text))
            conclusion_hits = len(CENTRAL_TEXT_PATTERN.findall(conclusion_text))
            record["fatigue_centrality_front_hits"] = front_hits
            record["fatigue_centrality_conclusion_hits"] = conclusion_hits
            if not CENTRAL_TITLE_PATTERN.search(record["title"]) and not (front_hits >= 8 and conclusion_hits >= 3):
                reasons.append("FATIGUE_NOT_CENTRAL_RESEARCH_QUESTION")
            _, scope_reasons = _scope_ok(record["tier"], f"{record['title']}\n{fulltext}")
            reasons.extend(scope_reasons)
            record["reasons"] = list(dict.fromkeys(reasons))
            if not record["reasons"]:
                record["status"] = "FULLTEXT_SCREENED"
            records.append(record)
            if len(records) % 20 == 0:
                print(f"FULLTEXT_AUDIT_PROGRESS {len(records)}", flush=True)

    audit_path = args.output / "candidate_fulltext_audit.jsonl"
    audit_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records), encoding="utf-8")
    accepted = [row for row in records if row["status"] == "FULLTEXT_SCREENED"]
    summary = {
        "pdf_validated_inputs": len(records),
        "unique_sha256": len({row["sha256"] for row in records if row["sha256"]}),
        "fulltext_screened": len(accepted),
        "rejected": len(records) - len(accepted),
        "tier_counts_screened": {tier: sum(row["tier"] == tier for row in accepted) for tier in sorted({row["tier"] for row in accepted})},
        "formal_accepted": 0,
        "formal_acceptance_performed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
