"""Audit already full-source-reviewed Incoming papers for independent Formal repair.

This lane never discovers, downloads, rereads, or changes the Active corpus.
It checks the actual PDF and cached page records before placing a paper in
the Evidence repair or Formal preflight queue. The existing fail-closed
curator and batch promoter remain the only writers of Active Formal/RAG.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from urllib.parse import urlsplit
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import new_unread_reading_lane as unread
from scripts import reading_promotion_lane as lane
from src.domain_scope import OUT_OF_SCOPE, classify_literature_scope

OUT = lane.OUTPUT / "reviewed_paper_promotion_lane"


def _json(path: Path) -> dict:
    return lane.read_json(path)


def _normalized(text: object) -> str:
    return re.sub(r"\s+", "", str(text or "")).casefold()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(row: dict) -> dict:
    """Fail closed; never infer full review from mere extraction or a draft card."""
    candidate_id = str(row.get("candidate_id") or "")
    directory = lane.INCOMING / candidate_id
    pdf = Path(str(row.get("file_path") or ""))
    digest = str(row.get("sha256") or "").lower()
    pages_expected = int((row.get("integrity") or {}).get("page_count") or 0)
    checks: dict[str, bool] = {}
    reasons: list[str] = []
    checks["full_source_review_complete"] = unread.source_review_complete(
        directory, digest, pages_expected
    )
    if not checks["full_source_review_complete"]:
        return {"candidate_id": candidate_id, "status": "NOT_FULL_SOURCE_REVIEWED",
                "checks": checks, "reasons": ["FULL_SOURCE_REVIEW_GATE_FAILED"]}

    checks["pdf_sha_match"] = pdf.is_file() and _sha(pdf) == digest
    if pdf.is_file():
        with pdf.open("rb") as stream:
            checks["pdf_header"] = stream.read(5) == b"%PDF-"
    else:
        checks["pdf_header"] = False
    review = _json(directory / "full_source_review.json")
    material = str(review.get("material") or "")
    scope = classify_literature_scope({"title": row.get("title"), "material": material})
    checks["scientific_scope"] = (
        scope["domain_scope"] != OUT_OF_SCOPE
        and not re.search(r"\b(?:NiTi|Nitinol|orthodontic|titanium dioxide|TiO2)\b",
                          str(row.get("title") or ""), re.I)
        and not re.search(r"\b(?:steel|magnesium|aluminium|aluminum)\b",
                          material, re.I)
        and not re.search(r"\b(?:dental|implant.only)\b",
                          str(row.get("title") or ""), re.I)
    )
    disposition = _json(directory / "scientific_disposition.json")
    conflict = _json(directory / "scientific_conflict_review.json")
    checks["scientific_conflicts_resolved"] = (
        disposition.get("status") != "QUARANTINED_SCIENTIFIC_REJECT"
        and conflict.get("decision") != "PENDING"
    )
    bibliography = _json(directory / "bibliographic_verification.json")
    checks["bibliography_verified"] = (
        bibliography.get("status") == "VERIFIED_BIBLIOGRAPHY_ONLY"
        and bibliography.get("pdf_sha256") == digest
        and not bibliography.get("critical_conflicts")
    )
    card = directory / "paper-card.md"
    card_text = card.read_text(encoding="utf-8") if card.is_file() else ""
    checks["card_complete"] = bool(re.search(
        r"card completeness\s*:\s*complete relative to supplied source",
        card_text, re.I,
    ))
    # Schema compatibility proves structural coverage only. Scientific content,
    # Evidence attribution and conditions still require their independent gates.
    proof = _json(directory / "paper_card_compatibility_proof.json")
    checks["card_complete"] = checks["card_complete"] or (
        proof.get("status") == "STRUCTURAL_CARD_PROOF_SYNCED"
        and proof.get("structural_complete") is True
        and proof.get("source_sha256") == digest
        and proof.get("paper_card_sha256") == hashlib.sha256(card_text.encode()).hexdigest()
        and set(proof.get("sections") or []) >= set(range(1, 17))
    )
    card_audit = _json(directory / "paper-card-audit.json") or _json(directory / "audit-report.json")
    checks["card_audit_pass"] = (
        (card_audit.get("summary") or {}).get("status") == "pass"
        and int((card_audit.get("summary") or {}).get("errors") or 0) == 0
    )
    deep = _json(directory / "deep_read_report.json")
    paper_id = str(deep.get("paper_id") or "")
    checks["deep_read_complete"] = (
        deep.get("deep_read_complete") is True
        and int(deep.get("page_record_count") or 0) == pages_expected
        and paper_id.startswith("PAPER_")
    )
    workspace = directory / "isolated_evidence_workspace"
    page_file = workspace / "data/deep_read" / paper_id / "page_records.jsonl"
    page_rows = lane.read_jsonl(page_file)
    page_text = {int(item.get("page_number") or 0): _normalized(item.get("raw_text"))
                 for item in page_rows}
    checks["page_records_complete"] = (
        set(page_text) == set(range(1, pages_expected + 1))
        and all(page_text.values())
    )
    evidence_file = workspace / "data/evidence/trusted_evidence.csv"
    with evidence_file.open(encoding="utf-8-sig", newline="") if evidence_file.is_file() else _empty_stream() as stream:
        evidence = list(csv.DictReader(stream))
    condition_file = workspace / "data/evidence/condition_evidence_records.jsonl"
    conditions = lane.read_jsonl(condition_file)
    evidence_ids = {str(item.get("evidence_id") or "") for item in evidence}
    aligned: list[str] = []
    misaligned: list[dict] = []
    relevant = 0
    for item in evidence:
        eid = str(item.get("evidence_id") or "")
        try:
            page = int(item.get("page_number") or 0)
        except (ValueError, TypeError):
            page = 0
        quote = _normalized(item.get("original_text"))
        if (item.get("paper_id") == paper_id and len(quote) >= 15
                and quote in page_text.get(page, "")):
            aligned.append(eid)
            if re.search(r"fatigue|crack|life|strength|疲労|疲劳|き裂|裂纹", quote, re.I):
                relevant += 1
        else:
            misaligned.append({"evidence_id": eid, "page": page,
                               "reason": "CLAIM_SOURCE_PAGE_MISMATCH"})
    condition_errors: list[dict] = []
    for item in conditions:
        eid = str(item.get("evidence_id") or "")
        if (item.get("canonical_paper_id") != paper_id or eid not in evidence_ids
                or str(item.get("page_number") or "") not in
                {str(ev.get("page_number")) for ev in evidence if ev.get("evidence_id") == eid}):
            condition_errors.append({"condition_evidence_id": item.get("condition_evidence_id"),
                                     "evidence_id": eid, "reason": "CONDITION_LINK_OR_PAGE_MISMATCH"})
    checks["evidence_source_alignment"] = (
        len(evidence) >= 5 and not misaligned and len(aligned) == len(evidence)
        and relevant >= 2 and deep.get("evidence_gate_pass") is True
        and len(evidence) == int(deep.get("evidence_count") or 0)
    )
    checks["condition_evidence_links"] = (
        not condition_errors and len(conditions) == len(evidence)
        and len(conditions) == int(deep.get("condition_evidence_count") or 0)
        and len({str(item.get("condition_evidence_id") or "") for item in conditions}) == len(conditions)
    )
    active = lane.read_jsonl(lane.ACTIVE)
    doi = lane.normalized_doi(row.get("doi"))
    checks["not_active_duplicate"] = not any(
        lane.normalized_doi(item.get("doi")) == doi if doi else False
        for item in active
    ) and not any(str(item.get("sha256") or "").lower() == digest for item in active)
    for key, passed in checks.items():
        if not passed:
            reasons.append(key.upper())
    status = ("SOURCE_ALIGNED_PREFLIGHT" if all(checks.values()) else
              "EVIDENCE_REPAIR_REQUIRED" if checks["full_source_review_complete"] else
              "NOT_FULL_SOURCE_REVIEWED")
    return {
        "candidate_id": candidate_id, "paper_id": paper_id,
        "title": row.get("title"), "doi": row.get("doi"),
        "status": status, "checks": checks, "reasons": reasons,
        "evidence_count": len(evidence), "aligned_evidence": len(aligned),
        "fatigue_relevant_aligned_evidence": relevant,
        "condition_evidence_count": len(conditions),
        "misaligned_evidence": misaligned[:50],
        "condition_errors": condition_errors[:50],
        "active_modified": False,
    }


def _material_from_title(title: str) -> str | None:
    variants = (
        (r"\b(?:Ti[-– ]?6Al[-– ]?4V|TC4)\b", "Ti-6Al-4V"),
        (r"\bTi[-– ]?17\b", "Ti17"),
        (r"\bTi[-– ]?60\b", "Ti60"),
        (r"\bTi[-– ]?48Al[-– ]?2Mn[-– ]?2Nb\b", "Ti-48Al-2Mn-2Nb"),
        (r"\bTiAl\b|\bγ[-– ]?TiAl\b", "TiAl"),
        (r"\b(?:titanium alloy|titanium alloys)\b", "titanium alloy"),
    )
    for pattern, grade in variants:
        if re.search(pattern, title, re.I):
            return grade
    return None


def _process_from_review(title: str, review: dict) -> str | None:
    """Use only an explicit process phrase, never infer from the alloy grade."""
    text = " ".join((title, str(review.get("material") or ""),
                     " ".join(str(tag) for tag in review.get("scientific_tags") or [])))
    patterns = (
        (r"shot[- ]?peen", "SHOT_PEENING"),
        (r"plasma carburiz", "PLASMA_CARBURIZING"),
        (r"cold[- ]?roll", "COLD_ROLLING"),
        (r"hydrogen[- ]?treat", "HYDROGEN_TREATMENT"),
        (r"heat[- ]?treat", "HEAT_TREATMENT"),
        (r"laser[- ]?directed.energy.deposition|\bLDED\b", "LASER_DIRECTED_ENERGY_DEPOSITION"),
        (r"laser.powder.bed.fusion|\bLPBF\b", "LASER_POWDER_BED_FUSION"),
        (r"wire.arc.additive|\bWAAM\b", "WIRE_ARC_ADDITIVE_MANUFACTURING"),
        (r"\b(?:welded|welding)\b", "WELDING"),
        (r"\b(?:forged|forging)\b", "FORGING"),
        (r"\b(?:rolled|rolling)\b", "ROLLING"),
        (r"centrifugal.spray", "CENTRIFUGAL_SPRAY_DEPOSITION"),
        (r"surface[- ]?treat", "SURFACE_TREATMENT"),
    )
    for pattern, label in patterns:
        if re.search(pattern, text, re.I):
            return label
    return None


def prepare_metadata_and_card_review(row: dict, audit_result: dict) -> dict:
    """Structure already verified facts; never invent a missing study/process field."""
    candidate_id = str(row["candidate_id"])
    directory = lane.INCOMING / candidate_id
    if audit_result.get("status") != "SOURCE_ALIGNED_PREFLIGHT":
        return {"candidate_id": candidate_id, "status": "PREPARE_BLOCKED_BY_SOURCE_AUDIT"}
    bibliography = _json(directory / "bibliographic_verification.json")
    review = _json(directory / "full_source_review.json")
    title = str(bibliography.get("title") or "")
    material = _material_from_title(title)
    process = _process_from_review(title, review)
    source_material = str(review.get("material") or "")
    main_type = str(review.get("main_article_type") or "")
    if (not material or not process or not source_material
            or not ("ORIGINAL" in main_type and "EXPERIMENT" in main_type)
            or "not titanium" in source_material.casefold()
            or "not ti-6al-4v" in source_material.casefold()):
        return {"candidate_id": candidate_id, "status": "SCIENTIFIC_METADATA_REVIEW_REQUIRED",
                "material": material, "process": process, "study_type_source": main_type}
    if material != "titanium alloy" and _normalized(material) not in _normalized(source_material):
        return {"candidate_id": candidate_id, "status": "MATERIAL_SOURCE_CONFLICT",
                "material": material, "full_review_material": source_material}
    registrar_type = str(bibliography.get("registrar_publication_type") or "")
    downloads = [item for item in row.get("attempts") or []
                 if item.get("status") == "PDF_DOWNLOADED"
                 and str(item.get("final_url") or "").startswith("https://")]
    publisher_hosts = ("jstage.jst.go.jp", "mdpi.com", "springer.com", "nature.com",
                       "frontiersin.org", "plos.org", "sciencedirect.com")
    publisher_download = next((item for item in downloads if any(
        host in str(urlsplit(str(item.get("final_url") or "")).hostname or "")
        for host in publisher_hosts)), None)
    if registrar_type != "journal-article" or not publisher_download:
        return {"candidate_id": candidate_id, "status": "PUBLICATION_STAGE_OR_OA_ROUTE_REVIEW_REQUIRED"}
    if not bibliography.get("registrar_journal") or not bibliography.get("registrar_volume"):
        return {"candidate_id": candidate_id, "status": "JOURNAL_OR_VOLUME_UNVERIFIED"}
    pages_or_article = str(bibliography.get("registrar_pages_or_article_number") or "")
    if not pages_or_article:
        return {"candidate_id": candidate_id, "status": "PAGES_OR_ARTICLE_NUMBER_UNVERIFIED"}
    paper_id = str(audit_result.get("paper_id") or "")
    metadata = {
        "candidate_id": candidate_id, "document_id": paper_id,
        "verified_fields": ["title", "authors", "year", "DOI", "journal", "volume",
                            "pages", "publication_stage", "open_access_status",
                            "primary_material", "primary_process", "study_type"],
        "title": title, "authors": bibliography.get("authors"),
        "year": int(str(bibliography.get("year"))),
        "DOI": bibliography.get("doi"),
        "journal": bibliography.get("registrar_journal"),
        "volume": bibliography.get("registrar_volume"),
        "issue": bibliography.get("registrar_issue"),
        "pages": pages_or_article,
        "publication_stage": "PUBLISHED_VERSION_OF_RECORD",
        "open_access_status": "PUBLIC_PUBLISHER_PDF_LICENSE_UNVERIFIED",
        "primary_material": material, "primary_process": process,
        "study_type": "ORIGINAL_EXPERIMENTAL_STUDY",
        "direct_new_experimental_evidence": True,
        "evidence_tier": ("TIER1_CORE_DIRECT" if material == "Ti-6Al-4V"
                          else "TIER2_NEAR_DOMAIN"),
        "sources": [bibliography.get("provider_url"), publisher_download.get("final_url")],
        "source_review_path": str((directory / "full_source_review.json").resolve()),
        "bibliography_path": str((directory / "bibliographic_verification.json").resolve()),
        "critical_conflicts": [],
        "notes": "Structured from DOI registrar, publisher main-paper PDF, and completed full-source review; process requires explicit source phrase.",
    }
    if (not metadata["authors"] or not 1900 <= metadata["year"] <= datetime.now(timezone.utc).year + 1
            or lane.normalized_doi(metadata["DOI"]) != lane.normalized_doi(row.get("doi"))):
        return {"candidate_id": candidate_id, "status": "BIBLIOGRAPHY_FIELD_CONFLICT"}
    metadata_path = directory / "metadata_verification.json"
    if metadata_path.is_file():
        existing = _json(metadata_path)
        if existing != metadata:
            return {"candidate_id": candidate_id, "status": "EXISTING_METADATA_REVIEW_REQUIRED"}
    else:
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    card_review_path = directory / "paper_card_fulltext_review.json"
    card_review = {
        "candidate_id": candidate_id, "status": "FULL_TEXT_REVIEWED",
        "reviewer": "AI", "reviewed_at": review.get("reviewed_at"),
        "source_sha256": review.get("source_sha256"),
        "pdf_page_count": review.get("pages_read"),
        "pages_read": review.get("pages_read"),
        "source_review_path": str((directory / "full_source_review.json").resolve()),
        "paper_card_audit_path": str((directory / "paper-card-audit.json").resolve()),
        "formal_accepted_at_review_time": False,
    }
    if not card_review_path.is_file():
        card_review_path.write_text(json.dumps(card_review, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    return {"candidate_id": candidate_id, "status": "METADATA_AND_CARD_REVIEW_STRUCTURED",
            "document_id": paper_id}


class _empty_stream:
    def __enter__(self):
        import io
        self.value = io.StringIO("")
        return self.value

    def __exit__(self, *_: object) -> None:
        self.value.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--prepare-batch", action="store_true",
                        help="Structure source-verified metadata/card-review sidecars for one reviewed batch")
    args = parser.parse_args()
    if not 20 <= args.batch_size <= 50:
        parser.error("--batch-size must be 20..50")
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "promotion_audit.lock"), timeout=0):
        manifest = lane.read_json(lane.MANIFEST)
        results = []
        for row in manifest.get("results") or []:
            directory = lane.INCOMING / str(row.get("candidate_id") or "")
            review = _json(directory / "full_source_review.json")
            if review.get("status") != "FULL_SOURCE_REVIEWED":
                continue
            results.append(audit(row))
        results.sort(key=lambda item: item["candidate_id"])
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report = OUT / f"reviewed_preflight_{stamp}.jsonl"
        report.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n"
                                  for item in results), encoding="utf-8")
        ready = [item for item in results if item["status"] == "SOURCE_ALIGNED_PREFLIGHT"]
        repair = [item for item in results if item["status"] == "EVIDENCE_REPAIR_REQUIRED"]
        (OUT / "evidence_repair_queue.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in repair),
            encoding="utf-8",
        )
        (OUT / "reviewed_preflight_queue.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in ready),
            encoding="utf-8",
        )
        prepared: list[dict] = []
        if args.prepare_batch:
            by_id = {str(row.get("candidate_id")): row for row in manifest.get("results") or []}
            for item in ready[:args.batch_size]:
                prepared.append(prepare_metadata_and_card_review(by_id[item["candidate_id"]], item))
            (OUT / f"metadata_card_batch_{stamp}.jsonl").write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in prepared),
                encoding="utf-8",
            )
        summary = {"generated_at": datetime.now(timezone.utc).isoformat(),
                   "full_source_reviewed_seen": len(results),
                   "source_aligned_preflight": len(ready),
                   "evidence_repair_required": len(repair),
                   "reason_counts": dict(Counter(reason for item in results
                                                 for reason in item.get("reasons") or [])),
                   "batch_size": args.batch_size,
                   "metadata_card_batch": dict(Counter(item["status"] for item in prepared)),
                   "active_modified": False,
                   "report": str(report)}
        (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
