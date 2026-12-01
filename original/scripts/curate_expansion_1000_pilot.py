"""Fail-closed curation of a downloaded OA pilot paper for Active promotion.

This only writes a private selected JSONL and audit report. It does not mutate
Active. The generic promoter must pass its own preflight before any apply.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.curate_active_checkpoint_323 import pdf_fingerprint
from src.stage1_store import normalize_doi, normalize_title

PILOT = ROOT / "paper/incoming/expansion_1000/oa_pilot_20260925"
REGISTRY = ROOT / "data/system/active_formal_registry.jsonl"
REQUIRED_METADATA = {
    "title", "authors", "year", "DOI", "journal", "volume",
    "publication_stage", "open_access_status",
    "primary_material", "primary_process", "study_type",
}


def phase_statuses(checks: dict[str, bool], full_source_review: dict,
                   mapping_gate: dict, rag_pending: bool) -> dict[str, str]:
    """Keep reading, scientific proof and publication outcomes independent."""
    reading = (
        "FULL_SOURCE_REVIEWED"
        if full_source_review.get("status") in {"FULL_SOURCE_REVIEWED", "FULL_SOURCE_REVIEW_COMPLETE"}
        and full_source_review.get("scientific_review_complete") is True
        and checks.get("full_source_review_complete") is True
        else "READING_INCOMPLETE"
    )
    science_checks = ("evidence_gate_pass", "condition_evidence_complete",
                      "full_source_evidence_repair_resolved", "structured_mapping_proof_valid")
    if mapping_gate.get("pass") is True and all(checks.get(key) is True for key in science_checks):
        science = ("V4_CLAIM_COVERAGE_VERIFIED" if mapping_gate.get("rule_version") ==
                   "formal-claim-experiment-provenance-v4.1" else
                   "LEGACY_EVIDENCE_GATE_PASS_ATTRIBUTION_NOT_V4_VERIFIED")
    else:
        science = "SCIENTIFIC_PROOF_PENDING_OR_BLOCKED"
    if rag_pending:
        publication = "STAGED_RETRIEVAL_PENDING"
    elif checks.get("staged_rag_retrieval_pass") is True:
        publication = "RETRIEVAL_VERIFIED_PENDING_FORMAL_TRANSACTION"
    else:
        publication = "RETRIEVAL_NOT_VERIFIED"
    return {"reading": reading, "scientific_evidence": science,
            "index_and_publication": publication}


def persist_shadow_phase(path: Path, payload: dict, *, jsonl: bool = False) -> None:
    """Write only changed isolated shadow state; never touch source artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         indent=None if jsonl else 2) + "\n"
    if path.is_file() and path.read_text(encoding="utf-8") == encoded:
        return
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_rows(path: Path, field: str, paper_id: str) -> int:
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return sum(row.get(field) == paper_id for row in csv.DictReader(stream))
    return sum(row.get(field) == paper_id for row in read_jsonl(path))


def cached_fingerprint(path: Path, records: Path, expected_pages: int) -> tuple[str, int, int]:
    """Reuse persisted extraction; never open/reparse a reviewed PDF."""
    rows = read_jsonl(records)
    pages = {int(r.get("page_number") or 0): str(r.get("raw_text") or "") for r in rows}
    # Legacy extraction explicitly records an empty trailing publisher page.
    # It participates as empty text, exactly as the original parser fingerprint;
    # absent/unaccounted pages still fail. This grants no scientific-read proof.
    accounted_empty = {int(r.get("page_number") or 0) for r in rows if r.get("parse_status") == "EMPTY_PAGE"}
    if (set(pages) != set(range(1, expected_pages + 1))
            or any(not text and number not in accounted_empty for number, text in pages.items())):
        raise RuntimeError(f"CACHED_FULLTEXT_INCOMPLETE:{path.name}")
    text = "\n".join(pages[i] for i in range(1, expected_pages + 1))
    normalized = re.sub(r"\W+", "", text.casefold(), flags=re.UNICODE)
    return hashlib.sha256(normalized[:250000].encode()).hexdigest(), expected_pages, len(text)


def load_active_context(*, cached_only: bool = False) -> dict:
    """Build the expensive Active dedup context once per promotion batch."""
    active = read_jsonl(REGISTRY)
    active_fingerprints: set[str] = set()
    failures: list[dict] = []
    for index, row in enumerate(active, start=1):
        path = Path(str(row.get("local_file_path") or ""))
        try:
            if cached_only:
                if file_sha256(path) != row.get("sha256"):
                    raise RuntimeError("ACTIVE_PDF_HASH_MISMATCH")
                fingerprint, _, _ = cached_fingerprint(path,
                    ROOT / "data/deep_read" / row["document_id"] / "page_records.jsonl", int(row["page_count"]))
            else:
                fingerprint, _, _ = pdf_fingerprint(path)
            if not fingerprint:
                raise ValueError("EMPTY_ACTIVE_TEXT_FINGERPRINT")
            active_fingerprints.add(fingerprint)
        except Exception as exc:
            failures.append({"document_id": row.get("document_id"),
                             "error": f"{type(exc).__name__}:{exc}"})
        if index % 50 == 0:
            print(f"active text fingerprints: {index}/{len(active)}", flush=True, file=sys.stderr)
    return {
        "active": active,
        "dois": {normalize_doi(row.get("doi") or "") for row in active},
        "titles": {normalize_title(row.get("title") or "") for row in active},
        "hashes": {str(row.get("sha256") or "").lower() for row in active},
        "fingerprints": active_fingerprints,
        "fingerprint_failures": failures,
    }


def curate(candidate_id: str, *, active_context: dict | None = None, cached_only: bool = False,
           defer_batch_rag: bool = False, science_rule_version: str | None = None,
           shadow_input: dict | None = None, shadow_dir: Path | None = None) -> dict:
    from scripts.formal_mapping_v2 import STRUCTURED_MAPPING_RULE_VERSION
    from scripts.formal_gate_semantics_v4 import RULE_VERSION as V4_RULE_VERSION
    science_rule_version = science_rule_version or STRUCTURED_MAPPING_RULE_VERSION
    if science_rule_version not in {STRUCTURED_MAPPING_RULE_VERSION, V4_RULE_VERSION}:
        raise ValueError("UNKNOWN_SCIENCE_RULE_VERSION")
    shadow = science_rule_version == V4_RULE_VERSION
    if shadow:
        if shadow_dir is None or shadow_input is None:
            raise ValueError("V4_SHADOW_REQUIRES_ISOLATED_OUTPUT_AND_INPUT")
        shadow_dir = Path(shadow_dir).resolve()
        if shadow_dir == PILOT.resolve() or PILOT.resolve() in shadow_dir.parents or shadow_dir in PILOT.resolve().parents:
            raise ValueError("SHADOW_OUTPUT_MUST_BE_ISOLATED_FROM_PILOT")
    candidate_dir = (PILOT / candidate_id).resolve()
    if PILOT.resolve() not in candidate_dir.parents or not candidate_dir.is_dir():
        raise RuntimeError("CANDIDATE_OUTSIDE_PRIVATE_PILOT_OR_MISSING")
    manifest_rows = read_json(PILOT / "manifest.json")["results"]
    candidate = next((row for row in manifest_rows if row.get("candidate_id") == candidate_id), None)
    if candidate is None:
        raise RuntimeError("CANDIDATE_NOT_IN_PILOT_MANIFEST")

    report = read_json(candidate_dir / "deep_read_report.json")
    card = (read_json(candidate_dir / "audit-report.json")
            if (candidate_dir / "audit-report.json").is_file() else {})
    if not card:
        card = (read_json(candidate_dir / "paper-card-audit.json")
                if (candidate_dir / "paper-card-audit.json").is_file() else {})
    card_review_path = candidate_dir / "paper_card_fulltext_review.json"
    card_review = read_json(card_review_path) if card_review_path.is_file() else {}
    full_source_review = (read_json(candidate_dir / "full_source_review.json")
                          if (candidate_dir / "full_source_review.json").is_file() else {})
    evidence_alignment_review = (read_json(candidate_dir / "evidence_alignment_review.json")
                                 if (candidate_dir / "evidence_alignment_review.json").is_file() else {})
    card_text = ((candidate_dir / "paper-card.md").read_text(encoding="utf-8")
                 if (candidate_dir / "paper-card.md").is_file() else "")
    metadata = read_json(candidate_dir / "metadata_verification.json")
    rag_path = candidate_dir / "staged_rag_report.json"
    rag = read_json(rag_path) if rag_path.is_file() else {}
    pdf = Path(str(candidate.get("file_path") or "")).resolve()
    workspace = (candidate_dir / "isolated_evidence_workspace").resolve()
    paper_id = str(report.get("paper_id") or "")
    if candidate_dir not in pdf.parents or not pdf.is_file() or not workspace.is_dir():
        raise RuntimeError("PRIVATE_SOURCE_ARTIFACT_MISSING")

    context = active_context if active_context is not None else load_active_context(cached_only=cached_only)
    active = context["active"]
    active_dois = context["dois"]
    active_titles = context["titles"]
    active_hashes = context["hashes"]
    digest = file_sha256(pdf)
    if cached_only:
        fingerprint, pages, characters = cached_fingerprint(pdf,
            workspace / "data/deep_read" / paper_id / "page_records.jsonl",
            int(candidate.get("integrity", {}).get("page_count") or 0))
    else:
        fingerprint, pages, characters = pdf_fingerprint(pdf)
    active_fingerprints = context["fingerprints"]
    active_fingerprint_failures = context["fingerprint_failures"]

    evidence = count_rows(workspace / "data/evidence/trusted_evidence.csv", "paper_id", paper_id)
    conditions = count_rows(
        workspace / "data/evidence/condition_evidence_records.jsonl", "canonical_paper_id", paper_id
    )
    doi = normalize_doi(metadata.get("DOI") or "")
    title = str(metadata.get("title") or "").strip()
    material_tokens = [normalize_title(token) for token in str(metadata.get("primary_material") or "").split("/")]
    title_key = normalize_title(title)
    downloaded_urls = {
        str(attempt.get("final_url") or "").rstrip("/")
        for attempt in candidate.get("attempts") or []
        if attempt.get("status") == "PDF_DOWNLOADED"
    }
    publisher_link = metadata.get("publisher_pdf_identity_verification") or {}
    article_url = str(publisher_link.get("article_url") or "")
    publisher_pdf_url = str(publisher_link.get("pdf_url") or "").rstrip("/")
    article_path = urlsplit(article_url).path.rstrip("/")
    pdf_path = urlsplit(publisher_pdf_url).path.rstrip("/")
    publisher_identity_pass = (
        publisher_link.get("status") == "VERIFIED_PUBLISHER_ARTICLE_PDF_LINK"
        and bool(publisher_link.get("verified_at"))
        and urlsplit(article_url).hostname == urlsplit(publisher_pdf_url).hostname == "www.jstage.jst.go.jp"
        and article_path.endswith("/_article")
        and pdf_path == article_path[:-len("/_article")] + "/_pdf"
        and publisher_pdf_url in downloaded_urls
        and normalize_doi(publisher_link.get("doi") or "") == doi
        and normalize_title(publisher_link.get("title") or "") == title_key
        and bool(candidate.get("integrity", {}).get("author_match"))
    )
    repository_link = metadata.get("repository_pdf_identity_verification") or {}
    bibliography = (read_json(candidate_dir / "bibliographic_verification.json")
                    if (candidate_dir / "bibliographic_verification.json").is_file() else {})
    # Recent full-source reading verifies many older publisher PDFs whose
    # typeset front page predates DOI printing. Require independent registrar
    # title/author/year agreement *and* the PDF-front title/author match; a
    # bare DOI assignment or a title match alone is never enough.
    registrar_pdf_identity_pass = (
        bibliography.get("status") == "VERIFIED_BIBLIOGRAPHY_ONLY"
        and bibliography.get("pdf_sha256") == digest
        and normalize_doi(bibliography.get("doi") or "") == doi
        and normalize_title(bibliography.get("title") or "") == title_key
        and float(bibliography.get("title_similarity") or 0) >= 0.9
        and float(bibliography.get("pdf_front_title_word_coverage") or 0) >= 0.85
        and bibliography.get("first_author_match") is True
        and bibliography.get("year_match") is True
        and bibliography.get("registrar_publication_type") == "journal-article"
        and not bibliography.get("critical_conflicts")
        and bool(candidate.get("integrity", {}).get("author_match"))
    )
    repo_article_url = str(repository_link.get("article_url") or "")
    repo_pdf_url = str(repository_link.get("pdf_url") or "").rstrip("/")
    repo_article_path = urlsplit(repo_article_url).path.rstrip("/")
    repo_pdf_path = urlsplit(repo_pdf_url).path.rstrip("/")
    # This narrow alternative is for the official Kyushu repository cover:
    # it prints title/authors/journal/pages but not DOI.  The DOI is checked
    # independently against the publisher record during metadata curation.
    repo_id = repo_article_path.rsplit("/", 1)[-1]
    repository_identity_pass = (
        repository_link.get("status") == "VERIFIED_INSTITUTIONAL_REPOSITORY_PUBLICATION_PDF_LINK"
        and bool(repository_link.get("verified_at"))
        and urlsplit(repo_article_url).hostname == "hdl.handle.net"
        and urlsplit(repo_pdf_url).hostname == "catalog.lib.kyushu-u.ac.jp"
        and repo_article_path == f"/2324/{repo_id}"
        and repo_id.isdecimal()
        and repo_pdf_path == f"/opac_download_md/{repo_id}/{repo_id}_1.pdf"
        and repo_pdf_url in downloaded_urls
        and normalize_doi(repository_link.get("doi") or "") == doi
        and normalize_title(repository_link.get("title") or "") == title_key
        and bool(repository_link.get("authors_match"))
        and bool(repository_link.get("year_volume_pages_match"))
        and bool(candidate.get("integrity", {}).get("author_match"))
        and metadata.get("publication_stage") == "INSTITUTIONAL_REPOSITORY_MANUSCRIPT_OF_PUBLISHED_ARTICLE_VERSION_UNSPECIFIED"
    )
    assembly = candidate.get("multipart_assembly") or {}
    parts = assembly.get("parts") or []
    multipart_integrity_pass = (
        assembly.get("status") == "VERIFIED_COMPLETE_MAIN_ARTICLE_COMPONENTS"
        and assembly.get("main_paper_only") is True
        and assembly.get("supporting_information_included") is False
        and assembly.get("every_page_render_match") is True
        and assembly.get("composite_sha256") == digest
        and assembly.get("composite_path") == str(pdf)
        and assembly.get("composite_page_count") == pages
        and len(parts) == 3
        and [part.get("role") for part in parts] == ["main_text", "main_tables", "main_figures"]
        and [part.get("page_count") for part in parts] == [38, 4, 10]
        and sum(int(part.get("page_count") or 0) for part in parts) == pages
        and all(
            Path(str(part.get("path") or "")).is_file()
            and Path(str(part.get("path") or "")).resolve().parent == candidate_dir
            and file_sha256(Path(str(part.get("path") or ""))) == part.get("sha256")
            and part.get("official_url") == (
                f"https://catalog.lib.kyushu-u.ac.jp/opac_download_md/4483403/"
                + suffix
            )
            for part, suffix in zip(parts, (
                "4483403_Manuscript.pdf", "4483403_Tables.pdf", "4483403_Figures.pdf"
            ))
        )
    )
    multipart_identity_pass = (
        repository_link.get("status") == "VERIFIED_INSTITUTIONAL_REPOSITORY_MULTIPART_MAIN_PAPER"
        and bool(repository_link.get("verified_at"))
        and repo_article_url == "https://hdl.handle.net/2324/4483403"
        and repo_pdf_url == "https://catalog.lib.kyushu-u.ac.jp/opac_download_md/4483403/4483403_Manuscript.pdf"
        and repo_pdf_url in downloaded_urls
        and normalize_doi(repository_link.get("doi") or "") == doi
        and normalize_title(repository_link.get("title") or "") == title_key
        and bool(repository_link.get("authors_match"))
        and bool(repository_link.get("year_volume_pages_match"))
        and bool(candidate.get("integrity", {}).get("author_match"))
        and metadata.get("publication_stage") == "INSTITUTIONAL_REPOSITORY_MANUSCRIPT_OF_PUBLISHED_ARTICLE_VERSION_UNSPECIFIED"
        and multipart_integrity_pass
    )
    compatibility_path = candidate_dir / "paper_card_compatibility_proof.json"
    compatibility = read_json(compatibility_path) if compatibility_path.is_file() else {}
    compatibility_pass = (
        compatibility.get("status") == "STRUCTURAL_CARD_PROOF_SYNCED"
        and compatibility.get("structural_complete") is True
        and compatibility.get("source_sha256") == digest
        and compatibility.get("paper_card_sha256") == hashlib.sha256(card_text.encode()).hexdigest()
        and set(compatibility.get("sections") or []) >= set(range(1, 17))
    )
    targeted_path = candidate_dir / "targeted_formal_remediation.json"
    targeted = read_json(targeted_path) if targeted_path.is_file() else {}
    source_material_proof = (targeted.get("status") == "TARGETED_SEMANTIC_PASS"
        and targeted.get("source_sha256") == digest
        and targeted.get("material_quote_bound") is True
        and metadata.get("primary_material_source_quote") == (targeted.get("decision") or {}).get("primary_material_source_quote")
        and bool(metadata.get("primary_material_source_quote")))
    mapping_path = candidate_dir / "structured_mapping_proof_v2.json"
    mapping_pass = False
    mapping_gate = {"rule_version": "LEGACY_PROOF_NOT_PRESENT", "status": "NOT_EVALUATED",
                    "pass": None, "reason": "STRUCTURED_MAPPING_PROOF_ABSENT"}
    if mapping_path.is_file() or shadow:
        from scripts.formal_mapping_v2 import evaluate_structured_mapping_gate
        mapping_gate = (evaluate_structured_mapping_gate(
            candidate_dir, digest, paper_id, rule_version=science_rule_version,
            shadow_input=shadow_input, shadow_cache_dir=shadow_dir / "science_cache")
            if shadow else evaluate_structured_mapping_gate(candidate_dir, digest, paper_id))
        mapping_pass = mapping_gate["pass"]
    if mapping_path.is_file():
        mapping = read_json(mapping_path)
        bound = mapping.get("material_source_proof") or {}
        source_material_proof = source_material_proof or (
            not shadow and mapping_pass and bound.get("verified") is True
            and metadata.get("primary_material_source_quote") == bound.get("source_quote")
            and metadata.get("primary_material") == bound.get("material"))
    checks = {
        "pdf_exists_and_magic": pdf.read_bytes()[:5] == b"%PDF-",
        "pdf_sha_matches_download": digest == str(candidate.get("sha256") or "").lower(),
        "pdf_page_count_matches": pages == int(candidate.get("integrity", {}).get("page_count") or 0) and pages >= 3,
        "pdf_extractable_text": characters >= 3000,
        "title_and_doi_identity_verified": float(candidate.get("integrity", {}).get("title_match_score") or 0) >= 0.9
            and (bool(candidate.get("integrity", {}).get("doi_match")) or publisher_identity_pass
                 or repository_identity_pass or multipart_identity_pass or registrar_pdf_identity_pass),
        "main_paper_components_verified": not assembly or multipart_integrity_pass,
        "scientific_screen": bool(candidate.get("science", {}).get("screen_pass"))
            and candidate.get("science", {}).get("document_type") == "ORIGINAL_STUDY",
        "legal_oa_location": any(
            attempt.get("status") == "PDF_DOWNLOADED"
            and str(attempt.get("final_url") or "").startswith("https://")
            for attempt in candidate.get("attempts") or []
        ),
        "metadata_verified": REQUIRED_METADATA <= set(metadata.get("verified_fields") or [])
            and bool({"pages", "article_number"} & set(metadata.get("verified_fields") or []))
            and not metadata.get("critical_conflicts")
            and doi == normalize_doi(candidate.get("doi") or "")
            and normalize_title(title) == normalize_title(candidate.get("title") or ""),
        "primary_material_title_match": (bool(material_tokens)
            and all(token and token in title_key for token in material_tokens)) or source_material_proof,
        "study_classification_verified": metadata.get("study_type") in {
            "ORIGINAL_EXPERIMENTAL_STUDY", "ORIGINAL_NUMERICAL_MODEL_WITH_EXTERNAL_EXPERIMENTAL_COMPARISON",
            "REVIEW", "FOUNDATIONAL_ORIGINAL_STUDY",
        },
        "tier_verified": metadata.get("evidence_tier") in {
            "TIER1_CORE_DIRECT", "TIER2_AM_TITANIUM", "TIER2_NEAR_DOMAIN",
            "TIER3_CONVENTIONAL_TITANIUM", "TIER3_FOUNDATIONAL_MECHANICS", "TIER4_FOUNDATION",
        },
        "deep_read_complete": report.get("ingest_status") == "DEEP_READ_COMPLETE"
            and bool(report.get("deep_read_complete"))
            and report.get("page_record_count") == pages,
        "evidence_gate_pass": (not shadow or evidence > 0)
            and (shadow or bool(report.get("evidence_gate_pass")))
            and evidence == int(report.get("evidence_count") or 0) and evidence > 0,
        "condition_evidence_complete": conditions == int(report.get("condition_evidence_count") or 0)
            and conditions > 0,
        "paper_card_audit_pass": card.get("summary", {}).get("status") == "pass"
            and card.get("summary", {}).get("errors") == 0
            and (candidate_dir / "paper-card.md").is_file(),
        "paper_card_fulltext_reviewed": card_review.get("status") == "FULL_TEXT_REVIEWED"
            and card_review.get("reviewer") in {"AI", "HUMAN_REVIEWER"}
            and bool(card_review.get("reviewed_at"))
            and card_review.get("source_sha256") == digest
            and card_review.get("pdf_page_count") == pages
            and card_review.get("pages_read") == pages
            and (compatibility_pass or (bool(re.search(r"^>\s*(?:\*\*)?source coverage(?:\*\*)?\s*:\s*full (?:paper|article)",
                               card_text, re.I | re.M))
            and bool(re.search(r"^>\s*(?:\*\*)?card completeness(?:\*\*)?\s*:\s*complete relative to supplied source",
                               card_text, re.I | re.M)))),
        "full_source_review_complete": (
            full_source_review.get("status") in {"FULL_SOURCE_REVIEWED", "FULL_SOURCE_REVIEW_COMPLETE"}
            and full_source_review.get("scientific_review_complete") is True
            and full_source_review.get("source_sha256") == digest
            and full_source_review.get("pages_read") == pages
            and full_source_review.get("reviewed_page_numbers") == list(range(1, pages + 1))
            and full_source_review.get("paper_card_audit_status") == "PASS"
        ) if full_source_review else not shadow,
        "full_source_evidence_repair_resolved": (
            evidence_alignment_review.get("status") == "EVIDENCE_CONDITION_PROVENANCE_VERIFIED"
            and evidence_alignment_review.get("source_sha256") == digest
            and evidence_alignment_review.get("paper_id") == paper_id
            and evidence_alignment_review.get("evidence_count") == evidence
            and evidence_alignment_review.get("condition_evidence_count") == conditions
            and not evidence_alignment_review.get("unresolved_issues")
        ) if full_source_review and full_source_review.get("evidence_status") == "EVIDENCE_REPAIR_REQUIRED" else True,
        "staged_rag_retrieval_pass": rag.get("status") == "STAGED_RAG_RETRIEVAL_VERIFIED"
            and rag.get("paper_id") == paper_id
            and len(rag.get("checks") or []) >= 3
            and all(row.get("bm25_executed") and row.get("vector_executed")
                    for row in rag.get("checks") or [])
            and (rag.get("checks") or [{}])[0].get("found")
            and (rag.get("checks") or [{}])[-1].get("found")
            and any(row.get("found") for row in rag.get("checks") or []
                    if "doi" in str(row.get("query") or "").casefold() or str(row.get("query") or "").casefold() == doi),
        "unique_document_id": paper_id not in {str(row.get("document_id") or "") for row in active},
        "unique_doi": bool(doi) and doi not in active_dois,
        "unique_title": bool(title) and normalize_title(title) not in active_titles,
        "unique_pdf_sha": digest not in active_hashes,
        "unique_fulltext_fingerprint": bool(fingerprint) and fingerprint not in active_fingerprints,
        "all_active_fingerprints_checked": not active_fingerprint_failures,
    }
    rag_pending = defer_batch_rag and not checks["staged_rag_retrieval_pass"]
    if mapping_path.is_file() or shadow:
        checks["structured_mapping_proof_valid"] = mapping_pass
    if defer_batch_rag:
        # Explicit pending field below, never a fabricated retrieval PASS.
        checks.pop("staged_rag_retrieval_pass")
    output = {
        "candidate_id": candidate_id,
        "document_id": paper_id,
        "active_baseline": len(active),
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "active_fingerprint_failures": active_fingerprint_failures,
        "candidate_text_fingerprint": fingerprint,
        "evidence_count": evidence,
        "condition_evidence_count": conditions,
        "rag_verification_pending": rag_pending,
        "classification": metadata.get("study_type"),
        "direct_new_experimental_evidence": bool(metadata.get("direct_new_experimental_evidence")),
        "tier": metadata.get("evidence_tier"),
        "scientific_gate": {key: mapping_gate[key] for key in ("rule_version", "status", "reason")},
        "phase_statuses": phase_statuses(checks, full_source_review, mapping_gate, rag_pending),
    }
    selected = {
        "candidate_id": candidate_id,
        "document_id": paper_id,
        "paper_id": paper_id,
        "file_path": str(pdf),
        "artifact_workspace": str(workspace),
        "doi": doi,
        "title": title,
        "sha256": digest,
        "verified_page_count": pages,
        "verified_text_characters": characters,
        "verified_text_fingerprint": fingerprint,
        "verified_evidence_count": evidence,
        "verified_condition_evidence_count": conditions,
        "final_tier": output["tier"],
        "publication_stage": metadata.get("publication_stage"),
        "study_type": output["classification"],
        "primary_material": metadata.get("primary_material"),
        "primary_process": metadata.get("primary_process"),
        "domain_scope": "CORE" if "ti-6al-4v" in title.casefold() or "tc4" in title.casefold() else "CONTEXT",
        "scope_reason": "VERIFIED_PRIMARY_MATERIAL_FROM_FULLTEXT_AND_TITLE",
        "curation_status": ("SHADOW_CURATION_PASSED" if output["status"] == "PASS" else "SHADOW_CURATION_BLOCKED")
            if shadow else ("FORMAL_ACCEPTED_EXPANSION_1000" if output["status"] == "PASS" else "CURATION_REJECTED"),
        "verification_checks": checks,
        "scientific_rule_version": mapping_gate["rule_version"],
        "phase_statuses": output["phase_statuses"],
        "rag_verification_pending": rag_pending,
        "provenance_path": str((candidate_dir / "metadata_verification.json").resolve()),
        "paper_card_path": str((candidate_dir / "paper-card.md").resolve()),
    }
    audit_path = (shadow_dir / candidate_id / "formal_curation_audit.json") if shadow else candidate_dir / "formal_curation_audit.json"
    if shadow:
        phase_dir = shadow_dir / candidate_id
        persist_shadow_phase(phase_dir / "reading.json", {
            "status": output["phase_statuses"]["reading"], "paper_id": paper_id,
            "pdf_sha256": digest, "review_source_sha256": full_source_review.get("source_sha256")})
        persist_shadow_phase(phase_dir / "scientific_evidence.json", {
            "status": output["phase_statuses"]["scientific_evidence"], "paper_id": paper_id,
            "pdf_sha256": digest, "rule_version": science_rule_version,
            "input_sha256": mapping_gate.get("input_sha256"), "gate_pass": mapping_pass})
        persist_shadow_phase(phase_dir / "index_and_publication.json", {
            "status": output["phase_statuses"]["index_and_publication"],
            "paper_id": paper_id, "pdf_sha256": digest,
            "rag_report_sha256": file_sha256(rag_path) if rag_path.is_file() else None,
            "active": False})
        persist_shadow_phase(audit_path, output)
    else:
        audit_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if output["status"] == "PASS":
        selected_path = (shadow_dir / candidate_id / "selected.jsonl") if shadow else PILOT / f"formal_selected_{candidate_id}.jsonl"
        if shadow:
            selected["shadow_output_dir"] = str((shadow_dir / candidate_id).resolve())
            selected["shadow_input_sha256"] = mapping_gate.get("input_sha256")
            persist_shadow_phase(selected_path, selected, jsonl=True)
        else:
            selected_path.write_text(json.dumps(selected, ensure_ascii=False) + "\n", encoding="utf-8")
        output["selected_path"] = str(selected_path.resolve())
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_id", nargs="?")
    parser.add_argument("--batch-ids", nargs="+", help="Curate existing candidates with one Active fingerprint scan")
    args = parser.parse_args()
    if bool(args.candidate_id) == bool(args.batch_ids):
        parser.error("provide one candidate_id or --batch-ids")
    if args.batch_ids:
        context = load_active_context()
        results = []
        for candidate_id in dict.fromkeys(args.batch_ids):
            try:
                result = curate(candidate_id, active_context=context)
                results.append({"candidate_id": candidate_id, "status": result["status"],
                                "selected_path": result.get("selected_path"),
                                "failed_checks": [key for key, value in (result.get("checks") or {}).items() if not value]})
            except Exception as exc:
                results.append({"candidate_id": candidate_id, "status": "CURATION_EXCEPTION",
                                "error": f"{type(exc).__name__}:{exc}"})
        print(json.dumps({"results": results, "active_baseline": len(context["active"]),
                          "active_fingerprint_failures": context["fingerprint_failures"]}, ensure_ascii=False))
        return 0  # Individual failures are explicit results, not silent passes.
    result = curate(args.candidate_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
