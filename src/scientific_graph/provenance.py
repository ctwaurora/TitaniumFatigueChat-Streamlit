"""Hard source gate for graph evidence; no PDF or model rereading."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path


VERIFIED_EVIDENCE_STATES = {"AUTO_PROVENANCE_VALIDATED", "MANUAL_VERIFIED", "VERIFIED"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compact(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    return re.sub(r"[^\w]+", "", normalized, flags=re.UNICODE)


def validate_formal_pdf(formal: dict) -> tuple[bool, str]:
    if formal.get("formal_status") != "FORMAL_INDEXED":
        return False, "NOT_FORMAL"
    path = Path(str(formal.get("local_file_path") or ""))
    if not path.is_file():
        return False, "PDF_MISSING"
    expected = str(formal.get("sha256") or "").lower()
    if len(expected) != 64 or sha256_file(path).lower() != expected:
        return False, "PDF_SHA_MISMATCH"
    return True, "PDF_SHA_VERIFIED"


def validate_evidence(evidence: dict, condition: dict, formal: dict,
                      page_record: dict | None) -> tuple[dict | None, str]:
    paper_id = str(formal.get("document_id") or "")
    evidence_id = str(evidence.get("evidence_id") or "")
    if not evidence_id or str(evidence.get("paper_id") or "") != paper_id:
        return None, "EVIDENCE_PAPER_OR_ID_MISMATCH"
    if evidence.get("review_status") not in VERIFIED_EVIDENCE_STATES:
        return None, "EVIDENCE_NOT_VERIFIED"
    if str(condition.get("evidence_id") or "") != evidence_id or str(
            condition.get("canonical_paper_id") or "") != paper_id:
        return None, "CONDITION_ATTRIBUTION_MISMATCH"
    try:
        page = int(evidence.get("page_number") or 0)
        condition_page = int(condition.get("page_number") or 0)
    except (TypeError, ValueError):
        return None, "PAGE_NOT_INTEGER"
    if (page < 1 or page > int(formal.get("page_count") or 0)
            or page != condition_page):
        return None, "PAGE_MISMATCH"
    if not page_record or int(page_record.get("page_number") or 0) != page:
        return None, "PAGE_RECORD_MISSING"
    source_hash = str(condition.get("source_hash") or "").lower()
    pdf_hash = str(formal.get("sha256") or "").lower()
    if source_hash and source_hash != pdf_hash:
        return None, "CONDITION_SOURCE_HASH_MISMATCH"
    original = str(evidence.get("original_text") or "").strip()
    condition_original = str(condition.get("original_text") or "").strip()
    page_text = str(page_record.get("page_text") or page_record.get("cleaned_text") or "")
    needle, source = compact(original), compact(page_text)
    numeric_tokens = re.findall(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?(?:[Ee][-+]?\d+)?", original)
    prose_verb = re.search(r"\b(?:is|are|was|were|show(?:s|ed)?|indicat\w*|"
                           r"increas\w*|decreas\w*|observ\w*|found|result\w*|"
                           r"occur\w*|caus\w*|promot\w*|reduc\w*)\b", original, re.I)
    if len(numeric_tokens) >= 8 and not prose_verb:
        return None, "NUMERIC_FIGURE_OR_TABLE_DETAIL_UNVERIFIED"
    if len(needle) < 50 or needle not in source:
        return None, "SOURCE_QUOTE_NOT_FOUND_ON_PAGE"
    if compact(condition_original) != needle:
        return None, "CONDITION_SOURCE_TEXT_MISMATCH"
    section = str(evidence.get("section") or "").strip()
    condition_section = str(condition.get("section") or "").strip()
    if not section or section.upper() == "NOT_REPORTED" or section != condition_section:
        return None, "SECTION_MISMATCH_OR_MISSING"
    return {
        "paper_id": paper_id,
        "document_id": paper_id,
        "evidence_id": evidence_id,
        "page": page,
        "section": section,
        "source_hash": pdf_hash,
        "source_hash_binding": "CONDITION_RECORD" if source_hash else "VERIFIED_FORMAL_PDF_AND_EXACT_PAGE_QUOTE",
        "source_text_hash": hashlib.sha256(original.encode("utf-8")).hexdigest(),
        "verification_status": "EXACT_PAGE_QUOTE_VERIFIED",
    }, "PASS"
