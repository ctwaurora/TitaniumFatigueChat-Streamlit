"""Bind explicit, SHA-verified source fact roles to indexed page excerpts."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


FACT_ROLES = {"method": "method", "result": "results", "limitation": "limitation"}
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _normalized(text: object) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text)).casefold())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class BoundSourceRoles:
    paper_id: str
    file_hash_sha256: str
    record_sha256: str
    pdf_sha256_verified: bool
    by_role: dict[str, tuple[dict[str, Any], ...]]
    fact_counts: dict[str, int]
    anchored_fact_counts: dict[str, int]

    def __call__(self, paper_id: str, file_hash_sha256: str, role: str):
        """Serve as the bounded lookup callback for paper-local recall."""
        if (paper_id, file_hash_sha256) != (self.paper_id, self.file_hash_sha256):
            return ()
        return self.by_role.get(role, ())


def prepare_recalled_qa_context(
    selected_pages: Iterable[Mapping[str, Any]],
    original_context: Iterable[Mapping[str, Any]],
    member: Mapping[str, Any],
    source_roles: BoundSourceRoles,
) -> list[dict[str, Any]]:
    """Verify selected recalled excerpts against the PDF and assign local citations.

    This is an offline prompt preparation step. It never changes the RAG index,
    the source record, or the published citation registry.
    """
    from src.read_completed_context import _qa_page_bound
    from src.outbound_evidence import validate_outbound_prompt
    from src.qa_source_scope import compare_conditions

    if (
        member.get("paper_id") != source_roles.paper_id
        or member.get("file_hash_sha256") != source_roles.file_hash_sha256
        or not source_roles.pdf_sha256_verified
    ):
        raise ValueError("RECALLED_QA_SOURCE_IDENTITY_MISMATCH")
    pdf_path = Path(member.get("source_pdf_path") or "")
    if not pdf_path.is_file() or _file_sha256(pdf_path) != source_roles.file_hash_sha256:
        raise ValueError("RECALLED_QA_PDF_CHANGED")

    record_path = Path(member.get("source_directory") or "") / "full_source_scientific_record.json"
    if not record_path.is_file() or _file_sha256(record_path) != source_roles.record_sha256:
        raise ValueError("RECALLED_QA_SOURCE_RECORD_CHANGED")

    original = list(original_context)
    original_by_doc = {row.get("doc_id"): row for row in original}
    known_citations = {
        str(row.get("citation_id")) for row in original if row.get("citation_id")
    }
    eligible = {
        row.get("doc_id"): row
        for rows in source_roles.by_role.values()
        for row in rows
    }
    prepared = []
    next_number = 1
    for row in selected_pages:
        prior = original_by_doc.get(row.get("doc_id"))
        if prior is not None:
            if any(row.get(key) != prior.get(key) for key in (
                "paper_id", "file_hash_sha256", "page_number", "citation_id",
                "context_excerpt", "doi",
            )):
                raise ValueError("ORIGINAL_QA_CONTEXT_CHANGED")
            if not row.get("citation_id") or not row.get("context_excerpt"):
                raise ValueError("ORIGINAL_QA_CONTEXT_INCOMPLETE")
            prepared.append(dict(row))
            continue
        bound = eligible.get(row.get("doc_id"))
        if (
            bound is None
            or row.get("paper_id") != source_roles.paper_id
            or row.get("file_hash_sha256") != source_roles.file_hash_sha256
            or row.get("source_role_record_sha256") != source_roles.record_sha256
            or any(row.get(key) != bound.get(key) for key in (
                "text", "page_number", "source_role_fact_ids", "roles",
            ))
            or row.get("source_pdf_path") != str(pdf_path)
            or row.get("index_type") != "page"
            or not isinstance(row.get("page_number"), int)
            or isinstance(row["page_number"], bool)
            or row["page_number"] <= 0
        ):
            raise ValueError("RECALLED_QA_PAGE_NOT_BOUND")
        excerpt = str(row.get("text") or "")
        if not excerpt or not _qa_page_bound(pdf_path, row["page_number"], excerpt):
            raise ValueError("RECALLED_QA_EXCERPT_NOT_IN_PDF")
        validate_outbound_prompt(excerpt)
        while f"S{next_number}" in known_citations:
            next_number += 1
        citation_id = f"S{next_number}"
        known_citations.add(citation_id)
        next_number += 1
        prepared.append(dict(
            row,
            citation_id=citation_id,
            context_excerpt=excerpt,
            context_truncated=True,
            source_text_hash=hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
            source_analysis_only=True,
            scientific_fact_usable=False,
            l3_eligible=False,
            l2_status="UNVERIFIED",
            source_status="LITERATURE_SOURCE",
            graph_source=False,
            comparability=compare_conditions({}, row.get("experimental_conditions") or {}),
        ))
    return prepared


def prepare_multi_paper_qa_context(
    selected_pages: Iterable[Mapping[str, Any]],
    original_context: Iterable[Mapping[str, Any]],
    members: Mapping[str, Mapping[str, Any]],
    source_roles: Mapping[str, BoundSourceRoles],
) -> list[dict[str, Any]]:
    """Prepare selected pages across papers with one noncolliding citation set."""
    original = list(original_context)
    reserved = list(original)
    prepared = []
    for row in selected_pages:
        paper_id = row.get("paper_id")
        member = members.get(paper_id)
        bound = source_roles.get(paper_id)
        if member is None or bound is None:
            raise ValueError("RECALLED_QA_UNREQUESTED_PAPER")
        (item,) = prepare_recalled_qa_context([row], reserved, member, bound)
        prepared.append(item)
        if item.get("doc_id") not in {source.get("doc_id") for source in reserved}:
            reserved.append(item)
    citations = [row["citation_id"] for row in prepared]
    if len(citations) != len(set(citations)):
        raise ValueError("RECALLED_QA_CITATION_COLLISION")
    return prepared


def bind_source_roles(
    member: Mapping[str, Any], page_documents: Iterable[Mapping[str, Any]]
) -> BoundSourceRoles:
    """Annotate only excerpts containing a quoted fact from the bound source record.

    The inventory must bind the scientific record's bytes, Paper ID, and PDF
    SHA. Missing or changed bindings fail before any page is returned.
    """
    paper_id = member.get("paper_id")
    pdf_sha = str(member.get("file_hash_sha256") or "").lower()
    directory = member.get("source_directory")
    if not paper_id or not _SHA256.fullmatch(pdf_sha) or not directory:
        raise ValueError("SOURCE_ROLE_MEMBER_IDENTITY_INVALID")

    record_path = Path(directory) / "full_source_scientific_record.json"
    bindings = member.get("source_bindings") or {}
    expected_sha = str(bindings.get(str(record_path)) or "").lower()
    if not _SHA256.fullmatch(expected_sha):
        raise ValueError("SOURCE_ROLE_RECORD_BINDING_MISSING")
    payload = record_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError("SOURCE_ROLE_RECORD_SHA_MISMATCH")
    record = json.loads(payload.decode("utf-8-sig"))
    if (
        record.get("paper_id") != paper_id
        or record.get("document_id") != paper_id
        or str(record.get("source_sha256") or "").lower() != pdf_sha
    ):
        raise ValueError("SOURCE_ROLE_RECORD_IDENTITY_MISMATCH")
    pdf_path = Path(member.get("source_pdf_path") or "")
    if not pdf_path.is_file() or _file_sha256(pdf_path) != pdf_sha:
        raise ValueError("SOURCE_ROLE_PDF_SHA_MISMATCH")

    facts_by_page: dict[int, list[tuple[str, str, str]]] = defaultdict(list)
    fact_ids: dict[str, set[str]] = {role: set() for role in FACT_ROLES.values()}
    for fact in record.get("page_grounded_facts") or []:
        role = FACT_ROLES.get(str(fact.get("role") or "").strip().lower())
        page = fact.get("pdf_page")
        fact_id = str(fact.get("fact_id") or "").strip()
        quote = _normalized(fact.get("source_quote") or "")
        section = str(fact.get("section") or "").strip().lower()
        if (
            role is None
            or section in {"references", "bibliography"}
            or not isinstance(page, int)
            or isinstance(page, bool)
            or page <= 0
            or not fact_id
            or len(quote) < 15
        ):
            continue
        facts_by_page[page].append((role, fact_id, quote))
        fact_ids[role].add(fact_id)

    by_role: dict[str, list[dict[str, Any]]] = {role: [] for role in FACT_ROLES.values()}
    anchored: dict[str, set[str]] = {role: set() for role in FACT_ROLES.values()}
    for page_doc in page_documents:
        number = page_doc.get("page_number")
        if (
            page_doc.get("paper_id") != paper_id
            or str(page_doc.get("file_hash_sha256") or "").lower() != pdf_sha
            or page_doc.get("index_type") != "page"
            or not isinstance(number, int)
            or isinstance(number, bool)
            or number <= 0
            or page_doc.get("role")
            or page_doc.get("roles")
        ):
            continue
        text = _normalized(page_doc.get("text") or "")
        matched = [
            (role, fact_id)
            for role, fact_id, quote in facts_by_page.get(number, ())
            if quote in text
        ]
        if not matched:
            continue
        roles = sorted({role for role, _ in matched})
        annotated = dict(page_doc)
        annotated["roles"] = roles
        annotated["source_role_fact_ids"] = sorted({fact_id for _, fact_id in matched})
        annotated["source_role_record_sha256"] = expected_sha
        for role, fact_id in matched:
            anchored[role].add(fact_id)
        for role in roles:
            by_role[role].append(annotated)

    return BoundSourceRoles(
        paper_id=str(paper_id),
        file_hash_sha256=pdf_sha,
        record_sha256=expected_sha,
        pdf_sha256_verified=True,
        by_role={role: tuple(rows) for role, rows in by_role.items()},
        fact_counts={role: len(ids) for role, ids in fact_ids.items()},
        anchored_fact_counts={role: len(ids) for role, ids in anchored.items()},
    )
