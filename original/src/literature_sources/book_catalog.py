"""Read-only adapter for explicitly curated book and course-module records.

This adapter keeps books outside the journal-article discovery lifecycle. It
validates local reference identity and reported rights; it never downloads,
extracts, indexes, or publishes book content.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .base import normalize_doi


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_VERIFIED_LICENSES = {
    ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"):
        "VERIFIED_CC_BY_4_0",
}


@dataclass(frozen=True)
class BookSourceRecord:
    key: str
    document_type: str
    title: str
    authors: tuple[str, ...]
    year: str
    doi: str
    isbn: str
    publisher: str
    edition: str
    license: str
    license_url: str
    source_url: str
    pdf_url: str
    source_pdf: Path | None
    sha256: str
    physical_pages: int | None
    availability: str
    rights_status: str
    chapter_index_state: str
    fulltext_read_status: str = "NOT_READ"
    rag_status: str = "NOT_INDEXED"
    graph_status: str = "NOT_INDEXED"


class BookManifestSource:
    """Load and search a curated JSON object without network or writes."""

    name = "CURATED_BOOK_MANIFEST"

    def __init__(self, manifest_path: Path, *, asset_root: Path | None = None) -> None:
        self.manifest_path = Path(manifest_path).resolve(strict=True)
        self.asset_root = Path(asset_root or self.manifest_path.parent).resolve(strict=True)
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("BOOK_MANIFEST_OBJECT_REQUIRED")
        self.records = {key: self._parse(key, value) for key, value in payload.items()}

    def _parse(self, key: str, item: object) -> BookSourceRecord:
        if not isinstance(key, str) or not key.strip() or not isinstance(item, dict):
            raise ValueError("BOOK_MANIFEST_ENTRY_INVALID")
        document_type = str(item.get("type") or "")
        if not (document_type.startswith("OPEN_") or document_type.startswith("BOOK_")):
            raise ValueError("BOOK_DOCUMENT_TYPE_REQUIRED")
        title = str(item.get("title") or "").strip()
        authors = item.get("authors") or []
        if not title or not isinstance(authors, list) or any(not str(a).strip() for a in authors):
            raise ValueError("BOOK_IDENTITY_INCOMPLETE")

        source_url = self._https_url(item.get("source"), "BOOK_SOURCE_URL_INVALID")
        pdf_url = self._https_url(item.get("url"), "BOOK_PDF_URL_INVALID", optional=True)
        local_file = item.get("file")
        expected_sha = str(item.get("sha256") or "").casefold()
        pages_value = item.get("physical_pages")
        pages = int(pages_value) if pages_value is not None else None
        if pages is not None and pages < 1:
            raise ValueError("BOOK_PAGE_COUNT_INVALID")

        local_path: Path | None = None
        if local_file:
            relative = Path(str(local_file))
            if relative.is_absolute() or ".." in relative.parts or not _SHA256.fullmatch(expected_sha):
                raise ValueError("BOOK_LOCAL_REFERENCE_INVALID")
            local_path = (self.asset_root / relative).resolve(strict=True)
            if not local_path.is_relative_to(self.asset_root) or not local_path.is_file():
                raise ValueError("BOOK_LOCAL_REFERENCE_OUTSIDE_ROOT")
            digest = hashlib.sha256(local_path.read_bytes()).hexdigest()
            if digest != expected_sha:
                raise ValueError("BOOK_LOCAL_SHA256_MISMATCH")
            if pages is not None:
                import fitz

                with fitz.open(local_path) as document:
                    if document.page_count != pages:
                        raise ValueError("BOOK_PHYSICAL_PAGE_COUNT_MISMATCH")
        elif expected_sha or pages is not None:
            raise ValueError("BOOK_METADATA_ONLY_HAS_FILE_PROOF")

        license_name = str(item.get("license") or "").strip()
        license_url = self._https_url(item.get("license_url"), "BOOK_LICENSE_URL_INVALID", optional=True)
        rights_status = _VERIFIED_LICENSES.get((license_name, license_url),
            "LICENSE_REVIEW_REQUIRED" if license_name or local_path else "LICENSE_NOT_REPORTED")
        availability = (
            "VERIFIED_LOCAL_REFERENCE" if local_path else
            "BIBLIOGRAPHY_ONLY" if str(item.get("status") or "") == "NEEDS_USER_ACCESS" else
            "NO_LOCAL_FULLTEXT"
        )
        return BookSourceRecord(
            key=key,
            document_type=document_type,
            title=title,
            authors=tuple(str(author).strip() for author in authors),
            year=str(item.get("year") or "UNKNOWN"),
            doi=normalize_doi(item.get("doi")),
            isbn=str(item.get("isbn") or "").strip(),
            publisher=str(item.get("publisher") or "").strip(),
            edition=str(item.get("edition") or "").strip(),
            license=license_name,
            license_url=license_url,
            source_url=source_url,
            pdf_url=pdf_url,
            source_pdf=local_path,
            sha256=expected_sha if local_path else "",
            physical_pages=pages if local_path else None,
            availability=availability,
            rights_status=rights_status,
            chapter_index_state=str(item.get("chapter_index_state") or "NOT_INDEXED"),
        )

    @staticmethod
    def _https_url(value: object, error: str, *, optional: bool = False) -> str:
        text = str(value or "").strip()
        if not text and optional:
            return ""
        parsed = urlsplit(text)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError(error)
        return text

    def get(self, key: str) -> BookSourceRecord | None:
        return self.records.get(str(key))

    def search(self, query: str = "", *, limit: int = 25) -> list[BookSourceRecord]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("BOOK_SEARCH_LIMIT_INVALID")
        terms = [term.casefold() for term in re.findall(r"[\w-]+", query) if term.strip()]
        found = []
        for key, record in sorted(self.records.items()):
            haystack = " ".join((key, record.title, *record.authors, record.publisher,
                                 record.doi, record.isbn)).casefold()
            if all(term in haystack for term in terms):
                found.append(record)
        return found[:limit]
