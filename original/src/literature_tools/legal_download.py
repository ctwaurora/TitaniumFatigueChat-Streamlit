"""Fail-closed wrappers for two installed, lawful full-text download tools.

These wrappers only place candidate PDFs in incoming storage. Formal promotion
still requires the project's PDF, scientific, DeepRead and Evidence gates.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen


DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.I)
DENIED = ("sci-hub", "libgen", "annas-archive", "z-library", "scihub")


def normalize_doi(value: str) -> str:
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value.strip(), flags=re.I).lower()


def safe_doi(value: str) -> str:
    doi = normalize_doi(value)
    if not DOI_RE.fullmatch(doi) or any(part in doi for part in ("\n", "\r", "\x00")):
        raise ValueError("INVALID_DOI")
    return doi


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_pdf(path: Path, incoming_root: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_relative_to(incoming_root.resolve()):
        raise ValueError("PDF_OUTSIDE_INCOMING")
    if not resolved.is_file() or resolved.stat().st_size < 20_000:
        raise ValueError("PDF_MISSING_OR_TOO_SMALL")
    with resolved.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError("INVALID_PDF_MAGIC")
    import fitz

    with fitz.open(resolved) as document:
        if document.page_count < 3:
            raise ValueError("NOT_FULLTEXT_PDF")
        pages = document.page_count
    return {"file_path": str(resolved), "sha256": sha256(resolved), "bytes": resolved.stat().st_size, "page_count": pages}


@dataclass(frozen=True)
class LegalDownloaderConfig:
    scansci_python: Path
    scansci_bridge: Path
    scansci_data_dir: Path
    nature_node: Path
    nature_script: Path
    incoming_root: Path

    def verify(self) -> None:
        settings = json.loads((self.scansci_data_dir / "config.json").read_text(encoding="utf-8"))
        required_false = ("scihub_enabled", "vpnsci_enabled", "carsi_enabled", "ezproxy_enabled", "auto_relogin", "use_tor_for_scihub", "lane_mdpi_cdn", "oa_browser_fallback", "browser_humanize")
        if settings.get("download_strategy") != "legal_only" or any(settings.get(key) is not False for key in required_false):
            raise ValueError("SCANSCI_CONFIG_NOT_LEGAL_ONLY")
        if settings.get("scihub_domains") != []:
            raise ValueError("SCANSCI_GREY_DOMAINS_PRESENT")
        for executable in (self.scansci_python, self.scansci_bridge, self.nature_node, self.nature_script):
            if not executable.is_file():
                raise FileNotFoundError(executable)


def _result(doi: str, adapter: str, status: str, **extras: Any) -> dict[str, Any]:
    return {"doi": doi, "adapter": adapter, "status": status, "attempted_at": utc_now(), **extras}


def scansci_batch(dois: list[str], config: LegalDownloaderConfig, batch_name: str, timeout: int = 900) -> list[dict[str, Any]]:
    """Run only ScanSci's batch-lane API with a pinned legal-only config."""
    config.verify()
    identifiers = list(dict.fromkeys(safe_doi(doi) for doi in dois))
    if not identifiers:
        return []
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", batch_name):
        raise ValueError("INVALID_BATCH_NAME")
    target = config.incoming_root / "scansci" / batch_name
    target.mkdir(parents=True, exist_ok=False)
    queue = target / "doi_queue.txt"
    queue.write_text("\n".join(identifiers) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["SCANSCI_PDF_DATA_DIR"] = str(config.scansci_data_dir.resolve())
    completed = subprocess.run(
        [str(config.scansci_python), str(config.scansci_bridge), "--queue", str(queue), "--output", str(target)],
        cwd=target, env=env, capture_output=True, text=True, timeout=timeout, check=False,
    )
    manifest = target / "batch_results.json"
    if not manifest.is_file():
        return [_result(doi, "scansci_legal_only", "TOOL_FAILED", exit_code=completed.returncode, error=completed.stderr[-600:]) for doi in identifiers]
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    rows = raw.get("results", []) if isinstance(raw, dict) else raw
    by_doi = {normalize_doi(str(row.get("doi") or row.get("identifier") or "")): row for row in rows if isinstance(row, dict)}
    results = []
    for doi in identifiers:
        row = by_doi.get(doi, {})
        source = str(row.get("source") or row.get("provider") or "")
        file_value = str(row.get("file") or row.get("pdf_path") or "")
        if any(term in source.lower() for term in DENIED):
            results.append(_result(doi, "scansci_legal_only", "REJECTED_PROVENANCE", source=source))
            continue
        try:
            if not file_value:
                raise ValueError("NO_PDF_PATH")
            pdf = checked_pdf(Path(file_value), config.incoming_root)
            results.append(_result(doi, "scansci_legal_only", "CANDIDATE_PDF_DOWNLOADED", source=source, source_url=row.get("url") or "", **pdf))
        except (OSError, ValueError, RuntimeError) as exc:
            results.append(_result(doi, "scansci_legal_only", "NOT_DOWNLOADED", source=source, error=f"{type(exc).__name__}:{exc}"))
    return results


def nature_oa_fallback(doi: str, config: LegalDownloaderConfig, batch_name: str, timeout: int = 300) -> dict[str, Any]:
    """Use only Nature's explicit open-access route, without SI or browser route."""
    config.verify()
    identifier = safe_doi(doi)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", batch_name):
        raise ValueError("INVALID_BATCH_NAME")
    target = config.incoming_root / "nature_oa" / batch_name
    target.mkdir(parents=True, exist_ok=False)
    completed = subprocess.run(
        [str(config.nature_node), str(config.nature_script), "--dois", identifier, "--route", "open_access", "--no-si", "--out", str(target)],
        cwd=target, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=False,
    )
    manifests = sorted(target.glob("*manifest*.json"))
    try:
        raw = json.loads(completed.stdout)
    except json.JSONDecodeError:
        raw = {}
    rows = raw.get("results") or []
    row = rows[0] if rows else {}
    source_url = str(row.get("url") or row.get("pdf_url") or "")
    if any(term in source_url.lower() for term in DENIED):
        return _result(identifier, "nature_open_access", "REJECTED_PROVENANCE", source_url=source_url)
    files = list(target.glob("*.pdf"))
    if len(files) != 1:
        return _result(identifier, "nature_open_access", "NOT_DOWNLOADED", tool_status=row.get("status") or "", manifest=str(manifests[0]) if manifests else "", error=completed.stderr[-600:])
    try:
        pdf = checked_pdf(files[0], config.incoming_root)
    except (OSError, ValueError, RuntimeError) as exc:
        return _result(identifier, "nature_open_access", "INVALID_PDF", error=f"{type(exc).__name__}:{exc}")
    return _result(identifier, "nature_open_access", "CANDIDATE_PDF_DOWNLOADED", source_url=source_url, tool_status=row.get("status") or "", manifest=str(manifests[0]) if manifests else "", **pdf)


def official_repository_pdf(candidate: dict[str, Any], config: LegalDownloaderConfig, batch_name: str, timeout: int = 45) -> dict[str, Any]:
    """Direct official OSTI public-access fallback, with final-host validation."""
    identifier = safe_doi(str(candidate.get("DOI") or ""))
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", batch_name):
        raise ValueError("INVALID_BATCH_NAME")
    locations = candidate.get("OA_locations") or []
    selected = next((item for item in locations if str(item.get("source") or "").upper() == "OSTI"
                     and str(item.get("license") or "").upper() == "PUBLIC_ACCESS_LOCATION"
                     and urlparse(str(item.get("pdf_url") or "")).hostname in {"osti.gov", "www.osti.gov"}), None)
    if selected is None:
        return _result(identifier, "official_osti", "NO_VERIFIED_OFFICIAL_LOCATION")
    url = str(selected["pdf_url"])
    if urlparse(url).scheme != "https":
        return _result(identifier, "official_osti", "REJECTED_NON_HTTPS")
    target = config.incoming_root / "official_osti" / batch_name
    target.mkdir(parents=True, exist_ok=False)
    try:
        with urlopen(Request(url, headers={"User-Agent": "TitaniumFatigueChat/1.2 (lawful OA research)", "Accept": "application/pdf"}), timeout=timeout) as response:
            final_url = response.geturl()
            if urlparse(final_url).scheme != "https" or urlparse(final_url).hostname not in {"osti.gov", "www.osti.gov"}:
                raise ValueError("UNTRUSTED_REDIRECT_HOST")
            payload = response.read(120 * 1024 * 1024 + 1)
        if len(payload) > 120 * 1024 * 1024:
            raise ValueError("PDF_EXCEEDS_120MB")
        if not payload.startswith(b"%PDF-"):
            raise ValueError("INVALID_PDF_MAGIC")
        pdf_path = target / "official_fulltext.pdf"
        pdf_path.write_bytes(payload)
        pdf = checked_pdf(pdf_path, config.incoming_root)
    except (OSError, ValueError, RuntimeError) as exc:
        return _result(identifier, "official_osti", "NOT_DOWNLOADED", source_url=url, error=f"{type(exc).__name__}:{exc}")
    return _result(identifier, "official_osti", "CANDIDATE_PDF_DOWNLOADED", source_url=url, final_url=final_url, license=selected["license"], **pdf)
