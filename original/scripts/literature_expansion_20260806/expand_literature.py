"""Paper-oriented TitaniumFatigueChat literature expansion (2026-08-06 round).

The orchestrator reuses the project's existing legal OA discovery, download,
deep-read and quality-gate pipeline. It adds a P0-focused query plan, OpenAlex
citation chaining, incremental search/candidate/exclusion logs and a single
unified RAG rebuild at the end.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.oa_expansion_manager import refresh_formal_whitelist
from src.auto_oa_pipeline import (
    discover_oa_candidates,
    evaluate_auto_rag_gate,
    validate_oa_metadata,
)
from src.domain_scope import classify_literature_scope
from src.full_library_deep_read import set_queue_control
from src.oa_literature import (
    DEFAULT_TIMEOUT,
    USER_AGENT,
    _location_candidate,
    _now,
    _request_with_resilience,
    download_and_deep_read,
    normalize_doi,
    normalize_title,
    oa_download_allowed,
)
from src.pdf_naming import rename_new_formal_pdf
from src.stage1_store import (
    load_paper_manifest,
    update_paper_domain_scope,
    update_paper_library_status,
)
from src.unified_rag import build_unified_rag

from scripts.literature_expansion_20260806.audit_current_library import (
    P0_THEMES,
    _theme_matches,
)


OUT_DIR = ROOT / "outputs" / "literature_expansion_20260806"
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
NTRS_SEARCH_URL = "https://ntrs.nasa.gov/api/citations/search"
OSTI_RECORDS_URL = "https://www.osti.gov/api/v1/records"

CURATED_DOI_SEEDS = (
    "10.1007/s11661-008-9633-z",        # Ti-6246 VHCF crack initiation (Springer OA)
    "10.1007/s11837-015-1442-4",        # Beta titanium airframe review (Springer OA)
    "10.1007/s11661-020-05945-4",       # Microplasticity in alpha/beta Ti alloys (Springer OA)
    "10.1007/bf02321056",               # Fatigue: a complex subject, simple approximations (NASA NTRS)
    "10.3390/met8070506",               # Metastable beta titanium alloys review (MDPI OA)
    "10.3390/ma17010114",               # Biomedical titanium alloys review (MDPI OA)
    "10.1155/2019/2842416",             # Three-point bending fatigue TiAl6V4 (Hindawi OA)
    "10.1016/j.commatsci.2016.10.003",  # Residual stress/distortion prediction in AM (OSTI OA)
    "10.1016/j.ijfatigue.2018.09.022",  # EBM Ti-6Al-4V fatigue review (OSTI OA)
    "10.20944/preprints202511.1603.v1", # AM Ti-6Al-4V FCG phenomena preprint (Preprints.org)
)

TRANSFERABLE_NTRS_IDS = {
    "19730024067",  # A study of crack closure in fatigue (classic closure mechanism)
    "19650010514",  # Fatigue: a complex subject - some simple approximations (NASA)
}

NTRS_SEED_QUERIES = (
    "crack closure fatigue",
    "titanium fatigue crack growth",
    "Ti-6Al-4V fatigue",
    "electron beam melted Ti-6Al-4V",
    "titanium short crack fatigue",
    "probabilistic fatigue life titanium",
)

OSTI_SEED_QUERIES = (
    '"Ti-6Al-4V" fatigue crack growth',
    '"Ti-6Al-4V" residual stress fatigue',
    'titanium short crack fatigue',
)

REPOSITORY_HOST_HINTS = (
    "pmc.ncbi.nlm.nih.gov",
    "www.ncbi.nlm.nih.gov",
    "arxiv.org",
    "zenodo.org",
    "figshare.com",
    "core.ac.uk",
    "hal.science",
    "escholarship.org",
    "repository.",
    "researchgate.net",
    "osti.gov",
    "ntrs.nasa.gov",
)

PUBLISHER_HOST_HINTS = (
    "mdpi.com",
    "sciencedirect.com",
    "wiley.com",
    "springer.com",
    "tandfonline.com",
    "iopscience.iop.org",
)


def _host_rank(url: str) -> int:
    host = str(url or "").lower()
    if any(hint in host for hint in REPOSITORY_HOST_HINTS):
        return 0
    if any(hint in host for hint in PUBLISHER_HOST_HINTS):
        return 2
    return 1


def _download_with_timeout(
    candidate: dict[str, Any],
    base_dir: Path,
    session: Optional[requests.Session],
    timeout_seconds: int = 90,
) -> dict[str, Any]:
    result_holder: dict[str, Any] = {}

    def worker() -> None:
        try:
            result_holder["result"] = download_and_deep_read(
                candidate,
                base_dir=base_dir,
                session=session,
            )
        except Exception as exc:
            result_holder["error"] = f"{type(exc).__name__}:{exc}"

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout_seconds)
    if thread.is_alive():
        return {
            "status": "DOWNLOAD_TIMEOUT",
            "failure_reason": f"hard timeout {timeout_seconds}s",
            "candidate": candidate,
        }
    if "error" in result_holder:
        return {
            "status": "DOWNLOAD_FAILED",
            "failure_reason": str(result_holder["error"])[:300],
            "candidate": candidate,
        }
    return result_holder.get("result") or {
        "status": "DOWNLOAD_FAILED",
        "failure_reason": "empty result",
        "candidate": candidate,
    }

QUERY_PLAN: list[dict[str, Any]] = [
    # A. 残余应力与短裂纹直接证据
    {"query_id": "P0_RS_SC_01", "theme": "P0_RESIDUAL_STRESS_SHORT_CRACK", "query": "Ti-6Al-4V residual stress microstructurally short crack fatigue"},
    {"query_id": "P0_RS_SC_02", "theme": "P0_RESIDUAL_STRESS_SHORT_CRACK", "query": "Ti-6Al-4V residual stress small crack growth fatigue"},
    {"query_id": "P0_RS_SC_03", "theme": "P0_RESIDUAL_STRESS_SHORT_CRACK", "query": "Ti-6Al-4V residual stress crack closure Delta K effective"},
    {"query_id": "P0_RS_SC_04", "theme": "P0_RESIDUAL_STRESS_SHORT_CRACK", "query": "laser powder bed fusion Ti-6Al-4V residual stress fatigue crack growth"},
    {"query_id": "P0_RS_SC_05", "theme": "P0_RESIDUAL_STRESS_SHORT_CRACK", "query": "Ti-6Al-4V cyclic residual stress relaxation fatigue"},
    {"query_id": "P0_RS_SC_06", "theme": "P0_RESIDUAL_STRESS_SHORT_CRACK", "query": "Ti-6Al-4V residual stress redistribution crack propagation"},
    {"query_id": "P0_RS_SC_07", "theme": "P0_RESIDUAL_STRESS_SHORT_CRACK", "query": "Ti-6Al-4V neutron diffraction residual stress fatigue crack"},
    {"query_id": "P0_RS_SC_08", "theme": "P0_RESIDUAL_STRESS_SHORT_CRACK", "query": "Ti-6Al-4V synchrotron XRD residual stress fatigue"},
    {"query_id": "P0_RS_SC_09", "theme": "P0_RESIDUAL_STRESS_SHORT_CRACK", "query": "selective laser melted Ti-6Al-4V residual stress crack growth threshold"},
    {"query_id": "P0_RS_SC_10", "theme": "P0_RESIDUAL_STRESS_SHORT_CRACK", "query": "Ti-6Al-4V compressive tensile residual stress fatigue crack growth comparison"},
    # B. 微观组织与短裂纹直接证据
    {"query_id": "P0_MS_SC_01", "theme": "P0_MICROSTRUCTURE_SHORT_CRACK", "query": "Ti-6Al-4V alpha lath width short fatigue crack growth"},
    {"query_id": "P0_MS_SC_02", "theme": "P0_MICROSTRUCTURE_SHORT_CRACK", "query": "Ti-6Al-4V microstructurally short crack alpha colony"},
    {"query_id": "P0_MS_SC_03", "theme": "P0_MICROSTRUCTURE_SHORT_CRACK", "query": "Ti-6Al-4V short crack EBSD crack path prior beta grain"},
    {"query_id": "P0_MS_SC_04", "theme": "P0_MICROSTRUCTURE_SHORT_CRACK", "query": "Ti-6Al-4V martensite alpha prime short crack fatigue"},
    {"query_id": "P0_MS_SC_05", "theme": "P0_MICROSTRUCTURE_SHORT_CRACK", "query": "Ti-6Al-4V basal slip prismatic slip short fatigue crack"},
    {"query_id": "P0_MS_SC_06", "theme": "P0_MICROSTRUCTURE_SHORT_CRACK", "query": "Ti-6Al-4V crack deflection alpha colony orientation fatigue"},
    {"query_id": "P0_MS_SC_07", "theme": "P0_MICROSTRUCTURE_SHORT_CRACK", "query": "Ti-6Al-4V in situ EBSD short crack growth fatigue"},
    {"query_id": "P0_MS_SC_08", "theme": "P0_MICROSTRUCTURE_SHORT_CRACK", "query": "Ti-6Al-4V heat treatment alpha beta microstructure short crack"},
    {"query_id": "P0_MS_SC_09", "theme": "P0_MICROSTRUCTURE_SHORT_CRACK", "query": "additive manufactured Ti-6Al-4V microstructure fatigue short crack simulation"},
    {"query_id": "P0_MS_SC_10", "theme": "P0_MICROSTRUCTURE_SHORT_CRACK", "query": "Ti-6Al-4V microtexture facet fatigue crack initiation EBSD"},
    # C. 残余应力—微观组织交互
    {"query_id": "P0_INTERACT_01", "theme": "P0_INTERACTION", "query": "Ti-6Al-4V residual stress microstructure crack closure short crack"},
    {"query_id": "P0_INTERACT_02", "theme": "P0_INTERACTION", "query": "laser powder bed fusion Ti-6Al-4V residual stress alpha prime crack growth"},
    {"query_id": "P0_INTERACT_03", "theme": "P0_INTERACTION", "query": "Ti-6Al-4V residual stress texture EBSD fatigue crack propagation"},
    {"query_id": "P0_INTERACT_04", "theme": "P0_INTERACTION", "query": "Ti-6Al-4V residual stress stress relaxation microstructure crack growth same specimen"},
    # D. 短裂纹—长裂纹转变
    {"query_id": "P0_TRANS_01", "theme": "P0_SHORT_LONG_TRANSITION", "query": "Ti-6Al-4V short crack long crack transition fatigue"},
    {"query_id": "P0_TRANS_02", "theme": "P0_SHORT_LONG_TRANSITION", "query": "Ti-6Al-4V Kitagawa Takahashi threshold short crack"},
    {"query_id": "P0_TRANS_03", "theme": "P0_SHORT_LONG_TRANSITION", "query": "Ti-6Al-4V El Haddad intrinsic crack length fatigue"},
    {"query_id": "P0_TRANS_04", "theme": "P0_SHORT_LONG_TRANSITION", "query": "microstructurally short crack closure establishment long crack behavior"},
    {"query_id": "P0_TRANS_05", "theme": "P0_SHORT_LONG_TRANSITION", "query": "small crack anomaly titanium fatigue crack growth"},
    {"query_id": "P0_TRANS_06", "theme": "P0_SHORT_LONG_TRANSITION", "query": "titanium alloy short crack threshold stress intensity transition crack length"},
    # E. 反证、零效应与强条件依赖
    {"query_id": "P0_COUNTER_01", "theme": "P0_COUNTER", "query": "Ti-6Al-4V residual stress no effect fatigue crack growth"},
    {"query_id": "P0_COUNTER_02", "theme": "P0_COUNTER", "query": "Ti-6Al-4V residual stress relaxation rapid early cycles fatigue"},
    {"query_id": "P0_COUNTER_03", "theme": "P0_COUNTER", "query": "Ti-6Al-4V shot peening fatigue no improvement residual stress"},
    {"query_id": "P0_COUNTER_04", "theme": "P0_COUNTER", "query": "Ti-6Al-4V heat treatment fatigue residual stress benefit offset"},
    {"query_id": "P0_COUNTER_05", "theme": "P0_COUNTER", "query": "Ti-6Al-4V residual stress Delta K effective crack growth collapse"},
    {"query_id": "P0_COUNTER_06", "theme": "P0_COUNTER", "query": "Ti-6Al-4V crack growth residual stress insignificant effect"},
    # 权威公式原始来源
    {"query_id": "FORMULA_01", "theme": "FORMULA", "query": "Paris law fatigue crack growth original paper 1963"},
    {"query_id": "FORMULA_02", "theme": "FORMULA", "query": "Walker equation fatigue crack growth stress ratio 1970"},
    {"query_id": "FORMULA_03", "theme": "FORMULA", "query": "Forman equation fatigue crack growth stress ratio"},
    {"query_id": "FORMULA_04", "theme": "FORMULA", "query": "NASGRO crack growth equation fatigue"},
    {"query_id": "FORMULA_05", "theme": "FORMULA", "query": "Murakami square root area model fatigue limit defect"},
    {"query_id": "FORMULA_06", "theme": "FORMULA", "query": "Kitagawa Takahashi diagram fatigue crack growth threshold"},
    {"query_id": "FORMULA_07", "theme": "FORMULA", "query": "El Haddad intrinsic crack length fatigue threshold"},
    {"query_id": "FORMULA_08", "theme": "FORMULA", "query": "Basquin equation fatigue life original"},
    {"query_id": "FORMULA_09", "theme": "FORMULA", "query": "Coffin Manson equation low cycle fatigue original"},
    {"query_id": "FORMULA_10", "theme": "FORMULA", "query": "Smith Watson Topper fatigue parameter original"},
    {"query_id": "FORMULA_11", "theme": "FORMULA", "query": "Goodman Gerber mean stress fatigue life equation"},
    {"query_id": "FORMULA_12", "theme": "FORMULA", "query": "weakest link probabilistic fatigue model Weibull defect statistics"},
    # 平衡覆盖：热处理、表面、载荷、环境与其他工艺
    {"query_id": "BALANCE_01", "theme": "BALANCE", "query": "Ti-6Al-4V hot isostatic pressing fatigue crack growth additive"},
    {"query_id": "BALANCE_02", "theme": "BALANCE", "query": "Ti-6Al-4V annealed microstructure fatigue short crack"},
    {"query_id": "BALANCE_03", "theme": "BALANCE", "query": "Ti-6Al-4V laser shock peening fatigue crack growth"},
    {"query_id": "BALANCE_04", "theme": "BALANCE", "query": "Ti-6Al-4V surface roughness fatigue crack initiation additive"},
    {"query_id": "BALANCE_05", "theme": "BALANCE", "query": "Ti-6Al-4V stress ratio R effect fatigue crack growth threshold"},
    {"query_id": "BALANCE_06", "theme": "BALANCE", "query": "Ti-6Al-4V variable amplitude fatigue crack growth"},
    {"query_id": "BALANCE_07", "theme": "BALANCE", "query": "Ti-6Al-4V dwell fatigue crack initiation facet"},
    {"query_id": "BALANCE_08", "theme": "BALANCE", "query": "Ti-6Al-4V fretting fatigue crack growth"},
    {"query_id": "BALANCE_09", "theme": "BALANCE", "query": "Ti-6Al-4V corrosion fatigue crack growth saline"},
    {"query_id": "BALANCE_10", "theme": "BALANCE", "query": "Ti-6Al-4V multiaxial fatigue crack growth"},
    {"query_id": "BALANCE_11", "theme": "BALANCE", "query": "electron beam melted Ti-6Al-4V fatigue crack growth"},
    {"query_id": "BALANCE_12", "theme": "BALANCE", "query": "directed energy deposition Ti-6Al-4V fatigue"},
    {"query_id": "BALANCE_13", "theme": "BALANCE", "query": "wire arc additive Ti-6Al-4V fatigue crack growth"},
    {"query_id": "BALANCE_14", "theme": "BALANCE", "query": "Ti-6242 dwell fatigue crack initiation microtexture"},
    {"query_id": "BALANCE_15", "theme": "BALANCE", "query": "Ti-17 fatigue crack growth microstructure"},
    {"query_id": "BALANCE_16", "theme": "BALANCE", "query": "near alpha titanium alloy high temperature fatigue crack growth"},
]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def _append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(row)
    exists = path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _read_csv_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return {
            normalize_doi(str(row.get("doi") or ""))
            or normalize_title(str(row.get("title") or ""))
            for row in reader
        }


def _candidate_key(candidate: dict[str, Any]) -> str:
    return (
        normalize_doi(str(candidate.get("doi") or ""))
        or normalize_title(str(candidate.get("title") or ""))
    )


def _existing_formal(base_dir: Path) -> tuple[set[str], set[str], dict[str, dict[str, Any]]]:
    manifest = load_paper_manifest(base_dir)
    by_id: dict[str, dict[str, Any]] = {}
    dois: set[str] = set()
    titles: set[str] = set()
    for row in manifest:
        if row.get("library_status") == "FORMAL" and row.get("rag_status") == "INDEXED_STAGE3_UNIFIED":
            pid = str(row.get("paper_id") or "")
            by_id[pid] = row
            doi = normalize_doi(str(row.get("doi") or ""))
            title = normalize_title(str(row.get("title") or ""))
            if doi:
                dois.add(doi)
            if title:
                titles.add(title)
    return dois, titles, by_id


def _relevance_score(candidate: dict[str, Any]) -> float:
    text = " ".join([
        str(candidate.get("title") or ""),
        str(candidate.get("abstract") or ""),
    ]).lower()
    score = 0.0
    if re.search(r"\bti[- ]?6al[- ]?4v\b|\btc4\b|钛合金tc4", text):
        score += 50
    elif "titanium" in text or "钛" in text:
        score += 25
    if re.search(r"\b(?:fatigue|crack|cyclic|dwell)\b", text):
        score += 35
    if re.search(r"\b(?:l-pbf|slm|laser powder bed fusion|selective laser melting|additive|ebm|ded|waam)\b", text):
        score += 15
    if re.search(r"\bresidual stress", text):
        score += 20
    if re.search(r"\b(?:short crack|small crack|microstructurally short|physically short)\b", text):
        score += 20
    if re.search(r"\b(?:alpha lath|alpha colony|martensite|alpha prime|prior beta|texture|ebsd|grain boundary)\b", text):
        score += 15
    if re.search(r"\b(?:closure|delta k effective|k open|kopen)\b", text):
        score += 10
    if re.search(r"\b(?:transition|kitagawa|el haddad|threshold)\b", text):
        score += 10
    return score


def _openalex_candidates_from_works(works: Iterable[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for work in works:
        locations = [
            work.get("best_oa_location") or {},
            work.get("primary_location") or {},
            *(work.get("locations") or []),
        ]
        seen_urls = set()
        variants = 0
        for location in locations:
            if variants >= 4:
                break
            candidate = _location_candidate(work, location)
            url = str(candidate.get("pdf_url") or "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            candidate["source"] = source
            candidate["year"] = str(work.get("publication_year") or work.get("publication_date") or "")
            candidate["abstract"] = _openalex_abstract(work)
            candidates.append(candidate)
            variants += 1
    return candidates


def search_openalex_variants(
    query: str,
    *,
    max_results: int = 30,
    session: Optional[requests.Session] = None,
) -> list[dict[str, Any]]:
    response, _meta = _request_with_resilience(
        "get",
        OPENALEX_WORKS_URL,
        source="OpenAlex",
        session=session,
        params={
            "search": query,
            "filter": "is_oa:true,has_fulltext:true",
            "per-page": min(50, max(1, max_results)),
        },
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout=DEFAULT_TIMEOUT,
    )
    return _openalex_candidates_from_works(
        response.json().get("results") or [],
        "OpenAlex",
    )


def curated_doi_candidates(
    *,
    session: Optional[requests.Session] = None,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for doi in CURATED_DOI_SEEDS:
        try:
            response, _meta = _request_with_resilience(
                "get",
                f"{OPENALEX_WORKS_URL}/https://doi.org/{normalize_doi(doi)}",
                source="OpenAlex-curated",
                session=session,
                params={"mailto": "research@example.com"},
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=DEFAULT_TIMEOUT,
                acceptable_statuses=(404,),
            )
        except Exception:
            continue
        if response.status_code != 200:
            continue
        candidates.extend(
            _openalex_candidates_from_works([response.json()], "OpenAlex-curated")
        )
    return candidates


def ntrs_search_candidates(
    query: str,
    *,
    max_results: int = 12,
    session: Optional[requests.Session] = None,
) -> list[dict[str, Any]]:
    query = re.sub(r"\s+", " ", str(query or "").strip())
    candidates: list[dict[str, Any]] = []
    for attempt_query in (query, re.sub(r"\bTi-6Al-4V\b", "titanium", query)):
        try:
            response, _meta = _request_with_resilience(
                "post",
                NTRS_SEARCH_URL,
                source="NTRS",
                session=session,
                json={"q": attempt_query, "page": {"size": min(50, max(1, max_results))}},
                headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
                timeout=DEFAULT_TIMEOUT,
            )
        except Exception:
            continue
        items = (response.json() or {}).get("results") or []
        for item in items:
            if item.get("onlyAbstract") is True:
                continue
            downloads = list(item.get("downloads") or [])
            pdf_link = next(
                (
                    str((entry.get("links") or {}).get("pdf") or "").strip()
                    for entry in downloads
                    if (entry.get("links") or {}).get("pdf")
                ),
                "",
            )
            if not pdf_link:
                continue
            authors = "; ".join(
                str(((aff.get("meta") or {}).get("author") or {}).get("name") or "").strip()
                for aff in item.get("authorAffiliations") or []
            )
            record_id = str(item.get("id") or "")
            date = str(item.get("distributionDate") or item.get("submittedDate") or "")
            landing = f"https://ntrs.nasa.gov/citations/{record_id}" if record_id else ""
            title_text = str(item.get("title") or "")
            transferable = bool(
                not re.search(r"\btitanium\b|\bti\b|\btc4\b", title_text, re.I)
                and re.search(r"\b(?:crack closure|threshold|Paris|fatigue crack growth|intrinsic crack|Kitagawa|El Haddad|short crack)\b", title_text, re.I)
            ) or record_id in TRANSFERABLE_NTRS_IDS
            candidates.append({
                "source": "NTRS",
                "metadata_source": "NTRS",
                "title": title_text,
                "authors": authors,
                "date": date,
                "year": date[:4],
                "doi": "",
                "landing_page": landing,
                "pdf_url": pdf_link if pdf_link.startswith("https://") else f"https://ntrs.nasa.gov{pdf_link}",
                "license": "US-GOV-PUBLIC",
                "version": "record",
                "host_type": "government_repository",
                "is_oa": True,
                "oa_status": "green",
                "retrieved_at": _now(),
                "data_version": "stage3.0",
                "ntrs_id": record_id,
                "transferable_mechanism": transferable,
                "evidence_level": "LEVEL4_TRANSFERABLE_MECHANISM" if transferable else "",
            })
        if candidates:
            break
    return candidates[:max_results]


def osti_search_candidates(
    query: str,
    *,
    max_results: int = 12,
    session: Optional[requests.Session] = None,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    try:
        response, _meta = _request_with_resilience(
            "get",
            OSTI_RECORDS_URL,
            source="OSTI",
            session=session,
            params={"q": str(query or "").strip(), "rows": min(50, max(1, max_results))},
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=DEFAULT_TIMEOUT,
        )
    except Exception:
        return candidates
    payload = response.json()
    records = payload if isinstance(payload, list) else (payload.get("records") or [])
    for item in records:
        if not isinstance(item, dict):
            continue
        links = list(item.get("links") or [])
        pdf_url = ""
        landing = ""
        for link in links:
            href = str(link.get("href") or "")
            rel = str(link.get("rel") or "")
            if rel == "fulltext" and href:
                pdf_url = href
            elif rel == "citation" and href:
                landing = href
        if not pdf_url or not pdf_url.startswith("https://"):
            continue
        date = str(item.get("publication_date") or "")
        title_text = str(item.get("title") or "")
        transferable = bool(
            not re.search(r"\btitanium\b|\bti\b|\btc4\b", title_text, re.I)
            and re.search(r"\b(?:crack closure|threshold|Paris|fatigue crack growth|intrinsic crack|Kitagawa|El Haddad|short crack)\b", title_text, re.I)
        )
        candidates.append({
            "source": "OSTI",
            "metadata_source": "OSTI",
            "title": title_text,
            "authors": str(item.get("authors") or ""),
            "date": date,
            "year": date[:4],
            "doi": normalize_doi(str(item.get("doi") or "")),
            "landing_page": landing,
            "pdf_url": pdf_url,
            "license": "US-GOV-PUBLIC",
            "version": "record",
            "host_type": "government_repository",
            "is_oa": True,
            "oa_status": "green",
            "retrieved_at": _now(),
            "data_version": "stage3.0",
            "osti_id": str(item.get("osti_id") or ""),
            "transferable_mechanism": transferable,
            "evidence_level": "LEVEL4_TRANSFERABLE_MECHANISM" if transferable else "",
        })
    return candidates[:max_results]


def _trusted_repository_candidate(candidate: dict[str, Any]) -> bool:
    title = str(candidate.get("title") or "").strip()
    authors = str(candidate.get("authors") or "").strip()
    pdf_url = str(candidate.get("pdf_url") or "").strip()
    landing = str(candidate.get("landing_page") or "").strip()
    return bool(
        title
        and authors
        and pdf_url.startswith("https://")
        and (landing.startswith("https://") or pdf_url.startswith("https://"))
        and candidate.get("is_oa") is True
        and str(candidate.get("oa_status") or "").strip()
    )


def ntrs_seed_candidates(
    *,
    session: Optional[requests.Session] = None,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for query in NTRS_SEED_QUERIES:
        try:
            rows = ntrs_search_candidates(query, max_results=12, session=session)
        except Exception:
            rows = []
        for row in rows:
            key = _candidate_key(row)
            if key:
                merged.setdefault(key, row)
    return list(merged.values())


def osti_seed_candidates(
    *,
    session: Optional[requests.Session] = None,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for query in OSTI_SEED_QUERIES:
        try:
            rows = osti_search_candidates(query, max_results=12, session=session)
        except Exception:
            rows = []
        for row in rows:
            key = _candidate_key(row)
            if key:
                merged.setdefault(key, row)
    return list(merged.values())


def _openalex_abstract(work: dict[str, Any]) -> str:
    inverted = work.get("abstract_inverted_index")
    if not isinstance(inverted, dict):
        return ""
    items = []
    for token, positions in inverted.items():
        for position in positions:
            items.append((int(position), str(token)))
    return " ".join(token for _, token in sorted(items))


def openalex_chain_candidates(
    seed_dois: list[str],
    *,
    session: Optional[requests.Session],
    max_results: int = 40,
) -> list[dict[str, Any]]:
    """Backward/forward citation chaining from real seed works via OpenAlex."""
    candidates: list[dict[str, Any]] = []
    seen_work_ids: set[str] = set()
    for doi in seed_dois:
        if not doi:
            continue
        try:
            response, _meta = _request_with_resilience(
                "get",
                f"{OPENALEX_WORKS_URL}/https://doi.org/{normalize_doi(doi)}",
                source="OpenAlex-chain",
                session=session,
                params={"mailto": "research@example.com"},
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=DEFAULT_TIMEOUT,
                acceptable_statuses=(404,),
            )
        except Exception:
            continue
        if response.status_code != 200:
            continue
        work = response.json()
        work_id = str(work.get("id") or "")
        if work_id:
            seen_work_ids.add(work_id)
        referenced = list(work.get("referenced_works") or [])
        # Backward: references of the seed (fetch up to 50 at once).
        if referenced:
            filter_value = "ids.openalex:" + "|".join(
                str(value).split("/")[-1] for value in referenced[:50]
            )
            try:
                response, _meta = _request_with_resilience(
                    "get",
                    OPENALEX_WORKS_URL,
                    source="OpenAlex-chain-refs",
                    session=session,
                    params={
                        "filter": f"ids.openalex:{filter_value.split(':', 1)[1]},is_oa:true,has_fulltext:true",
                        "per-page": 50,
                        "mailto": "research@example.com",
                    },
                    headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                    timeout=DEFAULT_TIMEOUT,
                )
                for item in response.json().get("results") or []:
                    if str(item.get("id") or "") not in seen_work_ids:
                        seen_work_ids.add(str(item.get("id") or ""))
                        candidates.extend(_openalex_candidates_from_works([item], "OpenAlex-chain-reference"))
            except Exception:
                pass
        # Forward: works citing the seed.
        if work_id:
            try:
                response, _meta = _request_with_resilience(
                    "get",
                    OPENALEX_WORKS_URL,
                    source="OpenAlex-chain-cited-by",
                    session=session,
                    params={
                        "filter": f"cites:{work_id.split('/')[-1]},is_oa:true,has_fulltext:true",
                        "per-page": 50,
                        "mailto": "research@example.com",
                    },
                    headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                    timeout=DEFAULT_TIMEOUT,
                )
                for item in response.json().get("results") or []:
                    if str(item.get("id") or "") not in seen_work_ids:
                        seen_work_ids.add(str(item.get("id") or ""))
                        candidates.extend(_openalex_candidates_from_works([item], "OpenAlex-chain-cited-by"))
            except Exception:
                pass
        if len(candidates) >= max_results:
            break
    return candidates[:max_results]


def _seed_dois_from_library(base_dir: Path) -> list[str]:
    _, _, by_id = _existing_formal(base_dir)
    keywords = (
        "microstructurally short", "small crack", "short crack", "residual stress",
        "crack closure", "ebsd", "alpha lath", "kitagawa", "el haddad",
        "hip", "heat treatment", "crack growth", "texture",
    )
    seeds: list[str] = []
    seen: set[str] = set()
    for row in by_id.values():
        text = f"{row.get('title') or ''} {row.get('normalized_title') or ''}".lower()
        if any(keyword in text for keyword in keywords):
            doi = normalize_doi(str(row.get("doi") or ""))
            if doi and doi not in seen:
                seen.add(doi)
                seeds.append(doi)
    return seeds[:25]


def _log_query(
    query_id: str,
    query: str,
    theme: str,
    source: str,
    returned: int,
    deduped: int,
    fulltext_acquired: int,
    candidate_count: int,
    formal_added: int,
    exclusion_reasons: str,
) -> None:
    _append_csv(OUT_DIR / "search_query_log.csv", {
        "query_id": query_id,
        "theme": theme,
        "data_source": source,
        "search_expression": query,
        "search_date": _now(),
        "returned_count": returned,
        "deduplicated_count": deduped,
        "fulltext_acquired_count": fulltext_acquired,
        "candidate_count": candidate_count,
        "formal_added_count": formal_added,
        "exclusion_reasons": exclusion_reasons,
    })


def _log_excluded(candidate: dict[str, Any], reason: str, query_id: str, detail: str = "") -> None:
    _append_csv(OUT_DIR / "excluded_records.csv", {
        "candidate_id": _candidate_key(candidate),
        "title": candidate.get("title") or "",
        "authors": candidate.get("authors") or "",
        "year": candidate.get("year") or candidate.get("date") or "",
        "doi": normalize_doi(str(candidate.get("doi") or "")),
        "source": candidate.get("source") or "",
        "landing_page": candidate.get("landing_page") or "",
        "pdf_url": candidate.get("pdf_url") or "",
        "query_id": query_id,
        "exclusion_reason": reason,
        "detail": detail[:500],
        "excluded_at": _now(),
    })


def _log_discovered(candidate: dict[str, Any], query_id: str, status: str) -> None:
    _append_csv(OUT_DIR / "discovered_candidates.csv", {
        "candidate_id": _candidate_key(candidate),
        "title": candidate.get("title") or "",
        "authors": candidate.get("authors") or "",
        "year": candidate.get("year") or candidate.get("date") or "",
        "doi": normalize_doi(str(candidate.get("doi") or "")),
        "source": candidate.get("source") or "",
        "landing_page": candidate.get("landing_page") or "",
        "pdf_url": candidate.get("pdf_url") or "",
        "license": candidate.get("license") or "",
        "oa_status": candidate.get("oa_status") or "",
        "query_id": query_id,
        "relevance_score": round(float(_relevance_score(candidate)), 2),
        "status": status,
        "discovered_at": _now(),
    })


def _log_acquired(
    candidate: dict[str, Any],
    result: dict[str, Any],
    query_id: str,
    gate: Optional[dict[str, Any]],
) -> None:
    _append_csv(OUT_DIR / "acquired_fulltexts.csv", {
        "paper_id": result.get("paper_id") or "",
        "title": candidate.get("title") or result.get("title") or "",
        "authors": candidate.get("authors") or "",
        "year": candidate.get("year") or candidate.get("date") or "",
        "doi": normalize_doi(str(candidate.get("doi") or "")),
        "source": candidate.get("source") or "",
        "pdf_url": candidate.get("pdf_url") or "",
        "license": candidate.get("license") or "",
        "file_hash_sha256": result.get("file_hash_sha256") or "",
        "file_size": result.get("file_size") or 0,
        "real_page_count": result.get("real_page_count") or 0,
        "processed_page_count": result.get("processed_page_count") or 0,
        "evidence_count": result.get("evidence_count") or 0,
        "direct_evidence_count": result.get("direct_evidence_count") or 0,
        "download_status": result.get("status") or "",
        "quality_gate": "PASSED" if gate and gate.get("passed") else "FAILED",
        "gate_reasons": ";".join(gate.get("reasons") or []) if gate else "",
        "query_id": query_id,
        "acquired_at": _now(),
    })


def run_queries(
    base_dir: Path,
    *,
    max_downloads: int,
    per_query: int,
    dry_run: bool,
    query_filter: Optional[str],
    resume: bool,
    session: Optional[requests.Session],
) -> dict[str, Any]:
    existing_dois, existing_titles, existing_by_id = _existing_formal(base_dir)
    attempted = _read_csv_keys(OUT_DIR / "excluded_records.csv")
    attempted |= _read_csv_keys(OUT_DIR / "acquired_fulltexts.csv")
    attempted |= existing_dois | existing_titles
    attempted_urls: set[tuple[str, str]] = set()
    seen: dict[str, dict[str, Any]] = {}
    excluded_reasons: Counter[str] = Counter()
    pending_formal: list[str] = []
    completed_query_ids: set[str] = set()
    if resume:
        state = _read_json(OUT_DIR / "expansion_state.json", {})
        pending_formal = [
            pid for pid in dict.fromkeys(state.get("pending_formal_paper_ids") or [])
            if pid not in existing_by_id
        ]
        if (OUT_DIR / "search_query_log.csv").exists():
            with (OUT_DIR / "search_query_log.csv").open("r", encoding="utf-8-sig", newline="") as handle:
                completed_query_ids = {
                    str(row.get("query_id") or "")
                    for row in csv.DictReader(handle)
                    if row.get("query_id")
                }
    query_log: list[dict[str, Any]] = []
    downloads = 0
    acquired = 0
    added = 0

    seeds = _seed_dois_from_library(base_dir)
    for repository in (ntrs_seed_candidates, osti_seed_candidates):
        try:
            for candidate in repository(session=session):
                if _trusted_repository_candidate(candidate):
                    seen.setdefault(_candidate_key(candidate), candidate)
        except Exception:
            pass
    for plan in QUERY_PLAN:
        if downloads >= max_downloads:
            break
        query_id = str(plan["query_id"])
        if query_filter and query_filter not in query_id:
            continue
        if resume and query_id in completed_query_ids:
            continue
        query = str(plan["query"])
        theme = str(plan["theme"])
        print(f"[query] {query_id}: {query}", flush=True)
        try:
            discovery = discover_oa_candidates(
                query,
                max_results_per_source=max(6, per_query * 3),
                session=session,
                base_dir=base_dir,
            )
        except Exception as exc:
            _log_query(query_id, query, theme, "OpenAlex+Crossref+S2+Unpaywall", 0, 0, 0, 0, 0, f"DISCOVERY_ERROR:{exc}")
            continue
        raw_candidates = list(discovery.get("candidates") or [])
        chain_candidates: list[dict[str, Any]] = []
        variant_candidates: list[dict[str, Any]] = []
        repository_candidates: list[dict[str, Any]] = []
        if theme.startswith("P0_") or theme == "FORMULA":
            try:
                chain_candidates = openalex_chain_candidates(seeds[:8], session=session, max_results=per_query * 2)
            except Exception:
                chain_candidates = []
        try:
            variant_candidates = search_openalex_variants(
                query,
                max_results=max(10, per_query * 4),
                session=session,
            )
        except Exception:
            variant_candidates = []
        if theme.startswith("P0_") or theme == "FORMULA":
            try:
                repository_candidates.extend(ntrs_search_candidates(query, max_results=max(6, per_query), session=session))
            except Exception:
                pass
            try:
                repository_candidates.extend(osti_search_candidates(query, max_results=max(6, per_query), session=session))
            except Exception:
                pass
        curated: list[dict[str, Any]] = []
        if theme.startswith("P0_") or theme in {"FORMULA", "BALANCE"}:
            try:
                curated = curated_doi_candidates(session=session)
            except Exception:
                curated = []
        candidates: list[dict[str, Any]] = []
        for candidate in [*raw_candidates, *chain_candidates, *variant_candidates, *curated, *repository_candidates]:
            normalized = dict(candidate)
            if str(normalized.get("source") or "").startswith("OpenAlex"):
                normalized["metadata_source"] = "OpenAlex"
            if str(normalized.get("source") or "") in {"NTRS", "OSTI"}:
                if not _trusted_repository_candidate(normalized):
                    continue
                checked = normalized
            else:
                checked = validate_oa_metadata(normalized)
                if checked.get("validation_status") != "VALID_METADATA":
                    continue
            key = _candidate_key(checked)
            if not key:
                continue
            seen.setdefault(key, checked)
        unique = list(seen.values())
        ranked = sorted(unique, key=_relevance_score, reverse=True)
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for candidate in ranked:
            grouped[_candidate_key(candidate)].append(candidate)
        for key, variants in grouped.items():
            if downloads >= max_downloads:
                break
            if key in attempted:
                continue
            ordered_variants = sorted(
                variants,
                key=lambda item: (_host_rank(str(item.get("pdf_url") or "")), -_relevance_score(item)),
            )
            group_success = False
            for candidate in ordered_variants[:4]:
                if downloads >= max_downloads:
                    break
                variant_url = str(candidate.get("pdf_url") or "")
                if (key, variant_url) in attempted_urls:
                    continue
                attempted_urls.add((key, variant_url))
                _log_discovered(candidate, query_id, "DISCOVERED")
                scope = classify_literature_scope(candidate)
                candidate = {**candidate, **scope}
                if scope["domain_scope"] == "OUT_OF_SCOPE":
                    if candidate.get("transferable_mechanism"):
                        scope = {
                            "domain_scope": "CONTEXT",
                            "scope_reason": "TRANSFERABLE_MECHANISM_EXPLICIT_SEED",
                        }
                        candidate = {**candidate, **scope}
                    else:
                        reason = "NOT_TITANIUM_FATIGUE" if not any(
                            term in str(candidate.get("title") or "").lower()
                            for term in ("titanium", "ti-6al-4v", "tc4", "钛")
                        ) else "OUT_OF_SCOPE"
                        _log_excluded(candidate, reason, query_id, scope.get("scope_reason") or "")
                        excluded_reasons[reason] += 1
                        continue
                allowed, reason = oa_download_allowed(candidate)
                if not allowed:
                    _log_excluded(candidate, reason, query_id)
                    excluded_reasons[reason] += 1
                    continue
                if dry_run:
                    downloads += 1
                    group_success = True
                    break
                try:
                    result = _download_with_timeout(
                        candidate,
                        base_dir=base_dir,
                        session=session,
                        timeout_seconds=90,
                    )
                except Exception as exc:
                    result = {
                        "status": "DOWNLOAD_FAILED",
                        "failure_reason": str(exc)[:300],
                        "candidate": candidate,
                    }
                status = str(result.get("status") or "FAILED")
                downloads += 1
                if status == "DUPLICATE_SKIPPED":
                    reason = str(result.get("reason") or "DUPLICATE_SKIPPED")
                    _log_excluded(candidate, reason, query_id)
                    excluded_reasons[reason] += 1
                    group_success = True
                    break
                if status not in {"DEEP_READ_COMPLETE", "DEEP_READ_PARTIAL"}:
                    _log_excluded(
                        candidate,
                        status,
                        query_id,
                        str(result.get("failure_reason") or result.get("reason") or ""),
                    )
                    excluded_reasons[status] += 1
                    continue
                paper_id = str(result.get("paper_id") or "")
                if paper_id in existing_by_id:
                    _log_excluded(candidate, "DUPLICATE_DOI_OR_TITLE", query_id, "existing formal paper id")
                    excluded_reasons["DUPLICATE_DOI_OR_TITLE"] += 1
                    group_success = True
                    break
                gate = None
                if status == "DEEP_READ_COMPLETE":
                    gate = evaluate_auto_rag_gate(paper_id, base_dir=base_dir)
                _log_acquired(candidate, result, query_id, gate)
                if gate and gate.get("passed") and paper_id not in pending_formal:
                    if candidate.get("transferable_mechanism"):
                        update_paper_domain_scope(
                            paper_id,
                            "CONTEXT",
                            scope_reason="TRANSFERABLE_MECHANISM_FROM_LEGAL_REPOSITORY",
                            base_dir=base_dir,
                        )
                    pending_formal.append(paper_id)
                    acquired += 1
                    group_success = True
                    break
                reasons = ";".join(gate.get("reasons") or []) if gate else "DEEP_READ_PARTIAL"
                _log_excluded(candidate, "EVIDENCE_TOO_WEAK" if gate else "DEEP_READ_PARTIAL", query_id, reasons)
                excluded_reasons["EVIDENCE_TOO_WEAK" if gate else "DEEP_READ_PARTIAL"] += 1
                continue
            attempted.add(key)

        deduped = len(unique)
        fulltext_count = sum(
            1
            for row in _read_jsonl(base_dir / "data" / "oa" / "downloads.jsonl")
        ) if (base_dir / "data" / "oa" / "downloads.jsonl").exists() else 0
        _log_query(
            query_id,
            query,
            theme,
            "OpenAlex;Crossref;SemanticScholar;Unpaywall-if-configured;OpenAlex-citation-chain;NTRS;OSTI",
            len(raw_candidates) + len(chain_candidates) + len(repository_candidates),
            deduped,
            fulltext_count,
            deduped,
            len(pending_formal),
            ";".join(f"{name}:{count}" for name, count in excluded_reasons.items()),
        )
        query_log.append({
            "query_id": query_id,
            "theme": theme,
            "query": query,
            "returned_count": len(raw_candidates) + len(chain_candidates) + len(repository_candidates),
            "deduplicated_count": deduped,
            "candidate_count": deduped,
            "fulltext_acquired_count": fulltext_count,
            "formal_added_count": len(pending_formal),
        })
        print(json.dumps({
            "query_id": query_id,
            "returned": len(raw_candidates) + len(chain_candidates) + len(repository_candidates),
            "candidates": len(unique),
            "downloads": downloads,
            "pending_formal": len(pending_formal),
        }, ensure_ascii=False), flush=True)

    result = {
        "downloads": downloads,
        "acquired_deep_read_complete": acquired,
        "pending_formal_paper_ids": pending_formal,
        "excluded_reason_counts": dict(excluded_reasons),
        "query_log": query_log,
        "seed_dois_used": seeds,
    }
    _write_json(OUT_DIR / "expansion_state.json", result)
    return result


def finalize(base_dir: Path, pending_formal: list[str]) -> dict[str, Any]:
    existing_dois, existing_titles, existing_by_id = _existing_formal(base_dir)
    new_ids = [pid for pid in dict.fromkeys(pending_formal) if pid not in existing_by_id]
    if not new_ids:
        return {"finalized_paper_count": 0, "rag_paper_count": len(existing_by_id)}
    all_ids = list(dict.fromkeys([*existing_by_id, *new_ids]))
    rag = build_unified_rag(all_ids, base_dir=base_dir, required_paper_ids=all_ids)
    rag_manifest = _read_json(base_dir / "data" / "rag" / "manifest.json", {})
    accepted = {str(value) for value in (rag_manifest.get("paper_ids") or [])}
    renamed = 0
    for paper_id in new_ids:
        if paper_id not in accepted:
            continue
        update_paper_library_status(paper_id, "FORMAL", base_dir=base_dir)
        try:
            naming = rename_new_formal_pdf(base_dir, paper_id)
            renamed += int(naming.get("renamed_count") or 0)
        except Exception as exc:
            print(f"[rename-failed] {paper_id}: {exc}", flush=True)
    whitelist = refresh_formal_whitelist(base_dir)
    return {
        "finalized_paper_count": len([pid for pid in new_ids if pid in accepted]),
        "rag_paper_count": len(accepted),
        "whitelist_paper_count": len(whitelist),
        "renamed_pdf_count": renamed,
        "rag_status": rag,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=ROOT)
    parser.add_argument("--max-downloads", type=int, default=80)
    parser.add_argument("--per-query", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--query-filter", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    base_dir = args.base_dir.resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.finalize_only:
        state = _read_json(OUT_DIR / "expansion_state.json", {})
        pending = list(state.get("pending_formal_paper_ids") or [])
        summary = finalize(base_dir, pending)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    control_path = base_dir / "data" / "system" / "pdf_watch_control.json"
    previous_control = str(
        (_read_json(control_path, {}) or {}).get("action") or "RUN"
    )
    set_queue_control("PAUSE", base_dir=base_dir)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    try:
        state = run_queries(
            base_dir,
            max_downloads=args.max_downloads,
            per_query=args.per_query,
            dry_run=args.dry_run,
            query_filter=args.query_filter,
            resume=args.resume,
            session=session,
        )
        if args.dry_run:
            print(json.dumps(state, ensure_ascii=False, indent=2))
            return 0
        summary = finalize(base_dir, list(state["pending_formal_paper_ids"]))
        _write_json(OUT_DIR / "finalize_state.json", summary)
        print(json.dumps({**state, "finalize": summary}, ensure_ascii=False, indent=2))
        return 0
    finally:
        set_queue_control(previous_control, base_dir=base_dir)


if __name__ == "__main__":
    raise SystemExit(main())
