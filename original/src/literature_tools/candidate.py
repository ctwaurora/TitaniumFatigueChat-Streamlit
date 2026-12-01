"""Single candidate schema and conservative metadata-only deduplication."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from src.literature_sources.base import SourceCandidate, normalize_doi
from src.stage1_store import normalize_title


TOPIC_PATTERNS = {
    "ADDITIVE_MANUFACTURING": r"additive manufactur|powder bed|\bLPBF\b|\bSLM\b|\bEBM\b|\bSEBM\b|\bDED\b|\bWAAM\b|laser metal deposition",
    "DEFECT": r"defect|pore|porosit|lack of fusion|keyhole|inclusion|sqrt\s*\(?area|internal initiation",
    "SURFACE": r"surface|roughness|machining|polish|etching|peening|hirtis|ultrasonic rolling",
    "POST_PROCESSING": r"\bHIP\b|hot isostatic|stress relief|anneal|aging|ageing|heat treatment|solution treatment",
    "MICROSTRUCTURE": r"microstructur|martensite|lamellar|bimodal|basketweave|texture|grain size|phase fraction",
    "RESIDUAL_STRESS": r"residual stress|stress redistribution|stress relaxation|contour method|hole drilling|\bXRD\b",
    "FATIGUE_REGIME": r"\bLCF\b|\bHCF\b|\bVHCF\b|gigacycle|ultrasonic fatigue|dwell|thermomechanical fatigue|fretting",
    "CRACK_INITIATION": r"crack initiation|surface initiation|internal initiation|subsurface initiation|facet initiation",
    "SHORT_CRACK": r"short crack|small crack|microstructurally short|physically short",
    "FATIGUE_CRACK_GROWTH": r"crack growth|crack propagation|\bFCG\b|\bda\s*/\s*dN\b|Paris regime|Delta\s*K|threshold|crack closure",
}
TI_RE = re.compile(r"titanium|\bTi[-–]?(?:6Al4V|17|60|6242|6246|5553|1023|5Al)|\bTC(?:4|11)\b|\bTiAl\b", re.I)
FATIGUE_RE = re.compile(r"fatigue|cyclic|crack growth|crack propagation|short crack|small crack|dwell|fretting", re.I)
ALLOY_PATTERNS = (
    ("TI_6AL_4V", r"Ti\s*[-–]?\s*6\s*Al\s*[-–]?\s*4\s*V|\bTi64\b|\bTC4\b"),
    ("TI_17", r"\bTi\s*[-–]?\s*17\b|\bTC17\b"),
    ("TI_60", r"\bTi\s*[-–]?\s*60\b"),
    ("TI_6242", r"\bTi\s*[-–]?\s*6242(?:Si)?\b"),
    ("TI_6246", r"\bTi\s*[-–]?\s*6246\b"),
    ("TI_5553", r"\bTi\s*[-–]?\s*5553\b|Ti\s*[-–]?\s*5Al[-–]?5Mo[-–]?5V[-–]?3Cr"),
    ("TI_1023", r"\bTi\s*[-–]?\s*1023\b"),
    ("TC11", r"\bTC11\b"),
    ("TI_AL", r"\bTiAl\b|titanium aluminide"),
)
PROCESS_PATTERNS = (
    ("LPBF", r"\bLPBF\b|\bSLM\b|laser powder bed|selective laser melting|PBF-LB"),
    ("EBM", r"\bEBM\b|electron beam melting|SEBM"),
    ("DED", r"\bDED\b|directed energy deposition|\bLENS\b|laser metal deposition"),
    ("WAAM", r"\bWAAM\b|wire[- ]arc additive"),
    ("WROUGHT", r"wrought"), ("FORGED", r"forg(?:ed|ing)"),
    ("ROLLED", r"roll(?:ed|ing)"), ("CAST", r"cast(?:ing)?"),
    ("WELDING", r"weld(?:ed|ing)"),
)
REGIME_PATTERNS = (
    ("LCF", r"low[- ]cycle fatigue|\bLCF\b"),
    ("HCF", r"high[- ]cycle fatigue|(?<!V)\bHCF\b"),
    ("VHCF", r"very[- ]high[- ]cycle fatigue|\bVHCF\b|gigacycle"),
    ("DWELL", r"dwell|load hold"),
    ("FCG", r"fatigue crack growth|fatigue crack propagation|\bFCG\b|crack growth"),
    ("SHORT_CRACK", r"short[- ]crack|small[- ]crack"),
    ("FRETTING", r"fretting"),
    ("TMF", r"thermomechanical fatigue|\bTMF\b"),
    ("HIGH_TEMPERATURE", r"high[- ]temperature fatigue|elevated[- ]temperature fatigue"),
    ("ENVIRONMENTAL", r"corrosion fatigue|environmental fatigue|hydrogen[- ]assisted fatigue"),
)
MECHANISM_PATTERNS = (
    ("DEFECT", r"defect|pore|porosity|lack of fusion|keyhole"),
    ("SURFACE", r"surface roughness|surface condition|surface treatment"),
    ("RESIDUAL_STRESS", r"residual stress"),
    ("MICROSTRUCTURE", r"microstructur|grain size|lamellar|bimodal"),
    ("TEXTURE", r"texture|crystallographic orientation"),
    ("FACET", r"facet|basal crack"),
    ("CRACK_CLOSURE", r"crack closure"),
    ("DELTA_K_EFF", r"delta\s*k\s*eff|effective stress intensity"),
    ("THRESHOLD", r"crack growth threshold|fatigue threshold|delta\s*k\s*th"),
)
CHARACTERIZATION_PATTERNS = (
    ("SEM", r"\bSEM\b|scanning electron microscop"),
    ("EBSD", r"\bEBSD\b|electron backscatter diffraction"),
    ("XCT", r"\bXCT\b|micro[- ]?ct|computed tomograph"),
    ("XRD", r"\bXRD\b|x[- ]ray diffraction"),
    ("DIC", r"\bDIC\b|digital image correlation"),
    ("TEM", r"\bTEM\b|transmission electron microscop"),
)


@dataclass
class CandidateRecord:
    candidate_id: str
    document_id: str = ""
    canonical_title: str = ""
    authors: list[str] = field(default_factory=list)
    year: str = "UNKNOWN"
    journal: str = "UNKNOWN"
    DOI: str = ""
    arxiv_id: str = ""
    openalex_id: str = ""
    semantic_scholar_id: str = ""
    publication_type: str = "UNKNOWN"
    publication_stage: str = "UNKNOWN"
    material: str = "UNKNOWN"
    alloy: str = "OTHER_TI"
    process: str = "OTHER"
    fatigue_regime: list[str] = field(default_factory=list)
    mechanisms: list[str] = field(default_factory=list)
    characterization: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    primary_topic: str = "UNCLASSIFIED"
    secondary_tags: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    OA_locations: list[dict[str, Any]] = field(default_factory=list)
    fulltext_locations: list[dict[str, Any]] = field(default_factory=list)
    citation_count: int = 0
    gap_priority: str = "UNASSESSED"
    scientific_relevance_score: float = 0.0
    fulltext_availability_score: float = 0.0
    tier_candidate: str = "UNASSIGNED"
    discovery_score: float = 0.0
    formal_status: str = "DISCOVERED_PENDING_FORMAL_GATE"
    abstract: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def from_source(row: SourceCandidate) -> CandidateRecord:
    title = str(row.title or "").strip()
    doi = normalize_doi(row.DOI)
    key = doi or f"{normalize_title(title)}|{row.year}|{(row.authors or [''])[0].casefold()}"
    candidate_id = "EXP-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16].upper()
    sample = f"{title} {row.abstract or ''}"
    title_topics = [name for name, pattern in TOPIC_PATTERNS.items() if re.search(pattern, title, re.I)]
    all_topics = [name for name, pattern in TOPIC_PATTERNS.items() if re.search(pattern, sample, re.I)]
    topics = title_topics + [name for name in all_topics if name not in title_topics]
    alloy = next((name for name, pattern in ALLOY_PATTERNS if re.search(pattern, title, re.I)), "OTHER_TI")
    process = next((name for name, pattern in PROCESS_PATTERNS if re.search(pattern, title, re.I)), "OTHER")
    ti_title = bool(TI_RE.search(title))
    fatigue_title = bool(FATIGUE_RE.search(title))
    oa_pdf = any(str(location.get("pdf_url") or "").startswith("https://") and str(location.get("is_oa") or "").lower() != "false" for location in row.OA_locations)
    relevance = 30 * ti_title + 30 * fatigue_title + 10 * bool(TI_RE.search(sample)) + 10 * bool(FATIGUE_RE.search(sample))
    availability = 100.0 if oa_pdf else (50.0 if row.OA_status.upper() in {"OPEN", "GOLD", "GREEN", "BRONZE"} else 0.0)
    score = 30 * ti_title + 30 * fatigue_title + 15 * oa_pdf + 5 * bool(doi) + min(20.0, 4.0 * math.log1p(max(0, row.citation_count)))
    primary = title_topics[0] if title_topics else (topics[0] if topics else "UNCLASSIFIED")
    return CandidateRecord(
        candidate_id=candidate_id, canonical_title=title, authors=list(row.authors),
        year=str(row.year or "UNKNOWN"), journal=str(row.journal or "UNKNOWN"), DOI=doi,
        arxiv_id=row.arxiv_id, openalex_id=row.openalex_id, semantic_scholar_id=row.semantic_scholar_id,
        publication_type=(row.publication_types or ["UNKNOWN"])[0], publication_stage=row.publication_stage or "UNKNOWN",
        material="TITANIUM" if ti_title else "UNVERIFIED", alloy=alloy, process=process,
        fatigue_regime=[name for name, pattern in REGIME_PATTERNS if re.search(pattern, title, re.I)],
        mechanisms=[name for name, pattern in MECHANISM_PATTERNS if re.search(pattern, title, re.I)],
        characterization=[name for name, pattern in CHARACTERIZATION_PATTERNS if re.search(pattern, title, re.I)],
        topics=topics, primary_topic=primary, secondary_tags=[tag for tag in topics if tag != primary],
        sources=list(row.source_database), OA_locations=list(row.OA_locations),
        fulltext_locations=[{"pdf_url": row.pdf_candidate_url, "status": "CANDIDATE_UNVERIFIED"}] if row.pdf_candidate_url else [],
        citation_count=row.citation_count, scientific_relevance_score=float(relevance),
        fulltext_availability_score=availability,
        tier_candidate="TIER1_CORE_DIRECT" if ti_title and fatigue_title else "SCREEN_REQUIRED",
        discovery_score=round(score, 3), abstract=row.abstract,
    )


def merge_records(records: list[CandidateRecord]) -> list[CandidateRecord]:
    """DOI first; title+first-author fallback when an identifier is absent."""
    merged: list[CandidateRecord] = []
    by_doi: dict[str, CandidateRecord] = {}
    by_title_author: dict[tuple[str, str], CandidateRecord] = {}
    for row in records:
        first_author = (row.authors or [""])[0].split(",", 1)[0].casefold().strip()
        fallback = (normalize_title(row.canonical_title), first_author)
        existing = by_doi.get(row.DOI) if row.DOI else None
        if existing is None and fallback[0] and fallback[1]:
            existing = by_title_author.get(fallback)
        if existing is None:
            merged.append(row)
            existing = row
        else:
            existing.sources = list(dict.fromkeys(existing.sources + row.sources))
            seen_urls = {str(item.get("pdf_url") or "") for item in existing.OA_locations}
            existing.OA_locations.extend(item for item in row.OA_locations if str(item.get("pdf_url") or "") not in seen_urls)
            existing.citation_count = max(existing.citation_count, row.citation_count)
            existing.discovery_score = max(existing.discovery_score, row.discovery_score)
            existing.topics = list(dict.fromkeys(existing.topics + row.topics))
            existing.secondary_tags = [tag for tag in existing.topics if tag != existing.primary_topic]
            existing.fatigue_regime = list(dict.fromkeys(existing.fatigue_regime + row.fatigue_regime))
            existing.mechanisms = list(dict.fromkeys(existing.mechanisms + row.mechanisms))
            existing.characterization = list(dict.fromkeys(existing.characterization + row.characterization))
            existing.scientific_relevance_score = max(existing.scientific_relevance_score, row.scientific_relevance_score)
            existing.fulltext_availability_score = max(existing.fulltext_availability_score, row.fulltext_availability_score)
            existing.fulltext_locations = list({str(item.get("pdf_url") or ""): item for item in existing.fulltext_locations + row.fulltext_locations}.values())
            if not existing.DOI and row.DOI:
                existing.DOI = row.DOI
            if not existing.abstract and row.abstract:
                existing.abstract = row.abstract
        if row.DOI:
            by_doi[row.DOI] = existing
        if fallback[0] and fallback[1]:
            by_title_author[fallback] = existing
    return merged
