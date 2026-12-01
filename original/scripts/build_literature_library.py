"""
build_literature_library.py — Build SCI-grade literature library for TitaniumFatigueChat
面向 L-PBF Ti-6Al-4V 疲劳论文的 seed literature 核验、分类、建库。

用法:
    python scripts/build_literature_library.py

输出:
    data/candidate_papers.csv
    data/literature_database.csv
    data/manual_download_needed.csv
    outputs/26_literature_library_build_report.md
"""

import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote
from urllib.request import Request, urlopen

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
PAPERS_DIR = BASE_DIR / "papers"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# SEED LITERATURE LIST
# ═══════════════════════════════════════════════════════════════════════════

SEED_PAPERS = [
    # ── Reviews ──
    {"id": "S001", "title": "Fatigue performance of selective laser melted Ti6Al4V components: state of the art", "suggested_tags": "review; SLM; Ti64; fatigue", "type": "review"},
    {"id": "S002", "title": "Fatigue behaviour of laser powder bed fusion (L-PBF) Ti–6Al–4V, Al–Si–Mg and stainless steels: a brief overview", "suggested_tags": "review; LPBF; fatigue", "type": "review"},
    {"id": "S003", "title": "A review of the fatigue properties of additively manufactured Ti-6Al-4V", "suggested_tags": "review; AM Ti64; fatigue", "type": "review"},
    {"id": "S004", "title": "Additive manufacturing and postprocessing of Ti–6Al–4V for superior mechanical properties", "suggested_tags": "review; post-processing", "type": "review"},
    {"id": "S005", "title": "Additive manufacturing of fatigue resistant materials: challenges and opportunities", "suggested_tags": "review; AI background", "type": "review"},
    {"id": "S006", "title": "A holistic review on fatigue properties of additively manufactured metals", "suggested_tags": "review; fatigue dataset", "type": "review"},
    {"id": "S007", "title": "Additive manufacturing of metals: a brief review of the characteristic microstructures and properties of steels, Ti–6Al–4V and high-entropy alloys", "suggested_tags": "review; microstructure", "type": "review"},
    {"id": "S008", "title": "Bridging process, microstructure, and fatigue behavior in L-PBF Ti-6Al-4V", "suggested_tags": "review; process-microstructure-fatigue", "type": "review"},

    # ── Pore / Defect — Fatigue Life ──
    {"id": "S009", "title": "Impact of Surface and Pore Characteristics on Fatigue Life of Laser Powder Bed Fusion Ti-6Al-4V Alloy Described by Neural Network Models", "suggested_tags": "pore_size; surface; Nf; ML", "type": "pore_fatigue_life"},
    {"id": "S010", "title": "Effects of defects in laser additive manufactured Ti–6Al–4V on fatigue properties", "suggested_tags": "defect; fatigue", "type": "pore_fatigue_life"},
    {"id": "S011", "title": "Influence of defects on mechanical properties of Ti–6Al–4V components produced by selective laser melting and electron beam melting", "suggested_tags": "defect; SLM; EBM", "type": "pore_fatigue_life"},
    {"id": "S012", "title": "Effects of Process Parameters and Process Defects on the Fatigue Performance of Laser Powder Bed Fusion-Fabricated Ti-6Al-4V Alloy", "suggested_tags": "process defects; fatigue", "type": "pore_fatigue_life"},
    {"id": "S013", "title": "Fatigue life prediction for LPBF-fabricated Ti-6Al-4V up to very-high-cycle fatigue regime", "suggested_tags": "VHCF; prediction; defects", "type": "pore_fatigue_life"},
    {"id": "S014", "title": "Critical defect-driven fatigue evolution mechanism and life prediction of laser powder bed fusion components", "suggested_tags": "critical defect; life prediction", "type": "pore_fatigue_life"},
    {"id": "S015", "title": "Empirical fatigue life model based on micro-CT defect characterization for L-PBF Ti-6Al-4V", "suggested_tags": "micro-CT; life model", "type": "pore_fatigue_life"},
    {"id": "S016", "title": "Image-based study on fatigue crack initiation mechanism of as-built PBF-LB Ti-6Al-4V", "suggested_tags": "crack initiation; image-based", "type": "pore_fatigue_life"},
    {"id": "S017", "title": "High cycle fatigue behavior of a selective laser melted Ti6Al4V alloy at different stress ratios", "suggested_tags": "HCF; stress ratio; pores", "type": "pore_fatigue_life"},
    {"id": "S018", "title": "High-cycle and very-high-cycle fatigue behavior at two stress ratios of L-PBF Ti-6Al-4V", "suggested_tags": "HCF; VHCF; R ratio", "type": "pore_fatigue_life"},
    {"id": "S019", "title": "Microstructure and defect sensitivities in the very high-cycle fatigue behavior of LPBF-Ti-6Al-4V", "suggested_tags": "VHCF; microstructure; defect", "type": "pore_fatigue_life"},
    {"id": "S020", "title": "Fatigue performance of laser additive manufactured Ti–6Al–4V in very high cycle fatigue regime up to 109 cycles", "suggested_tags": "VHCF", "type": "pore_fatigue_life"},

    # ── Micro-CT / Defect Characterization ──
    {"id": "S021", "title": "Quantitative study of geometric characteristics and formation mechanism of porosity defects in selective laser melted Ti6Al4V alloy by micro-computed tomography", "suggested_tags": "micro-CT; porosity", "type": "micro_ct_defects"},
    {"id": "S022", "title": "A study of keyhole porosity in selective laser melting: single-track scanning with micro-CT analysis", "suggested_tags": "keyhole porosity; micro-CT", "type": "micro_ct_defects"},
    {"id": "S023", "title": "Computed tomography for characterization of fatigue performance of selective laser melted parts", "suggested_tags": "CT; fatigue performance", "type": "micro_ct_defects"},
    {"id": "S024", "title": "Image-based Study on Fatigue Crack Initiation Mechanism of LPBF Ti-6Al-4V", "suggested_tags": "image-based; initiation", "type": "micro_ct_defects"},
    {"id": "S025", "title": "Investigation of individual lack-of-fusion defects in the fatigue life of L-PBF Ti6Al4V", "suggested_tags": "LOF defect; fatigue life", "type": "micro_ct_defects"},
    {"id": "S026", "title": "Laser-inherent porosity defects in additively manufactured Ti-6Al-4V investigated by X-ray micro-CT", "suggested_tags": "porosity; X-ray CT", "type": "micro_ct_defects"},
    {"id": "S027", "title": "Analysis of defect generation in Ti–6Al–4V parts made using powder bed fusion additive manufacturing processes", "suggested_tags": "defect generation", "type": "micro_ct_defects"},
    {"id": "S028", "title": "Spatial and geometrical-based characterization of microstructure and microhardness for an electron beam melted Ti–6Al–4V component", "suggested_tags": "geometry; microstructure", "type": "micro_ct_defects"},

    # ── Surface Roughness ──
    {"id": "S029", "title": "Effect of surface roughness on fatigue performance of additive manufactured Ti–6Al–4V", "suggested_tags": "surface roughness; fatigue", "type": "surface_roughness"},
    {"id": "S030", "title": "Fatigue performance of additively manufactured Ti–6Al–4V: surface condition vs internal defects", "suggested_tags": "surface vs internal defect", "type": "surface_roughness"},
    {"id": "S031", "title": "Improved fatigue strength of additively manufactured Ti6Al4V by surface post processing", "suggested_tags": "post-processing; fatigue", "type": "surface_roughness"},
    {"id": "S032", "title": "The impact of surface orientation on surface roughness and fatigue life of laser-based powder bed fusion Ti-6Al-4V", "suggested_tags": "surface orientation; roughness", "type": "surface_roughness"},
    {"id": "S033", "title": "Surface improvement of laser powder bed fusion manufactured Ti6Al4V components", "suggested_tags": "surface finishing", "type": "surface_roughness"},
    {"id": "S034", "title": "Surface treatment of powder-bed fusion additive manufactured metals for improved fatigue life", "suggested_tags": "surface treatment; fatigue", "type": "surface_roughness"},
    {"id": "S035", "title": "Effect of Surface Roughness on Fatigue Strength of Ti-6Al-4V Alloy Manufactured by Additive Manufacturing", "suggested_tags": "roughness; fatigue strength", "type": "surface_roughness"},
    {"id": "S036", "title": "Effect of hirtisation on the roughness and fatigue performance of porous titanium lattice structures", "suggested_tags": "roughness; lattice; Ti64", "type": "surface_roughness"},

    # ── HIP / Heat Treatment ──
    {"id": "S037", "title": "Hot Isostatic Pressing for Fatigue Critical Additively Manufactured Ti-6Al-4V", "suggested_tags": "HIP; fatigue critical", "type": "hip_heat_treatment"},
    {"id": "S038", "title": "Influence of defects, surface roughness and HIP on the fatigue strength of Ti–6Al–4V manufactured by additive manufacturing", "suggested_tags": "HIP; defect; roughness", "type": "hip_heat_treatment"},
    {"id": "S039", "title": "Effects of Build Direction and Heat Treatment on the Defect Characterization and Fatigue Properties of Laser Powder Bed Fusion Ti6Al4V", "suggested_tags": "heat treatment; build direction", "type": "hip_heat_treatment"},
    {"id": "S040", "title": "Microstructure and tensile properties of selectively laser-melted and of HIPed laser-melted Ti–6Al–4V", "suggested_tags": "HIP; microstructure", "type": "hip_heat_treatment"},
    {"id": "S041", "title": "The role of microstructural evolution on the fatigue behavior of additively manufactured Ti-6Al-4V alloy", "suggested_tags": "microstructure evolution", "type": "hip_heat_treatment"},
    {"id": "S042", "title": "Fatigue performance at ultra-low porosity of Ti6Al4V manufactured by laser powder bed fusion", "suggested_tags": "ultra-low porosity", "type": "hip_heat_treatment"},
    {"id": "S043", "title": "High-Cycle Fatigue Performance of Laser Powder Bed Fusion Ti-6Al-4V after Heat Treatment", "suggested_tags": "HCF; heat treatment", "type": "hip_heat_treatment"},

    # ── FCGR / Paris Law ──
    {"id": "S044", "title": "Fatigue crack growth behavior of laser powder bed fusion additive manufactured Ti-6Al-4V: Roles of post heat treatment and build orientation", "suggested_tags": "FCGR; Paris; heat treatment", "type": "fcgr_paris_law"},
    {"id": "S045", "title": "Near-threshold fatigue crack growth rates of Laser Powder Bed Fusion produced Ti-6Al-4V", "suggested_tags": "ΔKth; FCGR", "type": "fcgr_paris_law"},
    {"id": "S046", "title": "Representing crack growth in additively manufactured Ti-6Al-4V", "suggested_tags": "crack growth model", "type": "fcgr_paris_law"},
    {"id": "S047", "title": "Fatigue crack growth in Ti-6Al-4V specimens produced by Laser Powder Bed Fusion", "suggested_tags": "FCGR; LPBF", "type": "fcgr_paris_law"},
    {"id": "S048", "title": "Overloading effect on transient fatigue crack growth of Ti-6Al-4V parts produced by Laser Powder Bed Fusion", "suggested_tags": "overload; transient FCGR", "type": "fcgr_paris_law"},
    {"id": "S049", "title": "Fatigue crack growth under corrosive environments of Ti-6Al-4V specimens produced by SLM", "suggested_tags": "FCGR; environment", "type": "fcgr_paris_law"},
    {"id": "S050", "title": "Fatigue crack growth behavior in additive manufactured SLM Ti6Al4V alloy with embedded defects", "suggested_tags": "embedded defect; FCGR", "type": "fcgr_paris_law"},
]


# ═══════════════════════════════════════════════════════════════════════════
# API helpers
# ═══════════════════════════════════════════════════════════════════════════

def _safe_request(url: str, timeout: int = 15) -> Optional[Dict]:
    """Safe HTTP GET, returns None on failure."""
    try:
        req = Request(url, headers={
            "User-Agent": "TitaniumFatigueChat/1.0 (mailto:research@example.com)",
            "Accept": "application/json",
        })
        with urlopen(req, timeout=timeout) as resp:
            data = resp.read().decode("utf-8")
            return json.loads(data) if data else None
    except Exception:
        return None


def verify_via_openalex(title: str) -> Dict[str, Any]:
    """
    Verify paper via OpenAlex API.
    Returns dict with verification results.
    """
    encoded = quote(title)
    url = (
        f"https://api.openalex.org/works?"
        f"filter=title.search:{encoded}"
        f"&sort=relevance_score:desc"
        f"&per_page=3"
        f"&select=id,title,authorships,publication_year,doi,primary_location,open_access,cited_by_count"
    )
    data = _safe_request(url)
    if not data or "results" not in data or not data["results"]:
        return {"verified": False, "confidence": 0}

    best = data["results"][0]
    best_title = (best.get("title") or "").lower()
    query_title = title.lower()[:40]

    # Check if title matches
    title_match = query_title in best_title or best_title[:40] in query_title

    year = best.get("publication_year")
    doi = (best.get("doi") or "").replace("https://doi.org/", "")
    oa_info = best.get("open_access", {}) or {}
    is_oa = oa_info.get("is_oa", False)
    oa_url = oa_info.get("oa_url", "")

    # Authors
    authors = []
    for a in best.get("authorships", []):
        name = a.get("author", {}).get("display_name", "")
        if name:
            authors.append(name)

    # Journal
    loc = best.get("primary_location", {}) or {}
    source = loc.get("source", {}) or {}
    journal = source.get("display_name", "")

    return {
        "verified": title_match,
        "confidence": 0.9 if title_match else 0.3,
        "title": best.get("title", ""),
        "authors": "; ".join(authors[:5]),
        "year": year,
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else "",
        "journal": journal,
        "is_open_access": is_oa,
        "pdf_url": oa_url or "",
        "cited_count": best.get("cited_by_count", 0),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Classification
# ═══════════════════════════════════════════════════════════════════════════

TYPE_FOLDERS = {
    "review": "reviews",
    "pore_fatigue_life": "pore_fatigue_life",
    "micro_ct_defects": "micro_ct_defects",
    "surface_roughness": "surface_roughness",
    "hip_heat_treatment": "hip_heat_treatment",
    "fcgr_paris_law": "fcgr_paris_law",
    "defect_tolerance_models": "defect_tolerance_models",
    "ai_materials_fatigue": "ai_materials_fatigue",
    "candidate": "candidate_papers",
    "other": "other",
}

TYPE_RESEARCH_TOPICS = {
    "review": "综述; 文献综述; 已有共识",
    "pore_fatigue_life": "孔隙/缺陷-疲劳寿命关系",
    "micro_ct_defects": "micro-CT缺陷三维表征",
    "surface_roughness": "表面粗糙度效应",
    "hip_heat_treatment": "HIP与热处理影响",
    "fcgr_paris_law": "裂纹扩展与Paris参数",
    "defect_tolerance_models": "缺陷容限模型",
    "ai_materials_fatigue": "AI/机器学习-材料疲劳",
    "candidate": "候选未分类",
    "other": "其他",
}

# Secondary type keywords
SECONDARY_KEYWORDS = {
    "micro_ct_defects": ["micro-ct", "x-ray", "computed tomography", "microtomography"],
    "surface_roughness": ["surface roughness", "surface finish", "polished", "machined", "shot peening"],
    "hip_heat_treatment": ["hip", "hot isostatic pressing", "annealing", "heat treatment"],
    "fcgr_paris_law": ["crack growth", "fcgr", "da/dn", "paris", "crack propagation"],
    "defect_tolerance_models": ["murakami", "kitagawa", "el haddad", "threshold", "defect tolerance"],
    "ai_materials_fatigue": ["machine learning", "neural network", "data-driven", "artificial intelligence"],
}


def classify_paper(title: str, primary_type: str, abstract: str = "") -> Dict[str, Any]:
    """
    Classify paper into types and determine storage folder.
    """
    text = (title + " " + abstract).lower()
    folder = TYPE_FOLDERS.get(primary_type, "candidate_papers")
    topic = TYPE_RESEARCH_TOPICS.get(primary_type, "疲劳力学")

    # Determine secondary types
    secondary = []
    tags = []
    for stype, keywords in SECONDARY_KEYWORDS.items():
        if stype != primary_type:
            for kw in keywords:
                if kw in text:
                    secondary.append(stype)
                    tags.append(kw)
                    break

    # Determine if conflict-relevant
    conflict_keywords = [
        "compet", "dominant", "surface vs", "versus", "vs internal",
        "conflict", "contradict", "discrepancy", "争论", "争议",
    ]
    is_conflict = any(kw in text for kw in conflict_keywords)

    tags_str = "; ".join(tags[:5]) if tags else primary_type
    secondary_str = "; ".join(secondary[:3]) if secondary else ""

    return {
        "paper_type_primary": primary_type,
        "paper_type_secondary": secondary_str,
        "research_topic": topic,
        "storage_folder": folder,
        "tags": tags_str,
        "is_conflict_relevant": str(is_conflict),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Relevance scoring for literature database ingestion
# ═══════════════════════════════════════════════════════════════════════════

def score_relevance(title: str, primary_type: str, verified: Dict) -> float:
    """
    Score paper relevance for ingestion into literature_database.csv (0.0-1.0).
    Threshold: >= 0.70 for ingestion.
    """
    score = 0.0
    text = title.lower()

    # Domain relevance
    domain_kw = ["ti-6al-4v", "ti64", "titanium", "l-pbf", "slm",
                  "laser powder bed", "additive manufactur"]
    if any(kw in text for kw in domain_kw):
        score += 0.25

    # Fatigue relevance
    fatigue_kw = ["fatigue", "crack", "fcgr", "s-n", "da/dn", "fracture", "failure"]
    if any(kw in text for kw in fatigue_kw):
        score += 0.20

    # Primary type relevance (core variables)
    type_bonus = {
        "pore_fatigue_life": 0.25,
        "fcgr_paris_law": 0.25,
        "micro_ct_defects": 0.20,
        "surface_roughness": 0.20,
        "hip_heat_treatment": 0.20,
        "review": 0.10,
        "defect_tolerance_models": 0.15,
        "ai_materials_fatigue": 0.10,
    }
    score += type_bonus.get(primary_type, 0.05)

    # Verified bonus
    if verified.get("verified"):
        score += 0.15
    if verified.get("doi"):
        score += 0.10
    if verified.get("is_open_access"):
        score += 0.05

    return min(score, 1.0)


# ═══════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════════════

def build_literature_library(use_api: bool = True):
    """
    Build the SCI-grade literature library from seed papers.

    Args:
        use_api: Whether to query OpenAlex for verification (requires internet)
    """
    print(f"{'='*60}")
    print(f"Building SCI Literature Library")
    print(f"Seed papers: {len(SEED_PAPERS)}")
    print(f"API verification: {'ON' if use_api else 'OFF'}")
    print(f"{'='*60}")

    candidates = []
    lit_db = []
    manual_download = []
    verified_count = 0
    unverified_count = 0
    duplicate_count = 0

    # Track DOIs to avoid duplicates
    seen_dois = set()
    seen_titles = set()

    for i, seed in enumerate(SEED_PAPERS, 1):
        title = seed["title"]
        primary_type = seed["type"]
        suggested_tags = seed["suggested_tags"]
        print(f"\n[{i}/{len(SEED_PAPERS)}] Processing: {title[:60]}...")

        # Step 1: Verify via API
        verified = {"verified": False, "confidence": 0}
        if use_api:
            verified = verify_via_openalex(title)
            time.sleep(0.35)  # Rate limit
            v_status = "VERIFIED" if verified.get("verified") else "NOT FOUND"
            print(f"  API: {v_status} (conf={verified.get('confidence', 0):.1f})")

        is_verified = verified.get("verified", False)
        doi = verified.get("doi", "")

        # Step 2: Dedup
        if doi and doi in seen_dois:
            print(f"  DUPLICATE DOI: {doi}")
            duplicate_count += 1
            continue
        if doi:
            seen_dois.add(doi)

        title_norm = title.lower().strip()[:60]
        if title_norm in seen_titles:
            print(f"  DUPLICATE TITLE")
            duplicate_count += 1
            continue
        seen_titles.add(title_norm)

        # Step 3: Classify
        abstract = ""  # We don't have abstracts in seed list
        classification = classify_paper(title, primary_type, abstract)

        # Step 4: Score relevance
        relevance = score_relevance(title, primary_type, verified)

        # Step 5: Build candidate entry
        candidate_id = f"CAND_{i:04d}"
        verification_status = "verified" if is_verified else "unverified"
        download_status = "open_access" if verified.get("is_open_access") else "manual_download_needed"

        candidate_entry = {
            "candidate_id": candidate_id,
            "title_original": title,
            "title_verified": verified.get("title", title) if is_verified else title,
            "authors": verified.get("authors", ""),
            "year": str(verified.get("year", "")),
            "journal": verified.get("journal", ""),
            "doi": doi,
            "url": verified.get("url", ""),
            "source_database": "OpenAlex" if is_verified else "seed_list",
            "abstract": "",
            "keywords": suggested_tags,
            "is_verified": str(is_verified),
            "verification_status": verification_status,
            "is_open_access": str(verified.get("is_open_access", False)),
            "pdf_url": verified.get("pdf_url", ""),
            "paper_type_primary": classification["paper_type_primary"],
            "paper_type_secondary": classification["paper_type_secondary"],
            "research_topic": classification["research_topic"],
            "storage_folder": classification["storage_folder"],
            "tags": classification["tags"],
            "relevance_score": f"{relevance:.2f}",
            "classification_reason": f"Seed type: {primary_type}; API match: {is_verified}",
            "classification_confidence": "high" if is_verified else "medium",
            "download_status": download_status,
            "local_path": "",
            "status": "verified" if is_verified else "unverified",
            "notes": f"Suggested tags: {suggested_tags}",
        }
        candidates.append(candidate_entry)

        if is_verified:
            verified_count += 1
        else:
            unverified_count += 1

        # Step 6: If verified and relevant enough, ingest into literature_database
        should_ingest = is_verified and relevance >= 0.70
        if should_ingest:
            lit_entry = {
                "paper_id": f"LPBF_{len(lit_db)+1:04d}",
                "title": verified.get("title", title),
                "authors": verified.get("authors", ""),
                "year": str(verified.get("year", "")),
                "journal": verified.get("journal", ""),
                "doi": doi,
                "url": verified.get("url", ""),
                "paper_type_primary": classification["paper_type_primary"],
                "paper_type_secondary": classification["paper_type_secondary"],
                "storage_folder": classification["storage_folder"],
                "tags": classification["tags"],
                "material": "Ti-6Al-4V",
                "process": "L-PBF",
                "heat_treatment": "",
                "surface_state": "",
                "build_orientation": "",
                "fatigue_type": "",
                "stress_ratio_R": "",
                "stress_amplitude": "",
                "Nf": "",
                "fatigue_limit": "",
                "pore_size": "",
                "sqrt_area": "",
                "pore_location": "",
                "distance_to_surface": "",
                "pore_aspect_ratio": "",
                "porosity": "",
                "defect_type": "",
                "surface_roughness_Ra": "",
                "surface_roughness_Rz": "",
                "crack_initiation_site": "",
                "micro_CT_available": "",
                "SEM_available": "",
                "EBSD_available": "",
                "Delta_K": "",
                "da_dN": "",
                "Paris_C": "",
                "Paris_m": "",
                "Delta_Kth": "",
                "main_conclusion": "",
                "evidence_type": primary_type,
                "usable_for_hypothesis": "True",
                "usable_for_validation": "True",
                "verification_status": "verified",
                "notes": f"Added from seed list; relevance={relevance:.2f}",
            }
            lit_db.append(lit_entry)
            print(f"  [OK] INGESTED into literature_database.csv (score={relevance:.2f})")
        else:
            reason = "unverified" if not is_verified else f"low_relevance({relevance:.2f})"
            print(f"  [CANDIDATE] Candidate only ({reason})")
            if not is_verified:
                manual_download.append({
                    "title": title,
                    "doi": doi,
                    "url": verified.get("url", ""),
                    "journal": verified.get("journal", ""),
                    "reason": "未通过API核验，需人工确认",
                    "suggested_action": "手动搜索并核验题名和元数据",
                })

    # Step 7: Save candidate_papers.csv
    cand_fields = [
        "candidate_id", "title_original", "title_verified", "authors", "year",
        "journal", "doi", "url", "source_database", "abstract", "keywords",
        "is_verified", "verification_status", "is_open_access", "pdf_url",
        "paper_type_primary", "paper_type_secondary", "research_topic",
        "storage_folder", "tags", "relevance_score", "classification_reason",
        "classification_confidence", "download_status", "local_path", "status", "notes",
    ]
    with open(DATA_DIR / "candidate_papers.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cand_fields, extrasaction="ignore")
        writer.writeheader()
        for c in candidates:
            writer.writerow({k: c.get(k, "") for k in cand_fields})
    print(f"\n[OK] candidate_papers.csv: {len(candidates)} papers")

    # Step 8: Save literature_database.csv
    lit_fields = [
        "paper_id", "title", "authors", "year", "journal", "doi", "url",
        "paper_type_primary", "paper_type_secondary", "storage_folder", "tags",
        "material", "process", "heat_treatment", "surface_state", "build_orientation",
        "fatigue_type", "stress_ratio_R", "stress_amplitude", "Nf", "fatigue_limit",
        "pore_size", "sqrt_area", "pore_location", "distance_to_surface",
        "pore_aspect_ratio", "porosity", "defect_type",
        "surface_roughness_Ra", "surface_roughness_Rz",
        "crack_initiation_site", "micro_CT_available", "SEM_available", "EBSD_available",
        "Delta_K", "da_dN", "Paris_C", "Paris_m", "Delta_Kth",
        "main_conclusion", "evidence_type",
        "usable_for_hypothesis", "usable_for_validation",
        "verification_status", "notes",
    ]
    with open(DATA_DIR / "literature_database.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=lit_fields, extrasaction="ignore")
        writer.writeheader()
        for l in lit_db:
            writer.writerow({k: l.get(k, "") for k in lit_fields})
    print(f"[OK] literature_database.csv: {len(lit_db)} papers")

    # Step 9: Save manual_download_needed.csv
    man_fields = ["title", "doi", "url", "journal", "reason", "suggested_action"]
    with open(DATA_DIR / "manual_download_needed.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=man_fields, extrasaction="ignore")
        writer.writeheader()
        for m in manual_download:
            writer.writerow(m)
    print(f"[OK] manual_download_needed.csv: {len(manual_download)} papers")

    # Step 10: Generate report
    report = generate_report(
        len(SEED_PAPERS), verified_count, unverified_count,
        len(candidates), len(lit_db), duplicate_count,
        candidates, lit_db, manual_download,
    )
    report_path = OUTPUTS_DIR / "26_literature_library_build_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"[OK] Report: {report_path}")

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"  Seed papers: {len(SEED_PAPERS)}")
    print(f"  Verified: {verified_count}")
    print(f"  Unverified: {unverified_count}")
    print(f"  Duplicates: {duplicate_count}")
    print(f"  Literature database: {len(lit_db)}")
    print(f"  Candidate papers: {len(candidates)}")
    print(f"  Manual download needed: {len(manual_download)}")
    print(f"{'='*60}")

    return candidates, lit_db


def generate_report(
    n_seed: int, n_verified: int, n_unverified: int,
    n_candidates: int, n_lit: int, n_dup: int,
    candidates: List[Dict], lit_db: List[Dict],
    manual_download: List[Dict],
) -> str:
    """Generate the library build report markdown."""

    # Count by type
    type_counts = {}
    for c in candidates:
        t = c.get("paper_type_primary", "other")
        type_counts[t] = type_counts.get(t, 0) + 1

    lit_type_counts = {}
    for l in lit_db:
        t = l.get("paper_type_primary", "other")
        lit_type_counts[t] = lit_type_counts.get(t, 0) + 1

    # Top papers by relevance
    scored = [c for c in candidates if float(c.get("relevance_score", 0)) >= 0.3]
    scored.sort(key=lambda x: -float(x.get("relevance_score", 0)))

    lines = [
        "# Literature Library Build Report（文献库构建报告）",
        "",
        f"**生成时间**: {datetime.now().isoformat()}",
        "",
        "---",
        "",
        "## 1. 总体统计",
        "",
        f"| 指标 | 数量 |",
        f"|---|---|",
        f"| Seed 文献总数 | {n_seed} |",
        f"| 成功核验 | {n_verified} |",
        f"| 未核验 | {n_unverified} |",
        f"| 重复文献 | {n_dup} |",
        f"| 进入候选文献库 | {n_candidates} |",
        f"| 进入正式文献库 | {n_lit} |",
        f"| 需要手动下载 | {len(manual_download)} |",
        "",
        "---",
        "",
        "## 2. 文献类型分布（候选库）",
        "",
        "| 类型 | 数量 | 占比 |",
        "|---|---|---|",
    ]
    for t, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
        pct = cnt / max(n_candidates, 1) * 100
        lines.append(f"| {t} | {cnt} | {pct:.1f}% |")

    lines.extend([
        "",
        "## 3. 正式文献库类型分布",
        "",
        "| 类型 | 数量 |",
        "|---|---|",
    ])
    for t, cnt in sorted(lit_type_counts.items(), key=lambda x: -x[1]):
        lines.append(f"| {t} | {cnt} |")

    if manual_download:
        lines.extend([
            "",
            "## 4. 需手动下载的文献",
            "",
            "| 题名 | DOI | 期刊 |",
            "|---|---|---|",
        ])
        for m in manual_download[:10]:
            lines.append(f"| {m['title'][:50]} | {m.get('doi', '—')} | {m.get('journal', '—')} |")

    lines.extend([
        "",
        "## 5. 建议优先精读的前20篇文献",
        "",
        "| 排名 | 题名 | 类型 | 相关度 | 核验 |",
        "|---|---|---|---|---|",
    ])
    for i, c in enumerate(scored[:20], 1):
        t = (c.get("title_verified") or c.get("title_original", ""))[:50]
        ptype = c.get("paper_type_primary", "")
        score = c.get("relevance_score", "0")
        v = "[OK]" if c.get("is_verified") == "True" else "[FAIL]"
        lines.append(f"| {i} | {t} | {ptype} | {score} | {v} |")

    lines.extend([
        "",
        "---",
        "",
        "## 6. 建议下一步操作",
        "",
        "1. 对未核验文献进行手动搜索和核验",
        "2. 对 verified 文献下载全文并提取结构化字段",
        "3. 将 extracted 数据填入 literature_database.csv 的结构化字段",
        "4. 根据文献数据更新 equation_parameters / evidence_snippets",
        "5. 运行 `python scripts/update_literature_stats.py` 更新系统统计",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build SCI literature library")
    parser.add_argument("--no-api", action="store_true", help="Skip API verification")
    args = parser.parse_args()

    build_literature_library(use_api=not args.no_api)
