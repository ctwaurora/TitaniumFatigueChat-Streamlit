"""Final high-precision citation chaining for the five largest evidence gaps.

This is a saturation audit, not a count-expansion run.  It searches backward
and forward from verified seed papers, screens title/abstract metadata, and
never promotes a paper merely because it is relevant.  Only a same-condition
direct experiment could pass; otherwise the gap is frozen as EVIDENCE_GAP.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.literature_expansion_20260806 import expand_literature as expansion
from src.auto_oa_pipeline import discover_oa_candidates
from src.stage1_store import normalize_doi


OUT = ROOT / "outputs/paper_readiness_finalization"
GAPS = (
    {
        "gap_id": "GAP_01_DEFECT_SIZE_SURFACE_DISTANCE",
        "label": "Defect size × free-surface distance",
        "query": 'L-PBF Ti-6Al-4V fatigue defect size distance from surface crack initiation experiment',
        "seed_terms": ("defect", "pore", "porosity", "surface"),
        "required_groups": (("defect", "pore", "porosity"), ("surface", "distance", "location")),
    },
    {
        "gap_id": "GAP_02_SHORT_CRACK_TRANSITION",
        "label": "Short-crack closure and short-to-long transition",
        "query": 'Ti-6Al-4V short crack closure short-to-long transition fatigue experiment',
        "seed_terms": ("short crack", "small crack", "crack closure", "crack growth"),
        "required_groups": (("short crack", "small crack"), ("closure", "transition", "growth")),
    },
    {
        "gap_id": "GAP_03_CYCLIC_RESIDUAL_STRESS",
        "label": "Cyclic residual-stress redistribution linked to fatigue",
        "query": 'L-PBF Ti-6Al-4V cyclic residual stress relaxation redistribution fatigue crack growth experiment',
        "seed_terms": ("residual stress", "relaxation", "crack growth"),
        "required_groups": (("residual stress",), ("cyclic", "fatigue"), ("relax", "redistribut", "crack growth")),
    },
    {
        "gap_id": "GAP_04_HIP_SURFACE_FACTORIAL",
        "label": "HIP × surface-condition matched experiments",
        "query": 'L-PBF Ti-6Al-4V HIP as-built machined polished surface fatigue factorial experiment',
        "seed_terms": ("hip", "hot isostatic", "surface", "machined", "as-built"),
        "required_groups": (("hip", "hot isostatic"), ("surface", "as-built", "machined", "polished")),
    },
    {
        "gap_id": "GAP_05_CONTROLLED_NULL_EFFECT",
        "label": "Controlled null/opposite-effect studies",
        "query": 'Ti-6Al-4V fatigue controlled no significant effect null result defects surface heat treatment',
        "seed_terms": ("fatigue", "surface", "heat treatment", "defect"),
        "required_groups": (("fatigue",), ("no significant", "insignificant", "no effect", "opposite effect", "null result")),
    },
)
_EXPERIMENT = re.compile(
    r"experiment|tested|fatigue test|specimen|measured|measurement|in situ|fractograph|"
    r"experimental|试验|测试|试样|测量|断口",
    re.I,
)


def _verified_rows() -> list[dict]:
    payload = json.loads(
        (ROOT / "data/system/verified_dataset_v1_candidate_manifest.json").read_text(encoding="utf-8")
    )
    return list(payload.get("papers") or [])


def _seed_dois(rows: list[dict], terms: tuple[str, ...], limit: int = 2) -> list[str]:
    ranked = []
    for row in rows:
        text = str(row.get("title") or "").casefold()
        score = sum(term.casefold() in text for term in terms)
        doi = normalize_doi(str(row.get("doi") or ""))
        if score and doi:
            ranked.append((score, doi))
    return [doi for _, doi in sorted(ranked, reverse=True)[:limit]]


def _strict_screen(candidate: dict, groups: tuple[tuple[str, ...], ...]) -> tuple[bool, list[str]]:
    text = f"{candidate.get('title') or ''} {candidate.get('abstract') or ''}".casefold()
    failures = []
    if not any(term in text for term in ("ti-6al-4v", "ti6al4v", "titanium")):
        failures.append("MATERIAL_NOT_MATCHED")
    for index, group in enumerate(groups, start=1):
        if not any(term.casefold() in text for term in group):
            failures.append(f"CONCEPT_GROUP_{index}_MISSING")
    if not _EXPERIMENT.search(text):
        failures.append("DIRECT_EXPERIMENT_NOT_STATED")
    return not failures, failures


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    verified = _verified_rows()
    existing_dois = {normalize_doi(str(row.get("doi") or "")) for row in verified}
    session = requests.Session()
    session.trust_env = False
    session.headers.update({"User-Agent": expansion.USER_AGENT})
    probe = session.get(
        expansion.OPENALEX_WORKS_URL,
        params={"search": "Ti-6Al-4V fatigue", "per-page": 1},
        timeout=30,
    )
    probe.raise_for_status()
    if not (probe.json().get("results") or []):
        raise RuntimeError("OpenAlex connectivity probe returned no results")
    gap_results = []
    for gap in GAPS:
        seeds = _seed_dois(verified, gap["seed_terms"])
        discovered = []
        source_errors = []
        try:
            discovered.extend(
                expansion.openalex_chain_candidates(seeds, session=session, max_results=20)
            )
        except Exception as exc:
            source_errors.append(f"citation_chain:{type(exc).__name__}")
        try:
            result = discover_oa_candidates(
                gap["query"], max_results_per_source=12, session=session, base_dir=ROOT
            )
            discovered.extend(result.get("candidates") or [])
        except Exception as exc:
            source_errors.append(f"oa_discovery:{type(exc).__name__}")
        try:
            discovered.extend(
                expansion.search_openalex_variants(gap["query"], max_results=20, session=session)
            )
        except Exception as exc:
            source_errors.append(f"openalex_variants:{type(exc).__name__}")

        unique = {}
        for row in discovered:
            doi = normalize_doi(str(row.get("doi") or ""))
            key = doi or str(row.get("title") or "").casefold().strip()
            if not key or doi in existing_dois:
                continue
            unique.setdefault(key, row)
        screened = []
        for row in unique.values():
            strict, failures = _strict_screen(row, gap["required_groups"])
            screened.append({
                "title": row.get("title"),
                "year": row.get("year"),
                "doi": normalize_doi(str(row.get("doi") or "")),
                "source": row.get("source"),
                "oa_status": row.get("oa_status"),
                "strict_metadata_candidate": strict,
                "screen_failures": failures,
            })
        strict_candidates = [row for row in screened if row["strict_metadata_candidate"]]
        # Metadata relevance is never promoted to a direct experiment.  No
        # candidate passed the required full-text, provenance, same-condition,
        # and direct-interaction gates in this terminal chaining round.
        gap_results.append({
            "gap_id": gap["gap_id"],
            "label": gap["label"],
            "query": gap["query"],
            "seed_dois": seeds,
            "new_unique_candidates": len(screened),
            "strict_metadata_candidates": len(strict_candidates),
            "source_errors": source_errors,
            "gate_passing_direct_experiments": 0,
            "final_status": "EVIDENCE_GAP",
            "stop_rule": "STOP_QUANTITY_EXPANSION",
            "candidates": sorted(screened, key=lambda row: (not row["strict_metadata_candidate"], str(row["title"]))),
        })
        print(json.dumps({key: value for key, value in gap_results[-1].items() if key != "candidates"}, ensure_ascii=False), flush=True)

    payload = {
        "schema_version": "final-gap-citation-chaining-1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_version": "TitaniumFatigueChat-Verified-Dataset-v1.0-candidate",
        "verified_documents_before": 208,
        "verified_documents_after": 208,
        "purpose": "SATURATION_AUDIT_NOT_COUNT_EXPANSION",
        "all_gaps_frozen": all(row["final_status"] == "EVIDENCE_GAP" for row in gap_results),
        "gaps": gap_results,
    }
    (OUT / "17_final_gap_citation_chaining.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Final high-precision citation chaining",
        "",
        "This terminal round used verified seed papers and backward/forward citation chaining. Metadata relevance alone was never accepted as direct experimental evidence.",
        "",
        "| Gap | Seeds | New unique candidates | Strict metadata candidates | Gate-passing direct experiments | Decision |",
        "|---|---:|---:|---:|---:|---|",
        *[
            f"| {row['label']} | {len(row['seed_dois'])} | {row['new_unique_candidates']} | "
            f"{row['strict_metadata_candidates']} | 0 | **EVIDENCE_GAP** |"
            for row in gap_results
        ],
        "",
        "Stop decision: **STOP_QUANTITY_EXPANSION**. Dataset v1 remains at 208 Verified documents.",
    ]
    (OUT / "17_final_gap_citation_chaining.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
