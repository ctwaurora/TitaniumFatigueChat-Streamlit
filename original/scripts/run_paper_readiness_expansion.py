"""Gap-driven OA acquisition for the paper-readiness finalization phase.

The run intentionally stops after legal download, deep read, and the existing
quality gate. Promotion into Verified Dataset v1 is a separate audited step.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.literature_expansion_20260806 import expand_literature as runner
from src.formal_pdf_protection import validate_formal_pdf_locks


runner.OUT_DIR = ROOT / "outputs/paper_readiness_finalization/phase2_expansion"
runner.QUERY_PLAN = [
    {
        "query_id": "P0_DEFECT_DISTANCE_01",
        "theme": "P0_DEFECT_LOCATION",
        "query": "L-PBF Ti-6Al-4V same defect size distance from free surface fatigue crack initiation XCT",
    },
    {
        "query_id": "P0_DEFECT_DISTANCE_02",
        "theme": "P0_DEFECT_LOCATION",
        "query": "additive Ti-6Al-4V artificial defect depth near surface internal sqrt area fatigue life experiment",
    },
    {
        "query_id": "P0_SHORT_CRACK_01",
        "theme": "P0_SHORT_CRACK",
        "query": "Ti-6Al-4V microstructurally physically short crack da dN Delta K effective experiment",
    },
    {
        "query_id": "P0_SHORT_CRACK_02",
        "theme": "P0_SHORT_CRACK",
        "query": "additive Ti-6Al-4V short crack long crack transition crack closure experiment",
    },
    {
        "query_id": "P0_RESIDUAL_01",
        "theme": "P0_RESIDUAL_STRESS",
        "query": "L-PBF Ti-6Al-4V cyclic residual stress relaxation fatigue XRD crack growth",
    },
    {
        "query_id": "P0_RESIDUAL_02",
        "theme": "P0_RESIDUAL_STRESS",
        "query": "additive Ti-6Al-4V residual stress redistribution crack closure fatigue experiment",
    },
    {
        "query_id": "P0_HIP_SURFACE_01",
        "theme": "P0_HIP",
        "query": "L-PBF Ti-6Al-4V HIP as-built machined polished surface fatigue crack initiation comparison",
    },
    {
        "query_id": "P0_HIP_SURFACE_02",
        "theme": "P0_HIP",
        "query": "additive Ti-6Al-4V post HIP surface dominated fatigue internal defect closure experiment",
    },
    {
        "query_id": "P0_NULL_01",
        "theme": "P0_COUNTER",
        "query": "Ti-6Al-4V fatigue no significant effect defect size alone insufficient build orientation experiment",
    },
    {
        "query_id": "P0_NULL_02",
        "theme": "P0_COUNTER",
        "query": "Ti-6Al-4V residual stress rapidly relaxed limited fatigue benefit experiment",
    },
]


def _defer_promotion(base_dir: Path, pending_formal: list[str]) -> dict:
    return {
        "finalized_paper_count": 0,
        "deferred_pending_paper_ids": list(dict.fromkeys(pending_formal)),
        "reason": "PAPER_READINESS_REQUIRES_SEPARATE_VERIFIED_PROMOTION",
    }


if __name__ == "__main__":
    validate_formal_pdf_locks(ROOT, require_lock=True)
    runner.finalize = _defer_promotion
    raise SystemExit(runner.main())
